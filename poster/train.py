"""Train a single poster checkpoint, resuming at completed epoch boundaries."""

import argparse
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from omegaconf import OmegaConf

from poster.dataset import Trajectories, Windows
from poster.models import build, weights
from poster.paths import MODELS, TRAIN, VALID, WORK, checkpoint, digest, validate
from poster_td.helpers import seed_everything


def save(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def optimizers(model, family):
    if family in ("dino", "lewm"):
        model.reward_head.requires_grad_(False)
    if family == "ts":
        return list(model.optimizers().values())
    if family == "dino":
        return [
            torch.optim.AdamW(module.parameters(), lr=0.0005)
            for module in (model.predictor, model.action_encoder)
        ]
    parameters = model.parameters() if family == "flow_jepa" else model.wm.parameters()
    return [
        torch.optim.AdamW(
            parameters, lr=0.00005, weight_decay=0.001, fused=family == "flow_jepa"
        )
    ]


def loss(model, family, x, a):
    if family == "lewm":
        return model.wm({"visual": x}, a).loss
    if family == "flow_jepa":
        return model.loss(x, a)
    if family == "ts":
        return model.loss(x, a)[0]
    z = model.encode(x)
    return (model.predict(z[:, :3], a) - z[:, 1:4]).square().mean()


def td_train(condition, task, out, workers):
    from poster_td.training import train_tdmpc2 as td

    cfg = OmegaConf.load(Path(__file__).with_name("tdmpc2.yaml"))
    cfg.env.name = cfg.dataset.task = task
    cfg.dataset.condition = condition
    cfg.training.num_workers = workers
    work = WORK / "training" / condition / task / "tdmpc2"
    work.mkdir(exist_ok=True, parents=True)
    previous = Path.cwd()
    try:
        os.chdir(work)
        trainer = td.TDMPC2Trainer(cfg)
        trainer.total_epochs = max(0, 50 - trainer.epoch)
        trainer.run()
        final = torch.load(
            "checkpoints/model_50.pt", map_location="cpu", weights_only=True
        )
        final.update(condition=condition, task=task, family="tdmpc2")
        save(out, final)
    finally:
        os.chdir(previous)


def train(condition, task, family, workers):
    validate(condition, task)
    out = checkpoint(condition, task, family)
    if out.exists():
        print("Existing checkpoint:", out)
        return
    seed_everything(0)
    if family == "tdmpc2":
        td_train(condition, task, out, workers)
        return
    recovery = WORK / "training" / condition / task / family / "epoch.pt"
    model = build(family).cuda()
    donor = None
    if family == "flow_jepa":
        donor = checkpoint(condition, task, "lewm")
        base = weights(donor, condition, task, "lewm")
        if base["epoch"] != 20:
            raise ValueError("Flow-JEPA needs the matching epoch-20 LeWM model")
        prefix = "wm.encoder.visual."
        model.encoder.load_state_dict(
            {
                n[len(prefix) :]: v
                for n, v in base["model"].items()
                if n.startswith(prefix)
            },
            strict=True,
        )
        del base
    opts = optimizers(model, family)
    first = 1
    if recovery.exists():
        old = torch.load(recovery, map_location="cpu", weights_only=True)
        if (old["condition"], old["task"], old["family"]) != (condition, task, family):
            raise ValueError("Recovery checkpoint mismatch")
        if donor and old["donor_sha256"] != digest(donor):
            raise ValueError("Initialization checkpoint changed")
        model.load_state_dict(old["model"])
        for opt, state in zip(opts, old["optimizers"], strict=True):
            opt.load_state_dict(state)
        torch.set_rng_state(old["cpu_rng"])
        torch.cuda.set_rng_state(old["cuda_rng"])
        first = old["epoch"] + 1
        del old
    donor_hash = digest(donor) if donor else None
    trainset = Windows(Trajectories(condition, task, family, TRAIN))
    valid = (
        Windows(Trajectories(condition, task, family, VALID))
        if family != "flow_jepa"
        else None
    )
    for epoch in range(first, 21):
        model.train()
        order = torch.randperm(
            len(trainset), generator=torch.Generator().manual_seed(epoch)
        ).tolist()
        loader = DataLoader(
            Subset(trainset, order),
            batch_size=32,
            num_workers=workers,
            pin_memory=True,
            generator=torch.Generator().manual_seed(epoch),
        )
        total = 0.0
        for x, a in loader:
            for opt in opts:
                opt.zero_grad(set_to_none=True)
            micro = 4 if family == "ts" else 32
            for xx, aa in zip(x.split(micro), a.split(micro), strict=True):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    value = loss(model, family, xx.cuda(), aa.cuda()) * (
                        len(xx) / len(x)
                    )
                if not torch.isfinite(value):
                    raise FloatingPointError("Nonfinite training loss")
                value.backward()
                total += float(value.detach()) * len(x)
            if family == "flow_jepa":
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
            for opt in opts:
                opt.step()
        if valid is not None:
            model.eval()
            with (
                torch.random.fork_rng(),
                torch.inference_mode(),
                torch.autocast("cuda", dtype=torch.bfloat16),
            ):
                val = sum(
                    float(loss(model, family, x.cuda(), a.cuda())) * len(x)
                    for x, a in DataLoader(
                        valid,
                        batch_size=32,
                        num_workers=workers,
                        generator=torch.Generator().manual_seed(0),
                    )
                )
            print("validation", epoch, val / len(valid), flush=True)
        record = dict(
            condition=condition,
            task=task,
            family=family,
            epoch=epoch,
            model=model.state_dict(),
            donor_sha256=donor_hash,
        )
        save(
            recovery,
            dict(
                record,
                optimizers=[opt.state_dict() for opt in opts],
                cpu_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state(),
            ),
        )
        print("train", epoch, total / len(trainset), flush=True)
    save(
        out,
        dict(
            condition=condition,
            task=task,
            family=family,
            epoch=20,
            model=model.state_dict(),
            donor_sha256=donor_hash,
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("condition", "task"):
        p.add_argument(name)
    p.add_argument("family", choices=MODELS)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    train(a.condition, a.task, a.family, a.workers)


if __name__ == "__main__":
    main()
