"""Score a frozen model using the poster's recorded cases and frame IDs."""

import argparse
import hashlib
import numpy as np
import torch
from PIL import Image

from poster import measure
from poster.models import for_planning, load
from poster.paths import (
    MODELS,
    PROTOCOL,
    WORK,
    bank,
    checkpoint,
    digest,
    episode,
    label_file,
    read,
    save_json,
    stats,
    validate,
)
from poster.planning import rollout


def fit_data(condition, task, positions):
    pictures, targets = [], []
    from itertools import groupby

    for eid, group in groupby(positions, key=lambda pair: pair[0]):
        times = [row[1] for row in group]
        pictures.append(np.load(episode(condition, task, eid), mmap_mode="r")[times])
        with np.load(label_file(task, eid)) as raw:
            targets.append(measure.labels(task, raw["obs"][times]))
    return np.concatenate(pictures), np.concatenate(targets)


def window(condition, task, case, starts):
    eid = case["source_episode"]
    frames = starts[:, None] + np.arange(0, 26, 5)
    rgb = np.load(episode(condition, task, eid), mmap_mode="r")[frames]
    with np.load(label_file(task, eid)) as raw:
        y = measure.labels(task, raw["obs"][frames])
        act = raw["action"][starts[:, None] + np.arange(1, 26), :2].reshape(-1, 5, 10)
        if not np.isfinite(act).all():
            raise ValueError("Invalid recorded actions")
    return rgb, y, act


def probe(condition, task, family, model, cases, coords):
    fit = fit_data(condition, task, coords["train_positions"])
    valid = fit_data(condition, task, coords["validation_positions"])
    images, states, actions, keys, swapped = [], [], [], [], []
    for c in cases:
        starts = c["offset"] + np.linspace(0, c["budget"] - 25, 4, dtype=int)
        x, y, a = window(condition, task, c, starts)
        images.append(x)
        states.append(y)
        actions.append(a)
        keys.extend(
            (c["index"], c["source_episode"], int(s) + 10, c["planner_seed"])
            for s in starts
        )
        if condition != "hidden":
            other = "walls" if condition == "original" else "original"
            swapped.append(
                np.load(episode(other, task, c["source_episode"]), mmap_mode="r")[
                    starts + 10
                ]
            )
    test = (
        np.concatenate(images),
        np.concatenate(states),
        np.concatenate(actions),
        np.asarray(keys),
        np.concatenate(swapped) if swapped else None,
    )
    penalty, rows = measure.score(
        family, model, fit, valid, test, stats(condition, task)
    )
    return dict(ridge=penalty, heldout_cases=len(cases), windows=len(keys), rows=rows)


def pixel_hash(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def endpoints(condition, task, c):
    pixels = np.load(episode(condition, task, c["source_episode"]), mmap_mode="r")
    start = c["offset"]
    return pixels[start], pixels[start + c["budget"]]


def plan(condition, task, family, folder, cases, identity, split):
    from poster.envs import make

    model = for_planning(condition, task, family)
    checks = read(PROTOCOL / "pixels" / condition / task / (split + ".json"))
    outcomes = []

    class Interrupts:
        def check(self):
            pass

    for c, ref in zip(cases, checks, strict=True):
        case_path = folder / f"case-{c['index']:03d}.json"
        if case_path.exists():
            row = read(case_path)
            if row["identity"] != identity or row["case"] != c["index"]:
                raise ValueError("Case provenance mismatch")
        else:
            initial, goal = endpoints(condition, task, c)
            if (pixel_hash(initial), pixel_hash(goal)) != (ref["initial"], ref["goal"]):
                raise ValueError(
                    f"Case {c['index']} RGB differs from the archived test images"
                )
            if family == "flow_jepa":
                model.model.flow.set_flow_seed(c["planner_seed"])
            if c["initial_success"]:
                row = dict(success=True, executed_recorded_actions=0, plans=[])
            else:
                env = make(condition, task)
                try:
                    row = rollout(model, env, c, goal, Interrupts(), mode="latent")
                finally:
                    env.close()
            row.update(case=c["index"], identity=identity)
            save_json(case_path, row)
        outcomes.append(row)
    wins = sum(r["success"] for r in outcomes)
    from poster.progress import summarize

    return dict(
        cases=len(outcomes),
        successes=wins,
        success_rate=wins / len(outcomes),
        goal_progress=summarize(cases, outcomes),
    )


@torch.inference_mode()
def decode(condition, task, family, model, cases, coords, folder):
    fit = fit_data(condition, task, coords["train_positions"])[0]
    val = fit_data(condition, task, coords["validation_positions"])[0]
    chosen = [c for c in cases if not c["initial_success"]][:2]
    samples = [window(condition, task, c, np.asarray([c["offset"]])) for c in chosen]
    images = np.concatenate([s[0] for s in samples])
    actions = torch.tensor(np.concatenate([s[2] for s in samples]), device="cuda")
    flow = family == "flow_jepa"
    z = measure.encode(model, images[:, :3].reshape(-1, 224, 224, 3), flow)
    histories = z.reshape(2, 3, *z.shape[1:])
    future = measure.predict(
        model, family, histories, actions, stats(condition, task), chosen
    )
    pixels, diagnostics = measure.readout(
        measure.encode(model, fit, flow),
        measure.encode(model, val, flow),
        torch.cat((histories[:, -1:], future), 1).flatten(0, 1),
        torch.from_numpy(fit).cuda(),
        torch.from_numpy(val).cuda(),
    )
    for i, c in enumerate(chosen):
        dest = folder / f"case-{c['index']:03d}"
        dest.mkdir(parents=True, exist_ok=True)
        for j, h in enumerate((0, 5, 10, 15)):
            Image.fromarray(pixels.reshape(2, 4, 224, 224, 3)[i, j]).save(
                dest / f"{family}-{h:02d}.png"
            )
            Image.fromarray(images[i, j + 2]).save(dest / f"ground_truth-{h:02d}.png")
    return diagnostics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("measurement", choices=["plan", "probe", "decode"])
    p.add_argument("condition")
    p.add_argument("task")
    p.add_argument("family", choices=MODELS)
    p.add_argument("--split", choices=["test", "validation"], default="test")
    a = p.parse_args()
    validate(a.condition, a.task)
    if a.split != "test" and a.measurement != "plan":
        p.error("The poster uses the test bank for readouts")
    if a.family == "dino" and a.measurement == "decode":
        p.error("DINO has a numerical probe. The RGB figures use four model columns.")
    bank_doc = bank(a.condition, a.task, a.split)
    cases = bank_doc["cases"]
    sha = digest(checkpoint(a.condition, a.task, a.family))
    meta = dict(
        condition=a.condition,
        task=a.task,
        family=a.family,
        seed=0,
        checkpoint=sha,
        bank=bank_doc["identity"],
    )
    folder = (
        WORK
        / "evaluation"
        / a.measurement
        / a.split
        / a.condition
        / a.task
        / a.family
        / sha
    )
    folder.mkdir(parents=True, exist_ok=True)
    if a.measurement == "plan":
        result = plan(a.condition, a.task, a.family, folder, cases, meta, a.split)
    else:
        coords = read(PROTOCOL / "frames" / a.condition / (a.task + ".json.gz"))
        torch.manual_seed(7301)
        model = load(a.condition, a.task, a.family)
        if a.measurement == "probe":
            result = probe(a.condition, a.task, a.family, model, cases, coords)
        else:
            result = decode(a.condition, a.task, a.family, model, cases, coords, folder)
    save_json(folder / "result.json", dict(meta, **result))
    print(folder / "result.json")


if __name__ == "__main__":
    main()
