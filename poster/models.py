"""Training factories and adapters for published or locally trained checkpoints."""

import csv
import os
from unittest.mock import patch

import torch
from omegaconf import OmegaConf
from poster.paths import RESULTS, checkpoint, digest, stats
from poster.adapters import latent_adapter
from poster.flow_adapter import Adapter as FlowAdapter
from poster.planning import CurrentTDAdapter


def build(family, *, pretrained=True):
    from poster_latent.campaign.lewm import LeWMSystem
    from poster_latent.campaign.models import DinoSystem
    from poster_latent.models.flow_jepa import FlowJEPA
    from poster.straightening import StraightenedDino

    if family == "flow_jepa":
        return FlowJEPA(
            10,
            0.09,
            flow_source="noisy_current",
            flow_source_noise_scale=0.5,
            causal_self_attention=True,
        )
    if family == "lewm":
        return LeWMSystem(10)
    if family not in ("dino", "ts"):
        raise ValueError(family)

    # The frozen encoder is included in every trained state dictionary.
    def backbone(repo, name):
        from poster_dino.hub.backbones import dinov2_vits14

        if name != "dinov2_vits14":
            raise ValueError(name)
        model = dinov2_vits14(pretrained=False)
        if pretrained:
            weight = os.getenv("POSTER_DINO_WEIGHTS")
            if not weight:
                raise ValueError(
                    "Set POSTER_DINO_WEIGHTS to dinov2_vits14_pretrain.pth"
                )
            if (
                digest(weight)
                != "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9"
            ):
                raise ValueError("DINOv2 weights differ from the poster backbone")
            model.load_state_dict(
                torch.load(weight, map_location="cpu", weights_only=True)
            )
        return model

    with patch("torch.hub.load", side_effect=backbone):
        return (DinoSystem if family == "dino" else StraightenedDino)(10)


def expected_digest(condition, task, family):
    display = dict(
        flow_jepa="Flow-JEPA", lewm="LeWM", dino="DINO-WM", ts="TS", tdmpc2="TD-MPC2"
    )
    with (RESULTS / "tables/checkpoints.csv").open() as stream:
        return next(
            r["sha256"]
            for r in csv.DictReader(stream)
            if (r["condition"], r["task"], r["model"])
            == (condition, task, display[family])
        )


def weights(path, condition, task, family):
    # Legacy suite checkpoints can include NumPy RNG state. Only deserialize
    # that format after matching the published per-condition SHA-256.
    archived = digest(path) == expected_digest(condition, task, family)
    state = torch.load(path, map_location="cpu", weights_only=not archived)
    if not archived and (
        state.get("condition"),
        state.get("task"),
        state.get("family"),
    ) != (condition, task, family):
        raise ValueError(
            "Checkpoint does not identify the requested condition, task and family"
        )
    return state


def load(condition, task, family):
    p = checkpoint(condition, task, family)
    s = stats(condition, task)
    state = weights(p, condition, task, family)
    if family == "tdmpc2":
        from poster_td.models.tdmpc2 import build_tdmpc2

        cfg = OmegaConf.create(
            state["config_yaml"]
            .replace("current_jepa", "poster_td")
            .replace("jepa_agent", "poster_td")
        )
        model = build_tdmpc2(
            cfg, action_dim=state["action_dim"], proprio_dim=state["proprio_dim"]
        )
        for name, value in state["state_dicts"].items():
            getattr(model, name).load_state_dict(value, strict=True)
        return CurrentTDAdapter(model.cuda(), s, state["meta"]["discount"])
    model = build(family, pretrained=False)
    model.load_state_dict(state["model"], strict=True)
    model.cuda().eval().requires_grad_(False)
    if family == "flow_jepa":
        return model
    return latent_adapter(model, family, s)


def for_planning(condition, task, family):
    model = load(condition, task, family)
    return (
        FlowAdapter(model, stats(condition, task)) if family == "flow_jepa" else model
    )
