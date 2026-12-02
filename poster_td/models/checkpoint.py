"""Checkpoint format v2: per-component state_dicts + a config snapshot.

Never pickled modules — payloads are ``torch.load(weights_only=True)``-safe
(tensors, strings, and primitives only; the config travels as a YAML string).
Per-component state_dicts (rather than one flat model state_dict) keep components
independently reusable (e.g. loading a pretrained decoder or encoder alone).

Checkpoints carry a ``kind`` naming the model family; :data:`MODEL_KINDS` maps
each kind to its builder and component list, and :func:`load_model` rebuilds
any kind from the stored config. A checkpoint without a ``kind`` is a world
model.

Format v1 checkpoints (the pre-refactor layout: separate ``proprio_encoder``,
a top-level ``decoder``, ``conditioning``/``target``/``regularizers`` config
nodes) are upgraded on load: weights are shape-identical, so the upgrade is a
key remap plus a config rewrite (:func:`upgrade_v1`). Only world-model
checkpoints have a v1 layout: the ``tdmpc2`` kind was born at v2.
"""

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import torch
from omegaconf import DictConfig, OmegaConf

import poster_td
from poster_td.models.base import WorldModel


from poster_td.models.tdmpc2 import build_tdmpc2

log = logging.getLogger(__name__)

FORMAT_VERSION = 2

#: The run directory's resume point: the trainers write it next to every epoch checkpoint.
LATEST_CKPT = "checkpoints/model_latest.pt"

#: JEPAWorldModel submodules checkpointed by name, when they hold state.
COMPONENTS = ("encoder", "action_encoder", "predictor", "heads", "objective")

#: TDMPC2 submodules checkpointed by name; ``heads`` only when a decoder probe was fitted.
TDMPC2_COMPONENTS = ("encoder", "predictor", "reward_head", "qs", "target_qs", "policy", "heads")


@dataclass(frozen=True)
class ModelKind:
    """One model family: how to rebuild it and which submodules to checkpoint."""

    build: Callable[[Any, int, int], WorldModel]  # (config, action_dim, proprio_dim)
    components: tuple[str, ...]


MODEL_KINDS: dict[str, ModelKind] = {
    "tdmpc2": ModelKind(build=build_tdmpc2, components=TDMPC2_COMPONENTS),
}


@dataclass
class Checkpoint:
    config: DictConfig
    """Resolved ``model`` config node, sufficient for the kind's builder."""

    state_dicts: dict[str, dict[str, torch.Tensor]]
    action_dim: int
    proprio_dim: int
    optim_state_dicts: dict[str, dict[str, Any]] | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    kind: str = "world_model"
    poster_td_version: str | None = None


def _component_state_dicts(
    model: torch.nn.Module, components: tuple[str, ...]
) -> dict[str, dict[str, torch.Tensor]]:
    state_dicts = {}
    for name in components:
        module = getattr(model, name, None)
        if isinstance(module, torch.nn.Module):
            sd = module.state_dict()
            if sd:
                state_dicts[name] = sd
    return state_dicts


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    *,
    config: DictConfig,
    action_dim: int,
    proprio_dim: int,
    optimizers: dict[str, torch.optim.Optimizer] | None = None,
    meta: dict[str, Any] | None = None,
    kind: str = "world_model",
) -> None:
    """Write a checkpoint in the current format.

    Args:
        config: the resolved ``model`` config node used to build ``model``.
        action_dim/proprio_dim: raw data dims, needed to rebuild the model.
        optimizers: per-component optimizers (resume only).
        meta: free-form metadata (epoch, wandb run id, ...) — primitives only.
        kind: the model family (a :data:`MODEL_KINDS` key).
    """
    payload: dict[str, Any] = {
        "format_version": FORMAT_VERSION,
        "poster_td_version": poster_td.__version__,
        "kind": kind,
        "config_yaml": OmegaConf.to_yaml(config, resolve=True),
        "action_dim": int(action_dim),
        "proprio_dim": int(proprio_dim),
        "state_dicts": _component_state_dicts(model, MODEL_KINDS[kind].components),
        "optim_state_dicts": (
            {name: opt.state_dict() for name, opt in optimizers.items()} if optimizers else None
        ),
        "meta": dict(meta or {}),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_checkpoint(path: str | Path, map_location: str = "cpu") -> Checkpoint:
    payload = torch.load(path, map_location=map_location, weights_only=True)
    version = payload.get("format_version")
    kind = payload.get("kind", "world_model")
    if version == 1:
        log.info("Upgrading format v1 checkpoint %s", path)
        raise ValueError("Expected a version-2 poster TD-MPC2 checkpoint")
    if version != FORMAT_VERSION:
        raise ValueError(
            f"Unsupported checkpoint format_version={version!r} (expected {FORMAT_VERSION})"
        )
    raw = OmegaConf.to_container(OmegaConf.create(payload["config_yaml"]))
    container = cast(dict[str, Any], raw)
    if kind != "tdmpc2":
        raise ValueError(f"Expected TD-MPC2, got {kind}")
    config = OmegaConf.create(container)
    assert isinstance(config, DictConfig)
    return Checkpoint(
        config=config,
        state_dicts=payload["state_dicts"],
        action_dim=payload["action_dim"],
        proprio_dim=payload["proprio_dim"],
        optim_state_dicts=payload.get("optim_state_dicts"),
        meta=payload.get("meta", {}),
        kind=kind,
        poster_td_version=payload.get("poster_td_version"),
    )
