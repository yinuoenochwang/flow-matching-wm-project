"""World-model factory: config + data dims -> a ready :class:`JEPAWorldModel`.

Shared by training, planning, and checkpoint loading so derived quantities
(predictor token count and width, tokenizer channels, decoder width) have a
single home. The factory takes only ``(cfg, action_dim, proprio_dim)`` — never
a dataset object — so models can be rebuilt in any context.
"""

import inspect
import logging
from collections.abc import Mapping
from typing import Any

import hydra
from omegaconf import DictConfig

from poster_latent.models.base import Decoder, Encoder, Fusion, Head, Modality, Predictor, freeze
from poster_latent.models.encoders.visual_proprio import VisualProprioEncoder
from poster_latent.models.heads.reward import GoalConditionedRewardHead
from poster_latent.models.jepa_wm import JEPAWorldModel
from poster_latent.models.objectives.base import Objective
from poster_latent.models.objectives.reward import RewardMSE

log = logging.getLogger(__name__)


def build_head(
    head_cfg: Mapping[str, Any], *, emb_dim: int, encoder_cfg: Mapping[str, Any]
) -> Head:
    """Decoders are sized from the encoder's token width; every other head sizes
    itself from config. Shared by every model family that carries heads.

    A decoder that can invert the encoder's projector (``projector_cfg`` in its
    signature, e.g. ``VQVAEDecoder``) receives the projector's conv layers; any
    other decoder is built from ``emb_dim`` alone.
    """
    kwargs: dict[str, Any] = {}
    cls = hydra.utils.get_class(head_cfg["_target_"])
    if issubclass(cls, Decoder):
        kwargs["emb_dim"] = emb_dim
        projector_cfg = encoder_cfg.get("projector")
        inverts_projector = "projector_cfg" in inspect.signature(cls.__init__).parameters
        if projector_cfg is not None and "conv_layers" in projector_cfg and inverts_projector:
            kwargs["projector_cfg"] = projector_cfg
            log.info("Passing projector_cfg to the decoder")
    return hydra.utils.instantiate(head_cfg, _recursive_=False, **kwargs)


def build_jepa_wm(cfg: DictConfig, *, action_dim: int, proprio_dim: int) -> JEPAWorldModel:
    """Instantiate every component from the ``model`` config group.

    Args:
        cfg: the resolved ``model`` node (encoder / proprio_encoder / action_encoder /
            predictor / heads / objective plus scalar dims and flags).
        action_dim: raw action dimensionality from the dataset/env.
        proprio_dim: raw proprio dimensionality (ignored when the proprio
            encoder is disabled via ``model/proprio_encoder=none``).
    """
    visual: Encoder = hydra.utils.instantiate(cfg.encoder)

    proprio: Encoder | None = None
    if cfg.proprio_encoder is not None:
        proprio = hydra.utils.instantiate(
            cfg.proprio_encoder,
            in_chans=proprio_dim,
            emb_dim=cfg.proprio_emb_dim,
            modality=Modality.PROPRIO,
        )
    encoder = VisualProprioEncoder(
        visual=visual,
        proprio=proprio,
        fusion=Fusion(cfg.fusion),
        num_proprio_repeat=int(cfg.get("num_proprio_repeat", 1)),
    )

    action_encoder: Encoder = hydra.utils.instantiate(
        cfg.action_encoder,
        in_chans=action_dim,
        emb_dim=cfg.action_emb_dim,
        modality=Modality.ACTION,
    )

    predictor: Predictor = hydra.utils.instantiate(
        cfg.predictor,
        num_tokens=encoder.num_tokens,
        dim=encoder.emb_dim,
        action_emb_dim=action_encoder.emb_dim,
    )

    heads = {
        name: build_head(head_cfg, emb_dim=visual.emb_dim, encoder_cfg=cfg.encoder)
        for name, head_cfg in (cfg.get("heads") or {}).items()
        if head_cfg and "_target_" in head_cfg  # model/head@...=none composes to an empty node
    }

    objective: Objective = hydra.utils.instantiate(cfg.objective, _convert_="all")
    reward_cfg = cfg.get("reward_head")
    if reward_cfg and reward_cfg.get("enabled", False):
        if "reward" in heads or "reward_mse" in objective.losses:
            raise ValueError("model.reward_head owns heads.reward and objective.losses.reward_mse")
        heads["reward"] = GoalConditionedRewardHead(
            in_dim=visual.emb_dim,
            hidden_dim=int(reward_cfg.get("hidden_dim", 128)),
            num_hidden_layers=int(reward_cfg.get("num_hidden_layers", 2)),
            activation=str(reward_cfg.get("activation", "relu")),
            dropout=float(reward_cfg.get("dropout", 0.0)),
        )
        objective.losses["reward_mse"] = RewardMSE(
            weight=float(cfg.get("reward_loss_weight", 1.0)),
            detach=bool(reward_cfg.get("detach_world_model", True)),
        )

    # The train_* flags become requires_grad here, where the encoder's layout is
    # known: train_encoder is the visual encoder; the proprio tokenizer trains
    # with the action tokenizer under train_action_encoder, as it always has.
    if not cfg.train_encoder:
        freeze(visual)
    if not cfg.train_action_encoder:
        freeze(action_encoder)
        if proprio is not None:
            freeze(proprio)
    if not cfg.train_predictor:
        freeze(predictor)

    log.info(
        "world model: encoder=%s predictor=%s(num_hist=%d, num_pred=%d) heads=%s objective=%s",
        type(visual).__name__,
        type(predictor).__name__,
        predictor.num_hist,
        predictor.num_pred,
        {n: type(h).__name__ for n, h in heads.items()} or "none",
        {n: type(t).__name__ for n, t in objective.terms()},
    )
    return JEPAWorldModel(
        encoder=encoder,
        action_encoder=action_encoder,
        predictor=predictor,
        heads=heads,
        objective=objective,
    )
