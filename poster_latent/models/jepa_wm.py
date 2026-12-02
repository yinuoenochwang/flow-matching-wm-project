"""The JEPA world model: encoder + action encoder + predictor, optional heads,
and the training objective.

``forward`` is the training step: encode, predict one step over the history,
and hand every tensor to the objective, which is a weighted sum of loss terms
(:mod:`poster_latent.models.objectives`). Inference consumers use ``encode``,
``predict``, ``rollout``, and ``head``; per-modality views of any latent come
from ``encoder.split``.
"""

from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import dataclass

import torch

from poster_latent.models.base import Encoder, Head, Modality, Predictor, WorldModel
from poster_latent.models.objectives.base import LossContext, Objective

_CORE = ("encoder", "action_encoder", "predictor", "objective")


@dataclass
class JEPAWorldModelOutput:
    loss: torch.Tensor  # the objective's weighted total
    logs: dict[str, torch.Tensor]  # every loss term by name plus "loss"
    z: torch.Tensor  # (b, num_hist + num_pred, p, d) encoder latents of the whole window
    z_pred: torch.Tensor  # (b, num_hist, p, d) predictions num_pred frames ahead of the history


def _check_wiring(encoder: Encoder, heads: Mapping[str, Head], objective: Objective) -> None:
    """Fail at construction for what DDP or the first forward would fail on later."""
    terms = list(objective.terms())
    clashes = set(heads) & set(_CORE)
    missing = {n: t.head for n, t in terms if t.head is not None and t.head not in heads}
    unknown = {n: t.modality for n, t in terms if t.modality not in (None, *encoder.modalities)}
    unscored = {n for n, h in heads.items() if h.trainable} - objective.required_heads
    if clashes:
        raise ValueError(f"head names clash with core components: {sorted(clashes)}")
    if missing:
        raise ValueError(
            f"objective terms read heads the model does not have: {missing}; "
            f"available heads: {sorted(heads)}"
        )
    if unknown:
        raise ValueError(
            f"objective terms read modalities the encoder does not produce: {unknown}; "
            f"encoder produces {encoder.modalities}"
        )
    if unscored:  # never receive a gradient; DDP's reducer raises on them at the first backward
        raise ValueError(
            f"trainable heads {sorted(unscored)} are read by no loss term; set "
            "trainable: false to keep them for inference only, or add a term that reads them"
        )


class JEPAWorldModel(WorldModel):
    """Composition of the core components, named heads, and the objective.

    Submodule attribute names (``encoder``, ``action_encoder``, ``predictor``,
    ``heads``, ``objective``) are a stable contract: checkpoint components map
    onto them, and test-time adaptation reaches parameters through them.

    Which parameters train is decided before composition: ``requires_grad`` is
    the single source of truth, set by :func:`~poster_latent.models.build.build_jepa_wm`
    from the ``train_*`` config flags (it knows the encoder's layout) and here
    for heads whose ``trainable`` flag is off.
    """

    def __init__(
        self,
        *,
        encoder: Encoder,
        action_encoder: Encoder,
        predictor: Predictor,
        objective: Objective,
        heads: Mapping[str, Head] | None = None,
    ) -> None:
        super().__init__(heads)
        self.encoder = encoder
        self.action_encoder = action_encoder
        self.predictor = predictor
        self.objective = objective
        self.num_hist: int = predictor.num_hist  # plain ints, readable through a DDP wrapper
        self.num_pred: int = predictor.num_pred
        if "reward" in self.heads and self.num_pred != 1:
            raise ValueError("Reward rollouts require predictor.num_pred=1")
        _check_wiring(encoder, dict(heads or {}), objective)

    def rollout_latents(self, z: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        return self.rollout_from_z(z, act)

    def predict_reward(
        self,
        z_pred: torch.Tensor | Mapping[Modality, torch.Tensor],
        z_goal: torch.Tensor | Mapping[Modality, torch.Tensor],
    ) -> torch.Tensor:
        """Predicted successor states + goal -> (B,H) rewards; never detaches planning graphs."""
        if "reward" not in self.heads:
            raise ValueError("Reward planning requires a checkpoint trained with a reward head")
        pred = self.encoder.split(z_pred) if isinstance(z_pred, torch.Tensor) else z_pred
        goal = self.encoder.split(z_goal) if isinstance(z_goal, torch.Tensor) else z_goal
        return self.heads["reward"](pred, goal)

    # -- training step ----------------------------------------------------

    def forward(
        self,
        obs: Mapping[str, torch.Tensor],
        act: torch.Tensor,
        *,
        reward_targets: torch.Tensor | None = None,
        goal_obs: Mapping[str, torch.Tensor] | None = None,
    ) -> JEPAWorldModelOutput:
        """obs: (b, num_hist + num_pred, ...) frames; act aligned per frame.

        The prediction for history frame ``t`` is scored against frame
        ``t + num_pred`` (DINO-WM's horizon; 1 in every shipped recipe).
        """
        z = self.encode(obs)
        z_pred = self.predict(z[:, : self.num_hist], act[:, : self.num_hist])
        z_rollout = z_goal = None
        if "reward" in self.heads:
            if reward_targets is None or goal_obs is None:
                raise ValueError("Reward training requires environment reward labels and goal_obs")
            detach = self.objective.term("reward_mse").detach
            # Detached ablations avoid retaining a second dynamics graph. The ordinary
            # latent-prediction/regularization path above is unchanged.
            with torch.no_grad() if detach else nullcontext():
                z_rollout = self.rollout_latents(z[:, :1], act[:, : self.num_hist])[:, 1:]
                z_goal = self.encode(goal_obs)
        ctx = LossContext(
            obs=obs,
            act=act,
            z=z,
            z_pred=z_pred,
            z_tgt=z[:, self.num_pred :],  # frame t + num_pred for history frame t
            heads=dict(self.heads.items()),
            split=self.encoder.split,
            z_rollout=z_rollout,
            z_goal=z_goal,
            reward_targets=reward_targets,
        )
        logs = self.objective(ctx)
        return JEPAWorldModelOutput(loss=logs["loss"], logs=logs, z=z, z_pred=z_pred)


__all__ = ["JEPAWorldModel", "JEPAWorldModelOutput", "Modality"]
