"""Goal-conditioned scalar readout, using the existing visual mean-pooling convention."""

from collections.abc import Mapping

import torch
from torch import nn

from poster_latent.models.base import Head, Modality
from poster_latent.models.heads.pooling import AvgPoolHead


class GoalConditionedRewardHead(Head):
    """Visual (B,H,P,D) + goal (B,1,P,D) -> rewards (B,H).

    Pool each visual grid to D features (CLS/global latents already have P=1),
    concatenate state and goal features, then apply the same MLP at each step.
    Keeping conditioning here leaves room for action/previous-state inputs later.
    """

    def __init__(
        self,
        *,
        in_dim: int,
        hidden_dim: int = 128,
        num_hidden_layers: int = 2,
        activation: str = "relu",
        dropout: float = 0.0,
        trainable: bool = True,
    ) -> None:
        super().__init__(trainable=trainable)
        activations = {"relu": nn.ReLU, "gelu": nn.GELU, "silu": nn.SiLU, "tanh": nn.Tanh}
        if activation not in activations:
            raise ValueError(f"Unknown reward activation {activation!r}; use {list(activations)}")
        if in_dim < 1 or hidden_dim < 1 or num_hidden_layers < 0:
            raise ValueError("Reward dimensions must be positive and num_hidden_layers >= 0")
        if not 0 <= dropout < 1:
            raise ValueError("Reward dropout must be in [0, 1)")
        self.pool = AvgPoolHead(trainable=False)
        layers: list[nn.Module] = []
        width = 2 * in_dim
        for _ in range(num_hidden_layers):
            layers.extend([nn.Linear(width, hidden_dim), activations[activation]()])
            if dropout:
                layers.append(nn.Dropout(dropout))
            width = hidden_dim
        layers.append(nn.Linear(width, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(
        self,
        z: Mapping[Modality, torch.Tensor],
        goal: Mapping[Modality, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if goal is None:
            raise ValueError("Reward prediction requires an encoded goal observation")
        state_features = self.pool(z)
        goal_features = self.pool(goal)
        state_features, goal_features = torch.broadcast_tensors(state_features, goal_features)
        return self.mlp(torch.cat([state_features, goal_features], dim=-1)).squeeze(-1)
