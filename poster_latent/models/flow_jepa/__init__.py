"""Flow-JEPA with the suite's image preprocessing and packed-action convention.

The predictor and flow objective are from HuoYanchen/Flow-JEPA, revision
6b6a88b45a93ba1bcb2ce65af6c2003e771fe376 (see LICENSE).
"""

import torch
from torch import nn

from poster_latent.models.flow_jepa.upstream import Embedder, FlowTrajectoryPredictor, SIGReg
from poster_latent.models.flow_jepa.upstream_model import JEPA
from poster_latent.models.lewm import LeWMEncoder


class FlowJEPA(nn.Module):
    def __init__(
        self,
        action_dim: int,
        sigreg_weight: float = 0.09,
        *,
        flow_source: str = "standard_noise",
        flow_source_noise_scale: float = 1.0,
        causal_self_attention: bool = False,
    ):
        super().__init__()
        self.action_dim = action_dim
        self.encoder = LeWMEncoder()
        self.flow = JEPA(
            encoder=nn.Identity(),
            predictor=FlowTrajectoryPredictor(
                input_dim=192,
                hidden_dim=192,
                action_dim=192,
                output_dim=192,
                output_proj_hidden_dim=768,
                depth=6,
                heads=16,
                dim_head=64,
                mlp_dim=2048,
                dropout=0.1,
                causal_self_attention=causal_self_attention,
            ),
            action_encoder=Embedder(input_dim=action_dim, emb_dim=192),
            flow_source=flow_source,
            flow_source_noise_scale=flow_source_noise_scale,
        )
        self.sigreg = SIGReg()
        self.sigreg_weight = sigreg_weight

    def loss(self, images: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        latent = self.encoder(images)
        flow_loss = self.flow.flow_loss(
            latent[:, :1], self.flow.action_encoder(actions), latent[:, 1:]
        )
        regularizer = self.sigreg(latent.squeeze(2).transpose(0, 1).float())
        return flow_loss + self.sigreg_weight * regularizer

    def forecast(self, history: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return self.flow.predict(history[:, -1:], self.flow.action_encoder(actions))
