"""Spatial DINO straightening: frozen backbone, trainable 32-channel projector."""

import torch
from torch import nn

from poster_latent.models.base import Modality
from poster_latent.models.encoders import ChannelProjector, ProjectedDinoV2Encoder
from poster_latent.models.encoders.vector import ProprioceptiveEmbedding
from poster_latent.models.heads.pooling import MLPPoolHead
from poster_latent.models.objectives.curvature import cos_curvature
from poster_latent.models.predictors.vit import ViTPredictor


class StraightenedDino(nn.Module):
    family = "dino"

    def __init__(self, action_dim):
        super().__init__()
        self.action_dim = action_dim
        projector = ChannelProjector(
            in_dim=384,
            out_dim=32,
            norm_type="layer",
            conv_layers=[
                dict(in_dim=384, out_dim=192, kernel_size=3, stride=1, padding=1),
                dict(in_dim=192, out_dim=32, kernel_size=3, stride=1, padding=1),
            ],
        )
        self.encoder = ProjectedDinoV2Encoder(
            "dinov2_vits14", projector, image_size=224
        )
        self.agg = MLPPoolHead(num_tokens=196, in_dim=32, out_dim=128, hidden_dim=512)
        self.action_encoder = ProprioceptiveEmbedding(
            in_chans=action_dim, emb_dim=10, num_frames=1, modality="action"
        )
        self.predictor = ViTPredictor(
            num_hist=3,
            num_pred=1,
            num_tokens=196,
            dim=32,
            action_emb_dim=10,
            depth=6,
            heads=16,
            dim_head=64,
            mlp_dim=2048,
            dropout=0.1,
        )
        self.encoder.base_model.eval().requires_grad_(False)

    def train(self, mode=True):
        super().train(mode)
        self.encoder.base_model.eval()
        return self

    def encode(self, visual):
        # Only backbone parameters are frozen. The projector must retain its graph.
        return self.encoder(visual)

    def predict(self, z, actions):
        return self.predictor(z, self.action_encoder(actions))

    def loss(self, visual, actions):
        z = self.encode(visual[:, :4])
        prediction = self.predict(z[:, :3], actions[:, :3])
        mse = (prediction.float() - z[:, 1:4].detach().float()).square().mean()
        pooled = self.agg({Modality.VISUAL: z}).float()
        curvature = cos_curvature(pooled)
        return mse + 0.1 * curvature, dict(
            prediction=mse,
            curvature=curvature,
            latent_std=z.float().std(dim=(0, 1)).mean(),
        )

    def rollout(self, z, actions, past_actions=None):
        if past_actions is None:
            past_actions = actions.new_zeros(len(actions), 2, self.action_dim)
        history, ah, states = z, past_actions, []
        for action in actions.unbind(1):
            states.append(history[:, -1])
            ah = torch.cat([ah, action[:, None]], 1)[:, -3:]
            nxt = self.predict(history[:, -3:], ah)[:, -1:]
            history = torch.cat([history, nxt], 1)[:, -3:]
        return torch.stack(states, 1), history[:, -1]

    def optimizers(self):
        result = dict(
            projector=torch.optim.Adam(self.encoder.projector.parameters(), lr=1e-5),
            agg=torch.optim.Adam(self.agg.parameters(), lr=1e-5),
            predictor=torch.optim.AdamW(self.predictor.parameters(), lr=5e-4),
            action=torch.optim.AdamW(self.action_encoder.parameters(), lr=5e-4),
        )
        owned = [
            p
            for opt in result.values()
            for group in opt.param_groups
            for p in group["params"]
        ]
        assert len(owned) == len({id(p) for p in owned})
        assert {id(p) for p in owned} == {
            id(p) for p in self.parameters() if p.requires_grad
        }
        return result
