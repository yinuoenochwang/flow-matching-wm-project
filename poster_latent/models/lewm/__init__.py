"""LE-WM architecture adapted to jepa-agent's token interfaces.

Upstream blocks are retained verbatim in upstream.py; see PROVENANCE.json.
Inputs follow our dataloader convention (RGB normalized to [-1, 1]); the visual
encoder converts to upstream ImageNet normalization identically at train/eval.
"""

import torch
from torch import nn

from poster_latent.models.base import Encoder, Modality, Predictor
from .upstream import ARPredictor, Embedder, MLP


class LeWMEncoder(Encoder):
    def __init__(
        self,
        image_size=224,
        patch_size=14,
        emb_dim=192,
        depth=12,
        heads=3,
        projector_hidden_dim=2048,
    ):
        super().__init__()
        from transformers import ViTConfig, ViTModel

        self.emb_dim, self.num_tokens = emb_dim, 1
        self.backbone = ViTModel(
            ViTConfig(
                image_size=image_size,
                patch_size=patch_size,
                hidden_size=emb_dim,
                num_hidden_layers=depth,
                num_attention_heads=heads,
                intermediate_size=4 * emb_dim,
            ),
            add_pooling_layer=False,
            use_mask_token=False,
        )
        self.projector = MLP(emb_dim, projector_hidden_dim, emb_dim, nn.BatchNorm1d)
        self.register_buffer("image_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("image_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        b, t = x.shape[:2]
        pixels = ((x.flatten(0, 1).float() + 1) * 0.5 - self.image_mean) / self.image_std
        cls = self.backbone(pixels, interpolate_pos_encoding=True).last_hidden_state[:, 0]
        return self.projector(cls).reshape(b, t, 1, self.emb_dim)


class LeWMActionEncoder(Encoder):
    def __init__(
        self, in_chans, emb_dim=192, smoothed_dim=10, mlp_scale=4, modality=Modality.ACTION
    ):
        super().__init__()
        self.emb_dim, self.num_tokens = emb_dim, 1
        self.modalities = (Modality(modality),)
        self.embedder = Embedder(in_chans, smoothed_dim, emb_dim, mlp_scale)

    def forward(self, x):
        return self.embedder(x).unsqueeze(2)


class LeWMPredictor(Predictor):
    def __init__(
        self,
        num_tokens,
        dim,
        action_emb_dim,
        num_hist=3,
        num_pred=1,
        depth=6,
        heads=16,
        dim_head=64,
        mlp_dim=2048,
        dropout=0.1,
        emb_dropout=0.0,
        projector_hidden_dim=2048,
    ):
        super().__init__()
        if num_tokens != 1 or action_emb_dim != dim or num_pred != 1:
            raise ValueError(
                "LE-WM requires one CLS token, equal action/latent widths and num_pred=1"
            )
        self.num_hist, self.num_pred = num_hist, num_pred
        self.dynamics = ARPredictor(
            num_frames=num_hist,
            depth=depth,
            heads=heads,
            mlp_dim=mlp_dim,
            input_dim=dim,
            hidden_dim=dim,
            output_dim=dim,
            dim_head=dim_head,
            dropout=dropout,
            emb_dropout=emb_dropout,
        )
        self.projector = MLP(dim, projector_hidden_dim, dim, nn.BatchNorm1d)

    def forward(self, z, a):
        if z.shape[2] != 1 or a.shape[2] != 1 or not 1 <= z.shape[1] <= self.num_hist:
            raise ValueError("Invalid LE-WM token layout or history length")
        predicted = self.dynamics(z.squeeze(2), a.squeeze(2))
        return self.projector(predicted.flatten(0, 1)).reshape_as(z)
