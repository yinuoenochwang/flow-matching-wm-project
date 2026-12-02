"""LE-WM in the existing native-reward DINO campaign contract."""

import math
import torch
from torch import nn
from hydra import compose, initialize_config_module

from poster_latent.models.build import build_jepa_wm
from poster_latent.models.layers import mlp, weight_init
from poster_latent.models.tdmpc2.math import expected_value, soft_ce


class CLSRewardReadout(nn.Module):
    """Native packed-transition reward from the current CLS vector and action.

    Same 512-wide, two-hidden-layer, 101-bin readout as the DINO campaign. The CLS
    and action feed the first hidden layer directly, without pooling or projection.
    """

    def __init__(self, action_dim, latent_dim=192):
        super().__init__()
        self.mlp = mlp(latent_dim + action_dim, 512, 101)
        self.apply(weight_init)
        nn.init.zeros_(self.mlp[-1].weight)

    def forward(self, z, a):
        if z.shape[-2] != 1:
            raise ValueError("LE-WM reward readout requires exactly one CLS token")
        return self.mlp(torch.cat([z.squeeze(-2), a], -1))

    def value(self, z, a):
        return expected_value(self(z, a), 101, -10.0, 10.0)


class LeWMSystem(nn.Module):
    family = "lewm"

    def __init__(self, action_dim, config=None):
        super().__init__()
        if config is None:
            with initialize_config_module(config_module="poster_latent.configs", version_base="1.3"):
                config = compose(config_name="config", overrides=["+model=lewm"]).model
        self.action_dim = action_dim
        self.config = config
        self.wm = build_jepa_wm(config, action_dim=action_dim, proprio_dim=0)
        self.reward_head = CLSRewardReadout(action_dim, self.wm.encoder.emb_dim)

    def encode(self, visual):
        return self.wm.encode({"visual": visual})

    def predict(self, z, a):
        return self.wm.predict(z, a)

    def rollout(self, z, actions, past_actions=None):
        if past_actions is None:
            past_actions = actions.new_zeros(actions.shape[0], 2, self.action_dim)
        history, ah, states = z, past_actions, []
        for a in actions.unbind(1):
            states.append(history[:, -1])
            ah = torch.cat([ah, a[:, None]], 1)[:, -3:]
            nxt = self.predict(history[:, -3:], ah)[:, -1:]
            history = torch.cat([history, nxt], 1)[:, -3:]
        return torch.stack(states, 1), history[:, -1]

    def losses(self, visual, actions, rewards):
        out = self.wm({"visual": visual[:, :4]}, actions[:, :3])
        # Auxiliary readout training cannot change dynamics gradients, BatchNorm
        # running statistics or dropout RNG. Planning uses the same eval mode.
        mode = self.wm.training
        self.wm.eval()
        try:
            with torch.no_grad():
                seed = self.encode(visual[:, :1]).expand(-1, 3, -1, -1)
                pre, _ = self.rollout(seed, actions)
        finally:
            self.wm.train(mode)
        logits = self.reward_head(pre.detach(), actions)
        ce = soft_ce(logits, rewards, 101, -10.0, 10.0)
        weights = ce.new_tensor([0.5**k for k in range(actions.shape[1])])
        return out.loss, 0.1 * (ce * weights).mean()

    def optimizers(self):
        return dict(
            world_model=torch.optim.AdamW(self.wm.parameters(), lr=5e-5, weight_decay=1e-3),
            reward=torch.optim.AdamW(self.reward_head.parameters(), lr=3e-4, weight_decay=0.01),
        )

    def schedulers(self, optimizers):
        # Fixed total budget; milestone pauses never restart the schedule.
        def scale(epoch):
            if epoch < 2:
                return (epoch + 1) / 2
            return 0.5 * (1 + math.cos(math.pi * min(epoch - 2, 18) / 18))

        return {
            name: torch.optim.lr_scheduler.LambdaLR(
                opt, scale if name == "world_model" else lambda _: 1.0
            )
            for name, opt in optimizers.items()
        }
