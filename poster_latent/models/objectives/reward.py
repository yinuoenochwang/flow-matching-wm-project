"""Native transition-reward supervision on autoregressive predicted states."""

import torch

from poster_latent.models.objectives.base import Loss, LossContext


class RewardMSE(Loss):
    head = "reward"

    def __init__(self, *, weight: float = 1.0, detach: bool = True) -> None:
        super().__init__(weight=weight)
        if weight < 0:
            raise ValueError("reward_loss_weight must be nonnegative")
        self.detach = detach

    def forward(self, ctx: LossContext) -> torch.Tensor:
        if ctx.z_rollout is None or ctx.z_goal is None or ctx.reward_targets is None:
            raise ValueError("Reward training requires rollout latents, goal obs and reward labels")
        z = ctx.z_rollout.detach() if self.detach else ctx.z_rollout
        goal = ctx.z_goal.detach() if self.detach else ctx.z_goal
        predicted = ctx.heads[self.head](ctx.split(z), ctx.split(goal))
        targets = ctx.reward_targets.to(device=predicted.device, dtype=torch.float32)
        if targets.shape != predicted.shape:
            raise ValueError(
                f"Expected reward targets {tuple(predicted.shape)}, got {tuple(targets.shape)}"
            )
        if not torch.isfinite(targets).all():
            raise ValueError("Environment reward labels must be finite")
        # Float32 squared errors remain stable under autocast, including large raw rewards.
        error = (predicted.float() - targets).square()
        ctx.metrics.update(
            reward_pred_mean=predicted.detach().float().mean(),
            reward_pred_std=predicted.detach().float().std(unbiased=False),
            reward_target_mean=targets.mean(),
            reward_target_std=targets.std(unbiased=False),
        )
        for k, mse in enumerate(error.detach().mean(dim=0), start=1):
            ctx.metrics[f"reward_mse_h{k}"] = mse
        return error.mean()
