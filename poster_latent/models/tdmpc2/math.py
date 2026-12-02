"""Discrete-regression math for TD-MPC2 (mirrors ``tdmpc2/common/math.py``).

Reward and value targets are squashed by :func:`symlog`, encoded as soft
two-hot vectors over a fixed grid of bins (:func:`two_hot`), and predicted by
cross-entropy against that encoding (:func:`soft_ce`). The scalar value is
recovered as the bin-expectation, un-squashed by :func:`symexp`
(:func:`expected_value`).
"""

import torch


def _validate_bins(num_bins: int, vmin: float, vmax: float) -> None:
    if num_bins < 2 or vmax <= vmin:
        raise ValueError("Discrete regression needs num_bins >= 2 and vmax > vmin")


def symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.expm1(torch.abs(x))


def two_hot(x: torch.Tensor, num_bins: int, vmin: float, vmax: float) -> torch.Tensor:
    """Symlog value(s) ``(...,)`` -> soft two-hot targets ``(..., num_bins)``."""
    _validate_bins(num_bins, vmin, vmax)
    x = symlog(x).clamp(vmin, vmax)
    bin_size = (vmax - vmin) / (num_bins - 1)
    idx = (x - vmin) / bin_size
    low = idx.floor().long().clamp(0, num_bins - 1)
    high = idx.ceil().long().clamp(0, num_bins - 1)
    weight_high = (idx - low.to(idx.dtype)).unsqueeze(-1)
    target = x.new_zeros(*x.shape, num_bins)
    target.scatter_(-1, low.unsqueeze(-1), 1.0 - weight_high)
    target.scatter_add_(-1, high.unsqueeze(-1), weight_high)
    return target


def expected_value(logits: torch.Tensor, num_bins: int, vmin: float, vmax: float) -> torch.Tensor:
    """Bin logits ``(..., num_bins)`` -> scalar value(s) ``(...,)``."""
    _validate_bins(num_bins, vmin, vmax)
    if logits.shape[-1] != num_bins:
        raise ValueError(f"Expected {num_bins} bin logits, got {logits.shape[-1]}")
    bins = torch.linspace(vmin, vmax, num_bins, device=logits.device, dtype=logits.dtype)
    return symexp((logits.softmax(dim=-1) * bins).sum(dim=-1))


def soft_ce(
    logits: torch.Tensor, target: torch.Tensor, num_bins: int, vmin: float, vmax: float
) -> torch.Tensor:
    """Cross-entropy against the two-hot encoding of ``target`` values."""
    soft_target = two_hot(target, num_bins, vmin, vmax)
    return -(soft_target * logits.log_softmax(dim=-1)).sum(dim=-1)
