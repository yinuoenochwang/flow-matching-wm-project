import numpy as np
import torch
from torch.nn import functional as F

HORIZONS = (5, 10, 15)


def pixels_to_numpy(x):
    return x.clamp(0, 255).round().byte().cpu().numpy()


def encode(model, x, flow):
    encoded = []
    for start in range(0, len(x), 32):
        batch = (
            torch.from_numpy(x[start : start + 32])
            .cuda()
            .permute(0, 3, 1, 2)
            .float()
            .div_(127.5)
            .sub_(1)
        )
        if flow:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = model.encoder(batch[:, None])
        else:
            z = model.encode(batch[:, None])
        encoded.append(z[:, 0].float())
    return torch.cat(encoded)


def predict(model, family, history, acts, stats, examples):
    if family == "flow_jepa":
        mean, std = [
            torch.tensor(stats[k], device="cuda").repeat(5)
            for k in ("action_mean", "action_std")
        ]
        forecasts = []
        for i, case in enumerate(examples):
            model.flow.set_flow_seed(case["planner_seed"])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = model.forecast(
                    history[i : i + 1, -1:], (acts[i : i + 1, 2:] - mean) / std
                )
            forecasts.append(z.float())
        return torch.cat(forecasts)
    future = model.to_model(acts[:, 2:])
    if family == "tdmpc2":
        z = history[:, -1, 0]
        frames = []
        for a in future.unbind(1):
            z = model.model.next(z, a)
            frames.append(z[:, None])
        return torch.stack(frames, 1)
    before, terminal = model.model.rollout(history, future, model.to_model(acts[:, :2]))
    return torch.cat([before[:, 1:], terminal[:, None]], 1)


def readout(train, valid, query, targets, validation):
    """Kernel ridge pixel decoder in dual form. Select bandwidth using validation only."""
    a, b, q = [z.flatten(1) for z in (train, valid, query)]
    center = a.mean(0)
    a, b, q = a - center, b - center, q - center
    d = torch.cdist(a, a).square()
    d.diagonal().zero_()
    dval = torch.cdist(b, a).square()
    dq = torch.cdist(q, a).square()
    scale = d[:256].median().clamp_min(1e-8)
    small = F.avg_pool2d(targets.permute(0, 3, 1, 2).float(), 4).flatten(1)
    y = F.avg_pool2d(validation.permute(0, 3, 1, 2).float(), 4).flatten(1)
    mean = small.mean(0)
    best = None
    for width in (0.08, 0.3, 1.2):
        kernel = torch.exp(-d / (scale * width))
        kernel.diagonal().add_(0.01)
        chol = torch.linalg.cholesky(kernel)
        weights = torch.cholesky_solve(
            torch.exp(-dval / (scale * width)).T.contiguous(), chol
        ).T
        loss = ((weights @ (small - mean) + mean - y) ** 2).mean().item()
        if best is None or loss < best[0]:
            pred_weights = torch.cholesky_solve(
                torch.exp(-dq / (scale * width)).T.contiguous(), chol
            ).T
            best = (loss, width, pred_weights)
    loss, width, weights = best
    # Center targets algebraically, retaining native 224 px without a full floating-point image bank.
    weights += (1 - weights.sum(1, keepdim=True)) / len(a)
    raw = targets.flatten(1)
    decoded = torch.cat([weights @ part.float() for part in raw.split(8192, dim=1)], 1)
    assert torch.isfinite(decoded).all()
    return pixels_to_numpy(decoded.reshape(-1, 224, 224, 3)), dict(
        width=width, validation_psnr_56px=float(10 * np.log10(255**2 / loss))
    )


def labels(task, obs):
    if task.startswith("og-point-"):
        return obs[..., :2] * 20.0
    q = obs[..., :2]
    a = q.cumsum(-1)
    tip_cm = 12 * np.stack((np.cos(a).sum(-1), np.sin(a).sum(-1)), -1)
    return np.concatenate((tip_cm, np.sin(q), np.cos(q)), -1)


def ridge(train, valid, y_train, y_valid):
    # Center on the fit split. The dual form preserves spatial tokens for DINO and TS.
    a, b = train.flatten(1).double(), valid.flatten(1).double()
    center = a.mean(0)
    scale = a.std(0, unbiased=False).clamp_min(1e-5)
    a.sub_(center).div_(scale)
    b.sub_(center).div_(scale)
    y = torch.as_tensor(y_train, device=a.device, dtype=a.dtype)
    ymean = y.mean(0)
    yscale = y.std(0, unbiased=False).clamp_min(1e-6)
    yval = torch.as_tensor(y_valid, device=a.device, dtype=a.dtype)
    gram = (a @ a.T) / a.shape[1]
    val_gram = (b @ a.T) / a.shape[1]
    best = None
    for penalty in (0.0001, 0.001, 0.01, 0.1, 1.0):
        kernel = gram.clone()
        kernel.diagonal().add_(penalty)
        dual = torch.cholesky_solve(y - ymean, torch.linalg.cholesky(kernel))
        err = (((val_gram @ dual + ymean - yval) / yscale) ** 2).mean().item()
        if best is None or err < best[0]:
            best = (err, penalty, dual)
    weights = ((a.T @ best[2]) / a.shape[1]) / scale[:, None]
    intercept = ymean - center @ weights

    def apply(z):
        return (z.flatten(1).double() @ weights + intercept).cpu().numpy()

    return apply, best[1]


def errors(pred, truth):
    if truth.shape[-1] == 2:
        return {"agent_xy_maze_units": np.linalg.norm(pred - truth, axis=-1)}

    def angle(y):
        return np.arctan2(y[:, 2:4], y[:, 4:6])

    dq = np.rad2deg(np.abs((angle(pred) - angle(truth) + np.pi) % (2 * np.pi) - np.pi))
    return {
        "fingertip_xy_cm": np.linalg.norm(pred[:, :2] - truth[:, :2], axis=-1),
        "joint_mae_deg": dq.mean(1),
        "joint1_mae_deg": dq[:, 0],
        "joint2_mae_deg": dq[:, 1],
    }


@torch.inference_mode()
def score(family, model, fit, tune, test, stats):
    imgs, truth, actions, keys, swapped = test
    flow = family == "flow_jepa"
    train_z = encode(model, fit[0], flow)
    val_z = encode(model, tune[0], flow)
    apply, penalty = ridge(train_z, val_z, fit[1], tune[1])
    del train_z, val_z
    z = encode(model, imgs.reshape(-1, *imgs.shape[2:]), flow)
    z = z.reshape(*imgs.shape[:2], *z.shape[1:])
    refs = {k: [] for k in HORIZONS}
    for i in range(0, len(keys), 2):
        acts = torch.as_tensor(actions[i : i + 2], device=z.device)
        futures = predict(
            model,
            family,
            z[i : i + 2, :3],
            acts,
            stats,
            [{"planner_seed": int(k[3]) + int(k[2])} for k in keys[i : i + 2]],
        )
        assert futures.shape == z[i : i + 2, 3:].shape
        for j, h in enumerate(HORIZONS):
            refs[h].append(apply(futures[:, j]))
    decoded = apply(z[:, 2])
    rows = []

    def measure(name, h, values):
        for metric, x in values.items():
            assert len(x) == len(keys) and np.isfinite(x).all()
            rows.append(
                dict(
                    score=name,
                    actions=h,
                    metric=metric,
                    count=len(x),
                    mean=float(x.mean()),
                    median=float(np.median(x)),
                    per_case_mean=x.reshape(-1, 4).mean(1).tolist(),
                )
            )

    current = errors(decoded, truth[:, 2])
    measure("current", 0, current)
    measure(
        "fit_mean",
        0,
        errors(np.broadcast_to(fit[1].mean(0), decoded.shape), truth[:, 2]),
    )
    if swapped is not None:
        other = errors(apply(encode(model, swapped, flow)), truth[:, 2])
        measure("other_appearance", 0, other)
        measure("other_minus_native", 0, {k: other[k] - current[k] for k in current})
    for j, h in enumerate(HORIZONS):
        y = truth[:, 3 + j]
        measure("forecast", h, errors(np.concatenate(refs[h]), y))
        measure("encoded_endpoint", h, errors(apply(z[:, 3 + j]), y))
        measure("unchanged_readout", h, errors(decoded, y))
        measure("unchanged_true_state", h, errors(truth[:, 2], y))
    return penalty, rows
