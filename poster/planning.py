import json


def image_tensor(frame, device):
    import numpy as np
    import torch

    return (
        torch.as_tensor(np.asarray(frame).copy(), device=device)
        .permute(2, 0, 1)
        .float()
        / 127.5
        - 1
    )[None, None]


def cem(
    score,
    initial,
    generator,
    *,
    candidates=300,
    elites=30,
    iterations=30,
    policy_samples=None,
):
    """Unweighted CEM; policy samples occupy part of the total candidate budget."""
    import torch
    from poster_latent.campaign.planning import check_cost

    if not 0 < elites <= candidates:
        raise ValueError("Invalid CEM configuration")
    n_policy = 0 if policy_samples is None else len(policy_samples)
    if n_policy >= candidates:
        raise ValueError("Policy consumes entire CEM budget")
    mean = initial.detach().clone().clamp(-1, 1)
    std = torch.ones_like(mean)
    with torch.no_grad():
        best = mean.clone()
        best_cost = float(check_cost(score(best[None]))[0])
        for _ in range(iterations):
            samples = (
                mean
                + std
                * torch.randn(
                    (candidates - n_policy, *mean.shape),
                    device=mean.device,
                    generator=generator,
                )
            ).clamp(-1, 1)
            if policy_samples is not None:
                samples = torch.cat([samples, policy_samples], 0)
            costs = check_cost(score(samples))
            j = int(costs.argmin())
            if float(costs[j]) < best_cost:
                best, best_cost = samples[j].clone(), float(costs[j])
            elite = samples[costs.topk(elites, largest=False).indices]
            mean = elite.mean(0)
            std = elite.std(0, unbiased=False).clamp(0.05, 2.0)
        cost = float(check_cost(score(mean[None]))[0])
        if cost < best_cost:
            best, best_cost = mean.clone(), cost
    return best, best_cost


class CurrentTDAdapter:
    family = "tdmpc2"

    def __init__(self, model, stats, discount):
        import torch

        self.model = model.eval().requires_grad_(False)
        self.device = next(model.parameters()).device
        self.mean = torch.tensor(stats["action_mean"], device=self.device).repeat(5)
        self.std = torch.tensor(stats["action_std"], device=self.device).repeat(5)
        self.discount = float(discount)

    def encode(self, frames):
        return self.model.encode({"visual": frames})

    def to_model(self, actions):
        return (actions - self.mean) / self.std / self.model.action_scale

    def to_native(self, actions):
        return (actions * self.model.action_scale * self.std + self.mean).clamp(-1, 1)

    def score(self, history, past, goal, objective, actions):
        z = history[:, -1, 0].expand(len(actions), -1)
        zg = goal[:, 0].expand(len(actions), -1)
        reward = z.new_zeros(len(actions))
        discount = 1.0
        for a in self.to_model(actions).unbind(1):
            if objective == "policy_reward_value":
                reward += discount * self.model.reward_value(z, a, zg)
            z = self.model.next(z, a)
            discount *= self.discount
        if objective == "latent":
            return (z - zg).square().mean(-1)
        if objective != "policy_reward_value":
            raise ValueError(objective)
        terminal, _ = self.model.pi(z, zg)
        terminal = self.to_model(self.to_native(terminal))
        return -(reward + discount * self.model.q_value(z, terminal, zg, reduce="mean"))

    def proposals(self, history, goal, count=24):
        import torch

        z = history[:, -1, 0].expand(count, -1)
        zg = goal[:, 0].expand(count, -1)
        actions = []
        for _ in range(3):
            a, _ = self.model.pi(z, zg)
            native = self.to_native(a)
            actions.append(native)
            z = self.model.next(z, self.to_model(native))
        return torch.stack(actions, 1)


def rollout(
    adapter,
    runtime,
    case,
    goal_frame,
    signals,
    *,
    candidates=300,
    elites=30,
    iterations=30,
    mode="latent",
    max_blocks=None,
):
    import torch
    from poster_td.helpers import seed_everything

    seed_everything(case["planner_seed"])
    frame, state = runtime.reset(case)
    with torch.inference_mode():
        history = adapter.encode(image_tensor(frame, adapter.device))
        if adapter.family != "tdmpc2":
            history = history.expand(-1, 3, -1, -1).clone()
        goal = adapter.encode(image_tensor(goal_frame, adapter.device))[:, 0]
        dim = adapter.model.action_dim
        past = history.new_zeros(1, 2, dim)
        plan = history.new_zeros(3, dim)
        generator = torch.Generator(device=adapter.device).manual_seed(
            case["planner_seed"]
        )
        traces = []
        executed = 0
        success = False
        terminated = False
        truncated = False
        while executed < case["budget"] and (
            max_blocks is None or len(traces) < max_blocks
        ):
            signals.check()

            def score(actions):
                signals.check()
                return adapter.score(history, past, goal, mode, actions)

            policy = (
                adapter.proposals(history, goal)
                if mode == "policy_reward_value"
                else None
            )
            selected, cost = cem(
                score,
                plan,
                generator,
                candidates=candidates,
                elites=elites,
                iterations=iterations,
                policy_samples=policy,
            )
            actions = (
                selected[0]
                .reshape(5, -1)[: min(5, case["budget"] - executed)]
                .cpu()
                .numpy()
            )
            frame, state, info = runtime.step_block(actions, case)
            executed += info["executed"]
            success = bool(info["success"])
            terminated = bool(info["terminated"])
            truncated = bool(info["truncated"])
            traces.append(
                dict(
                    replan=len(traces),
                    horizon_wm_steps=3,
                    cost=cost,
                    actions=selected.cpu().tolist(),
                    executed=info["executed"],
                    success=success,
                    end_state=state.tolist(),
                )
            )
            print(
                json.dumps(
                    dict(
                        case=case["index"],
                        replan=len(traces),
                        executed=executed,
                        success=success,
                    )
                ),
                flush=True,
            )
            if success or terminated or truncated:
                break
            observed = adapter.encode(image_tensor(frame, adapter.device))
            history = (
                torch.cat([history, observed], 1)[:, -3:]
                if adapter.family != "tdmpc2"
                else observed
            )
            past = torch.cat([past, selected[:1][None]], 1)[:, -2:]
            plan = torch.cat([selected[1:], torch.zeros_like(selected[:1])], 0).clone()
    return dict(
        success=success,
        executed_recorded_actions=executed,
        terminated=terminated,
        truncated=truncated,
        plans=traces,
    )
