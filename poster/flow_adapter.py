import torch


class Adapter:
    family = "flow_jepa"
    device = torch.device("cuda")

    def __init__(self, model, stats):
        self.model = model.eval()
        self.mean, self.std = [
            torch.tensor(stats[k], device=self.device).repeat(5)
            for k in ("action_mean", "action_std")
        ]

    def encode(self, frames):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.model.encoder(frames).float()

    def score(self, history, past, goal, objective, actions):
        if objective != "latent":
            raise ValueError(objective)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prediction = self.model.forecast(
                history[:, -1:].expand(len(actions), -1, -1, -1),
                (actions - self.mean) / self.std,
            )
        return (prediction[:, -1].float() - goal).square().flatten(1).mean(1)
