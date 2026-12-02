def latent_adapter(model, family, stats):
    import torch
    from poster_latent.campaign.planning import Adapter

    class NormalizedAdapter(Adapter):
        def __init__(self):
            super().__init__(
                model, "lewm" if family == "lewm" else "dino", candidate_batch=8
            )
            self.mean = torch.tensor(stats["action_mean"], device=self.device).repeat(5)
            self.std = torch.tensor(stats["action_std"], device=self.device).repeat(5)

        def to_model(self, actions):
            return (actions - self.mean) / self.std

        def to_native(self, actions):
            return actions * self.std + self.mean

        def score(self, history, past, goal, objective, actions):
            if objective != "latent":
                raise ValueError("Latent-family planner only")
            return super().score(
                history, self.to_model(past), goal, objective, self.to_model(actions)
            )

    return NormalizedAdapter()
