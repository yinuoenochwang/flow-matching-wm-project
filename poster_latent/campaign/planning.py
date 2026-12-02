import torch
def check_cost(cost):
    if cost.ndim!=1 or not torch.isfinite(cost).all(): raise ValueError('Nonfinite/invalid planning cost')
    return cost

class Adapter:
    def __init__(self,model,family,*,candidate_batch=8):
        self.model=model.eval().requires_grad_(False)
        self.family=family
        self.device=next(model.parameters()).device
        self.candidate_batch=candidate_batch
    def encode(self,frames):
        if self.family in ('dino', 'lewm'): return self.model.encode(frames)
        return self.model.encode({'visual':frames})
    def score(self,history,past_actions,goal,objective,actions):
        if objective=='reward' and goal is not None: raise ValueError('Reward planning may not receive a goal')
        if objective=='latent' and goal is None: raise ValueError('Latent planning requires a fixed goal')
        history=history.detach()
        past_actions=past_actions.detach() if past_actions is not None else None
        goal=goal.detach() if goal is not None else None
        results=[]
        for a in actions.split(self.candidate_batch):
            n=len(a)
            if self.family in ('dino', 'lewm'):
                pre,terminal=self.model.rollout(history.expand(n,-1,-1,-1),a,past_actions.expand(n,-1,-1))
                cost=-self.model.reward_head.value(pre,a).sum(1) if objective=='reward' else (terminal-goal).square().flatten(1).mean(1)
            else:
                z=history[:,-1,0].expand(n,-1)
                rewards=[]
                for step in a.unbind(1):
                    if objective=='reward': rewards.append(self.model.reward_value(z,step))
                    z=self.model.next(z,step)
                cost=-torch.stack(rewards,1).sum(1) if objective=='reward' else (z-goal).square().mean(1)
            results.append(cost)
        return torch.cat(results)
