import torch
from torch import nn
from poster_latent.models.layers import mlp,weight_init
from poster_latent.models.tdmpc2.math import expected_value,soft_ce

class NativeRewardReadout(nn.Module):
    def __init__(self,action_dim,patch_input=False):
        super().__init__()
        self.patch_input=patch_input
        self.projection=nn.Linear(384,512) if patch_input else nn.Identity()
        self.mlp=mlp(512+action_dim,512,101)
        self.apply(weight_init)
        nn.init.zeros_(self.mlp[-1].weight)
    def forward(self,z,a):
        if self.patch_input: z=z.mean(-2)
        return self.mlp(torch.cat([self.projection(z),a],-1))
    def value(self,z,a): return expected_value(self(z,a),101,-10.,10.)

class DinoSystem(nn.Module):
    family='dino'
    def __init__(self,action_dim,encoder=None,predictor=None):
        super().__init__()
        from poster_latent.models.encoders.dino import DinoV2Encoder
        from poster_latent.models.encoders.vector import ProprioceptiveEmbedding
        from poster_latent.models.predictors.vit import ViTPredictor
        self.action_dim=action_dim
        self.encoder=encoder if encoder is not None else DinoV2Encoder('dinov2_vits14',image_size=224)
        self.encoder.requires_grad_(False).eval()
        self.action_encoder=ProprioceptiveEmbedding(in_chans=action_dim,emb_dim=10,num_frames=1,modality='action')
        self.predictor=predictor if predictor is not None else ViTPredictor(num_hist=3,num_pred=1,num_tokens=196,dim=384,action_emb_dim=10,depth=6,heads=16,dim_head=64,mlp_dim=2048,dropout=0.1)
        self.reward_head=NativeRewardReadout(action_dim,patch_input=True)
    def train(self,mode=True):
        super().train(mode);self.encoder.eval();return self
    def encode(self,visual):
        with torch.no_grad(): return self.encoder(visual)
    def predict(self,z,a): return self.predictor(z,self.action_encoder(a))
    def rollout(self,z,actions,past_actions=None):
        # Context always three frames. Future actions are outgoing at current pre-action grid.
        if past_actions is None: past_actions=actions.new_zeros(actions.shape[0],2,self.action_dim)
        history=z
        ah=past_actions
        states=[]
        for a in actions.unbind(1):
            states.append(history[:,-1])
            ah=torch.cat([ah,a[:,None]],1)[:,-3:]
            nxt=self.predict(history[:,-3:],ah)[:,-1:]
            history=torch.cat([history,nxt],1)[:,-3:]
        return torch.stack(states,1),history[:,-1]
    def losses(self,visual,actions,rewards):
        z=self.encode(visual)
        # Original latent one-step objective: 3 observed contexts -> successor grids.
        predicted=self.predict(z[:,:3],actions[:,:3])
        latent=(predicted-z[:,1:4]).square().mean()
        # Keep reward rollout dropout from advancing the dynamics training RNG.
        devices=[z.device.index] if z.is_cuda else []
        with torch.random.fork_rng(devices=devices), torch.no_grad():
            history=z[:,:1].expand(-1,3,-1,-1)
            pre,_=self.rollout(history,actions)
        logits=self.reward_head(pre.detach(),actions)
        ce=soft_ce(logits,rewards,101,-10.,10.)
        weights=ce.new_tensor([.5**k for k in range(5)])
        reward=(ce*weights).mean()
        return latent,.1*reward
    def optimizers(self):
        opts=dict(predictor=torch.optim.AdamW(self.predictor.parameters(),lr=5e-4),action=torch.optim.AdamW(self.action_encoder.parameters(),lr=5e-4),reward=torch.optim.AdamW(self.reward_head.parameters(),lr=3e-4))
        owned=[p for o in opts.values() for g in o.param_groups for p in g['params']]
        assert len(owned)==len({id(p) for p in owned})
        assert {id(p) for p in self.parameters() if p.requires_grad}=={id(p) for p in owned}
        return opts
