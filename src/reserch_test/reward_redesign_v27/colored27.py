"""History-conditioned Gaussian PPO in fixed initialization coordinates."""
from dataclasses import dataclass
import numpy as np
import torch
from torch.distributions import Normal
from torch.func import functional_call
from algorithm23 import StablePolicy

WIDTH=147


@dataclass(frozen=True)
class Profile:
    name: str
    fast: float=.2
    slow: float=1.
    slow_weight: float=.5
    arm_slow: float|None=None

    def parameters(self,dt):
        if self.name=='E1':
            time=np.full((5,1),self.slow)
            weights=np.ones(1)
        else:
            time=np.tile([self.fast,self.slow],(5,1))
            if self.arm_slow is not None:
                time[2:,1]=self.arm_slow
            weights=np.sqrt([1-self.slow_weight,self.slow_weight])
        return np.exp(-dt/time),weights


class History:
    """Kalman predictor for reference-normalized raw action history."""
    def __init__(self, n, profile, dt=.1):
        self.rho,self.w=profile.parameters(dt)
        k=len(self.w)
        self.mean=np.zeros((n,5,k),np.float64)
        self.cov=np.broadcast_to(np.eye(k),(n,5,k,k)).copy()

    def reset(self,lanes):
        self.mean[lanes]=0.
        self.cov[lanes]=np.eye(len(self.w))

    def prediction(self):
        projection=self.cov@self.w
        return self.mean@self.w, (projection@self.w).clip(1e-10), projection

    def observe(self,value):
        mean,variance,projection=self.prediction()
        self.mean += (projection/variance[...,None])*(value-mean)[...,None]
        self.mean *= self.rho
        self.cov -= projection[...,None]*projection[...,None,:]/variance[...,None,None]
        self.cov *= self.rho[...,None]*self.rho[...,None,:]
        k=np.arange(len(self.w))
        self.cov[...,k,k]+=1-self.rho**2

    def snapshot(self):
        return {key: getattr(self,key).copy() for key in ('mean','cov')}

    def restore(self,state):
        for key in ('mean','cov'):
            target=getattr(self,key)
            if state[key].shape!=target.shape:
                raise ValueError('Wrong number of history lanes')
            target[:]=state[key]


class ColoredPolicy(StablePolicy):
    """Policy observations stay 147D; PPO data add 10 context columns."""
    history=None

    def _build(self,lr_schedule):
        super()._build(lr_schedule)
        for prefix,module in (('latent',self.mlp_extractor.policy_net),('action',self.action_net)):
            for name,parameter in module.named_parameters():
                self.register_buffer(f'anchor_{prefix}_{name.replace(".","_")}',parameter.detach().clone())
        self.register_buffer('anchor_log_std',self.log_std.detach().clone())

    @torch.no_grad()
    def anchor(self,obs):
        def apply(prefix,module,x):
            params={name:getattr(self,f'anchor_{prefix}_{name.replace(".","_")}')
                    for name,_ in module.named_parameters()}
            return functional_call(module,params,(x,))
        latent=apply('latent',self.mlp_extractor.policy_net,self.extract_features(obs))
        mean=apply('action',self.action_net,latent)
        variance=latent.square()@self.action_dist.get_std(self.anchor_log_std).square()
        return mean,(variance+self.action_dist.epsilon).sqrt()

    @torch.no_grad()
    def freeze_initial_coordinates(self):
        for prefix,module in (('latent',self.mlp_extractor.policy_net),('action',self.action_net)):
            for name,p in module.named_parameters():
                getattr(self,f'anchor_{prefix}_{name.replace(".","_")}').copy_(p)
        self.anchor_log_std.copy_(self.log_std)

    def reset_noise(self,n_envs=1):
        # No gSDE sample is drawn or added by this policy.
        pass

    def conditional(self,obs,context):
        marginal=self.get_distribution(obs).distribution
        shift,scale=context.split(5,dim=-1)
        return Normal(marginal.mean+shift,marginal.stddev*scale)

    def forward(self,obs,deterministic=False):
        if deterministic:
            marginal=self.get_distribution(obs).distribution
            action=marginal.mean
            return action,self.predict_values(obs),marginal.log_prob(action).sum(-1)
        if self.history is None or len(obs)!=len(self.history.mean):
            raise RuntimeError('Configure the per-lane exploration history before sampling')
        reference_mean,reference_std=self.anchor(obs)
        prior,variance,_=self.history.prediction()
        prior=torch.as_tensor(prior,device=obs.device,dtype=obs.dtype)
        scale=torch.as_tensor(np.sqrt(variance),device=obs.device,dtype=obs.dtype)
        context=torch.cat((reference_std*prior,scale),dim=-1)
        distribution=self.conditional(obs,context)
        action=distribution.sample()
        self.history.observe(((action-reference_mean)/reference_std).detach().cpu().numpy())
        self.latest_context=context.detach().clone()
        return action,self.predict_values(obs),distribution.log_prob(action).sum(-1)

    def _predict(self,observation,deterministic=False):
        return self.forward(observation,deterministic)[0]

    def evaluate_actions(self,obs,actions):
        if obs.shape[-1]!=WIDTH+10:
            raise ValueError('Colored PPO requires its recorded conditional context')
        physical=obs[...,:WIDTH]
        normal=self.conditional(physical,obs[...,WIDTH:])
        return self.predict_values(physical),normal.log_prob(actions).sum(-1),normal.entropy().sum(-1)

    def component_values(self,obs):
        return super().component_values(obs[...,:WIDTH])
