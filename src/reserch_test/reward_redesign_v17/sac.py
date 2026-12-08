"""Soft actor-critic with separate task and episodic safety value functions."""
from copy import deepcopy
from math import log

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def mlp(inp, out):
    return nn.Sequential(nn.Linear(inp, 256), nn.ReLU(), nn.Linear(256, 256),
                         nn.ReLU(), nn.Linear(256, out))


class Actor(nn.Module):
    def __init__(self, obs_dim):
        super().__init__()
        self.network = mlp(obs_dim, 10)

    def forward(self, obs, noise=None, deterministic=False):
        mean, log_std = self.network(obs).chunk(2, -1)
        std = log_std.clamp(-20, 2).exp()
        if deterministic:
            return mean.tanh(), None, std
        noise = torch.randn_like(mean) if noise is None else noise
        raw = mean + std * noise
        correction = 2 * (log(2) - raw - F.softplus(-2 * raw))
        log_prob = (-.5 * noise.square() - std.log() - .5 * log(2 * np.pi) - correction).sum(-1)
        return raw.tanh(), log_prob, std


class Twin(nn.Module):
    def __init__(self, obs_dim, bounded=False):
        super().__init__()
        self.q = nn.ModuleList(mlp(obs_dim + 5, 1) for _ in range(2))
        self.bounded = bounded

    def forward(self, obs, action):
        joint = torch.cat((obs, action), dim=-1)
        result = torch.cat([head(joint) for head in self.q], dim=-1)
        return result.sigmoid() if self.bounded else result


def distribution(x):
    x = x.detach().float().flatten()
    return {'mean': x.mean().item(), 'std': x.std(unbiased=False).item(),
            'quantiles': torch.quantile(x, x.new_tensor([0., .05, .5, .95, 1.])).tolist()}


class SAC:
    def __init__(self, obs_dim=90, constrained=False, penalty=0., device='cpu', seed=42):
        self.device = torch.device(device)
        self.constrained, self.penalty = constrained, penalty
        self.multiplier = 5. if constrained else 0.
        self.updates = self.dual_updates = 0
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            self.actor = Actor(obs_dim).to(device)
            self.reward = Twin(obs_dim).to(device)
            self.cost = Twin(obs_dim, bounded=True).to(device) if constrained else None
        self.target_reward = deepcopy(self.reward).requires_grad_(False)
        self.target_cost = deepcopy(self.cost).requires_grad_(False) if constrained else None
        self.log_alpha = nn.Parameter(torch.tensor(0., device=device))
        self.actor_opt = self.optimizer(self.actor.parameters())
        self.reward_opt = self.optimizer(self.reward.parameters())
        self.cost_opt = self.optimizer(self.cost.parameters()) if constrained else None
        self.alpha_opt = self.optimizer([self.log_alpha])
        self.rng = torch.Generator(device=self.device).manual_seed(seed+1)

    @staticmethod
    def optimizer(params):
        return torch.optim.Adam(params, lr=3e-4)

    def tensor(self, x):
        return torch.as_tensor(x, device=self.device, dtype=torch.float32)

    def draw(self, obs):
        return self.actor(obs, torch.randn((len(obs), 5), generator=self.rng, device=self.device))

    @torch.no_grad()
    def action(self, obs, deterministic=False, noise=None):
        obs = self.tensor(obs)
        actions = (self.draw(obs) if noise is None and not deterministic else
                   self.actor(obs, noise=None if noise is None else self.tensor(noise),
                              deterministic=deterministic))
        return actions[0].cpu().numpy()

    def dual(self, completed):
        if completed:
            self.multiplier = float(np.clip(self.multiplier + 2*(np.mean(completed)-.30), 0., 40.))
            self.dual_updates += 1

    @torch.no_grad()
    def targets(self, batch, alpha):
        next_obs = batch['next_obs']
        actions, log_prob, _ = self.draw(next_obs)
        qr = self.target_reward(next_obs, actions).min(-1).values
        reward = batch['reward'] - self.penalty * batch['cost']
        yr = reward + .995 * batch['mask'] * (qr - alpha * log_prob)
        yc = None
        if self.constrained:
            qc = self.target_cost(next_obs, actions).mean(-1)
            yc = batch['cost'] + batch['mask'] * qc
        return yr, yc

    @staticmethod
    def step(loss, optimizer, params):
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = sum(p.grad.detach().square().sum() for p in params if p.grad is not None).sqrt()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        return norm

    def update(self, batch, weights, states, log_metrics=True, event_indices=()):
        b = {k:self.tensor(batch[k]) for k in ('obs','next_obs','reward','cost','mask','action')}
        weights, states = self.tensor(weights), self.tensor(states)
        alpha = self.log_alpha.detach().exp()
        yr, yc = self.targets(b, alpha)
        qr = self.reward(b['obs'], b['action'])
        td_r = qr - yr[:, None]
        loss_r = (weights * td_r.square().mean(-1)).mean()
        grad_r = self.step(loss_r, self.reward_opt, self.reward.parameters())
        qc = td_c = loss_c = grad_c = None
        if self.constrained:
            qc = self.cost(b['obs'], b['action'])
            td_c = qc - yc[:, None]
            loss_c = (weights * td_c.square().mean(-1)).mean()
            grad_c = self.step(loss_c, self.cost_opt, self.cost.parameters())
        critics = [self.reward] + ([self.cost] if self.constrained else [])
        for critic in critics:
            critic.requires_grad_(False)
        action, log_prob, std = self.draw(states)
        actor_loss = alpha * log_prob - self.reward(states, action).min(-1).values
        if self.constrained:
            actor_loss = actor_loss + self.multiplier * self.cost(states, action).mean(-1)
        actor_loss = actor_loss.mean()
        grad_actor = self.step(actor_loss, self.actor_opt, self.actor.parameters())
        for critic in critics:
            critic.requires_grad_(True)
        alpha_loss = -(self.log_alpha * (log_prob.detach() - 5)).mean()
        self.step(alpha_loss, self.alpha_opt, [self.log_alpha])
        with torch.no_grad():
            for online, target in [(self.reward, self.target_reward), (self.cost,self.target_cost)]:
                if online is not None:
                    for src, dst in zip(online.parameters(), target.parameters()):
                        dst.lerp_(src, .005)
        self.event_cost_td = (td_c.detach()[event_indices].abs().amax(-1).tolist()
                              if td_c is not None and len(event_indices) else [None]*len(event_indices))
        self.updates += 1
        priority = td_r.detach().abs().amax(-1).cpu().numpy()
        if not np.isfinite(priority).all():
            raise FloatingPointError('nonfinite reward TD error')
        if not log_metrics:
            return priority, None
        row = dict(update=self.updates, reward_loss=loss_r.item(), actor_loss=actor_loss.item(),
                   alpha_loss=alpha_loss.item(), alpha=self.log_alpha.exp().item(),
                   multiplier=self.multiplier, entropy=-log_prob.mean().item(),
                   actor_grad=grad_actor.item(), reward_grad=grad_r.item(),
                   std=std.mean(0).detach().tolist(), saturation=(action.abs()>.99).float().mean().item(),
                   reward_q=distribution(qr), reward_td=distribution(td_r), reward_target=distribution(yr),
                   reward_twin_gap=(qr[:,0]-qr[:,1]).abs().mean().item())
        if self.constrained:
            row.update(cost_loss=loss_c.item(),cost_grad=grad_c.item(),cost_q=distribution(qc),
                       cost_td=distribution(td_c),cost_target=distribution(yc),
                       cost_twin_gap=(qc[:,0]-qc[:,1]).abs().mean().item())
        return priority, row

    @torch.no_grad()
    def inspect_actions(self, obs, action):
        obs,action=self.tensor(obs),self.tensor(action)
        mean,log_std=self.actor.network(obs).chunk(2,-1)
        log_std=log_std.clamp(-20,2)
        raw=action.clamp(-1+1e-6,1-1e-6).atanh()
        correction=2*(log(2)-raw-F.softplus(-2*raw))
        lp=(-.5*((raw-mean)/log_std.exp()).square()-log_std-.5*log(2*np.pi)-correction).sum(-1)
        qr=self.reward(obs,action).min(-1).values
        qc=self.cost(obs,action).mean(-1) if self.constrained else None
        return [dict(mean_action=mean[i].tanh().tolist(),log_probability=lp[i].item(),
                     reward_q=qr[i].item(),cost_q=None if qc is None else qc[i].item())
                for i in range(len(obs))]

    def state(self):
        return dict(networks={k:v.state_dict() for k,v in vars(self).items()
                              if isinstance(v, (nn.Module,torch.optim.Optimizer))},
                    log_alpha=self.log_alpha.detach(), rng=self.rng.get_state(),
                    updates=self.updates, dual_updates=self.dual_updates,multiplier=self.multiplier)

    def restore(self, state):
        for key, value in state['networks'].items():
            getattr(self, key).load_state_dict(value)
        with torch.no_grad():
            self.log_alpha.copy_(state['log_alpha'])
        self.rng.set_state(state['rng'].cpu())
        for key in ('updates','dual_updates','multiplier'):
            setattr(self,key,state[key])
