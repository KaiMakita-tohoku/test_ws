"""Standard PPO on the GPU: one Gaussian actor, one critic, GAE, advantage normalisation, observation
normalisation, clipping, entropy bonus, gradient clipping. Rollout storage stays on the device."""
import time

import torch
import torch.nn as nn

from .env import REASONS


class RunningNorm(nn.Module):
    def __init__(self, dim, clip=10.0):
        super().__init__()
        self.register_buffer('mean', torch.zeros(dim))
        self.register_buffer('var', torch.ones(dim))
        self.register_buffer('count', torch.tensor(1e-4))
        self.clip = clip

    @torch.no_grad()
    def update(self, x):
        x = x.reshape(-1, x.shape[-1])
        m, v, n = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        tot = self.count + n
        delta = m - self.mean
        self.mean += delta * n / tot
        self.var = (self.var * self.count + v * n + delta ** 2 * self.count * n / tot) / tot
        self.count = tot

    def forward(self, x):
        return ((x - self.mean) / (self.var.sqrt() + 1e-8)).clamp(-self.clip, self.clip)


def mlp(i, h, o, gain=1.0):
    net = nn.Sequential(nn.Linear(i, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, o))
    for layer in net:
        if isinstance(layer, nn.Linear):
            nn.init.orthogonal_(layer.weight, 2 ** 0.5)
            nn.init.zeros_(layer.bias)
    nn.init.orthogonal_(net[-1].weight, gain)
    return net


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden, init_log_std):
        super().__init__()
        self.norm = RunningNorm(obs_dim)
        self.actor = mlp(obs_dim, hidden, act_dim, 0.01)
        self.critic = mlp(obs_dim, hidden, 1, 1.0)
        self.log_std = nn.Parameter(torch.full((act_dim,), init_log_std))

    def dist(self, obs):
        mu = self.actor(self.norm(obs))
        return torch.distributions.Normal(mu, self.log_std.exp().expand_as(mu))

    def value(self, obs):
        return self.critic(self.norm(obs)).squeeze(-1)

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        d = self.dist(obs)
        a = d.mean if deterministic else d.sample()
        return a, d.log_prob(a).sum(-1), self.value(obs)


class PPO:
    def __init__(self, cfg, env, device):
        self.cfg, self.env, self.device = cfg, env, device
        self.model = ActorCritic(env.obs_dim, env.act_dim, cfg.hidden, cfg.init_log_std).to(device)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=cfg.lr, eps=1e-5)
        self.obs = env.observe()
        self.transitions = 0
        T, N = cfg.rollout_steps, env.N
        z = dict(device=device)
        self.buf = dict(obs=torch.zeros(T, N, env.obs_dim, **z), act=torch.zeros(T, N, env.act_dim, **z),
                        logp=torch.zeros(T, N, **z), val=torch.zeros(T, N, **z), rew=torch.zeros(T, N, **z),
                        done=torch.zeros(T, N, **z))
        self.timing = dict(actor=0., env=0., update=0.)

    def collect(self):
        c, b, env = self.cfg, self.buf, self.env
        episode = []
        sync = self.device.type == 'cuda'
        for t in range(c.rollout_steps):
            t0 = time.perf_counter()
            a, logp, v = self.model.act(self.obs)
            if sync:
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            obs, r, term, trunc, info = env.step(a)
            if sync:
                torch.cuda.synchronize()
            t2 = time.perf_counter()
            self.timing['actor'] += t1 - t0
            self.timing['env'] += t2 - t1
            # truncation: bootstrap from the value of the final observation
            with torch.no_grad():
                r = r + c.gamma * torch.where(trunc, self.model.value(info['final_obs']), 0.)
            b['obs'][t], b['act'][t], b['logp'][t], b['val'][t] = self.obs, a, logp, v
            b['rew'][t], b['done'][t] = r, (term | trunc).float()
            episode.append(info['reason'])
            self.obs = obs
        self.transitions += c.rollout_steps * env.N
        reasons = torch.stack(episode)
        return torch.bincount(reasons.flatten(), minlength=len(REASONS))

    def update(self):
        c, b = self.cfg, self.buf
        t0 = time.perf_counter()
        with torch.no_grad():
            last = self.model.value(self.obs)
            adv = torch.zeros_like(b['rew'])
            gae = torch.zeros_like(last)
            for t in reversed(range(c.rollout_steps)):
                nxt = last if t == c.rollout_steps - 1 else b['val'][t + 1]
                nonterm = 1.0 - b['done'][t]
                delta = b['rew'][t] + c.gamma * nxt * nonterm - b['val'][t]
                gae = delta + c.gamma * c.gae_lambda * nonterm * gae
                adv[t] = gae
            ret = adv + b['val']
        flat = {k: v.flatten(0, 1) for k, v in b.items()}
        adv, ret = adv.flatten(), ret.flatten()
        n = adv.numel()
        mb = n // c.minibatches
        stats = torch.zeros(5, device=self.device)
        for _ in range(c.epochs):
            perm = torch.randperm(n, device=self.device)
            for i in range(c.minibatches):
                idx = perm[i * mb:(i + 1) * mb]
                a_mb = adv[idx]
                a_mb = (a_mb - a_mb.mean()) / (a_mb.std() + 1e-8)
                d = self.model.dist(flat['obs'][idx])
                logp = d.log_prob(flat['act'][idx]).sum(-1)
                ratio = (logp - flat['logp'][idx]).exp()
                pg = -torch.minimum(ratio * a_mb, ratio.clamp(1 - c.clip, 1 + c.clip) * a_mb).mean()
                v = self.model.value(flat['obs'][idx])
                vl = 0.5 * (v - ret[idx]).pow(2).mean()
                ent = d.entropy().sum(-1).mean()
                loss = pg + c.value_coef * vl - c.entropy * ent
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), c.max_grad_norm)
                self.opt.step()
                with torch.no_grad():
                    kl = (flat['logp'][idx] - logp).mean()
                    stats += torch.stack((pg.detach(), vl.detach(), ent.detach(), kl,
                                          ((ratio - 1).abs() > c.clip).float().mean()))
        self.model.norm.update(b['obs'])       # after the update: stored log-probs stay consistent
        if self.device.type == 'cuda':
            torch.cuda.synchronize()
        self.timing['update'] += time.perf_counter() - t0
        s = (stats / (c.epochs * c.minibatches)).tolist()
        return dict(policy_loss=s[0], value_loss=s[1], entropy=s[2], kl=s[3], clip_fraction=s[4],
                    log_std=self.model.log_std.mean().item())
