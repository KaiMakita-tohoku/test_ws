"""Batched PPO on the GPU (single actor; rollout buffer on the device; no per-lane Python loops).

Policy: Gaussian with a state-independent log std; the sampled (unclipped) action is what the log probability
refers to, and the environment clips it to [-1, 1] (so log probability and stored action stay consistent).
GAE: termination stops the bootstrap; truncation (time limit) bootstraps from the value of the final
observation of the finished episode. Observation normalisation statistics are updated after each update.
"""
import time

import torch
import torch.nn as nn


class RunningNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.register_buffer('mean', torch.zeros(dim))
        self.register_buffer('var', torch.ones(dim))
        self.register_buffer('count', torch.tensor(1e-4))

    def update(self, x):
        b_mean, b_var, n = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        delta, tot = b_mean - self.mean, self.count + n
        self.mean += delta * n / tot
        self.var = (self.var * self.count + b_var * n + delta ** 2 * self.count * n / tot) / tot
        self.count = tot

    def forward(self, x):
        return ((x - self.mean) / (self.var.sqrt() + 1e-8)).clamp(-10, 10)


def mlp(inp, hidden, out):
    layers, d = [], inp
    for h in hidden:
        layers += [nn.Linear(d, h), nn.Tanh()]
        d = h
    layers.append(nn.Linear(d, out))
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=(256, 256), init_log_std=-0.5):
        super().__init__()
        self.norm = RunningNorm(obs_dim)
        self.actor = mlp(obs_dim, hidden, act_dim)
        self.critic = mlp(obs_dim, hidden, 1)
        self.log_std = nn.Parameter(torch.full((act_dim,), float(init_log_std)))
        nn.init.orthogonal_(self.actor[-1].weight, 0.01)
        nn.init.zeros_(self.actor[-1].bias)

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


def gae(rewards, values, terminated, truncated, final_values, last_value, gamma, lam):
    """All [T, N]; final_values = V(final observation) where an episode ended. Returns advantages, returns."""
    T = rewards.shape[0]
    adv = torch.zeros_like(rewards)
    nxt_adv = torch.zeros_like(last_value)
    for t in reversed(range(T)):
        nxt_v = last_value if t == T - 1 else values[t + 1]
        done = terminated[t] | truncated[t]
        boot = torch.where(truncated[t], final_values[t], torch.where(terminated[t], 0., nxt_v))
        delta = rewards[t] + gamma * boot - values[t]
        nxt_adv = delta + gamma * lam * torch.where(done, 0., nxt_adv)
        adv[t] = nxt_adv
    return adv, adv + values


class PPO:
    def __init__(self, cfg, env, device):
        self.cfg, self.env, self.device = cfg, env, device
        self.model = ActorCritic(env.obs_dim, cfg.action_dim, cfg.hidden, cfg.init_log_std).to(device)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=cfg.lr, eps=1e-5)
        self.obs = env.observe()
        self.transitions = 0
        self.timing = {}

    @torch.no_grad()
    def collect(self):
        cfg, env, T, N = self.cfg, self.env, self.cfg.rollout_steps, self.env.N
        f = dict(device=self.device)
        buf = {k: [] for k in ('obs', 'act', 'logp', 'val', 'rew', 'term', 'trunc', 'final_val')}
        reasons = torch.zeros(8, dtype=torch.long, **f)
        t_act = t_env = 0.
        for _ in range(T):
            t0 = time.perf_counter()
            a, logp, v = self.model.act(self.obs)
            t1 = time.perf_counter()
            obs2, r, term, trunc, info = env.step(a)
            t2 = time.perf_counter()
            t_act, t_env = t_act + t1 - t0, t_env + t2 - t1
            fv = torch.where(trunc, self.model.value(info['final_obs']), 0.)
            for k, x in zip(buf, (self.obs, a, logp, v, r, term, trunc, fv)):
                buf[k].append(x)
            reasons += torch.bincount(info['reason'], minlength=8)
            self.obs = obs2
        self.buf = {k: torch.stack(v) for k, v in buf.items()}
        self.last_value = self.model.value(self.obs)
        self.transitions += T * N
        self.timing.update(actor=t_act, env=t_env)
        return reasons

    def update(self):
        cfg, b = self.cfg, self.buf
        t0 = time.perf_counter()
        adv, ret = gae(b['rew'], b['val'], b['term'], b['trunc'], b['final_val'], self.last_value, cfg.gamma,
                       cfg.gae_lambda)
        obs, act, logp = b['obs'].flatten(0, 1), b['act'].flatten(0, 1), b['logp'].flatten(0, 1)
        adv, ret = adv.flatten(), ret.flatten()
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        n = obs.shape[0]
        stats = {k: 0. for k in ('policy_loss', 'value_loss', 'entropy', 'approx_kl', 'clip_frac')}
        steps = 0
        for _ in range(cfg.epochs):
            perm = torch.randperm(n, device=self.device)
            for i in range(0, n, cfg.minibatch):
                idx = perm[i:i + cfg.minibatch]
                d = self.model.dist(obs[idx])
                lp = d.log_prob(act[idx]).sum(-1)
                ratio = (lp - logp[idx]).exp()
                pl = -torch.minimum(ratio * adv[idx], ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * adv[idx]).mean()
                vl = (self.model.value(obs[idx]) - ret[idx]).pow(2).mean()
                ent = d.entropy().sum(-1).mean()
                loss = pl + cfg.value_coef * vl - cfg.entropy * ent
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), cfg.max_grad_norm)
                self.opt.step()
                with torch.no_grad():
                    stats['policy_loss'] += float(pl)
                    stats['value_loss'] += float(vl)
                    stats['entropy'] += float(ent)
                    stats['approx_kl'] += float(((ratio - 1) - (lp - logp[idx])).mean())
                    stats['clip_frac'] += float(((ratio - 1).abs() > cfg.clip).float().mean())
                steps += 1
        self.model.norm.update(obs)
        self.timing['update'] = time.perf_counter() - t0
        return {k: v / steps for k, v in stats.items()}

    def state(self):
        return dict(model=self.model.state_dict(), opt=self.opt.state_dict(), transitions=self.transitions)

    def load(self, st):
        self.model.load_state_dict(st['model'])
        self.opt.load_state_dict(st['opt'])
        self.transitions = st['transitions']
