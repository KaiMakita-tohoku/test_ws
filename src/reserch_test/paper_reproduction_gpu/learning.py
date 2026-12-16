"""Torch rollout storage and standard clipped PPO. Reuse SB3 policy definitions."""
from dataclasses import dataclass
import torch
from stable_baselines3.common.policies import ActorCriticPolicy


@dataclass
class Config:
    steps: int
    batch: int
    epochs: int
    lr: float
    gamma: float
    clip: float
    network: list
    mode: str
    gae: float = .95


def policy_for(env, config, device):
    return ActorCriticPolicy(
        env.observation_space, env.action_space, lambda _: config.lr,
        net_arch=dict(pi=config.network, vf=config.network),
        activation_fn=torch.nn.LeakyReLU if config.mode == 'A' else torch.nn.Tanh,
    ).to(device)


def gae(reward, value, next_value, terminated, truncated, gamma, lam):
    advantages = torch.empty_like(value)
    acc = torch.zeros_like(value[0])
    for t in reversed(range(len(value))):
        delta = reward[t] + gamma * next_value[t] * (~terminated[t]) - value[t]
        acc = delta + gamma * lam * (~(terminated[t] | truncated[t])) * acc
        advantages[t] = acc
    return advantages, advantages + value


def loss(policy, obs, raw_action, old_logp, advantage, returns, clip):
    values, logp, entropy = policy.evaluate_actions(obs, raw_action)
    if len(advantage) > 1:
        advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
    ratio = (logp - old_logp).exp()
    policy_loss = -torch.minimum(ratio * advantage, ratio.clamp(1-clip, 1+clip) * advantage).mean()
    value_loss = (returns - values.flatten()).square().mean()
    return policy_loss, value_loss, ratio, entropy


class Trainer:
    def __init__(self, env, config, device, seed):
        self.env, self.config, self.device = env, config, torch.device(device)
        torch.manual_seed(seed)
        self.policy = policy_for(env, config, self.device)
        self.obs = env.reset(seed)
        self.steps = self.rollouts = 0
        self.window = []
        self.level = .1 if config.mode == 'A' else 1.

    @torch.no_grad()
    def collect(self):
        cfg, env = self.config, self.env
        device = self.device
        t, n = cfg.steps, env.num_envs
        shapes = {'obs': (t, n, *env.observation_space.shape),
                  'action': (t, n, *env.action_space.shape)}
        float_fields = ('reward', 'value', 'logp', 'next_value')
        shapes.update({key: (t,n) for key in float_fields})
        storage = {key: torch.empty(shape, device=device) for key, shape in shapes.items()}
        for key in ('terminated', 'truncated'):
            storage[key] = torch.empty((t,n), device=device, dtype=torch.bool)
        self.policy.set_training_mode(False)
        episodes = []
        for i in range(t):
            obs = self.obs.to(device, dtype=torch.float32)
            action, value, logp = self.policy(obs)
            future = env.step(action.clamp(-1, 1))
            self.obs, reward, terminated, truncated, final_obs, rows = future
            next_value = self.policy.predict_values(final_obs.to(device)).flatten()
            for key, data in zip(
                ('obs','action','value','logp','reward','terminated','truncated','next_value'),
                (obs,action,value.flatten(),logp,reward,terminated,truncated,next_value),
            ):
                storage[key][i].copy_(data)
            self.steps += n
            episodes.extend(dict(row, steps=self.steps, level=self.level) for row in rows)
        advantage, returns = gae(
            *(storage[k] for k in ('reward','value','next_value','terminated','truncated')),
            cfg.gamma, cfg.gae,
        )
        self.rollouts += 1
        if cfg.mode == 'A':
            self.window.extend(episodes)
            if self.rollouts % 50 == 0:
                size = len(self.window)
                if size >= 20 and sum(r['success'] for r in self.window)/size >= .85 and sum(r['pickup'] for r in self.window)/size >= .9:
                    self.level = min(1., self.level + .01)
                    env.set_level(self.level)
                self.window.clear()
        return storage, advantage, returns, episodes

    def update(self, storage, advantage, returns):
        cfg = self.config
        self.policy.set_training_mode(True)
        obs, actions, logp = (storage[k].flatten(0, 1) for k in ('obs','action','logp'))
        adv, ret = advantage.flatten(), returns.flatten()
        optimizer = self.policy.optimizer
        for _ in range(cfg.epochs):
            for idx in torch.randperm(len(obs), device=obs.device).split(cfg.batch):
                p, v, _, _ = loss(self.policy, obs[idx], actions[idx], logp[idx], adv[idx], ret[idx], cfg.clip)
                optimizer.zero_grad()
                (p + .5*v).backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), .5)
                optimizer.step()

    def checkpoint(self, path):
        torch.save(dict(policy=self.policy.state_dict(), optimizer=self.policy.optimizer.state_dict(),
                        steps=self.steps, rollouts=self.rollouts, level=self.level, window=self.window,
                        torch_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state_all() if self.device.type == 'cuda' else None,
                        config=vars(self.config), backend=self.env.backend,
                        environment=None), path)
