"""Non-learned baselines, for comparison only (never used to correct the actor). Both output representation A
(velocity command in the EE frame, normalised) and run through the same environment and limits.

straight   drives along the straight line to the goal; braking-limited speed sqrt(2 a d); no obstacle input.
potential  the same attraction plus repulsion from the virtual range sensor (the actor's observation, not the
           true geometry): each ray closer than `influence` pushes away with gain*(1/r - 1/influence).
"""
import math

import torch

from .geometry import rotate, wrap


def _command(env, v_world, w):
    c = env.cfg
    v = rotate(-env.pose[:, 2], v_world) / c.v_max
    n = v.norm(dim=-1, keepdim=True)
    v = torch.where(n > 1, v / n, v)
    return torch.cat((v, (w / c.w_max).clamp(-1, 1)[:, None]), -1)


def _attraction(env):
    c = env.cfg
    d = env.goal[:, :2] - env.pose[:, :2]
    dist = d.norm(dim=-1, keepdim=True)
    speed = torch.minimum(torch.full_like(dist, c.v_max), (2 * c.a_max * dist).sqrt())
    v = d / dist.clamp_min(1e-9) * speed
    e = wrap(env.goal[:, 2] - env.pose[:, 2])
    w = torch.sign(e) * torch.minimum(torch.full_like(e, c.w_max), (2 * c.alpha_max * e.abs()).sqrt())
    if c.stage < 2:
        w = torch.zeros_like(w)
    return v, w


def straight(env):
    assert env.cfg.action_mode == 'A'
    v, w = _attraction(env)
    return _command(env, v, w)


def potential(env, influence=0.35, gain=0.08):
    assert env.cfg.action_mode == 'A'
    v, w = _attraction(env)
    r = env.sense(env.pose).clamp_min(1e-3)                                    # N, R
    dirs = rotate(env.pose[:, None, 2], env.ray_dirs[None])                    # N, R, 2
    push = (gain * (1 / r - 1 / influence)).clamp_min(0)
    v = v - (push[..., None] * dirs).sum(1)
    return _command(env, v, w)


BASELINES = dict(straight=straight, potential=potential)
