"""Reward of g2 (ee_geometry_rl/reward.py, nothing changed); V2 besides: - field * cost(P) for motions that were run, did NOT grasp and that the field can judge. A physical grasp never pays for a low prediction (the field misses a third of the good grasps)."""
import torch

from ee_geometry_rl.reward import reward as g2

from .field import cost


def reward(j, plan, geo, field=0., said=None):
    """said: (probability, trusted)."""
    r, part = g2(j, plan, geo)
    if not field:
        return r, part
    p, ok = said
    part = part | dict(field=torch.where(ok & plan['fine'] & ~j['held_after'].bool(), -field * cost(p), 0.))
    return r + part['field'], part
