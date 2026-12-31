"""Reward of g2 (ee_geometry_rl/reward.py, nothing changed); V2 besides: - field * cost(P) for motions that were run, did NOT grasp and that the field can judge. A physical grasp never pays for a low prediction (the field misses a third of the good grasps)."""
import torch

from ee_geometry_rl import config as K
from ee_geometry_rl.reward import reward as g2

from . import leave, shortcut
from .field import cost


def reward(j, plan, geo, field=0., said=None, flow=None, short=None, weight=0.):
    """said: (probability, trusted). flow 'exit' (V4): `flow` looks until the exit is reached (leave.py). short (V5): shortcut.measure with its weight, takes the place of `deep`. Both replace a term, none is added."""
    r, part = g2(j, plan, geo)
    if flow or short is not None:
        assert flow in (None, 'exit')
        if flow:
            part['flow'] = torch.where(plan['fine'], K.W['flow'] * leave.flow(j), 0.).float()
        if short is not None:
            part['deep'] = torch.where(plan['fine'], -weight * shortcut.cost(short), 0.).float()
        r = sum(part.values())
    if not field:
        return r, part
    p, ok = said
    part = part | dict(field=torch.where(ok & plan['fine'] & ~j['held_after'].bool(), -field * cost(p), 0.))
    return r + part['field'], part
