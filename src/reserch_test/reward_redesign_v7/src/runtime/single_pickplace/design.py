"""Matched v7 reward conditions."""
from .transport import Reward

MODES=('R6a','R7a','R7b','R7c','R7d')


def settings(label):
    options={
        'R6a': {},
        'R7a': dict(stall_cost=0.,clearance_scale=0.),
        'R7b': dict(stall_cost=0.,clearance_scale=.25),
        'R7c': dict(stall_cost=0.,motion_only=True),
        'R7d': dict(stall_cost=0.,motion_only=True,time=0.,success_time_weight=20.),
    }
    return .995,Reward(variant='R4a',**options[label])
