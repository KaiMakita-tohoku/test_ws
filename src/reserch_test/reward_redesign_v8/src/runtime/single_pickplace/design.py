"""Matched v7 reward conditions."""
from .transport import Reward

MODES=('R6a','R7a','R7b','R7c','R7d')


V8_MODES=('R7c','R8a','R8b','R8c')

def settings(label, distance=.12, weight=5.):
    options={
        'R6a': {},
        'R7a': dict(stall_cost=0.,clearance_scale=0.),
        'R7b': dict(stall_cost=0.,clearance_scale=.25),
        'R7c': dict(stall_cost=0.,motion_only=True),
        'R8a': dict(stall_cost=0.,motion_only=True,linear_base=0.),
        'R8b': dict(stall_cost=0.,motion_only=True,clearance_scale=0.,entry_distance=distance,entry_weight=weight),
        'R8c': dict(stall_cost=0.,motion_only=True,clearance_scale=0.,entry_distance=distance,entry_weight=weight,linear_base=0.),
        'R7d': dict(stall_cost=0.,motion_only=True,time=0.,success_time_weight=20.),
    }
    return .995,Reward(variant='R4a',**options[label])
