"""Matched v7 reward conditions."""
from .transport import Reward
from .progress_v11 import LABELS,CANDIDATES
from .grasp_progress import MODES as V9_MODES,V10_MODES

MODES=('R6a','R7a','R7b','R7c','R7d')


V8_MODES=('R7c','R8a','R8b','R8c')

def settings(label, distance=.12, weight=5.):
    if label in LABELS:
        from dataclasses import replace
        metric=CANDIDATES[LABELS.index(label)][0]
        gamma,reward=settings(f'R10_{metric}_record_positive')
        return gamma,replace(reward,study_v11=label)
    if label in V10_MODES:
        _,metric,rule=label.split('_',2)
        from dataclasses import replace
        gamma,reward=settings('R9a' if metric=='grasp' else 'R8c',.07,2.)
        return gamma,replace(reward,progress_rule=rule)
    if label.startswith('R9'):
        if label not in V9_MODES:
            raise ValueError(f'Unknown v9 mode: {label}')
        gate,margin=label.split('_')[1:] if '_' in label else ('none','07')
        return .995,Reward(variant='R4a',stall_cost=0.,motion_only=True,clearance_scale=0.,
                           entry_distance=.07,entry_weight=2.,linear_base=0.,
                           grasp_metric=label.startswith(('R9a','R9c')),
                           progress_gate=gate,gate_distance=int(margin)/100.)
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
