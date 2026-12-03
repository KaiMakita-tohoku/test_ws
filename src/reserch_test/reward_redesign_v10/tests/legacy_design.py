"""Matched v6 experiment settings and fixed-trajectory rescoring."""
import numpy as np

from single_pickplace.transport import Reward

GAMMAS=(.99,.995,.999)
MODES=('R4a','R6a','R6b','R6c')
PROGRESS=('base','ee','orientation','insertion','velocity','transport')
FAILURES=('body_collision','finger_penetration','out_of_bounds','holding_failure')


def settings(label):
    if label not in MODES:
        raise ValueError(f'Unknown reward condition: {label}')
    gamma=.99 if label=='R4a' else .995
    options=dict(cancel_rate=.5) if label in ('R6b','R6c') else {}
    if label=='R6c':
        options.update(time=0.,success_time_weight=20.)
    return gamma,Reward(variant='R4a',**options)


def rescore(trace,gamma,*,rate=0.,mode='discounted',cap=25.,timeout=False,
            success_time=0.,grasp_time=0.,remove_time=False,pbrs_initial=None):
    """Replay control-step rewards as logged. Positive substep mass is preferred."""
    total=[]
    ledger=0.
    previous=None if pbrs_initial is None else np.asarray(pbrs_initial,dtype=float)
    reason=trace[-1]['reason']
    for i,row in enumerate(trace):
        parts=row['reward_components']
        gained=row.get('positive_progress_components')
        ledger=min(cap,ledger/(gamma if mode=='discounted' else 1)+sum(
            gained.values() if gained is not None else (max(parts.get(k,0.),0.) for k in PROGRESS)))
        value=sum(parts.values())-(parts.get('time',0.) if remove_time else 0.)
        if previous is not None:
            current=np.asarray(row['v6_pbrs_state'],float)
            if i==len(trace)-1 and reason!='running':
                current=np.zeros_like(current)
            value+=sum(gamma*current-previous)-sum(parts.get(k,0.) for k in PROGRESS)
            previous=current
        fraction=max(0.,1-row['duration_s']/45.)
        value+=grasp_time*fraction*int(parts.get('grasp',0.)>0.)
        if i==len(trace)-1:
            if reason=='success':
                value+=success_time*fraction
            if reason in FAILURES or (timeout and reason=='timeout'):
                value-=rate*ledger
        total.append(value)
    rtg=np.zeros(len(total))
    acc=0.
    for i in reversed(range(len(total))):
        acc=total[i]+gamma*acc
        rtg[i]=acc
    return dict(discounted=float(rtg[0]),undiscounted=float(sum(total)),terminal_ledger=ledger,rtg=rtg.tolist())
