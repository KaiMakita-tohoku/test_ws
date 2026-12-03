"""Matched trajectory scoring at physics-substep resolution."""
from dataclasses import replace
import numpy as np
from .diagnostic_trajectories import BEHAVIORS as OLD_BEHAVIORS,collect
from .design import settings
from .progress_v11 import LABELS as MODES
from .transport import TransportEnv
from .workflow import action_controller,rollout

BEHAVIORS=OLD_BEHAVIORS+('ee_only','branch_continue','branch_stop','branch_short','branch_leave','branch_avoid','branch_bounds')


def summarize(behavior,seed,trace,dt):
    audit=np.asarray([row['v11_audit'] for row in trace])
    recovery=np.asarray([row['recovery_audit'] for row in trace])
    parts={k:np.asarray([r['reward_components'][k] for r in trace]) for k in trace[0]['reward_components']}
    other=sum(v for k,v in parts.items() if k not in ('ee','velocity'))
    discounts=.995**np.arange(len(trace))
    modes={}
    for i,name in enumerate(MODES):
        approach=audit[:,i]
        values=other+approach
        modes[name]=dict(full=float(discounts@values),raw=float(values.sum()),
            prefix={str(t):float(discounts[:round(t/dt)]@values[:round(t/dt)]) for t in (.5,1.,2.,5.)},
            approach_positive=float(approach.clip(0).sum()),approach_negative=float(approach.clip(max=0).sum()),
            positive_step_fraction=float(np.mean(approach>1e-8)))
    import hashlib,json
    prefix=[(r['ee_distance_m'],r['grasp_distance_m'],r['lidar_clearance_m'],r['recovery_audit'],r['reward_components'])
            for r in trace[:40]]
    prefix_hash=hashlib.sha256(json.dumps(prefix,sort_keys=True).encode()).hexdigest()
    end=trace[-1]
    return dict(prefix_hash=prefix_hash,behavior=behavior,seed=int(seed),reason=end['reason'],seconds=end['duration_s'],
                truth_goal=end['truth_goal'],truth_pickup=end['pickup_success'],
                recovery_totals=recovery.sum(0).tolist(), min_grasp_distance_m=min(r['grasp_distance_m'] for r in trace),returns=modes,
                baseline_components={k:float(v@discounts) for k,v in parts.items()},
                trace=[dict(t=r['duration_s'],xy=r['grasp_relative_xy'],
                            clearance=r['lidar_clearance_m'],pose=r.get('exploration_state',[])[:3],
                            ee_yaw=r.get('ee_yaw_rad'),reason=r['reason'],
                            obstacle_entry=r['reward_components']['obstacle_entry'],
                            terminal=r['reward_components']['terminal'],ee_distance=r['ee_distance_m'],
                            grasp_distance=r['grasp_distance_m'],
                            approach=r['v11_audit'],recovery=r['recovery_audit'],other=float(other[i]))
                       for i,r in enumerate(trace)]
                if behavior in ('reach','direct_fast','goal','hold_stop','near_stop','avoid','retreat_reapproach','yaw_reapproach','cycle','random','branch_continue','branch_stop','branch_short','branch_leave','branch_avoid','branch_bounds') else None)


def add_record_signed_controls(row):
    """Extend the linear negative-weight sweep to the legacy weight 6."""
    returns=row['returns']
    for metric in ('ee','grasp'):
        positive=returns[f'R11_{metric}_control_0_0']
        half=returns[f'R11_{metric}_a_3_0']
        def linear(x,y):
            return 2*y-x
        control={k:linear(positive[k],half[k]) for k in ('full','raw')}
        control['prefix']={t:linear(positive['prefix'][t],half['prefix'][t]) for t in positive['prefix']}
        if row.get('trace'):
            j,k=MODES.index(f'R11_{metric}_control_0_0'),MODES.index(f'R11_{metric}_a_3_0')
            paid=np.array([linear(r['approach'][j],r['approach'][k]) for r in row['trace']])
            control.update(approach_positive=float(paid.clip(0).sum()),
                           approach_negative=float(paid.clip(max=0).sum()),
                           positive_step_fraction=float(np.mean(paid>1e-8)))
        else:
            control.update(approach_positive=None,approach_negative=None,positive_step_fraction=None)
        returns[f'R11_{metric}_record_signed_0_0']=control
    return row


def validate(config,region,sensors,witnesses,*,behaviors=BEHAVIORS,progress=None):
    config=replace(config,gamma=.995)
    rows=[]
    for behavior in behaviors:
        rows.extend(add_record_signed_controls(summarize(behavior,seed,trace,config.dt)) for seed,trace in
                    collect(config,region,sensors,'cpu',behavior,list(range(20000,20020)),450))
        if progress:
            progress(rows)
        print('v11 CPU trajectory:',behavior,flush=True)
    for w in witnesses:
        for behavior in ('goal','slow_goal','hold_stop','stop_before_pickup') if w['seed']==90016 else ('goal',):
            env=TransportEnv(config,1,'cpu',region,settings('R8c',.07,2.)[1],sensors,
                             auto_reset=False,evaluation=True,capture_trace=True)
            try:
                env._reset_indices([0],[w['seed']])
                source=dict(w,replay_actions=w['replay_actions'][:-6]) if behavior=='stop_before_pickup' else w
                driver=action_controller('stop' if behavior in ('hold_stop','stop_before_pickup') else 'goal',source)
                def action(obs,k,environment):
                    command=np.array(driver(obs,k,environment),copy=True)
                    if behavior=='slow_goal' and k>=len(w['replay_actions']):
                        command[...,0]=(command[...,0]+1)*.5-1 if not config.allow_reverse else command[...,0]*.5
                    return command
                rows.append(add_record_signed_controls(summarize(behavior,w['seed'],rollout(env,action,.995),config.dt)))
            finally:
                env.close()
    if progress:
        progress(rows)
    return rows
