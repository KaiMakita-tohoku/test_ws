"""Matched trajectory scoring at physics-substep resolution."""
from dataclasses import replace
import numpy as np
from .diagnostic_trajectories import BEHAVIORS as OLD_BEHAVIORS,collect
from .design import settings
from .grasp_progress import V10_MODES,V10_REFERENCE

MODES=(*V10_MODES,V10_REFERENCE)
from .transport import TransportEnv
from .workflow import action_controller,rollout

BEHAVIORS=OLD_BEHAVIORS+('ee_only',)


def summarize(behavior,seed,trace,dt):
    audit=np.asarray([row['progress_audit'] for row in trace])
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
    end=trace[-1]
    return dict(behavior=behavior,seed=int(seed),reason=end['reason'],seconds=end['duration_s'],
                truth_goal=end['truth_goal'],truth_pickup=end['pickup_success'],
                recovery_totals=recovery.sum(0).tolist(), min_grasp_distance_m=min(r['grasp_distance_m'] for r in trace),returns=modes,
                baseline_components={k:float(v@discounts) for k,v in parts.items()},
                trace=[dict(t=r['duration_s'],xy=r['grasp_relative_xy'],
                            clearance=r['lidar_clearance_m'],ee_distance=r['ee_distance_m'],
                            grasp_distance=r['grasp_distance_m'],
                            approach=r['progress_audit'],recovery=r['recovery_audit'],other=float(other[i]))
                       for i,r in enumerate(trace)]
                if behavior in ('reach','direct_fast','goal','hold_stop','near_stop','avoid','retreat_reapproach','yaw_reapproach','cycle','random') else None)


def validate(config,region,sensors,witnesses,*,behaviors=BEHAVIORS,progress=None):
    config=replace(config,gamma=.995)
    rows=[]
    for behavior in behaviors:
        rows.extend(summarize(behavior,seed,trace,config.dt) for seed,trace in
                    collect(config,region,sensors,'cpu',behavior,list(range(20000,20020)),450))
        if progress:
            progress(rows)
        print('v10 CPU trajectory:',behavior,flush=True)
    for w in witnesses:
        for behavior in ('goal','slow_goal','hold_stop') if w['seed']==90016 else ('goal',):
            env=TransportEnv(config,1,'cpu',region,settings('R8c',.07,2.)[1],sensors,
                             auto_reset=False,evaluation=True,capture_trace=True)
            try:
                env._reset_indices([0],[w['seed']])
                driver=action_controller('stop' if behavior=='hold_stop' else 'goal',w)
                def action(obs,k,environment):
                    command=np.array(driver(obs,k,environment),copy=True)
                    if behavior=='slow_goal' and k>=len(w['replay_actions']):
                        command[...,0]=(command[...,0]+1)*.5-1 if not config.allow_reverse else command[...,0]*.5
                    return command
                rows.append(summarize(behavior,w['seed'],rollout(env,action,.995),config.dt))
            finally:
                env.close()
    if progress:
        progress(rows)
    return rows
