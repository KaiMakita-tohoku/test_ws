"""Common-action counterfactuals and CPU forked-action probes."""
from collections import Counter
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np

from .exploration import high_speed_controller
from .factorial import condition
from .state import dump
from .terminal import FAILURES, MODES, REDUCED, settlement_from_time
from .transport import TransportEnv

SEEDS=tuple(range(20000,20020))


def classify(trace):
    last=trace[-1]
    reason=last['reason']
    if reason not in ('running','timeout'):
        if reason=='success':
            return 'transport_success'
        return reason
    if reason=='timeout' and last.get('sensor_grasp_ever'):
        return 'holding_timeout'
    bases=np.array([row['exploration_state'][:2] for row in trace])
    distances=np.array([row['ee_distance_m'] for row in trace])
    moved=np.linalg.norm(np.diff(bases,axis=0),axis=1).sum()
    prior=distances[0]
    if moved<.025:
        return 'arm_only' if prior-distances.min()>.03 else 'stationary'
    heading=np.unwrap([row['exploration_state'][2] for row in trace])
    if moved>.75 and np.ptp(heading)>=1.5*np.pi and np.linalg.norm(bases[-1]-bases[0])<.5*moved:
        return 'orbit_like'
    if distances[-1]-distances.min()>.08:
        return 'departed'
    if prior-distances[-1]>.03:
        return 'approached_without_failure'
    return 'other_motion'


def counterfactual(trace,gamma,dt,deadline):
    scores={}
    original=np.asarray([sum(row['reward_components'].values()) for row in trace])
    final=trace[-1]
    reason=final['reason']
    for mode in MODES:
        values=original.copy()
        terminal_delta=0.
        settlement=0.
        if mode!='V14-A' and (reason in REDUCED or (mode=='V14-D' and reason in FAILURES)):
            terminal_delta=-5.-final['reward_components']['terminal']
        if mode in MODES[2:] and reason in FAILURES:
            settlement=float(settlement_from_time(.02,gamma,final['duration_s'],deadline,len(trace),dt))
        values[-1]+=terminal_delta+settlement
        time_discount=gamma**np.arange(len(values))
        scores[mode]=dict(raw=float(values.sum()),discounted=float(time_discount@values),
            prefix={str(t):float(time_discount[:round(t/dt)]@values[:round(t/dt)]) for t in (.5,1.,2.,5.)},
            settlement=settlement,terminal_delta=terminal_delta)
    return dict(behavior_actual=classify(trace),reason=reason,duration=final['duration_s'],steps=len(trace),
                terminal_observed=reason!='running',minimum_ee=min(r['ee_distance_m'] for r in trace),
                distance_record_reward=sum(r.get('distance_record_reward',0.) for r in trace)
                                       if 'distance_record_reward' in final else None,
                distance_deviation_reward=sum(r.get('distance_deviation_reward',0.) for r in trace)
                                          if 'distance_deviation_reward' in final else None,
                score=scores)


def probes(config,region,sensors,output,*,seeds=SEEDS,limit=50,branches=4,only=None):
    gamma,reward,_=condition('V12-D')
    config=replace(config,gamma=gamma)
    rows=[]
    # Separate batched episodes share the same seed and their first eight approach controls (except the stationary baseline).
    # No simulator snapshot is edited, and matching prefix state/reward hashes are checked.
    families=('stop','branch_stop','ee_only','reach','fast','away','retreat','high_tangent','cycle')+tuple(f'draw_{j}' for j in range(branches))
    prefix={}
    all_seeds=list(map(int,seeds))
    for behavior in families if only is None else only:
        env=TransportEnv(config,len(seeds),'cpu',region,reward,sensors,auto_reset=False,evaluation=True,capture_trace=True)
        try:
            env._reset_indices(list(range(len(seeds))),all_seeds)
            traces=[[] for _ in seeds]
            done=np.zeros(len(seeds),dtype=bool)
            rng=np.random.default_rng(8800+int(behavior[5:])) if behavior.startswith('draw_') else np.random.default_rng(42)
            bias=np.zeros((len(seeds),5))
            for step in range(limit):
                if behavior=='stop':
                    request='stop'
                elif step<8:
                    request='reach'
                else:
                    request='stop' if behavior=='branch_stop' else behavior
                if request=='retreat':
                    request='away' if 20<=step<30 else 'reach'
                if request=='cycle':
                    request='away' if step%20>=10 else 'reach'
                if request.startswith('draw_'):
                    actions=high_speed_controller(env,'reach',rng)
                    if (step-8)%4==0:
                        bias=rng.normal(0.,(.45,.55,.27,.27,.27),actions.shape)
                    actions=np.clip(actions+bias,-1,1)
                elif request in ('slow_reach','bounds','orbit'):
                    main={'slow_reach':'reach','bounds':'away','orbit':'stop'}[request]
                    actions=high_speed_controller(env,main,rng)
                    neutral=0. if config.allow_reverse else -1.
                    if request=='slow_reach':
                        actions[:,0]=neutral+.5*(actions[:,0]-neutral)
                    elif request=='bounds':
                        actions[:,0]=np.where(actions[:,0]>neutral+.001,.80,neutral)
                    else:
                        actions[:,0]=.25 if config.allow_reverse else -.50
                        actions[:,1]=.28
                else:
                    actions=high_speed_controller(env,request,rng)
                _,_,finished,infos=env.step(actions)
                for lane in np.flatnonzero(~done):
                    traces[lane].append(infos[lane])
                done|=finished
                if done.all():
                    break
            for seed,trace in zip(seeds,traces):
                key=hashlib.sha256(json.dumps([(r['exploration_state'],r['reward_components']) for r in trace[:8]],
                                             sort_keys=True).encode()).hexdigest()
                if behavior!='stop':
                    assert prefix.setdefault(seed,key)==key
                rows.append(dict(seed=seed,behavior_intent=behavior,shared_prefix_sha256=key,
                                 **counterfactual(trace,gamma,config.dt,config.duration)))
            dump(Path(output)/'cpu_branches.json',rows)
            print(behavior,dict(Counter(r['reason'] for r in rows[-len(seeds):])),flush=True)
        finally:
            env.close()
    return rows


def evaluation_accounting(episodes):
    timing={}
    for lower,upper in ((0,2),(2,5),(5,15),(15,30),(30,float('inf'))):
        group=[r for r in episodes if lower<=r['duration_s']<upper]
        if group:
            timing[str(lower)]={'episodes':len(group),'reasons':dict(Counter(r['reason'] for r in group)),
                                'mean_discounted_return':float(np.mean([r['discounted_return'] for r in group]))}
    near=[r['near_contact'] for r in episodes]
    counts=Counter(c['direction'] for r in near for c in r['crossings'])
    velocities=[abs(c['speed']) for r in near for c in r['crossings']]
    close=[r for r in near if r['crossings']]
    return dict(terminal_time_buckets=timing,near_event_directions=dict(counts),near_episodes=len(close),
                near_episodes_with_entry=sum(r['entered_after_near'] for r in close),
                near_episodes_with_penetration=sum(r['penetration_after_near'] for r in close),
                near_speed_mean=float(np.mean(velocities)) if velocities else None,
                **{k+'_mean':float(np.mean([r[k] for r in near])) for k in
                   ('terminal_settlement','distance_record_reward','distance_deviation_reward')})
