"""Independent geometry diagnostics and matched normal-A rollout scoring."""
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .distance import DistanceMetric
from .exploration import high_speed_controller
from .factorial import condition
from .rl.planar_grasp.fingers import audit
from .state import dump
from .transport import TransportEnv
from .workflow import action_controller, rollout

MODES = ('D0','D1','D2')


def sample_metrics(config):
    traces = {
        'front': ((.12,0),0,(0,0),0),
        'side': ((0,.12),0,(0,0),0),
        'rear': ((-.12,0),0,(0,0),0),
        'finger': ((.12,.047),0,(0,.047),0),
        'yaw': ((.12,0),np.pi/4,(0,0),0),
    }
    metrics={mode:DistanceMetric(config,mode) for mode in MODES}
    data={}
    for name,(start,yaw,end,new_yaw) in traces.items():
        legal, interference=audit(config,start,yaw,end,new_yaw,config.opening,False)
        points=torch.tensor(np.linspace(start,end,61))
        data[name]=dict(positions=points.tolist(),normal_entry=legal,interference=interference,
                        distance={mode:metric(points).tolist() for mode,metric in metrics.items()})
    return data


def geometry_checks(config,sensors,output):
    cases=sample_metrics(config)
    points=torch.tensor([[.03, .012],[.04,.018],[.06,.016],[.02,.022]],dtype=torch.float64)
    apertures=[config.opening*fraction for fraction in (1.,.9,.8,.6)]
    widths={}
    for mode in MODES:
        widths[mode]=[]
        for width in apertures:
            m=DistanceMetric(config,mode,opening=width)
            widths[mode].append(dict(opening_m=width,available=m.available,distance_m=m(points).tolist()))
    grid=DistanceMetric(config,'D2')
    narrow_grid=DistanceMetric(config,'D2',resolution=.00125)
    large=replace(config,object_size=tuple(s*1.4 for s in config.object_size))
    batch=torch.tensor(np.random.default_rng(41).uniform(-2,2,(64,2)))
    latency={}
    for mode in MODES:
        metric=DistanceMetric(config,mode)
        started=perf_counter()
        for _ in range(500):
            metric(batch)
        latency[mode]=(perf_counter()-started)*1e6/500
        assert torch.isfinite(DistanceMetric(large,mode)(batch)).all()
    gate=grid.tip+grid.radius
    gate_delta={k:float((m(torch.tensor([[gate-1e-7,0.],[gate+1e-7,0.]],dtype=batch.dtype)).diff()).abs())
                for k,m in ((k,DistanceMetric(config,k)) for k in MODES)}
    assert gate_delta['D1']<1e-5
    assert cases['front']['normal_entry'] and cases['side']['interference'] and cases['rear']['interference']
    assert cases['rear']['distance']['D2'][0] > cases['front']['distance']['D2'][0]
    assert cases['side']['distance']['D2'][30] > cases['front']['distance']['D2'][30]
    assert not DistanceMetric(large,'D2').available
    cycling={}
    for mode in MODES:
        metric=DistanceMetric(config,mode)
        track=torch.tensor([[.18,0.],[.08,0.],[.18,0.],[.08,0.],[.18,0.]])
        distances=metric(track)
        best=distances.cummin(0).values
        gains=(best[:-1]-distances[1:]).clamp_min(0)
        assert not gains[2:].any()
        cycling[mode]=dict(distance=distances.tolist(),record_gain=gains.tolist())
    probe=torch.tensor(np.random.default_rng(9).uniform(-.25,.25,(300,2)))
    # Compare field approximations away from the forbidden region.
    mask=(probe.abs()>.10).any(-1)
    data=dict(cases=cases, aperture_probe_positions_m=points.tolist(),aperture=widths,
              gate_discontinuity_probe_m=gate_delta, metric_cpu_us_per_64=latency,
              d2_resolution_delta_m=(grid(probe[mask])-narrow_grid(probe[mask])).abs().mean().item(),
              oversized_fallback_finite=True, recurring_cycle=cycling)
    dump(Path(output)/'reward_validation.json',data)
    return data


def score_trace(trace,gamma,dt):
    values=np.asarray([sum(row['reward_components'].values()) for row in trace])
    powers=gamma**np.arange(len(trace))
    return dict(raw=float(values.sum()),discounted=float(powers@values),reason=trace[-1]['reason'],
                min_ee_m=min(row['ee_distance_m'] for row in trace),
                minimum_grasp_m=min(row['grasp_distance_m'] for row in trace),
                entry=any(row['current_entry'] for row in trace),
                distance_record_reward=sum(row['distance_record_reward'] for row in trace),
                distance_deviation_reward=sum(row['distance_deviation_reward'] for row in trace),
                components={key:float(sum(r['reward_components'][key] for r in trace)) for key in trace[0]['reward_components']},
                prefix={str(t):float(powers[:round(t/dt)]@values[:round(t/dt)]) for t in (.5,1.,2.,5.)})


def matched_probes(config,region,sensors,output,witnesses=(),seeds=(20000,20001),limit=50,behaviors=None,filename="matched_probes.json"):
    """Identical actions in separate environments, including native reward substeps."""
    gamma,reward,_=condition('V12-D')
    config=replace(config,gamma=gamma)
    rows=[]
    scripted=('stop','ee_only','reach','high_ee','high_tangent','away','direct_fast','direct_late','cycle','retreat')
    jobs=[(seed,behavior,None) for behavior in (scripted if behaviors is None else behaviors) for seed in seeds]
    jobs += [(int(w['seed']),name,w) for w in witnesses for name in ('goal','hold_stop')]
    for seed,behavior,witness in jobs:
        actions=[]
        entry=dict(seed=seed,behavior=behavior,witness=witness is not None)
        for mode in MODES:
            env=TransportEnv(config,1,'cpu',region,reward,sensors,auto_reset=False,evaluation=True,
                             capture_trace=True,distance_mode=mode)
            try:
                env._reset_indices([0],[seed])
                rng=np.random.default_rng(42)
                def controller(obs,step,environment):
                    if mode!='D0':
                        return actions[step]
                    if witness is not None:
                        action=action_controller('goal' if behavior=='goal' else 'stop',witness)(obs,step,environment)
                    else:
                        policy_mode=behavior
                        if behavior=='direct_fast':
                            policy_mode='fast'
                        if behavior=='direct_late':
                            policy_mode='stop' if step<20 else 'fast'
                        if behavior=='retreat':
                            policy_mode='away' if 19<=step<31 else 'reach'
                        action=high_speed_controller(environment,policy_mode,rng)[0]
                    actions.append(np.asarray(action).copy())
                    return action
                trace=rollout(env,controller,gamma,cap=limit if witness is None else None)
                entry[mode]=score_trace(trace,gamma,config.dt)
                if mode=='D0':
                    states=np.array([r['exploration_state'] for r in trace])
                    entry['steps']=len(trace)
                else:
                    assert np.array_equal(states,np.array([r['exploration_state'] for r in trace]))
            finally:
                env.close()
        rows.append(entry)
        dump(Path(output)/filename,rows)
    return rows


def near_episode_metrics(trace):
    """Use threshold crossings and distinguish episode-level contact outcomes."""
    crossings=[]
    inside=False
    associated=False
    for index,row in enumerate(trace):
        close=row['ee_distance_m']<=.10
        if close and not inside:
            x,y=row['grasp_relative_xy']
            direction='front' if x>=abs(y) else 'rear' if x<=-abs(y) else 'side'
            crossings.append(dict(step=index,direction=direction,speed=row['base_speed']))
            associated=True
        inside=close
    nearest=min(range(len(trace)),key=lambda j:trace[j]['ee_distance_m'])
    return dict(crossings=crossings,entered_after_near=any(
        r['current_entry'] for r in trace[crossings[0]['step']:] ) if associated else False,
        penetration_after_near=any(r['finger_penetration'] for r in trace[crossings[0]['step']:]) if associated else False,
        departure_m=trace[-1]['ee_distance_m']-trace[nearest]['ee_distance_m'])
