"""Common normal-A trajectories and independent reward rescoring."""
from itertools import product
import numpy as np

from .design import GAMMAS, rescore
from .exploration import high_speed_controller
from .transport import Reward, TransportEnv
from .workflow import action_controller, rollout

EXTRA_BEHAVIORS=('direct_fast','direct_slow','direct_late','cycle')
BEHAVIORS=('stop','reach','low_ee','high_ee','object','fast','late_collision','avoid','high_tangent','away','random')+EXTRA_BEHAVIORS


def collect(config,region,sensors,device,behavior,seeds,limit):
    env=TransportEnv(config,len(seeds),device,region,Reward(variant='R4a'),sensors,
                     auto_reset=False,evaluation=True,capture_trace=True)
    try:
        env._reset_indices(list(range(len(seeds))),seeds)
        initial=env.previous_phi[:,:5].cpu().tolist()
        traces=[[] for _ in seeds]
        done=np.zeros(len(seeds),dtype=bool)
        rng=np.random.default_rng(42)
        for step in range(limit):
            mode=('avoid' if step<100 else 'fast') if behavior=='late_collision' else behavior
            if mode in EXTRA_BEHAVIORS and not (mode=='direct_late' and step<100):
                pose=env.pose.cpu().numpy()
                delta=np.asarray(config.object_xy)-pose[:,:2]
                angle=np.arctan2(delta[:,1],delta[:,0])-pose[:,2]
                if mode=='cycle' and (step//15)%2:
                    angle+=np.pi
                angle=np.arctan2(np.sin(angle),np.cos(angle))
                commands=high_speed_controller(env,'stop',rng)
                speed=.25 if mode=='direct_slow' else .8
                velocity=np.where(abs(angle)<.25,speed*config.max_speed,0.)
                commands[:,0]=velocity/config.max_speed if config.allow_reverse else 2*velocity/config.max_speed-1
                commands[:,1]=np.clip(1.7*angle,-1,1)
            else:
                commands=high_speed_controller(env,'avoid' if mode=='direct_late' else mode,rng)
            _,_,final,infos=env.step(commands)
            for lane in np.flatnonzero(~done):
                row=infos[lane]
                traces[lane].append({key:row[key] for key in (
                    'reason','duration_s','reward_components','positive_progress_components','v6_pbrs_state',
                    'base_speed','ee_distance_m','lidar_clearance_m','idle_seconds',
                    'sensor_grasp_ever','pickup_success','truth_goal')})
            done|=final
            if done.all():
                break
        return [(seed,phi,trace) for seed,phi,trace in zip(seeds,initial,traces)]
    finally:
        env.close()


def summarize_trajectory(behavior,seed,initial,trace,dt):
    end=trace[-1]
    result=dict(behavior=behavior,seed=seed,reason=end['reason'],seconds=end['duration_s'],
                sensor_grasp=end.get('sensor_grasp_ever'),truth_pickup=end.get('pickup_success'),
                truth_goal=end.get('truth_goal'),
                mean_speed=float(np.mean([abs(row['base_speed']) for row in trace])),
                progress={k:sum(row['positive_progress_components'][k] for row in trace)
                          for k in end['positive_progress_components']},
                discounted_parts={k:sum(.995**i*row['reward_components'][k] for i,row in enumerate(trace))
                                  for k in end['reward_components']},returns={})
    specs=[('base',{}),('pbrs',dict(pbrs_initial=initial))]
    for mode,rate in product(('raw','discounted'),(.25,.5,1.)):
        specs.append((f'{mode}_{rate}',dict(rate=rate,mode=mode)))
    specs.append(('discounted_0.5_with_timeout',dict(rate=.5,timeout=True)))
    for weight in (10.,20.,40.):
        specs.append((f'time_{weight:g}',dict(rate=.5,remove_time=True,success_time=weight)))
        specs.append((f'grasp_time_{weight:g}',dict(rate=.5,remove_time=True,success_time=20.,grasp_time=weight)))
    for gamma in GAMMAS:
        result['returns'][str(gamma)]={}
        for name,options in specs:
            entry=rescore(trace,gamma,**options)
            entry.pop('rtg')
            result['returns'][str(gamma)][name]=entry
        result['returns'][str(gamma)]['prefix']={
            str(t):rescore(trace[:round(t/dt)],gamma)['discounted'] for t in (.5,1.,2.,5.)}
    return result


def validate(config,region,sensors,witnesses,device='cpu',*,limit=450,behaviors=BEHAVIORS,progress=None):
    seeds=list(range(20000,20020))
    rows=[]
    for behavior in behaviors:
        rows.extend(summarize_trajectory(behavior,*record,config.dt)
                    for record in collect(config,region,sensors,device,behavior,seeds,limit))
        if progress is not None:
            progress(rows)
        print('v6 CPU trajectory:',behavior,flush=True)
    if witnesses and limit>=450:
        witness=next(row for row in witnesses if row['seed']==90016)
        for behavior in ('hold_stop','goal','slow_goal'):
            env=TransportEnv(config,1,device,region,Reward(variant='R4a'),sensors,
                             auto_reset=False,evaluation=True,capture_trace=True)
            try:
                env._reset_indices([0],[witness['seed']])
                initial=env.previous_phi[0,:5].cpu().tolist()
                controller=action_controller('stop' if behavior=='hold_stop' else 'goal',witness)
                def action(obs,k,environment):
                    commands=np.array(controller(obs,k,environment),copy=True)
                    if behavior=='slow_goal' and k>=len(witness['replay_actions']):
                        commands[...,0]=(commands[...,0]+1)*.5-1 if not config.allow_reverse else commands[...,0]*.5
                    return commands
                trace=rollout(env,action,config.gamma,cap=limit)
                rows.append(summarize_trajectory(behavior,witness['seed'],initial,trace,config.dt))
            finally:
                env.close()
    if progress is not None:
        progress(rows)
    return rows
