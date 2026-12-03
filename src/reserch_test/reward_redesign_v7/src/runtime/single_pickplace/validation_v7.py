"""Common normal-A trajectories and independent reward rescoring."""
from dataclasses import replace
import numpy as np

from .design import MODES, settings
from .exploration import high_speed_controller
from .transport import TransportEnv
from .workflow import action_controller, rollout

EXTRA_BEHAVIORS=('direct_fast','direct_slow','direct_late','cycle')
BEHAVIORS=('stop','reach','low_ee','high_ee','object','fast','late_collision','avoid','high_tangent','away','random')+EXTRA_BEHAVIORS+('low_tangent','near_stop','safe_turn','spin_collision','spin','near_spin')


def collect(config,region,sensors,device,behavior,seeds,limit):
    env=TransportEnv(config,len(seeds),device,region,settings('R7c')[1],sensors,
                     auto_reset=False,evaluation=True,capture_trace=True)
    try:
        env._reset_indices(list(range(len(seeds))),seeds)
        traces=[[] for _ in seeds]
        done=np.zeros(len(seeds),dtype=bool)
        rng=np.random.default_rng(42)
        for step in range(limit):
            mode=('avoid' if step<100 else 'fast') if behavior=='late_collision' else behavior
            if mode=='near_stop':
                mode='reach' if step<50 else 'stop'
            if mode=='safe_turn':
                mode='reach' if step<50 else 'turn'
            if mode=='near_spin':
                mode='reach' if step<50 else 'spin_collision'
            if mode=='spin':
                commands=high_speed_controller(env,'stop',rng)
                commands[:,1]=.7
            elif mode in EXTRA_BEHAVIORS and not (mode=='direct_late' and step<100):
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
                    'sensor_grasp_ever','pickup_success','truth_goal','clearance_audit','base_angular_velocity','v7_legacy_stall')})
            done|=final
            if done.all():
                break
        return list(zip(seeds,traces))
    finally:
        env.close()


def summarize_trajectory(behavior,seed,trace,dt):
    end=trace[-1]
    numeric=np.asarray([[row['duration_s'],row['base_speed'],row['base_angular_velocity'],
                        row['lidar_clearance_m'],*row['clearance_audit']] for row in trace])
    parts={key:np.asarray([row['reward_components'][key] for row in trace])
           for key in end['reward_components']}
    discounts=.995**np.arange(len(trace))
    common=sum(v for k,v in parts.items() if not k.startswith('clearance'))
    static,linear,angular,new_linear,new_angular=numeric[:,4:].T
    original=static+linear+angular
    updated=new_linear+new_angular
    # The exact v6 stall cost is accumulated in the environment audit.
    stall=np.asarray([row['v7_legacy_stall'] for row in trace])
    first=dict()
    for name,values in zip(MODES,(common+original+stall,common,common+.25*original,
                                 common+updated,common+updated-parts['time'])):
        if name=='R7d' and end['reason']=='success':
            values[-1]+=20*max(0,1-end['duration_s']/45)
        first[name]=dict(discounted=float(discounts@values),undiscounted=float(values.sum()),
                         prefix={str(t):float(discounts[:round(t/dt)]@values[:round(t/dt)])
                                 for t in (.5,1.,2.,5.)})
    stationary=(abs(numeric[:,1])<.01)&(abs(numeric[:,2])<.01)
    return dict(behavior=behavior,seed=seed,reason=end['reason'],seconds=end['duration_s'],
                sensor_grasp=end['sensor_grasp_ever'],truth_pickup=end['pickup_success'],truth_goal=end['truth_goal'],
                returns=first,mean_speed=float(np.mean(abs(numeric[:,1]))),
                stationary_discounted_costs=(discounts[stationary]@numeric[stationary,4:]).tolist(),
                discounted_audit=(discounts@numeric[:,4:]).tolist(),
                replay_r7c_error=float(np.max(abs(common+updated-sum(parts.values())))),
                clearance_trace=numeric.tolist() if behavior in ('reach','near_stop','high_tangent','low_tangent','safe_turn','spin_collision','near_spin') else None)


def validate(config,region,sensors,witnesses,device='cpu',*,limit=450,behaviors=BEHAVIORS,progress=None):
    config=replace(config,gamma=.995)
    seeds=list(range(20000,20020))
    rows=[]
    for behavior in behaviors:
        rows.extend(summarize_trajectory(behavior,*record,config.dt)
                    for record in collect(config,region,sensors,device,behavior,seeds,limit))
        if progress is not None:
            progress(rows)
        print('v7 CPU trajectory:',behavior,flush=True)
    if witnesses and limit>=450:
        for witness in witnesses:
            for behavior in ('hold_stop','goal','slow_goal') if witness['seed']==90016 else ('goal',):
                env=TransportEnv(config,1,device,region,settings('R7c')[1],sensors,
                                 auto_reset=False,evaluation=True,capture_trace=True)
                try:
                    env._reset_indices([0],[witness['seed']])
                    controller=action_controller('stop' if behavior=='hold_stop' else 'goal',witness)
                    def action(obs,k,environment):
                        commands=np.array(controller(obs,k,environment),copy=True)
                        if behavior=='slow_goal' and k>=len(witness['replay_actions']):
                            commands[...,0]=(commands[...,0]+1)*.5-1 if not config.allow_reverse else commands[...,0]*.5
                        return commands
                    trace=rollout(env,action,config.gamma,cap=limit)
                    rows.append(summarize_trajectory(behavior,witness['seed'],trace,config.dt))
                finally:
                    env.close()
    if progress is not None:
        progress(rows)
    return rows
