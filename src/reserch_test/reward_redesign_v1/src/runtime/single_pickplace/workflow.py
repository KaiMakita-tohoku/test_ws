"""Evaluation, replay witnesses, and optional fresh PPO comparison."""
from dataclasses import asdict, replace
from pathlib import Path
import time
import hashlib
import json

import numpy as np
import torch

from .env import DEFAULT_PHASES
from .sensors import Sensors
from .state import dump, restore, numeric
from .training import train, summarize
from .transport import TransportEnv, Reward


def validation_fingerprint(config,region):
    data=dict(config=asdict(config),region=numeric(np.asarray(region)))
    return hashlib.sha256(json.dumps(numeric(data),sort_keys=True).encode()).hexdigest()


def estimator_metrics(report):
    n=report['sensor_confusion']
    def ratio(a,b):
        return a/b if b else None
    return dict(trace_steps=n,accuracy=ratio(n['tp']+n['tn'],sum(n.values())),
       false_positive_rate=ratio(n['fp'],n['fp']+n['tn']),miss_rate=ratio(n['fn'],n['fn']+n['tp']),
       false_success_episodes=report['false_success_episodes'],
       dual_confirmed_goal_trajectories=report['confirmed_success_trajectories'],
       sample_unit='Control steps of correlated validation trajectories')

def setup_env(c,n,device,region,reward,sensors,**kwargs):
    return TransportEnv(c,n,device,region,reward,sensors,**kwargs)


def rollout(env, actions, gamma, cap=None):
    observation=env.observation().cpu().numpy()
    trace=[]
    while cap is None or len(trace)<cap:
        try:
            action=actions(observation,len(trace),env)
        except StopIteration:
            break
        observation,reward,done,infos=env.step(np.asarray(action).reshape(1,5))
        row={k:v for k,v in infos[0].items() if k!='terminal_observation'}
        row.update(reward=float(reward[0]),base_pose=env.pose[0].cpu().tolist())
        trace.append(row)
        if done[0]:
            break
    g=0.
    for row in reversed(trace):
        g=row['reward']+gamma*g
        row['discounted_return_to_go']=g
    return trace


def check_goal(env):
    sample=[]
    for distance in (0.,env.reward_cfg.radius):
        for direction in np.arange(32)*2*np.pi/32:
            for yaw in np.arange(32)*2*np.pi/32:
                x,y=env.reward_cfg.goal
                sample.append([x+distance*np.cos(direction),y+distance*np.sin(direction),yaw])
    poses=env.geometry.tensor(sample)
    vel=torch.zeros_like(poses[:,:2])
    h=vel[:,0]
    hits=env.geometry.collision(poses,vel,h).any()
    xmin,xmax,ymin,ymax=env.c.workspace
    x,y=env.reward_cfg.goal;r=env.reward_cfg.radius
    feasible=xmin<x-r<x+r<xmax and ymin<y-r<y+r<ymax
    if hits or not feasible:
        raise ValueError('Goal disk lacks chassis clearance or crosses workspace')
    return len(sample)


def action_controller(mode,witness=None):
    replay=[] if witness is None else witness['replay_actions']
    if mode in ('pre_entry','wrong_heading'):
        replay=replay[:-3]
    def control(obs,k,env):
        if k<len(replay):
            return replay[k]
        turn=0.
        drive=0.
        if mode in ('goal','approach','reverse_goal','oscillate','side','collision'):
            pose=env.pose[0].cpu().numpy()
            if mode in ('goal','approach'):
                # Leave the source table to the south before steering to the goal.
                target=(pose[0],-.85) if pose[1]>-.75 and abs(pose[0]-.15)<.85 else env.reward_cfg.goal
                if mode=='approach' and np.linalg.norm(np.asarray(env.reward_cfg.goal)-pose[:2])<.6:
                    target=pose[:2]
            elif mode in ('reverse_goal','oscillate'):
                target=(-1.6,-1.4) if mode=='reverse_goal' or (k//12)%2 else env.reward_cfg.goal
            else:
                target=env.c.table_pose[:2] if mode=='collision' else (-.2,-.6)
            delta=np.asarray(target)-pose[:2]
            if np.linalg.norm(delta)>.06:
                heading=np.arctan2(delta[1],delta[0])-pose[2]
                heading=np.arctan2(np.sin(heading),np.cos(heading))
                turn=np.clip(heading*2/env.c.max_yaw_rate,-1,1)
                drive=.55 if abs(heading)<.38 else 0.
        command=2*drive/env.c.max_speed-1 if not env.c.allow_reverse else drive/env.c.max_speed
        if mode=='drop' and env.flags['held'][0] and not env._validation_drop:
            env.carrying[0]=False
            env.object_xy[0]=env.geometry.tensor((4.,2.))
            env._validation_drop=True
        arm=2*(env.u[0]-env.lower)/(env.upper-env.lower)-1
        if mode=='wrong_heading':
            arm[0]=-.7
        return [command,turn,*arm.cpu().tolist()]
    return control


def validate(config,region,witnesses,device='cpu',reward=None,sensors=None,extended=True):
    sensors=sensors or Sensors()
    reward=reward or Reward()
    tests={}
    confusion=dict(tp=0,tn=0,fp=0,fn=0)
    cases=[('stop','stop',None),('collision','collision',None)]
    if extended:
        cases.append(('side_pass','side',None))
        for witness in witnesses:
            label=witness['origin']
            cases.append((label+'/goal','goal',witness))
        if witnesses:
            w=next((row for row in witnesses if row['seed']==90016),witnesses[0])
            cases.extend((name,mode,w) for name,mode in [('hold_stop','stop'),('hold_approach','approach'),
                         ('hold_reverse','reverse_goal'),('hold_oscillate','oscillate'),('forced_drop','drop'),
                         ('pre_entry_attempt','pre_entry'),('wrong_heading_attempt','wrong_heading')])
    for label,mode,witness in cases:
        print(f'[reward validation] {reward.variant}: {label}',flush=True)
        env=setup_env(config,1,device,region,reward,sensors,auto_reset=False,evaluation=True)
        env._validation_drop=False
        try:
            env._reset_indices([0],[int(witness['seed']) if witness else 20000])
            if label=='stop':
                goal_samples=check_goal(env)
            if witness is not None:
                # Replay-prefix restoration is for reward validation only.
                restore(env.references[0],witness)
                env.sync_from_reference([0]);env._read_arms()
                env.previous_ee[0]=env.state()[3][0]
                env._sense(torch.ones_like(env.flags['ir']),torch.zeros_like(env.time),reset=True)
                env.previous_phi[0]=env._potential()[0]
                env.previous_distance[0]=env.relative_cache[0].norm()
            initial_phi=env.previous_phi[0].cpu().tolist()
            trace=rollout(env,action_controller(mode,witness),config.gamma)
            for row in trace:
                key={ (True,True):'tp',(False,False):'tn',(True,False):'fp',(False,True):'fn'}[row['sensor_grasp'],row['truth_held']]
                confusion[key]+=1
                if abs(sum(row['reward_components'].values())-row['reward'])>1e-4:
                    raise AssertionError('Reward component accounting failed')
            end=trace[-1]
            discounted={key:sum(config.gamma**i*row['reward_components'][key] for i,row in enumerate(trace))
                        for key in env.reward_names}
            if end['reason']!='running':
                for i,key in enumerate(env.reward_names[:6]):
                    if reward.variant=='R0' and key=='ee':
                        continue
                    if not np.isclose(discounted[key],-initial_phi[i],atol=1e-5):
                        raise AssertionError('Terminal PBRS telescoping failed')
            tests[label]=dict(trace=trace,steps=len(trace),end=end['reason'],truth_goal=end['truth_goal'],
                sensor_grasp=end['sensor_grasp_ever'],undiscounted=sum(row['reward'] for row in trace),
                discounted=trace[0]['discounted_return_to_go'],discounted_components=discounted,
                initial_potential=initial_phi)
        finally:
            env.close()
    both=[r for r in tests.values() if r['end']=='success' and r['truth_goal']]
    safe_returns=[tests[k]['discounted'] for k in ('stop','collision')]
    return dict(reward=asdict(reward),sensors=asdict(sensors),goal_clearance_samples=goal_samples,
                environment_sha256=validation_fingerprint(config,region),
                false_success_episodes=sum(r['end']=='success' and not r['truth_goal'] for r in tests.values()),
                sensor_confusion=confusion,confirmed_success_trajectories=len(both),
                success_better_than_stop_collision=bool(both) and tests['collision']['end']=='body_collision' and all(r['discounted']>max(safe_returns) for r in both),
                cases=tests)


def evaluate(model,config,region,reward,sensors,seeds,device):
    episodes=[]
    for seed in seeds:
        env=setup_env(config,1,device,region,reward,sensors,auto_reset=False,evaluation=True)
        try:
            env._reset_indices([0],[int(seed)])
            trace=rollout(env,lambda obs,*_:model.predict(obs,deterministic=True)[0],config.gamma)
            row=dict(trace[-1],evaluation_seed=seed,
                stopped_seconds=sum(abs(a['base_speed'])<.01 for a in trace)*config.dt,
                minimum_ee_m=min(a['ee_distance_m'] for a in trace),
                camera_detected_ever=any(a['camera_detected'] for a in trace),
                ir_detected_ever=any(a['ir_break_detected'] for a in trace),
                projection_step_fraction=float(np.mean([a['reference_diagnostics'].get('goal_projection_scale',1.)<.999 for a in trace])),
                discounted_components={key:sum(config.gamma**i*a['reward_components'][key] for i,a in enumerate(trace))
                                       for key in env.reward_names})
            episodes.append(row)
        finally:
            env.close()
    metrics=summarize(episodes)
    metrics['sensor_success_rate']=metrics['placement_success_rate']
    metrics['truth_success_rate']=float(np.mean([e['truth_goal'] for e in episodes]))
    metrics['truth_pickup_rate']=float(np.mean([e['pickup_success'] for e in episodes]))
    successes=[e['duration_s'] for e in episodes if e['success']]
    metrics['success_duration_mean_s']=float(np.mean(successes)) if successes else None
    metrics['false_success_count']=sum(e['success'] and not e['truth_goal'] for e in episodes)
    count=sum(e['sensor_grasp_ever'] for e in episodes)
    metrics['success_given_grasp']=sum(e['success'] for e in episodes)/count if count else None
    for key in ('stopped_seconds','minimum_ee_m','camera_detected_ever','ir_detected_ever',
                'ever_normal_entry','region_reached','projection_step_fraction','duration_s'):
        metrics[key+'_mean']=float(np.mean([e[key] for e in episodes]))
    return dict(metrics=metrics,episodes=episodes)


def fit(config,region,reward,sensors,path,device,*,seed=42,rollouts=32,_steps=64,smoke=False):
    config=replace(config,seed=seed,learning_rate=1e-4,n_epochs=3,release_at_delivery=False)
    path=Path(path)
    phase=replace(DEFAULT_PHASES[0],name='transport',pickup_only=False,min_steps=0,
                  max_steps=rollouts*64*_steps,advance_rule='steps')
    def factory(c,n,dev,phase,bank,**options):
        options['collect']=False
        return setup_env(c,n,dev,region,reward,sensors,**options)
    def assess(model,c,bank,seeds,dev,**options):
        result=evaluate(model,c,region,reward,sensors,seeds,dev)
        return dict(original_start=result,pickup_probe=result)
    dump(path.with_name(path.name+'_task.json'),dict(reward=asdict(reward),sensors=asdict(sensors),rng_seed=seed,
         transitions=rollouts*64*_steps,environment_sha256=validation_fingerprint(config,region),observation_dimension=42+sensors.lidar_beams,action_dimension=5))
    return train(config,[],[],[phase],path,seed=seed,device=device,rollout_steps=_steps,eval_updates=8,
                 selection_seeds=[20000,20001] if smoke else list(range(20000,20020)),
                 evaluation_mode='integration_smoke' if smoke else 'curriculum',environment_factory=factory,
                 evaluation_factory=assess)
