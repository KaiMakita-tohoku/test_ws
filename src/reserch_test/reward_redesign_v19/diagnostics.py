"""Paired physical rollouts and explicit phase/reward checks."""
from pathlib import Path

import numpy as np
import torch

from .experiment_v19 import environment
from .reward_v19 import FORMS, phase_next, potential_delta, scores, first_safe_event
from .state import dump
from .workflow import action_controller, rollout


def checks(config,region,sensors):
    p=torch.tensor([0,1,1,0,2])
    d=torch.tensor([.14,.18,.201,.5,1.])
    np.testing.assert_array_equal(phase_next(p,d,torch.tensor([0,0,0,1,0]).bool(),
                                  torch.tensor([0,0,0,0,1]).bool()),[1,1,0,2,3])
    a=torch.tensor([.7])
    b=torch.tensor([.3])
    zero=torch.tensor([False])
    one=~zero
    assert torch.allclose(potential_delta(a,b,zero,one,.995),.995*b-a)
    assert torch.allclose(potential_delta(a,b,one,one,.995),-a)
    assert torch.allclose(potential_delta(a,b,zero,zero,.995)+potential_delta(b,a,zero,one,.995),(.995-1)*a)
    v=scores(torch.tensor([[.04,0.],[.04,.05],[-.05,0.]]),
             torch.full((3,),config.opening),config.object_size,config.finger_length)
    assert v[0]>v[1] and v[0]>v[2] and v.isfinite().all()
    from .terminal import time_settlement
    known=-.02*(.6+.995+.995**2*.5)
    assert abs(time_settlement(.02,.995,.6,1.5)-known)<1e-12
    assert first_safe_event(one,zero,zero,one).all()
    assert not first_safe_event(one,one,zero,one).any()
    assert not first_safe_event(one,zero,one,one).any()
    env=environment(config,region,sensors,2,'cpu')
    try:
        env._reset_indices([0,1],[20000,20001])
        assert env.observation_space.shape==(147,) and not env.task_phase.any()
        assert not env.ir_paid.any() and not env.grasp_paid.any()
        obs,reward,done,info=env.step(np.zeros((2,5),np.float32))
        assert obs.shape==(2,147) and np.isfinite(obs).all()
        assert all(i['v19_scores'][1][env.reward_names.index('carry_dense')]==0 for i in info)
        env.task_phase[:]=2
        env.flags['held'][0]=True
        env.flags['held'][1]=False
        rates,_=env._rates()
        assert not rates[:,:2].any() and rates[0,2]>0 and rates[1,2]==0
        yes=torch.ones(2,dtype=torch.bool)
        no=~yes
        assert (env._check_termination(no,yes,no,no,yes)==2).all()
        env._reset_indices([0,1],[20000,20001])
        env.pose[:,:2]=env.goal
        neutral=np.zeros((2,5),np.float32)
        if not env.c.allow_reverse:
            neutral[:,0]=-1
        _,_,_,rows=env.step(neutral)
        assert all(not r['success'] and r['reward_components']['goal']==0 and not r['sensor_grasp'] for r in rows)

    finally:
        env.close()


def verify_pair(config,region,sensors):
    from .off_policy_v17 import make_env
    old=make_env(config,region,sensors,2,'cpu',False,'qp_observed')
    variants=[environment(config,region,sensors,2,'cpu',name) for name in ('legacy','R19-1')]
    try:
        for env in [old,*variants]:
            env._reset_indices([0,1],[20000,20001])
        rng=np.random.default_rng(123)
        for _ in range(8):
            action=rng.uniform(-.6,.6,(2,5)).astype(np.float32)
            left,reward,ended,infos=old.step(action)
            for env in variants:
                right,ret,done,rows=env.step(action)
                np.testing.assert_array_equal(left,right[:,:141])
                np.testing.assert_array_equal(ended,done)
                assert [r['reason'] for r in rows]==[r['reason'] for r in infos]
                if env.form=='legacy':
                    np.testing.assert_allclose(reward,ret,atol=1e-7,rtol=0)
        return dict(steps=8,lanes=2,legacy_reward_matches=True,observations_141_match=True,
                    terminals_match=True)
    finally:
        for env in [old,*variants]:
            env.close()

def exploration_update(config,region,sensors,out):
    from .experiment_v19 import Diagnostics
    from .training import make_model, model_hash
    receipt={}
    for form in ('legacy','R19-1'):
        env=environment(config,region,sensors,20,'cpu',form,True,True)
        try:
            model=make_model(env,env.c,42,'cpu',rollout_steps=32,sde_freq=4)
            initial=model_hash(model)
            callback=Diagnostics()
            model.learn(640,callback=callback)
            receipt[form]=dict(initial=initial,**callback.receipt())
        finally:
            env.close()
    assert receipt['legacy']['initial']==receipt['R19-1']['initial']
    dump(Path(out)/'exploration_advantage.json',receipt)


def normal_actions(env,kind,k,rng):
    action=np.zeros((env.n,5),np.float32)
    if kind=='initial_stop':
        action[:,0]=0 if env.c.allow_reverse else -1
        return action
    if kind=='random_exploration':
        return rng.uniform(-1,1,action.shape).astype(np.float32)
    pose=env.pose.cpu().numpy()
    delta=env.known.cpu().numpy()-pose[:,:2]
    heading=np.arctan2(delta[:,1],delta[:,0])-pose[:,2]
    dist=np.linalg.norm(delta,axis=-1)
    if kind=='goal_without_grasp':
        delta=np.array(env.reward_cfg.goal)-pose[:,:2]
        heading=np.arctan2(delta[:,1],delta[:,0])-pose[:,2]
    elif kind=='out_of_bounds':
        heading=-pose[:,2]
    elif kind=='orbit':
        heading+=np.pi/2
    elif kind=='side_approach':
        heading+=.5
    elif kind=='rear_approach':
        heading-=.65
    if not env.c.allow_reverse:
        if kind=='approach_retreat' and k>=15:
            heading+=np.pi
        if kind=='repeated_approach' and (k//25)%2:
            heading+=np.pi
    heading=np.arctan2(np.sin(heading),np.cos(heading))
    action[:,1]=np.clip(heading*1.7/env.c.max_yaw_rate,-1,1)
    speed={'slow_approach':.24,'fast_approach':.78,'early_collision':1.,'late_collision':.88}.get(kind,.52)
    moving=(abs(heading)<.35)
    if kind in ('safe_approach','slow_approach','fast_approach','near_stop','front_approach','side_approach','rear_approach'):
        moving &= dist>.83
    if kind=='late_collision' and k<100:
        moving[:]=False
    action[:,0]=speed*moving
    if kind in ('safe_approach','near_stop','front_approach','slow_approach','fast_approach'):
        q=env.relative_cache.cpu().numpy()
        action[:,2]=np.clip(q[:,0]*1.2,-.45,.45)
        action[:,3]=np.clip(q[:,1]*1.2,-.45,.45)
        if kind=='near_stop':
            action[np.linalg.norm(q,axis=1)<.35]=0
        elif kind=='front_approach':
            action[:,4]=np.clip(q[:,1]*1.8,-.4,.4)
    if not env.c.allow_reverse:
        action[:,0]=2*np.maximum(action[:,0],0)-1
    return action


def summaries(rows,names,seed):
    packet=np.asarray([row['v19_scores'] for row in rows])
    gamma=.995**np.arange(len(rows))
    report={}
    for i,name in enumerate(FORMS):
        series=packet[:,i].sum(-1)
        value=float(series@gamma)
        report[name]=dict(raw=float(series.sum()),discounted=value,
             five_second=float(series[:50]@gamma[:50]),
             components=dict(zip(names,packet[:,i].sum(0).tolist())),
             phase_rewards=np.sum([r['phase_rewards'] for r in rows],axis=0)[:,i].tolist(),
             with_penalty={str(k):value-k*float(np.asarray([r['safety_cost'] for r in rows])@gamma)
                           for k in (5,10,20)})
    last=rows[-1]
    return dict(seed=seed,end=last['reason'],duration=last['duration_s'],
        reward=report,phase_seconds=np.sum([r['phase_seconds'] for r in rows],axis=0).tolist(),
        ee_min=min(r['ee_distance_m'] for r in rows),safe_cost=sum(r['safety_cost'] for r in rows),
        goal=last['success'],grasp=last['sensor_grasp_ever'],ir=any(r['ir_break_detected'] for r in rows),
        entry=any(r['current_entry'] for r in rows))


KINDS=('initial_stop','safe_approach','fast_approach','slow_approach','near_stop',
       'side_approach','rear_approach','front_approach','approach_retreat','repeated_approach','orbit',
       'goal_without_grasp','early_collision','late_collision','out_of_bounds','random_exploration')


def cache_certificates(env):
    for reference in env.references:
        arm=reference.arm
        certify=arm.certify
        cache={}
        def evaluate(plan,certify=certify,cache=cache):
            key=(plan.duration,plan.coeff.tobytes())
            if key not in cache:
                if len(cache)>=512:
                    cache.clear()
                cache[key]=certify(plan)
            return cache[key]
        arm.certify=evaluate


def diagnostics(config,region,sensors,witnesses,out,kinds=KINDS,include_witness=True):
    out=Path(out)
    results={}
    traces={}
    seeds=list(range(20000,20020))
    for kind in kinds:
        env=environment(config,region,sensors,len(seeds),'cpu')
        cache_certificates(env)
        try:
            env._reset_indices(list(range(env.n)),seeds)
            rng=np.random.default_rng(42)
            model=None
            if kind=='random_exploration':
                from .training import make_model
                model=make_model(env,env.c,42,'cpu',rollout_steps=64,sde_freq=4)
                env._reset_indices(list(range(env.n)),seeds)
            histories=[[] for _ in seeds]
            finished=np.zeros(env.n,bool)
            for k in range(round(config.duration/config.dt)):
                if model is None:
                    action=normal_actions(env,kind,k,rng)
                else:
                    if k%4==0:
                        model.policy.reset_noise(env.n)
                    action=model.predict(env.observation().cpu().numpy(),deterministic=False)[0]
                _,reward,done,infos=env.step(action)
                for i in np.flatnonzero(~finished):
                    row={key:infos[i][key] for key in (
                        'v19_scores','phase_rewards','phase_seconds','reason','duration_s','success',
                        'sensor_grasp_ever','ir_break_detected','current_entry','ee_distance_m','safety_cost',
                        'exploration_state','ee_xyz','object_sensor_xy','ee_yaw_rad','task_phase',
                        'sensor_grasp','base_speed','base_angular_velocity','action_adapter','reward_components')}
                    histories[i].append(row)
                finished|=done
                if finished.all():
                    break
            results[kind]=[summaries(rows,env.reward_names,seed) for seed,rows in zip(seeds,histories)]
            if kind in ('random_exploration','safe_approach'):
                traces[kind]=min(histories,key=lambda seq:min(row['ee_distance_m'] for row in seq))
        finally:
            env.close()
    if include_witness:
        for name,mode in (('transport_success','goal'),('grasp_then_stop','stop'),
            ('grasp_then_reverse','reverse_goal'),('grasp_then_collision','collision'),
            ('entry_without_grasp','pre_entry')):
            results[name]=[]
            for witness in witnesses:
                env=environment(config,region,sensors,1,'cpu')
                # Recorded actions were encoded as joint targets in the old
                # diagnostic controller. Use that interpretation for replay only.
                env.velocity_mode='angle'
                cache_certificates(env)
                try:
                    seed=witness['seed']
                    env._reset_indices([0],[seed])
                    rows=rollout(env,action_controller(mode,witness),env.c.gamma)
                    results[name].append(summaries(rows,env.reward_names,seed))
                    if name=='transport_success' and (name not in traces or rows[-1]['success']):
                        traces[name]=rows
                finally:
                    env.close()
    receipt=dict(trajectories=results,traces=traces)
    dump(out/'reward_diagnostics.json',receipt)
    return receipt


def video(evidence,config,out,label='CPU diagnostic'):
    from .exploration_v16 import render_movie
    for name,rows in evidence['traces'].items():
        trace=[]
        cumulative=0.
        for r in rows:
            reward=r['reward'] if label=='Trained policy' else sum(r['v19_scores'][1])
            cumulative+=reward
            trace.append(dict(pose=r['exploration_state'][:3],ee_world=r['ee_xyz'],object_world=r['object_sensor_xy'],
                ee_yaw=r['ee_yaw_rad'],reason=
                f"{label} | phase {r['task_phase']} | IR {int(r['ir_break_detected'])} | "
                f"held {int(r['sensor_grasp'])} | base {r['base_speed']:.2f} m/s\n"
                f"EE distance {r['ee_distance_m']:.2f} m | reward {reward:.2f} | total {cumulative:.2f} | "
                f"cost {r['safety_cost']:.0f} | {r['reason']}"))
        render_movie(trace,config,Path(out)/f'{name}.mp4' if label=='Trained policy' else Path(out)/f'diagnostic_{name}.mp4')
