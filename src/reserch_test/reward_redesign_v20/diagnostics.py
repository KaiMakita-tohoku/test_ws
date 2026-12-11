"""Separated geometric, physical, and learned-policy diagnostics."""
from collections import Counter
from dataclasses import replace
from pathlib import Path
import hashlib
import json
from time import perf_counter

import numpy as np
import torch

from .experiment_v20 import KAPPA, environment
from .reward_v19 import PhaseEnv
from .reward_v20 import MAIN, VARIANTS, WEIGHTS, Shaping, components
from .state import dump
from .terminal import settlement_from_time
from .training import make_model, model_hash
from .workflow import action_controller, rollout
from .diagnostics_v19 import video as render_v19, normal_actions, cache_certificates


def geometry(config):
    data=[]
    for weight in WEIGHTS:
        for beta in (2.,5.,10.):
            for smooth in (False,True):
                spec=Shaping('geometry',weight,beta,smooth)
                for r in (.05,.10,.15,.20,.30,.50,1.):
                    for label,xy in (('front',(r,0)),('side',(0,r)),('rear',(-r,0))):
                        for width in (config.opening, config.opening*.8):
                            for size_factor in (.8,1.,1.25):
                                dim=np.asarray(config.object_size)*size_factor
                                rates=components(torch.tensor([xy],dtype=torch.float64),torch.tensor([width]),
                                                 dim,config.finger_length,spec)[0].tolist()
                                overlaps=(abs(xy[1])+dim[1]/2>width/2
                                          and abs(xy[1])-dim[1]/2<width/2+config.finger_thickness
                                          and xy[0]+dim[0]/2>0 and xy[0]-dim[0]/2<config.finger_length)
                                data.append(dict(weight=weight,beta=beta,smooth=smooth,distance=r,sector=label,
                                    opening=width,size_factor=size_factor,finger_overlap=bool(overlaps),
                                    rates=rates,total=sum(rates)))
    return data


def checks(config,region,sensors):
    from .diagnostics_v19 import checks as old_checks
    from .reward_v19 import potential_delta
    from .terminal import time_settlement
    old_checks(config,region,sensors)
    for r in (.05,.2,.3,.5,1.):
        val=components(torch.tensor([[r,0],[0,r],[-r,0],[0,0]]),
                 torch.full((4,),config.opening),config.object_size,config.finger_length)
        totals=val.sum(-1)
        assert totals[0]>totals[1]>totals[2]
        assert val.isfinite().all() and totals.max()<=1+1e-6
    for gamma in (.995,.998,.999):
        phi=torch.tensor([.7,.4,.9,0.],dtype=torch.float64)
        result=sum(gamma**k*potential_delta(phi[k],phi[k+1],torch.tensor(k==2),
                   torch.tensor(True),gamma) for k in range(3))
        assert abs(float(result)+.7)<1e-12
        assert abs(time_settlement(.02,gamma,.6,1.5)+.02*(.6+gamma+.5*gamma**2))<1e-12
    for mode in ('angle','velocity'):
        pair=[environment(config,region,sensors,2,'cpu',broad,mode) for broad in (False,True)]
        try:
            for env in pair:
                env._reset_indices([0,1],[20000,20001])
                assert env.observation().shape==(2,147)
            samples=np.random.default_rng(42).uniform(-1,1,(4,2,5)).astype(np.float32)
            for action in samples:
                a,ar,ad,ai=pair[0].step(action)
                b,br,bd,bi=pair[1].step(action)
                np.testing.assert_array_equal(a,b)
                np.testing.assert_array_equal(ad,bd)
                assert [i['reason'] for i in ai]==[i['reason'] for i in bi]
                for env in pair:
                    for ref in env.references:
                        arm=ref.arm
                        tool,*_=arm.fk()
                        assert abs(tool[2]-env.c.height)<1e-8
                        assert np.max(abs(arm.qd))<=env.c.joint_speed+1e-8
                        assert np.max(abs(arm.qdd))<=env.c.joint_acceleration+1e-8
        finally:
            for env in pair:
                env.close()


def trace_step(info, config):
    names=PhaseEnv.reward_names
    legacy=dict(zip(names,info['v19_scores'][1]))
    cost=info['safety_cost']
    return dict(**{key:info[key] for key in ('reason','duration_s','task_phase','grasp_relative_xy',
        'ee_distance_m','base_speed','base_angular_velocity','sensor_grasp','sensor_grasp_ever',
        'ir_break_detected','ir_tip_detected','ir_rear_detected','current_entry','success',
        'ee_xyz','object_sensor_xy','ee_yaw_rad','exploration_state','opening_m','broad_start',
        'broad_finish','broad_integral','step_elapsed','v20_phase_rewards')},legacy=legacy,cost=cost,
        unsafe=bool(cost), fallback=info['reference_diagnostics'].get('reference_fallback',
                       info['reference_diagnostics'].get('continuing_safe_plan',False)),
        projection=info['reference_diagnostics'].get('goal_projection_scale',1.)<.999,
        ee_speed=float(np.linalg.norm(info['action_adapter']['actual_ee'][:2])),
        local_ee=info['action_adapter']['actual_ee'])


def rescore(rows, gamma, gain, scale, mode='broad', kappa=20, deadline=45., start_step=0):
    task=[]; costs=[]; dense=[]; pbrs=[]; components_by_phase=np.zeros(4)
    for j,row in enumerate(rows):
        old=row['legacy']
        basic=sum(v for k,v in old.items() if k not in ('remaining_time_settlement','safety_penalty'))
        if row['reason'] not in ('running','success'):
            basic+=float(settlement_from_time(.02,gamma,row['duration_s'],deadline,start_step+j+1,.1))
        d=scale*sum(row['broad_integral']) if mode=='broad' else old['pre_dense']+old['grasp_dense']
        f=gain*(gamma*row['broad_finish']-row['broad_start']) if mode=='broad' else 0.
        if mode=='broad':
            basic+=d+f-old['pre_dense']-old['grasp_dense']
        task.append(basic)
        costs.append(row['cost']*kappa)
        dense.append(d)
        pbrs.append(f)
        components_by_phase[row['task_phase']]+=basic-row['cost']*kappa
    discounts=gamma**np.arange(len(rows))
    return dict(raw_task=float(sum(task)),discounted_task=float(discounts@task),
        discounted_cost=float(discounts@costs),discounted_training=float(discounts@(np.array(task)-costs)),
        discounted_dense=float(discounts@dense),discounted_pbrs=float(discounts@pbrs),
        mean_dense=float(np.mean(dense)),max_dense=float(max(dense)),
        phase_training_endpoint_bucket=components_by_phase.tolist(),
        five_second_training=float(discounts[:50]@(np.array(task[:50])-costs[:50])))


def analyze_episode(rows, seed, config, start_step=0):
    last=rows[-1]
    scores_out={}
    for gamma in (.995,.998,.999):
        for kappa in (10,20,30):
            key=f'{gamma}/{kappa}'
            args=dict(kappa=kappa,deadline=config.duration,start_step=start_step)
            scores_out[key]={'R20-0':rescore(rows,gamma,0.,1.,'legacy',**args)}
            for candidate in VARIANTS:
                scores_out[key][candidate.form]=rescore(rows,gamma,candidate.potential_gain,candidate.scale,**args)
            for gain in (2.,10.):
                scores_out[key][f'R20-2-k{gain:g}']=rescore(rows,gamma,gain,1.,**args)
    distance=[r['ee_distance_m'] for r in rows]
    dt=np.array([r['step_elapsed'] for r in rows])
    ee=[r['ee_speed'] for r in rows]
    return dict(seed=seed, steps=len(rows), elapsed=float(dt.sum()), reason=last['reason'],
        grasp=last['sensor_grasp_ever'], success=last['success'],
        entry=any(r['current_entry'] for r in rows), ir=any(r['ir_break_detected'] for r in rows),
        near={str(x):min(distance)<=x for x in (.30,.15,.10)}, ee_min=min(distance),
        ee_mean=float(np.average(ee,weights=dt)),
        ee_path=float(np.dot(ee,dt)),base_path=float(np.dot([abs(r['base_speed']) for r in rows],dt)),
        fallback=float(np.mean([r['fallback'] for r in rows])),
        scores=scores_out)


DIAGNOSTICS=('initial_stop','safe_approach','front_approach','side_approach','rear_approach','near_stop',
    'approach_retreat','repeated_approach','orbit','goal_without_grasp','early_collision',
    'late_collision','out_of_bounds')


def collect(config,region,sensors,mode,kind,cap=None):
    seeds=list(range(20000,20020))
    env=environment(config,region,sensors,len(seeds),'cpu',False,mode)
    cache_certificates(env)
    try:
        policy=make_model(env,env.c,42,'cpu',rollout_steps=64,sde_freq=4) if kind=='initial_actor' else None
        env._reset_indices(list(range(env.n)),seeds)
        rng=np.random.default_rng(42)
        histories=[[] for _ in seeds]
        finished=np.zeros(env.n,bool)
        start=perf_counter()
        limit=cap or round(config.duration/config.dt)
        for k in range(limit):
            if policy is not None:
                if k%4==0:
                    policy.policy.reset_noise(env.n)
                action=policy.predict(env.observation().cpu().numpy(),deterministic=False)[0]
            else:
                action=normal_actions(env,kind,k,rng)
                if mode=='angle':
                    normal=2*(env.u-env.lower)/(env.upper-env.lower)-1
                    action[:,2:]=normal.cpu().numpy()+.2*action[:,2:]
                    np.clip(action,-1,1,out=action)
            _,_,ended,infos=env.step(action)
            for i in np.flatnonzero(~finished):
                histories[i].append(trace_step(infos[i],config))
            finished |= ended
            if finished.all():
                break
        return dict(mode=mode,kind=kind,cap=cap,initial=None if policy is None else model_hash(policy),
            wall_s=perf_counter()-start,episodes=[analyze_episode(h,s,env.c) for h,s in zip(histories,seeds)],
            histories=histories)
    finally:
        env.close()


def witness_diagnostics(config,region,sensors,witnesses):
    results={}
    witness=next(w for w in witnesses if w['seed']==90016)
    for label,kind,ratio in (('fast_success','goal',1.),('slow_success','goal',.65),
                             ('hold_stop','stop',1.),('hold_reverse','reverse_goal',1.),
                             ('grasp_then_collision','collision',1.),('entry_no_grasp','pre_entry',1.)):
        env=environment(config,region,sensors,1,'cpu',False,'angle')
        cache_certificates(env)
        try:
            env._reset_indices([0],[witness['seed']])
            driver=action_controller(kind,witness)
            def command(obs,k,worker):
                action=np.asarray(driver(obs,k,worker),float).copy()
                if k>=len(witness['replay_actions']) and ratio!=1:
                    action[0]=action[0]*ratio if config.allow_reverse else (action[0]+1)*ratio-1
                return action
            trace=rollout(env,command,env.c.gamma)
            rows=[trace_step(r,config) for r in trace]
            ir_paid=sum(r['legacy']['ir_first'] for r in rows)
            assert ir_paid<=1+1e-8
            results[label]=dict(episode=analyze_episode(rows,witness['seed'],env.c),rows=rows,ir_paid=ir_paid)
        finally:
            env.close()
    return results


def discount_table():
    rows={}
    for gamma in (.995,.998,.999):
        half=.1*np.log(.5)/np.log(gamma)
        rows[str(gamma)]=dict(penalty_30_at_45=30*gamma**449,half_life_s=float(half),success_at_45=60*gamma**449,
           grasp_at_45=30*gamma**449,dense_upper=.1*(1-gamma**450)/(1-gamma),
           penalty_first=20,penalty_at_45=20*gamma**449,gae_half_s=float(.1*np.log(.5)/np.log(gamma*.95)))
    return rows


def diagnostics(config,region,sensors,witnesses,out):
    out=Path(out)
    dump(out/'geometry.json',geometry(config))
    dump(out/'discount.json',discount_table())
    dump(out/'witness.json',witness_diagnostics(config,region,sensors,witnesses))
    for case in DIAGNOSTICS:
        dump(out/f'physical_{case}.json',collect(config,region,sensors,'velocity',case))


def exploration(config,region,sensors,out,cap=50):
    for mode in ('velocity','angle'):
        dump(Path(out)/f'explore_{mode}.json',collect(config,region,sensors,mode,'initial_actor',cap))


def video(evidence,config,out,label='CPU diagnostic'):
    if 'traces' in evidence:
        return render_v19(evidence,config,out,label)
    from .exploration_v16 import render_movie
    for name,rows in evidence.items():
        rendered=[]
        cumulative=0.
        for r in rows:
            reward=sum(r['legacy'].values())-KAPPA*r['cost']
            cumulative+=reward
            rendered.append(dict(pose=r['exploration_state'][:3],ee_world=r['ee_xyz'],object_world=r['object_sensor_xy'],
                ee_yaw=r['ee_yaw_rad'],reason=f"CPU {name} | phase {r['task_phase']} | IR {int(r['ir_break_detected'])} "
                f"| held {int(r['sensor_grasp'])} | fallback {int(r['fallback'])}\n"
                f"base {r['base_speed']:.2f}, EE {r['ee_speed']:.2f} m/s | d {r['ee_distance_m']:.2f} m | "
                f"r {reward:.2f}, total {cumulative:.1f} | {r['reason']}"))
        render_movie(rendered,config,Path(out)/f'{name}.mp4')


def controller(config,region,sensors,out):
    results={}
    for mode in ('velocity','angle'):
        env=environment(config,region,sensors,64,'cpu',False,mode)
        cache_certificates(env)
        try:
            seeds=list(range(20000,20064))
            env._reset_indices(list(range(env.n)),seeds)
            rng=np.random.default_rng(42)
            action=np.zeros((64,5),np.float32)
            if not config.allow_reverse:
                action[:,0]=-1
            trials=[]
            times=[]
            for k in range(12):
                action[:,2:]=rng.uniform(-.3,.3,(len(action),3))
                if k>=6:
                    action[:,0]=-.45 if not config.allow_reverse else .25
                start=perf_counter()
                _,_,_,infos=env.step(action)
                times.append(perf_counter()-start)
                trials.extend([trace_step(i,config) for i in infos])
            results[mode]=dict(steps=12,parallel=64,transitions_per_s=64*12/sum(times),
                mean_step_s=float(np.mean(times)),p95_step_s=float(np.quantile(times,.95)),
                fallback=float(np.mean([r['fallback'] for r in trials])),
                projection=float(np.mean([r['projection'] for r in trials])),
                ee_rms=float(np.sqrt(np.mean([r['ee_speed']**2 for r in trials]))))
        finally:
            env.close()
    dump(Path(out)/'controller.json',results)


def branch_diagnostics(config,region,sensors,witnesses,out):
    """Fork deterministic live lanes at an identical checkpoint in a replayed prefix."""
    from .velocity import encode_plan
    witness=next(w for w in witnesses if w['seed']==90016)
    actions=witness['replay_actions']
    shared=max(0,len(actions)-7)
    labels=('stop','entry','side','rear','retreat_reapproach','stochastic','collision')
    env=environment(config,region,sensors,len(labels),'cpu',False,'angle')
    cache_certificates(env)
    try:
        env._reset_indices(list(range(env.n)),[witness['seed']]*env.n)
        for action in actions[:shared]:
            _,_,done,_=env.step(np.tile(action,(env.n,1)))
            if done.any():
                raise AssertionError('Witness prefix ended before branching')
        excluded=('action_elapsed',)
        tensor_fields={key:value.detach().cpu().numpy() for key,value in vars(env).items()
            if key not in excluded and isinstance(value,torch.Tensor) and value.ndim and value.shape[0]==env.n}
        flags={k:v.detach().cpu().numpy() for k,v in env.flags.items()}
        checks=[]
        for lane,ref in enumerate(env.references):
            digest=hashlib.sha256()
            for name,array in sorted({**tensor_fields,**flags}.items()):
                digest.update(name.encode())
                digest.update(np.asarray(array[lane]).tobytes())
            arm=ref.arm
            plan=encode_plan(arm.plan)
            native_rng=getattr(ref,'_np_random',None)
            extra=dict(plan=plan, elapsed=arm.elapsed, target=arm.target, accepted=arm.accepted_target,
                previous_request=arm.last_requested, rng=None if native_rng is None else native_rng.bit_generator.state)
            digest.update(json.dumps(extra,sort_keys=True,default=lambda value:value.tolist()).encode())
            checks.append(digest.hexdigest())
        assert len(set(checks))==1,'Branch state hash mismatch'
        trails=[[] for _ in labels]
        finished=np.zeros(env.n,bool)
        rng=np.random.default_rng(42)
        for t in range(shared,round(config.duration/config.dt)):
            pose=env.pose.cpu().numpy()
            target=np.tile(np.asarray(env.reward_cfg.goal),(env.n,1))
            target[1]=[pose[1,0],-.85] if pose[1,1]>-.75 and abs(pose[1,0]-.15)<.85 else target[1]
            target[2]=pose[2,:2]+[0.,1.]
            target[3]=pose[3,:2]+[-1.,0.]
            target[4]=pose[4,:2]+([-1.,-.5] if t-shared<14 else [1.,.5])
            target[6]=config.table_pose[:2]
            delta=target-pose[:,:2]
            yaw=np.arctan2(delta[:,1],delta[:,0])-pose[:,2]
            yaw=np.arctan2(np.sin(yaw),np.cos(yaw))
            drive=np.where(abs(yaw)<.38,.55,0.)
            action=np.column_stack((drive/config.max_speed,np.clip(yaw*2/config.max_yaw_rate,-1,1),
                                   (2*(env.u-env.lower)/(env.upper-env.lower)-1).cpu().numpy()))
            if not config.allow_reverse:
                action[:,0]=2*action[:,0]-1
            action[0,0]=0 if config.allow_reverse else -1
            action[0,1]=0
            action[5]=rng.uniform(-1,1,5)
            if t<len(actions):
                action[1]=actions[t]
                action[6]=actions[t]
            _,_,ended,infos=env.step(action)
            for i in np.flatnonzero(~finished):
                trails[i].append(trace_step(infos[i],config))
            finished|=ended
            if finished.all():
                break
        report=dict(prefix_steps=shared,seed=witness['seed'],mode='angle',hashes=dict(zip(labels,checks)),
                    tensor_fields=sorted(tensor_fields),scope='live replicated deterministic lanes; no checkpoint serialization',
                    branch={label:dict(episode=analyze_episode(rows,witness['seed'],env.c,start_step=shared),
                        rows=rows) for label,rows in zip(labels,trails)})
        dump(Path(out)/'branches.json',report)
        return report
    finally:
        env.close()


def sensitivity(config,region,sensors,out):
    from .action_space import jacobian
    cases={}
    for mode in ('velocity','angle'):
        env=environment(config,region,sensors,8,'cpu',False,mode)
        cache_certificates(env)
        try:
            env._reset_indices(list(range(8)),[20000]*8)
            hold=2*(env.u-env.lower)/(env.upper-env.lower)-1
            zero=np.zeros((8,5),np.float32)
            if mode=='angle':
                zero[:,2:]=hold.cpu().numpy()
            if not config.allow_reverse:
                zero[:,0]=-1.
            action=zero.copy()
            for i in range(3):
                action[2*i,2+i]+=.06
                action[2*i+1,2+i]-=.06
            j=jacobian(env.geometry,env.q)[0].cpu().numpy()
            states=[]
            for _ in range(5):
                _,_,_,infos=env.step(action)
                actual=np.asarray([row['action_adapter']['actual_ee'] for row in infos])
                matrix=np.column_stack([(actual[2*i]-actual[2*i+1])/.12 for i in range(3)])
                sigma=np.linalg.svd(matrix,compute_uv=False)
                states.append(dict(matrix=matrix.tolist(),singular_values=sigma.tolist(),
                                   rank=int(np.sum(sigma>1e-3))))
            cases[mode]=dict(sensitivity=states,initial_jacobian=j[0].tolist())
        finally:
            env.close()
    dump(Path(out)/'sensitivity.json',cases)


def matched_motion(config,region,sensors,out):
    """Compare representations using the same low-amplitude FK-generated motion."""
    from .velocity import TWIST_SCALE
    receipt={}
    for mode in ('velocity','angle'):
        env=environment(config,region,sensors,4,'cpu',False,mode)
        cache_certificates(env)
        try:
            env._reset_indices(list(range(4)),[20000]*4)
            u0=env.u.cpu().numpy().copy()
            last_tool,last_yaw,_=env.geometry.fk(env.q)
            last_tool=last_tool.cpu().numpy()
            last_yaw=last_yaw.cpu().numpy()
            traces=[]
            for k in range(30):
                t=(k+1)*config.dt
                q=u0+.055*np.stack((np.sin(2*t),np.sin(3*t),np.sin(t)))[None]
                full=np.array([env.references[i].arm.kin.full(q[i]) for i in range(env.n)])
                tool,yaw,_=env.geometry.fk(env.geometry.tensor(full))
                tool,yaw=tool.cpu().numpy(),yaw.cpu().numpy()
                yaw_delta=np.arctan2(np.sin(yaw-last_yaw),np.cos(yaw-last_yaw))
                target=np.column_stack(((tool[:,:2]-last_tool[:,:2])/config.dt,yaw_delta/config.dt))
                last_tool,last_yaw=tool,yaw
                action=np.zeros((4,5),np.float32)
                if not config.allow_reverse:
                    action[:,0]=-1.
                action[2:,0]=-.55 if not config.allow_reverse else .225
                if mode=='angle':
                    translated=2*(q-env.lower.cpu().numpy())/(env.upper-env.lower).cpu().numpy()-1
                else:
                    translated=target/np.asarray(TWIST_SCALE)
                assert np.max(abs(translated))<=1
                action[:,2:]=translated
                _,_,done,info=env.step(action)
                for lane,row in enumerate(info):
                    arm=env.references[lane].arm
                    arm.fk()
                    assert max(abs(arm.qd))<=config.joint_speed+1e-8
                    assert max(abs(arm.qdd))<=config.joint_acceleration+1e-8
                    traces.append(dict(moving=lane>=2,done=bool(done[lane]),target=target[lane].tolist(),
                        actual=row['action_adapter']['actual_ee'],fallback=bool(
                            row['reference_diagnostics'].get('reference_fallback',
                                row['reference_diagnostics'].get('continuing_safe_plan',False)))))
                assert not done.any()
            metrics={}
            for moving in (False,True):
                subset=[r for r in traces if r['moving']==moving]
                errors=np.asarray([np.subtract(r['target'],r['actual']) for r in subset])
                metrics[str(moving)]=dict(planar_rmse=float(np.sqrt(np.mean(np.sum(errors[:,:2]**2,axis=1)))),
                    yaw_rmse=float(np.sqrt(np.mean(errors[:,2]**2))),
                    fallback=float(np.mean([r['fallback'] for r in subset])))
            receipt[mode]=dict(metrics=metrics,traces=traces)
        finally:
            env.close()
    dump(Path(out)/'matched_motion.json',receipt)
