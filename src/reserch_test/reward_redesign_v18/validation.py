"""Paired controller interventions using the same simulator entry points as training."""
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .controller_v18 import features, peak_jerk, rejection
from .off_policy_v17 import make_env, evaluate
from .sac_v17 import SAC
from .state import dump
from .velocity import VelocityPlan


def rig(config,region,sensors,mode,seeds):
    env=make_env(config,region,sensors,len(seeds),'cpu',False,mode)
    env._reset_indices(list(range(len(seeds))),list(seeds))
    return env


def record(info):
    a=info['action_adapter']
    audit=info['reference_diagnostics']
    return dict(t=info['duration_s'],reason=info['reason'],ee=info['ee_xyz'],pose=info['exploration_state'],
                yaw=info['ee_yaw_rad'],obj=info['object_sensor_xy'],ee_distance=info['ee_distance_m'],
                entry=info['current_entry'],ir=info['ir_break_detected'],pickup=info['pickup_success'],
                success=info['success'],speed=info['base_speed'],request=a['requested'],qp=a['predicted'],
                planned=a['planned'],actual=a['actual_ee'],action=a['actor_action'],
                qd=info['joint_velocity_rad_s'],qdd=a['actual_joint_acceleration'],
                fallback=audit.get('reference_fallback',False),projection=audit.get('goal_projection_scale',1.)<.999,
                audit=audit,reference=a['reference_velocity'],cost=info['safety_cost'])


def temporal_metrics(rows,dt):
    command=np.asarray([r['request'] for r in rows])[:,:2]
    actual=np.asarray([r['actual'] for r in rows])[:,:2]
    terminal=command[-1]
    error=np.linalg.norm(actual-command,axis=1)
    normalized=np.linalg.norm(terminal)
    tail=np.flatnonzero(np.linalg.norm(command-terminal,axis=1)>1e-9)
    start=int(tail[-1]+1) if len(tail) else 0
    rise=settle=None
    if normalized>.015 and len(rows)-start>=4:
        progress=actual[start:]@(terminal/normalized)
        thresholds=[np.flatnonzero(progress/normalized>=fraction) for fraction in (.1,.9)]
        if all(len(v) for v in thresholds):
            rise=float((thresholds[1][0]-thresholds[0][0])*dt)
        stable=np.logical_and.accumulate((error[start:]<=.10*normalized)[::-1])[::-1]
        index=np.flatnonzero(stable)
        if len(index):
            settle=float(index[0]*dt)
    lag=None
    if len(command)>=8 and np.std(command,axis=0).max()>.02:
        errors=[np.mean((actual[n:]-command[:len(command)-n])**2) for n in range(6)]
        lag=float(np.argmin(errors)*dt)
    return dict(final_constant_segment_start_s=start*dt,rise_10_to_90_s=rise,
                settle_within_10pct_s=settle,min_shift_mse_lag_s=lag)

def summarize(rows,dt):
    cmd=np.asarray([r['request'] for r in rows])
    ee=np.asarray([r['actual'] for r in rows])
    qp=np.asarray([r['qp'] for r in rows])
    norm,actual=np.linalg.norm(cmd[:,:2],axis=1),np.linalg.norm(ee[:,:2],axis=1)
    active=(norm>.015)&(actual>.005)
    cosine=np.sum(cmd[active,:2]*ee[active,:2],axis=1)/(norm[active]*actual[active])
    streak=max((len(run.split()) for run in ''.join('1 ' if r['fallback'] else '|' for r in rows).split('|')),default=0)
    stage_q=np.array([r['planned'] for r in rows])
    ref_q=np.array([r['reference'] for r in rows])
    actual_q=np.array([np.array(r['qd'])[[0,1,3]] for r in rows])
    return dict(steps=len(rows),temporal=temporal_metrics(rows,dt),planar_rmse=float(np.sqrt(np.mean(np.sum((cmd[:,:2]-ee[:,:2])**2,axis=1)))),
        angular_rmse=float(np.sqrt(np.mean((cmd[:,2]-ee[:,2])**2))),
        ee_rms=float(np.sqrt(np.mean(actual**2))),ee_travel=float(actual.sum()*dt),
        ee_to_request=float(actual.sum()/max(1e-9,norm.sum())),
        qp_planar_rmse=float(np.sqrt(np.mean(np.sum((cmd[:,:2]-qp[:,:2])**2,axis=1)))),
        joint_qp_to_reference_rmse=float(np.sqrt(np.mean((stage_q-ref_q)**2))),
        joint_reference_to_actual_rmse=float(np.sqrt(np.mean((actual_q-ref_q)**2))),
        mean_cosine=float(cosine.mean()) if len(cosine) else None,
        reverse_fraction=float(np.mean(cosine<0)) if len(cosine) else None,
        nonzero_pairs=int(active.sum()),fallback=float(np.mean([r['fallback'] for r in rows])),
        projection=float(np.mean([r['projection'] for r in rows])),fallback_max_seconds=streak*dt,
        rejection_counts=dict(Counter(reason for row in rows for reason in row['audit'].get('projection_rejections',[]))))


def measure(env, commands, count_rejections=False):
    histories=[[] for _ in range(env.n)]
    failed=Counter()
    if count_rejections:
        for reference in env.references:
            arm=reference.arm
            certify=arm.certify
            def audited(plan,arm=arm,certify=certify):
                result=certify(plan)
                if not result[0]:
                    failed.update(rejection(arm,plan))
                return result
            arm.certify=audited
    ended=np.zeros(env.n,bool)
    elapsed=[]
    for action in commands:
        if ended.all():
            break
        start=perf_counter()
        _,_,done,infos=env.step(action)
        elapsed.append(perf_counter()-start)
        for i in np.flatnonzero(~ended):
            row=record(infos[i])
            arm=env.references[i].arm
            plan=arm.plan
            if env.controller_variant and isinstance(plan,VelocityPlan):
                assert peak_jerk(plan.first)<=row['audit']['jerk_limit']+1e-8
                assert peak_jerk(plan.brake)<=row['audit']['jerk_limit']+1e-8
                for first,next_state in zip(plan.first.at(plan.first.duration),plan.brake.at(0.)):
                    np.testing.assert_allclose(first,next_state,atol=2e-9,rtol=0)
            if env.controller_variant and plan is None:
                assert np.max(abs(arm.qd))<1e-8
            q,v,a=arm.q,arm.qd,arm.qdd
            assert np.isfinite(q).all() and np.isfinite(v).all() and np.isfinite(a).all()
            assert np.max(abs(v))<=env.c.joint_speed+1e-8
            assert np.max(abs(a))<=env.c.joint_acceleration+1e-8
            assert np.all(q>=arm.model.lower-1e-9) and np.all(q<=arm.model.upper+1e-9)
            arm.fk()
            histories[i].append(row)
        ended|=done
    return histories,elapsed,dict(failed)


def commands(config):
    t=np.arange(24)*config.dt
    values=np.zeros((len(t),12,5),np.float32)
    values[:,0,2]=.30
    values[:,1,3]=.30
    values[:,2,4]=.30
    values[:,3,2:]=[.33,.20,.36]
    values[:,4,2:4]=[.30,-.30]
    values[:,5,2]=.55*np.sin(t*3)
    values[5:,6,2]=.42
    values[:12,7,3]=.35
    values[12:,7,3]=-.35
    values[:,8,2]=.32*np.cos(t*4)
    values[:,8,3]=.32*np.sin(t*4)
    rng=np.random.default_rng(42)
    values[:,9,2:]=rng.uniform(-1,1,(len(t),3))
    values[:,10,2:]=np.repeat(rng.uniform(-1,1,(6,3)),4,axis=0)
    values[:,11,2:]=values[:,3,2:]
    values[:,11,0]=.28
    values[12:,11,1]=.4
    return values


def tracking(config,region,sensors,out):
    out=Path(out)
    all_results={}
    values=commands(config)
    for mode in ('qp','jerk','projected'):
        env=rig(config,region,sensors,mode,range(20000,20012))
        try:
            rows,timing,rejected=measure(env,values,count_rejections=mode=='qp')
        finally:
            env.close()
        all_results[mode]=dict(profiles=[summarize(r,config.dt) for r in rows],rows=rows,
            witnessed_certificate_rejections=rejected,timing=timing)
    names=['constant_x','constant_y','constant_yaw','combined','diagonal','sinusoid','step','reversal',
           'circular','iid_uniform','hold_uniform','moving_base']
    result=dict(profiles=names,modes=all_results)
    dump(out/'velocity_tracking_validation.json',result)
    dump(out/'controller_validation.json',dict(profiles=names,metrics={k:v['profiles'] for k,v in all_results.items()}))
    feasibility(config,region,sensors,out,result)


def feasibility(config,region,sensors,out,tracking_result=None):
    from scipy.optimize import linprog
    from .action_space import jacobian
    from .controller_v18 import update
    env=rig(config,region,sensors,'jerk',[20000,20001,20002])
    results={}
    try:
        j,dep,valid=jacobian(env.geometry,env.q)
        for i,arm in enumerate(ref.arm for ref in env.references):
            assert valid[i]
            g=np.vstack((np.eye(3)[:2],dep[i].cpu().numpy(),np.eye(3)[2:]))
            design=j[i].cpu().numpy()
            bounds=np.minimum(config.joint_speed,config.joint_acceleration*config.dt)*np.ones(4)
            tests=[]
            for speed in (.05,.15,.38):
                desired=np.array([speed,.0,.0])
                exact=linprog(np.zeros(3),A_ub=np.vstack((g,-g)),b_ub=np.tile(bounds,2),
                              A_eq=design,b_eq=desired,bounds=[(None,None)]*3,method='highs')
                shrink=linprog([0,0,0,-1],A_ub=np.column_stack((np.vstack((g,-g)),np.zeros(8))),
                    b_ub=np.tile(bounds,2),A_eq=np.column_stack((design,-desired)),b_eq=np.zeros(3),
                    bounds=[(None,None)]*3+[(0,1)],method='highs')
                tests.append(dict(target=desired.tolist(),endpoint_linear_exact=bool(exact.success),
                                  endpoint_linear_scale=float(shrink.x[-1]) if shrink.success else None,
                                  acceleration_only_instant_jump=float(np.max(abs(exact.x/config.dt)))
                                    if exact.success else None))
            # Boundary stress, retain the same height-manifold branch.
            reference=arm.reference.q.copy()
            reference[0]=arm.upper[0]-.035
            arm.reset(reference)
            states=[]
            for speed in (.25,.25,.25,.25,-.30,-.30,-.30):
                before=[v.copy() for v in (arm.reference.q,arm.reference.velocity,arm.reference.acceleration)]
                update(arm,np.array([speed,0,0]),True)
                audit=dict(arm.audit)
                if audit['replan_accepted']:
                    np.testing.assert_allclose(arm.plan.at(0.),before,atol=1e-9,rtol=0)
                arm.advance(config.dt)
                tool,_,_=arm.fk()
                assert abs(tool[2]-config.height)<1e-8
                assert arm.reference.q[0]<=arm.upper[0]+1e-10
                states.append(dict(q=arm.reference.q.tolist(),qd=arm.qd.tolist(),qdd=arm.qdd.tolist(),audit=audit))
            for _ in range(30):
                if arm.plan is None:
                    break
                update(arm,np.zeros(3),False)
                arm.advance(config.dt)
            assert arm.plan is None and np.max(abs(arm.qd))<1e-9
            stopped=arm.reference.q.copy()
            update(arm,np.array([np.nan,0.,0.]),True)
            arm.advance(config.dt)
            np.testing.assert_array_equal(stopped,arm.reference.q)
            assert arm.audit['reference_fallback']
            results[str(i)]=dict(linear_endpoint=tests,boundary_path=states,certified_stop=True,
                                  nonfinite_request_rejected=True)
    finally:
        env.close()
    dump(Path(out)/'feasibility_validation.json',dict(data=results,interval_certificate=True,
        independent_jerk='analytic endpoint maxima',global_feasible_set_proven=False,
        endpoint_probe_scope='necessary linear velocity and acceleration constraints only'))


def jerk_sweep(config,region,sensors,out):
    result={}
    for factor in (12.,20.,30.):
        env=rig(config,region,sensors,'jerk',range(20000,20012))
        try:
            env.controller_jerk_factor=factor
            rows,_,_=measure(env,commands(config))
            result[str(factor)]=[summarize(lane,config.dt) for lane in rows]
        finally:
            env.close()
    dump(Path(out)/'jerk_sweep.json',result)


def average_probe(config,region,sensors,out):
    env=rig(config,region,sensors,'jerk_average',range(20000,20012))
    try:
        rows,time,_=measure(env,commands(config))
    finally:
        env.close()
    dump(Path(out)/'average_velocity_probe.json',dict(profiles=[summarize(r,config.dt) for r in rows],
         meaning='next period integrated independent joint rate matched to the velocity IK target',
         wall_seconds=sum(time)))


def markov(config,region,sensors,out):
    from .velocity import update_reference
    env=rig(config,region,sensors,'qp_observed',[20000,20000])
    try:
        arm=env.references[0].arm
        update_reference(arm,np.array([.10,.08,.05]),True)
        assert arm.plan is not None
        before=env.observation().cpu().numpy()
        assert np.array_equal(before[0,:90],before[1,:90]) and not np.array_equal(before[0],before[1])
        original=env._decode_actions
        def forced_rejection(action):
            returned=original(action)
            env.local_solved=[False,False]
            return returned
        env._decode_actions=forced_rejection
        following,reward,done,infos=env.step(np.zeros((2,5),np.float32))
        cuts=[]
        for row in infos:
            adapter=row['action_adapter']
            cuts.append(dict(q=adapter['reference_position'],qd=adapter['reference_velocity'],
                qdd=adapter['reference_acceleration'],ee=adapter['actual_ee'],cost=row['safety_cost']))
        # Sensor-only intervention with equal cached values and equal mechanics.
        # The early camera refresh invalidates a stale synthetic detection.
        env._reset_indices([0,1],[20000,20000])
        env.camera_output[:]=env.camera_output.new_tensor([1.,.12,.03])
        env.camera_clock[:]=env.camera_clock.new_tensor([-.095,0.])
        common=env.observation().cpu().numpy()
        assert np.array_equal(common[0],common[1])
        env.time[:]=.02
        env._sense(torch.ones(2,dtype=torch.bool),env.time.new_full((2,),.02))
        camera=env.camera_output.cpu().numpy()
        assert not np.array_equal(camera[0],camera[1])
        dump(Path(out)/'markov_state_validation.json',dict(legacy_equal=True,extended_distinguishes=True,
            added=len(features(arm)),held_reference_position_delta_rad=float(np.linalg.norm(
                np.array(cuts[0]['q'])-cuts[1]['q'])),forced_solver_rejection=True,
            responses=cuts,rewards=reward.tolist(),done=done.tolist(),
            equal_extended_sensor_intervention=dict(equal=True,synthetic_shared_cache=[1.,.12,.03],
                camera_after_substep=camera.tolist(),timing_difference_s=.095),
            next_observation_difference=float(np.linalg.norm(following[0]-following[1])),
            unobserved=['raw sensor timing and debounce history','simulator contact state']))
    finally:
        env.close()


def sensitivity(config,region,sensors,out):
    result={}
    horizons=(1,2,4,5,10)
    for mode in ('qp','jerk','projected'):
        estimates=[]
        for seed in (20000,20001,20002):
            env=rig(config,region,sensors,mode,[seed]*6)
            try:
                action=np.zeros((6,5),np.float32)
                for i in range(3):
                    action[2*i:2*i+2,2+i]=[.15,-.15]
                traces,_,_=measure(env,[action]*max(horizons))
            finally:
                env.close()
            estimates.append({str(n):dict(matrix=matrix.tolist(),singular=np.linalg.svd(matrix,compute_uv=False).tolist(),
                rank=int(np.linalg.matrix_rank(matrix,tol=1e-3))) for n in horizons
                if all(len(t)>=n for t in traces)
                for matrix in [np.column_stack([(np.mean([r['actual'] for r in traces[2*i][:n]],axis=0)-
                    np.mean([r['actual'] for r in traces[2*i+1][:n]],axis=0))/.30 for i in range(3)])]})
        result[mode]=estimates
    dump(Path(out)/'action_sensitivity_validation.json',result)


def benchmark(config,region,sensors,out):
    result={}
    rng=np.random.default_rng(42)
    commands=rng.uniform(-.55,.55,(8,64,5)).astype(np.float32)
    commands[:,:,:2]=0
    for mode in ('qp','jerk','projected'):
        env=rig(config,region,sensors,mode,range(20000,20064))
        try:
            rows,elapsed,_=measure(env,commands)
        finally:
            env.close()
        times=[r['audit']['planning_seconds'] for lane in rows for r in lane]
        def describe(a):
            return dict(mean=float(np.mean(a)),median=float(np.median(a)),p95=float(np.quantile(a,.95)),max=float(max(a)))
        result[mode]=dict(env_step_s=describe(elapsed),arm_plan_s=describe(times),
                          transitions=sum(map(len,rows)),transitions_per_s=sum(map(len,rows))/sum(elapsed))
    dump(Path(out)/'controller_benchmark.json',result)


def kinematics(config,region,sensors,out):
    from .validation_v16 import kinematics as validate_legacy
    from .controller_v18 import cubic
    out=Path(out)
    validate_legacy(config,region,sensors,out)
    env=rig(config,region,sensors,'jerk',[20000,20001,20002])
    qd_error=qdd_error=0.
    try:
        for ref in env.references:
            arm=ref.arm
            plan=cubic(arm.reference,np.array([1.,-.7,.3]),config.dt)
            for t in (.02,.05,.08):
                h=1e-5
                left=arm.kin.motion(*plan.at(t-h))
                now=arm.kin.motion(*plan.at(t))
                right=arm.kin.motion(*plan.at(t+h))
                qd_error=max(qd_error,float(np.max(abs((right[0]-left[0])/(2*h)-now[1]))))
                qdd_error=max(qdd_error,float(np.max(abs((right[1]-left[1])/(2*h)-now[2]))))
        assert qd_error<1e-7 and qdd_error<1e-7
    finally:
        env.close()
    import json
    path=out/'kinematics_validation.json'
    result=json.loads(path.read_text())
    result.update(finite_difference_all_joint_velocity_error=qd_error,
                  finite_difference_all_joint_acceleration_error=qdd_error)
    dump(path,result)


def explore(config,region,sensors,out,mode=None,policy=None,trial=None,cap=50):
    results=[]
    for selected in (('qp','jerk') if mode is None else (mode,)):
        for p in (('gaussian','uniform','hold4','gsde4') if policy is None else (policy,)):
            for index in ((0,1) if trial is None else (trial,)):
                model=SAC()
                if p=='gsde4':
                    import gymnasium as gym
                    from stable_baselines3.sac.policies import SACPolicy
                    with torch.random.fork_rng(devices=[]):
                        torch.manual_seed(42)
                        model=SACPolicy(gym.spaces.Box(-np.inf,np.inf,shape=(90,),dtype=np.float32),
                            gym.spaces.Box(-1.,1.,shape=(5,),dtype=np.float32),lambda _:3e-4,use_sde=True)
                # Common 90-component view for both diagnostic policies.
                class Read90:
                    def action(self,obs,**options):
                        return model.action(obs[:,:90],**options)
                    def predict(self,obs,**options):
                        return model.predict(obs[:,:90],**options)
                    def reset_noise(self,n):
                        model.reset_noise(n)
                data=evaluate(Read90(),config,region,sensors,'cpu',True,cap=cap,exploration=p,trial=index,
                              representative=True,velocity_mode=selected)
                results.append(dict(controller=selected,horizon_s=cap*config.dt if cap is not None else None,**data))
    name='exploration_validation.json' if mode is None else f'explore_{mode}_{policy}_{trial}{"_full" if cap is None else ""}.json'
    dump(Path(out)/name,results)
