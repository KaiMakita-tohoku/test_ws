"""CPU receipts for local kinematics, tracking, and 64-lane performance."""
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .action_space import jacobian
from .integration_v15 import settings
from .state import dump
from .transport import TransportEnv
from .velocity import DAMPING, decode_plan, encode_plan, qp, ramp, update_reference, velocity_command

MODES=('angle','joint_rate','dls','qp')


def env_for(config,region,sensors,n,mode,duration=None):
    gamma,reward,_,_,_=settings('V15-B')
    cfg=replace(config,gamma=gamma,duration=duration if duration is not None else config.duration)
    return TransportEnv(cfg,n,'cpu',region,reward,sensors,
        auto_reset=False,evaluation=True,capture_trace=True,settle_failure_time=True,
        workspace=mode=='dls',velocity_mode=mode)


def kinematics(config,region,sensors,out):
    env=env_for(config,region,sensors,1,'qp')
    try:
        ref=env.references[0].arm
        rng=np.random.default_rng(28)
        checks=[]
        for u in rng.uniform(ref.lower,ref.upper,(140,3)):
            h=1e-5
            try:
                q=ref.kin.full(u)
                adjacent=np.array([[ref.kin.full(u+h*d),ref.kin.full(u-h*d)] for d in np.eye(3)])
            except ValueError:
                continue
            tensor=env.geometry.tensor(q[None])
            tool,yaw,_=env.geometry.fk(tensor)
            mat=ref.model.fk(q)
            fk=float(abs(tool.cpu().numpy()[0]-mat[:3,3]-mat[:3,0]*config.tool_offset).max())
            j,dep,valid=jacobian(env.geometry,tensor)
            assert valid.item()
            p,z,_=env.geometry.fk(env.geometry.tensor(adjacent.reshape(6,5)))
            p=p.reshape(3,2,3);z=z.reshape(3,2)
            dz=z[:,0]-z[:,1]
            diff=torch.cat((p[:,0,:2]-p[:,1,:2],torch.atan2(dz.sin(),dz.cos())[:,None]),dim=1).T/(2*h)
            dep_fd=(adjacent[:,0,2]-adjacent[:,1,2])/(2*h)
            checks.append([fk,float(abs(j[0]-diff).max()),float(abs(dep[0]-dep_fd).max()),abs(float(tool[0,2])-config.height)])
        maxima=np.max(checks,axis=0).tolist()
        assert len(checks)>30 and max(maxima)<2e-5
        dtype=torch.float64
        eye=torch.eye(3,dtype=dtype)[None]
        constraints=torch.cat((eye,-eye),dim=1)
        target=torch.tensor([[2.,-.8,.4]],dtype=dtype)
        val,status,raw=qp(eye,target,constraints,torch.ones((1,6),dtype=dtype))
        assert status.item() and torch.allclose(val,torch.clamp(target,-1,1))
        unlimited,ok,_=qp(eye,target,constraints,torch.ones((1,6),dtype=dtype)*100)
        assert ok.item() and torch.equal(unlimited,raw)
        _,infeasible,_=qp(eye,target,constraints,-torch.ones((1,6),dtype=dtype))
        assert not infeasible.item()
        near=torch.diag(torch.tensor([1.,.1,1e-10],dtype=dtype))[None]
        h=near.transpose(-1,-2)@near+DAMPING**2*eye
        b=(near.transpose(-1,-2)@target.unsqueeze(-1)).squeeze(-1)
        actual,ok,dls=qp(h,b,constraints,torch.full((1,6),100.,dtype=dtype))
        assert ok.item() and torch.isfinite(actual).all() and torch.allclose(actual,dls)
        p=np.array([.1,.2,-.13]);v=np.array([.1,-.2,.17]);a=np.array([.2,.4,-.2])
        requested=np.array([.4,-.2,.25])
        trajectory=ramp(p,v,a,requested,.26)
        assert all(np.allclose(x,y) for x,y in zip(trajectory.at(0),(p,v,a)))
        assert np.allclose(trajectory.at(.26)[1],requested) and np.allclose(trajectory.at(.26)[2],0.)
        env._reset_indices([0],[20000])
        env._local_limits()
        # Force an inconsistent numerical request; the certified suffix must remain intact.
        arm=env.references[0].arm
        update_reference(arm,np.array([.10,0.,0.]),True)
        before=arm.plan
        assert before is not None
        splice=before.first.at(before.first.duration)
        assert all(np.allclose(x,y) for x,y in zip(splice,before.brake.at(0)))
        cloned=decode_plan(encode_plan(before))
        for time in np.linspace(0,before.duration,10):
            assert all(np.array_equal(x,y) for x,y in zip(before.at(time),cloned.at(time)))
        update_reference(arm,np.zeros(3),False)
        assert arm.plan is before and arm.audit['qp_fallback']
        summary=dict(samples=len(checks),fk_max_error=maxima[0],jacobian_max_error=maxima[1],
            dependent_derivative_max_error=maxima[2],height_max_error=maxima[3],qp_infeasible_detected=True,
            dls_equivalence=True,near_singular_finite=True,zero_speed_at_braking_end=True,
            fallback_preserved_certified_suffix=True)
        dump(Path(out)/'kinematics_validation.json',summary)
        return summary
    finally:
        env.close()


def control(config,region,sensors,out):
    cases=('constant','sine','step','reverse','coordinated','toward_limit','away_from_limit','maximum','random')
    traces=[]
    for mode in MODES:
        for moving in (False,True):
            env=env_for(config,region,sensors,len(cases),mode,6.)
            try:
                env._reset_indices(list(range(len(cases))),list(range(21000,21000+len(cases))))
                for lane in (5,6):
                    arm=env.references[lane].arm
                    u=arm.reference.q.copy()
                    u[0]=min(arm.upper[0],arm.model.upper[0])-.055
                    arm.reset(u)
                env._read_arms()
                records=[[] for _ in cases]
                done=np.zeros(len(cases),dtype=bool)
                rng=np.random.default_rng(17)
                for i in range(24):
                    if i%4==0:
                        held=rng.normal(0,.42,3).clip(-1,1)
                    a=np.zeros((len(cases),5));a[:,0]=-.72 if moving else -1.
                    a[:,2:]=[(.38,0,0),(.4*np.sin(i*.45),0,0),
                        (.45 if i>=5 else 0.,0,0),(.5 if i<12 else -.5,0,0),
                        (.25,-.32,.28),(1.,0.,0.),(1. if i<15 else -1.,0.,0.),(.9,-.8,.89),held]
                    _,_,finished,infos=env.step(a)
                    for j in np.flatnonzero(~done):
                        row=infos[j]
                        item=dict(step=i,reason=row['reason'],speed=row['base_speed'],action=row['action_adapter'],
                                  joints=row['joint_velocity_rad_s'],projection=row['reference_diagnostics'])
                        records[j].append(item)
                        assert item['projection']['max_joint_speed_rad_s']<=config.joint_speed+1e-7
                        assert item['projection']['max_joint_acceleration_rad_s2']<=config.joint_acceleration+1e-7
                    done|=finished
                    if done.all():
                        break
                for case,rows in zip(cases,records):
                    traces.append(dict(mode=mode,moving=moving,case=case,rows=rows))
            finally:
                env.close()
    summary={}
    for mode in MODES:
        rows=[r for t in traces if t['mode']==mode for r in t['rows']]
        actions=[r['action'] for r in rows]
        projection=[r['projection'] for r in rows]
        actual=np.asarray([r['actual_ee'] for r in actions])
        requested=[r for r in actions if 'tracking_error' in r]
        solved=[r for r in actions if 'solver_converged' in r]
        summary[mode]=dict(samples=len(rows),ee_rms_m_s=float(np.sqrt(np.mean(np.square(actual[:,:2]).sum(-1)))),
            yaw_rms_rad_s=float(np.sqrt(np.mean(actual[:,2]**2))),
            joint_rms=float(np.sqrt(np.mean(np.square([r['joints'] for r in rows])))),
            acceleration_rms=float(np.sqrt(np.mean(np.square([r['actual_joint_acceleration'] for r in actions])))),
            projection_rate=float(np.mean([r.get('goal_projection_scale',1.)<.999 for r in projection])),
            fallback_rate=float(np.mean([r.get('reference_fallback',False) for r in projection])),
            direction_error_median=float(np.median([r['tracking_angle_error'] for r in requested
                                                        if r['tracking_angle_error']>=0])) if requested else None,
            tracking_error_rms=float(np.sqrt(np.mean(np.square([r['tracking_error'] for r in requested])))) if requested else None,
            saturated=float(np.mean([r['speed_saturated'] for r in requested])) if requested else None,
            bound_or_active=float(np.mean([r['limit_saturated'] for r in requested])) if requested else None,
            solver_success_rate=float(np.mean([r['solver_converged'] for r in solved])) if solved else None)
    data=dict(summary=summary,traces=traces)
    dump(Path(out)/'velocity_control_validation.json',data)
    dump(Path(out)/'action_space_validation.json',summary)
    return data


def benchmark(config,region,sensors,out,repeats=35):
    env=env_for(config,region,sensors,64,'qp',2.)
    try:
        env._reset_indices(list(range(64)),list(range(22000,22064)))
        env._local_limits()
        timings=[]
        rng=np.random.default_rng(25)
        flags=[]
        for i in range(repeats+3):
            a=env.geometry.tensor(rng.uniform(-1.,1.,(64,3)))
            start=perf_counter()
            _,ok,stats=velocity_command(env,a,True)
            if i>=3:
                timings.append(perf_counter()-start)
                flags.append([ok.tolist(),stats['solver_infeasible'].tolist(),stats['numerical_fault'].tolist()])
        full=[]
        for _ in range(12):
            a=np.column_stack((np.full(64,-1.),np.zeros(64),rng.uniform(-.75,.75,(64,3))))
            start=perf_counter()
            _,_,dones,infos=env.step(a)
            full.append(perf_counter()-start)
            assert not dones.any()
        data=dict(environments=64,repeats=repeats,mean_ms=float(np.mean(timings)*1e3),
            p95_ms=float(np.quantile(timings,.95)*1e3),max_ms=float(max(timings)*1e3),seconds=timings,
            solver_convergence=float(np.asarray(flags)[:,0].mean()),infeasible=float(np.asarray(flags)[:,1].mean()),
            numerical_fault=float(np.asarray(flags)[:,2].mean()),solver_fallback_rate=1-float(np.asarray(flags)[:,0].mean()),
            environment_transitions_per_second=64*len(full)/sum(full),env_step_seconds=full,device='cpu')
        dump(Path(out)/'solver_benchmark.json',data)
        return data
    finally:
        env.close()
