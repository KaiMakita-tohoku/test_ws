"""Matched tracking, feasible twists, and response of one-step state branches."""
from itertools import product
from time import perf_counter

import numpy as np
import torch

from adapter30 import DEFAULT, OLD_SCALE, SCALES, build, compensation
from diagnostic30 import MODES, save, write_csv, wrapped
from diagnostics29 import start, fallback, saturated


def velocity_bank():
    _,env,cfg=build('C',32)
    try:
        from single_pickplace.action_space import jacobian
        from single_pickplace.velocity import velocity_command, limits_for, TWIST_SCALE
        g=env.geometry
        start(env,list(range(97500,97532)))
        j,_,valid=jacobian(g,env.q)
        env._local_limits()
        env.velocity[:] = g.tensor(np.tile([[0,0],[.3,0],[.6,.45],[.85,-.65]],(8,1)))
        tool=g.fk(env.q)[0]
        carried=compensation(g,tool,env.velocity)
        near=np.zeros(env.n,dtype=bool)
        # The second half is an explicitly synthetic near-object bank.
        # Object position is irrelevant to the velocity solver and certificates.
        env.object_xy[16:] = env.state()[3][16:]+g.tensor([[.23,0.]])
        near[16:]=True
        lo,hi,_,_=limits_for(env,g)
        rng=np.random.default_rng(97030)
        samples=rng.uniform(-1.,1.,(36,env.n,3))
        box=j.abs().sum(-1)*cfg.joint_speed
        achieved=[]
        for sample in samples:
            target,valid,_=velocity_command(env,g.tensor(sample),True)
            if not bool(valid.all()):
                continue
            achieved.append(((j@target[...,None]).squeeze(-1)+carried).numpy())
        feasible=np.concatenate(achieved,axis=0)
        branches=[]
        for scale in SCALES:
            _, env2, _=build('C',32,scale)
            try:
                start(env2,[97500]*32)
                env2.velocity[:] = env.velocity
                env2.object_xy[16:]=env2.state()[3][16:]+g.tensor([[.23,0.]])
                action=np.column_stack((2*env.velocity[:,0].numpy()/cfg.max_speed-1,
                                        env.velocity[:,1].numpy()/cfg.max_yaw_rate,samples[0])).astype(np.float32)
                _,_,_,info=env2.step(action)
                for category,ids in [('normal',range(16)),('synthetic_near',range(16,32))]:
                    rr=[info[i] for i in ids]
                    err=np.array([r['ee29']['error'] for r in rr])
                    branchset=np.concatenate([r[list(ids)] for r in achieved])
                    branches.append(dict(scale=scale,bank=category,n=len(rr),fallback=float(np.mean([fallback(r) for r in rr])),
                                         saturation=float(np.mean([saturated(r) for r in rr])),
                                         coverage_sampled_twists=float(np.mean((abs(branchset)<=scale).all(1))),
                                         world_rmse=float(np.sqrt(np.square(err[:,:2]).sum(1).mean()))))
            finally:
                env2.close()
        return save('feasible_velocity_analysis.json',dict(scales=SCALES,provisional_scale=DEFAULT,alternatives=branches,
             method='Sampled QP-support velocities, with one-step physical branches also run through unchanged C2. Near-target bank synthetic, separate from seed 90016.',
             independent_joint_box_max=box.max(0).values.tolist(),local_constrained_absolute_twist_quantile_abs=np.quantile(abs(feasible),[.5,.95,1],axis=0).tolist(),
             base_offset=env.geometry.axle.tolist(),base_velocity_limits=[cfg.max_speed,cfg.max_yaw_rate],
             joint_velocity_limit=cfg.joint_speed,joint_acceleration_limit=cfg.joint_acceleration,
             qd_constraint_lower=lo.min(0).values.tolist(),qd_constraint_upper=hi.max(0).values.tolist(),
             support_caveat='QP support only samples the coupled set and does not imply a rectangular or C2-certified feasible region.'))
    finally:
        env.close()


def tracking(scale=DEFAULT):
    scenarios=list(product(('zero','constant','turn','reversal','sine'),(0.,.2,.4,.6)))
    allrows=[]
    for mode in MODES:
        _,e,c=build(mode,len(scenarios),scale)
        g=e.geometry
        try:
            start(e,[95040]*e.n)
            e.velocity[:,0]=g.tensor([v for _,v in scenarios])
            base_yaw=e.pose[:,2].clone()
            live=np.ones(e.n,bool)
            details=[[] for _ in scenarios]
            for k in range(10):
                v=np.array([v for _,v in scenarios])
                w=np.array([.42 if s=='turn' else 0. for s,_ in scenarios])
                req=g.tensor([[(0. if s in ('zero','turn') else .12 if s=='constant' else (.16 if k<5 else -.16) if s=='reversal'
                                else .17*np.sin(k*c.dt*2*np.pi)),0.,0.] for s,_ in scenarios])
                req[:,:2]=g.rotate(req[:,:2],base_yaw)
                desc=np.column_stack((2*v/c.max_speed-1,w/c.max_yaw_rate,np.zeros((e.n,3))))
                if mode=='A':
                    desc[:,2:]=(2*(e.u-e.lower)/(e.upper-e.lower)-1).numpy()
                else:
                    desc[:,2:4]=g.rotate(req[:,:2],-e.pose[:,2]).numpy()/np.asarray(OLD_SCALE if mode=='B' else scale)[:2]
                before=e.state()[3].clone()
                begin=perf_counter()
                _,_,done,infos=e.step(desc.astype(np.float32))
                elapsed=perf_counter()-begin
                for i in np.flatnonzero(live):
                    r=infos[i]
                    if mode=='A' and done[i]:
                        continue
                    actual=np.asarray(r['ee29']['actual_world'][:2]) if mode!='A' else (e.state()[3][i]-before[i]).numpy()/c.dt
                    details[i].append((float(np.linalg.norm(actual-req[i,:2].numpy())),saturated(r),fallback(r),elapsed/e.n,
                        abs(r['ee29']['actual_world'][2]) if mode!='A' else abs(r['base_angular_velocity'])))
                live &= ~done
            for (s,v),rows in zip(scenarios,details):
                if rows:
                    a=np.asarray(rows)
                    allrows.append(dict(mode=mode,scenario=s,base_speed=v,n=len(a),rmse=float(np.sqrt(np.mean(a[:,0]**2))),
                                        max_error=float(a[:,0].max()),yaw_rmse=float(np.sqrt(np.mean(a[:,4]**2))),
                                        saturation=float(a[:,1].mean()),fallback=float(a[:,2].mean()),step_s=float(a[:,3].mean())))
        finally:
            e.close()
    write_csv('tracking_comparison.csv',allrows)
    return allrows


def response(scale=DEFAULT):
    rows=[]
    for mode in MODES:
        _,e,c=build(mode,17,scale)
        try:
            for seed in (95100,95101,95102):
                start(e,[seed]*17)
                actions=np.zeros((17,5),np.float32)
                actions[:,0]=-.1
                actions[:,1]=.25
                actions[:,2]=np.linspace(-1,1,17)
                e.velocity[:,0]=.45
                e.velocity[:,1]=.3
                before=e.state()[3].clone()
                _,_,done,info=e.step(actions)
                actual=(e.state()[3]-before).numpy()/c.dt
                for i,r in enumerate(info):
                    assert np.isfinite(actual[i]).all()
                    actual_cmd=r.get('ee29',{}).get('actual_world',list(actual[i]))
                    meta=r['reference_diagnostics'].get('c2_v30',{})
                    rows.append(dict(mode=mode,seed=seed,a=float(actions[i,2]),fallback=fallback(r),saturated=saturated(r),
                                     vx=actual_cmd[0],vy=actual_cmd[1],safe=not bool(r['safety_cost']),
                                     delta_speed=float(np.linalg.norm(actual[i]-actual[i-1])) if i else None,
                                     selected=meta.get('selected'),executable_candidates=meta.get('accepted')))
        finally:
            e.close()
    write_csv('action_response_analysis.csv',rows)
    out={}
    for mode in MODES:
        q=[r for r in rows if r['mode']==mode]
        deltas=np.array([r['delta_speed'] for r in q if r['delta_speed'] is not None])
        out[mode]=dict(samples=len(q),fallback=float(np.mean([r['fallback'] for r in q])),
                       saturation=float(np.mean([r['saturated'] for r in q])),equal_adjacent=float(np.mean(deltas<1e-7)),
                       mean_adjacent_velocity_change=float(deltas.mean()),max_adjacent_velocity_change=float(deltas.max()),
                       x_command_vx_correlation=float(np.corrcoef([r['a'] for r in q],[r['vx'] for r in q])[0,1]))
    return save('action_response_summary.json',out)


def boundary_tracking():
    from diagnostic30 import v25
    v25.load()
    from single_pickplace.action_space import jacobian
    _,e,_=build('A',1)
    try:
        start(e,[95400])
        arm=e.references[0].arm
        rng=np.random.default_rng(95400)
        positions=[]
        for u in rng.uniform(arm.lower,arm.upper,(1200,3)):
            try:
                q=arm.full(u)
            except ValueError:
                continue
            positions.append((u,q))
        q=e.geometry.tensor(np.stack([x[1] for x in positions]))
        j,dep,valid=jacobian(e.geometry,q)
        sigma=torch.linalg.svdvals(j*e.geometry.tensor([1,1,.2])[None,:,None])[:,-1]
        margin=np.asarray([min(np.r_[u-arm.lower,arm.upper-u]) for u,_ in positions])
        indices=dict(joint_limit=int(np.argmin(margin)),height_branch=int(dep.abs().amax(-1).argmax()),
                     poorest_condition=int(sigma.argmin()))
        bank={key:(positions[i][0],float(sigma[i])) for key,i in indices.items()}
    finally:
        e.close()
    out=[]
    for mode in MODES:
        _,e,c=build(mode,1)
        try:
            for label,(u,s) in bank.items():
                start(e,[95400])
                e.references[0].arm.reset(u)
                e._read_arms()
                act=np.array([[-.4,.2,.28,-.2,.15]],dtype=np.float32)
                for k in range(5):
                    _,_,done,info=e.step(act)
                    r=info[0]
                    assert torch.isfinite(e.q).all() and torch.isfinite(e.qd).all()
                    if not done[0]:
                        assert e.qd.abs().max()<=c.joint_speed+1e-8
                        assert e.qdd.abs().max()<=c.joint_acceleration+1e-8
                    out.append(dict(mode=mode,state=label,tick=k,weighted_smallest_singular_value=s,
                                    fallback=fallback(r),saturated=saturated(r),reason=r['reason'],
                                    world_planar_error=float(np.linalg.norm(r['ee29']['error'][:2])) if 'ee29' in r else None))
                    if done[0]:
                        break
        finally:
            e.close()
    write_csv('tracking_boundaries.csv',out)
    return save('tracking_boundary_scope.json',dict(sampled_pose_count=len(positions),states={k:float(v[1]) for k,v in bank.items()},
                    caveat='Highest sampled dependent derivative is a height-branch stress proxy. A singular pose is unverified.'))
