"""Offline physical comparisons; the historical trajectory is never used by PPO."""
import collections
import copy
import csv
import json
from time import perf_counter

import numpy as np
import torch

from adapter30 import (HERE, DEFAULT, OLD_SCALE, SCALES, build, compensation,
                       explain, local_pose, select, wrapped)
from diagnostics29 import start, fallback, saturated, fixed_actions
from runner29 import v25

OUT=HERE/'results'
MODES='ABCD'


def save(name, payload):
    OUT.mkdir(exist_ok=True)
    (OUT/name).write_text(json.dumps(payload,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    return payload


def write_csv(name, rows):
    keys=list(dict.fromkeys(key for row in rows for key in row))
    with (OUT/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def snapshot(env):
    from single_pickplace.velocity import encode_plan
    g=env.geometry
    tool,yaw,_,ee,heading,_=env.state()
    arm=env.references[0].arm
    local=tool[0,:2].numpy()
    carried=compensation(g,tool,env.velocity)[0].numpy()
    from single_pickplace.action_space import jacobian
    j,_,valid=jacobian(g,env.q)
    arm_vel=(j[0]@env.qd[0,[0,1,3]]).numpy()
    plan=encode_plan(arm.plan)
    return dict(t=float(env.time[0]),pose=env.pose[0].tolist(),velocity=env.velocity[0].tolist(),
                axle=g.axle.tolist(),q=env.q[0].tolist(),qd=env.qd[0].tolist(),qdd=env.qdd[0].tolist(),
                ee=ee[0].tolist(),local=local.tolist(),ee_yaw=float(heading[0]),local_yaw=float(yaw[0]),
                carried=carried.tolist(),arm_instant=arm_vel.tolist(),
                world_instant=(np.r_[g.rotate(g.tensor((carried+arm_vel)[:2]),env.pose[0,2]).numpy(),(carried+arm_vel)[2]]).tolist(),
                height_branch_valid=bool(valid[0]),remaining=arm.remaining,plan_elapsed=arm.elapsed,
                plan=json.loads(json.dumps(plan,default=lambda x:x.tolist())),
                object=env.object_xy[0].tolist(),goal=env.goal.tolist())


def rotate(vec, yaw):
    c,s=np.cos(yaw),np.sin(yaw)
    return np.array([c*vec[0]-s*vec[1],s*vec[0]+c*vec[1]])


def mean_twist(before,after):
    dt=max(after['t']-before['t'],1e-10)
    local=np.r_[(np.asarray(after['local'])-before['local'])/dt,wrapped(after['local_yaw']-before['local_yaw'])/dt]
    world=np.r_[(np.asarray(after['ee'])-before['ee'])/dt,wrapped(after['ee_yaw']-before['ee_yaw'])/dt]
    body=np.r_[rotate(world[:2],-before['pose'][2]),world[2]]
    return local,world,body


def attach_audit(env,substeps):
    terminate=env._check_termination
    def record(valid,delivered,outside,capture,hit):
        reason=terminate(valid,delivered,outside,capture,hit)
        row=snapshot(env)
        row.update(grasp=bool(valid[0] or env.flags['step_grasp'][0]),held=bool(env.flags['held'][0]),
                   entry=bool(env.entry_step[0].any()),termination_code=int(reason[0]),success=bool(delivered[0]))
        substeps.append(row)
        return reason
    env._check_termination=record


def attach_rejections(env,reject,tick,mode):
    if mode not in 'BC':
        return
    arm=env.references[0].arm
    original=arm.certify
    counter=[None,0,False]
    def diagnose(plan):
        if tick[0]!=counter[0]:
            counter[:]=[tick[0],0,False]
        index=counter[1]
        braking=counter[2]
        valid,segments=original(plan)
        counter[1]+=int(braking or not valid)
        counter[2]=valid and not braking
        if not valid:
            reject.append(dict(mode=mode,step=tick[0],candidate=index,phase='brake' if braking else 'ramp',
                               duration=plan.duration,segments=segments,**explain(arm,plan,segments)))
        return valid,segments
    arm.certify=diagnose


def search_next(env,mode,target,action,scale):
    """Bounded diagnostic shooting using the arm endpoint, not an on-policy action source."""
    from single_pickplace.velocity import velocity_command, update_reference, TWIST_SCALE
    g=env.geometry
    arm=env.references[0].arm
    target_q=np.asarray(target['q'])[[0,1,3]]
    base=action[2:].copy()
    if mode=='A':
        # R0 itself is already a zero-error R2 candidate for A.
        return action
    env._local_limits()
    delta=g.tensor([env.c.acceleration,env.c.angular_acceleration])*env.c.dt
    desired=g.tensor([[(action[0]+1)*env.c.max_speed/2,action[1]*env.c.max_yaw_rate]])
    vel=env.velocity+(desired-env.velocity).clamp(-delta,delta)
    carry=compensation(g,g.fk(env.q)[0],vel)
    # Limit the shooting budget and maintain a deterministic order.
    proposals=np.vstack([base,np.clip(base+.35*np.eye(3),-1,1),np.clip(base-.35*np.eye(3),-1,1)])
    evaluated=[]
    for i,trial in enumerate(proposals):
        request=g.tensor(trial*scale)[None]-carry
        rates,solved,_=velocity_command(env,request/g.tensor(TWIST_SCALE),True)
        trial_arm=copy.deepcopy(arm)
        # Audit wrappers close over the original object; restore the class method on the clone.
        trial_arm.__dict__.pop('certify',None)
        if mode=='D':
            best,_=select(trial_arm,g,rates[0].numpy(),bool(solved[0]),request[0].numpy(),env.c.dt)
            plan=best[2] if best else trial_arm.plan
            elapsed=0. if best else trial_arm.elapsed
        else:
            update_reference(trial_arm,rates[0].numpy(),bool(solved[0]))
            plan,elapsed=trial_arm.plan,trial_arm.elapsed
        q=trial_arm.reference.q if plan is None else plan.at(min(plan.duration,elapsed+env.c.dt))[0]
        evaluated.append((float(np.linalg.norm(q-target_q)),i))
    result=action.copy()
    result[2:]=proposals[min(evaluated)[1]]
    return result


def replay(mode,kind,reference=None,scale=DEFAULT,seed=90016):
    from single_pickplace.workflow import action_controller
    _,env,cfg=build(mode,1,scale,detailed=True)
    try:
        obs=start(env,[seed])
        env.auto_reset=False
        substeps=[]
        rejects=[]
        tick=[0]
        if kind=='R0':
            attach_audit(env,substeps)
        else:
            attach_rejections(env,rejects,tick,mode)
        witnesses=v25.load()[-1]['witnesses']
        witness=next(w for w in witnesses if w['seed']==seed)
        driver=action_controller('goal',witness)
        rows=[]
        final=min(150,len(reference)) if reference is not None else 150
        for i in range(final):
            before = snapshot(env)
            tick[0]=i
            if kind=='R0':
                act=np.asarray(driver(obs,i,env),np.float32)
                raw=act[2:].copy()
            elif mode=='A':
                act=np.asarray(reference[i]['action'],np.float32)
                raw=act[2:].copy()
            else:
                ref=reference[i]
                act=np.asarray(ref['action'],np.float32)
                mode_scale=np.asarray(OLD_SCALE if mode=='B' else scale)
                raw=np.asarray(ref['body_average'])/mode_scale
                act[2:]=raw.clip(-1,1)
                if kind=='R2':
                    act=search_next(env,mode,ref['after'],act,mode_scale)
            begin=perf_counter()
            obs,_,done,infos=env.step(act[None])
            seconds=perf_counter()-begin
            r=infos[0]
            after=snapshot(env)
            local,world,body=mean_twist(before,after)
            meta=r['reference_diagnostics'].get('c2_v30',{})
            for detail in meta.get('rejection_details',[]):
                rejects.append(dict(mode=mode,step=i,**detail))
            r29=r.get('ee29',{})
            rows.append(dict(step=i,action=act.tolist(),unclipped_arm=raw.tolist(),before=before,after=after,
                 base_command=[float((act[0]+1)*cfg.max_speed/2),float(act[1]*cfg.max_yaw_rate)],
                 world_average=world.tolist(),local_average=local.tolist(),body_average=body.tolist(),
                 reason=r['reason'],entry=bool(r['current_entry'] and not r['safety_cost']),held=r['sensor_grasp'],
                 grasp=bool(r['sensor_grasp_this_step'] and not r['safety_cost']),success=r['success'],
                 fallback=fallback(r),saturation=saturated(r),solver_converged=r.get('action_adapter',{}).get('solver_converged'),
                 relative_request=r29.get('relative_command'),actual_error=r29.get('error'),distance=r['ee_distance_m'],
                 wall_s=seconds,ik_s=r.get('action_adapter',{}).get('solver_wall_s',0.),reference=r['reference_diagnostics']))
            if kind=='R0':
                # Attach each physical snapshot to the control interval.
                for row in substeps:
                    if 'step' not in row:
                        row.update(step=i,base_command=rows[-1]['base_command'])
            if done[0]:
                break
        return rows,substeps,rejects
    finally:
        env.close()


def phase_ranges(rows):
    first_entry=next(i for i,r in enumerate(rows) if r['entry'])
    first_grasp=next(i for i,r in enumerate(rows) if r['grasp'])
    phases=dict(approach=range(first_entry),entry=range(first_entry,first_grasp),
                pre_grasp=range(max(0,first_grasp-4),first_grasp),
                grasp=range(first_grasp,first_grasp+1),post_grasp=range(first_grasp+1,min(first_grasp+6,len(rows))),
                transport=range(min(first_grasp+6,len(rows)),len(rows)),all=range(len(rows)))
    def quantify(x):
        return dict(min=np.min(x,axis=0).tolist(),max=np.max(x,axis=0).tolist(),p05_abs=np.quantile(abs(x),.05,axis=0).tolist(),
                    p50_abs=np.quantile(abs(x),.50,axis=0).tolist(),p95_abs=np.quantile(abs(x),.95,axis=0).tolist())
    out={}
    for key,indices in phases.items():
        selected=[rows[i] for i in indices]
        if not selected:
            out[key]={'n':0}
            continue
        x=np.array([r['body_average'] for r in selected])
        overflow=abs(x)>OLD_SCALE
        out[key]=dict(n=len(selected),old_outside_axes=overflow.sum(0).tolist(),old_outside_any=int(overflow.any(1).sum()),
                      old_outside_multiple=int((overflow.sum(1)>1).sum()),max_excess=np.maximum(abs(x)-OLD_SCALE,0).max(0).tolist(),
                      body_average=quantify(x),world_average=quantify(np.array([r['world_average'] for r in selected])),
                      local_average=quantify(np.array([r['local_average'] for r in selected])),
                      base_component_start=quantify(np.array([r['before']['carried'] for r in selected])),
                      arm_component_start=quantify(np.array([r['before']['arm_instant'] for r in selected])),
                      body_instant_start=quantify(np.array([np.array(r['before']['carried'])+r['before']['arm_instant'] for r in selected])),
                      world_instant_end=quantify(np.array([r['after']['world_instant'] for r in selected])))
    return out


def audit():
    v25.load()
    rows,sub,_=replay('A','R0')
    assert len(rows)==71 and rows[-1]['success']
    save('witness_reference.json',rows)
    def flatten(r,phase,step):
        return dict(sample=phase,step=step,**{k:json.dumps(x,ensure_ascii=False) if isinstance(x,(list,dict)) else x for k,x in r.items()})
    write_csv('successful_witness_audit.csv',[flatten({**r['after'],'base_command':r['base_command'],
                    'world_average':r['world_average'],'local_average':r['local_average'],'entry':r['entry'],
                    'grasp':r['grasp'],'held':r['held'],'success':r['success']},'control',r['step']) for r in rows]+
              [flatten({k:v for k,v in r.items() if k!='step'},'physics',r['step']) for r in sub])
    save('command_range_analysis.json',dict(units=['m/s','m/s','rad/s'],v29_scale=OLD_SCALE,phase_ranges=phase_ranges(rows),
         note='Body axes at start of interval. Phase pre_grasp overlaps earlier phases. Transport excludes first five post-grasp steps.'))
    return rows


def replay_summary(mode,kind,rows,ref):
    n=len(rows)
    def errors(name,after=False):
        a=np.array([(x['after'] if after else x)[name] for x in rows])
        b=np.array([(x['after'] if after else x)[name] for x in ref[:n]])
        return float(np.sqrt(np.mean(np.square(a-b)))) if a.ndim==1 else float(np.sqrt(np.mean(np.square(a-b).sum(-1))))
    yaw=[wrapped(a['after']['ee_yaw']-b['after']['ee_yaw']) for a,b in zip(rows,ref)]
    return dict(mode=mode,replay=kind,steps=n,outside_count=int(sum(np.any(abs(np.array(r['unclipped_arm']))>1) for r in rows)),
                saturation_rate=float(np.mean([r['saturation'] for r in rows])),
                fallback_rate=float(np.mean([r['fallback'] for r in rows])),
                ee_velocity_rmse=float(np.sqrt(np.mean(np.square(np.array([r['world_average'][:2] for r in rows])-
                    np.array([r['world_average'][:2] for r in ref[:n]])).sum(-1)))),
                ee_position_rmse=errors('ee',True),ee_yaw_rmse=float(np.sqrt(np.mean(np.square(yaw)))),
                joint_rmse=errors('q',True),entry=any(r['entry'] for r in rows),grasp=any(r['grasp'] for r in rows),
                held_seconds=sum(r['after']['t']-r['before']['t'] for r in rows if r['held']),
                success=bool(rows[-1]['success']),collision=rows[-1]['reason']=='body_collision',
                penetration=rows[-1]['reason']=='finger_penetration',reason=rows[-1]['reason'],
                mean_speed=float(np.mean([r['after']['velocity'][0] for r in rows])))


def reconstruction(scale=DEFAULT):
    ref=json.loads((OUT/'witness_reference.json').read_text())
    traces={'A_R0':ref}
    summaries=[replay_summary('A','R0',ref,ref)]
    rejected=[]
    for mode in MODES:
        for kind in ('R1','R2'):
            rows,_,rejects=replay(mode,kind,ref,scale)
            traces[mode+'_'+kind]=rows
            summaries.append(replay_summary(mode,kind,rows,ref))
            rejected.extend(dict(replay=kind,**r) for r in rejects)
            print(mode,kind,summaries[-1]['reason'],flush=True)
    write_csv('action_reconstruction_comparison.csv',summaries)
    write_csv('c2_rejection_details.csv',rejected)
    save('replay_traces.json',traces)
    return save('dynamic_feasibility.json',dict(seed=90016,scope='normal reset, diagnostic only',rows=summaries,
          r2='7 proposals per step using the archived next arm state to rank predicted joint endpoint error; deterministic one-step shooting, never used by Actor or environment selection.',
          independent_witness='see independent_witnesses.json and independent_reconstruction.csv if run'))
