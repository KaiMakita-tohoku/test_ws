"""D1--D6 fixed-base grasp diagnosis. No learning or production controller edits.

20 ms integration uses the unmodified Stage 1 step with an in-memory dt=arm_dt;
PPO inference remains at the original 100 ms cadence. Reward discounting groups
substeps back into those PPO steps. Equivalence to ordinary rollout is checked.
"""
import argparse
import copy
import csv
import hashlib
import json
from dataclasses import replace
from pathlib import Path
import numpy as np
from .arm import rpy
from .grasp import box_corners,region_overlap
from .joint_core import JointPositionCore
from .arm_diagnostics import csv_write
from ..policy_tools import policy_experiment,load_ppo
from ...trajectory_tools import Trajectory


def encoded_q(core,q):
    return np.asarray(2*(q-core.arm.lower)/(core.arm.upper-core.arm.lower)-1,np.float32)


def policy_output(policy,observation):
    import torch
    if policy.policy.squash_output or policy.use_sde:
        raise ValueError('This diagnostic expects the trained unsquashed diagonal Gaussian MLP')
    with torch.no_grad():
        tensor,_=policy.policy.obs_to_tensor(observation);distribution=policy.policy.get_distribution(tensor).distribution
        raw=distribution.mean.cpu().numpy()[0];std=distribution.stddev.cpu().numpy()[0]
    action=np.clip(raw,policy.action_space.low,policy.action_space.high)
    predicted,_=policy.predict(observation,deterministic=True)
    np.testing.assert_allclose(action,predicted,atol=1e-7)
    return raw,std,np.asarray(action,np.float32)


def reference_audit(generator,target,dt):
    """Reproduce limiting math for flags; actual generator output is checked.

    Position reference equals actual q in this kinematic model: no motor/servo
    tracking dynamics are present. It is not the raw absolute PPO joint goal.
    """
    previous_q=generator.q.copy();previous_v=generator.velocity.copy();a=generator.acceleration
    clipped=np.clip(target,generator.lower,generator.upper);error=clipped-previous_q
    braking=np.sqrt((a*dt)**2+2*a*abs(error))-a*dt
    desired=np.sign(error)*np.minimum(generator.speed,braking)
    limited_v=previous_v+np.clip(desired-previous_v,-a*dt,a*dt)
    upper=-a*dt+np.sqrt((a*dt)**2+2*a*np.maximum(generator.upper-previous_q,0))
    lower=-a*dt+np.sqrt((a*dt)**2+2*a*np.maximum(previous_q-generator.lower,0))
    bounded_v=np.clip(limited_v,-lower,upper)
    capture_v=error/dt
    capture=(abs(capture_v)<=generator.speed)&(abs(capture_v-previous_v)<=a*dt)&(abs(capture_v)<=a*dt)
    v=np.where(capture,capture_v,bounded_v);q=np.where(capture,clipped,previous_q+bounded_v*dt)
    return dict(q_reference=q,requested_velocity=desired,
                speed_limit_active=braking>generator.speed+1e-10,
                acceleration_limit_active=abs(desired-previous_v)>a*dt+1e-10,
                joint_bound_braking_active=abs(limited_v-bounded_v)>1e-10,
                position_clip_active=abs(target-clipped)>1e-10,capture_active=capture)


def containment(corners,lower,upper):
    return np.vstack((corners.min(0)-lower,upper-corners.max(0)))


def geometry_row(core,sensor_opening=None):
    c=core.config;relative=np.linalg.inv(core.ee_world())@core.object_world()
    corners=box_corners(relative[:3,3],relative[:3,:3],c.object_size)
    detector_low,detector_high,grasp_low,grasp_high=core.gripper.regions()
    sensor_opening=core.gripper.opening if sensor_opening is None else sensor_opening
    sensor_low=np.array([c.detector_x[0],-sensor_opening/2,-c.detector_height/2])
    sensor_high=np.array([c.detector_x[1],sensor_opening/2,c.detector_height/2])
    # Hypothetical stationary closure uses the projected object width, exactly
    # as the existing gripper does when detection persists throughout closure.
    width=min(float(np.ptp(corners[:,1])),c.gripper_opening)
    static_low=np.array([c.grasp_x[0],-width/2-.001,-c.grasp_height/2])
    static_high=np.array([c.grasp_x[1],width/2+.001,c.grasp_height/2])
    margin=containment(corners,grasp_low,grasp_high);static_margin=containment(corners,static_low,static_high)
    orientation_ok=relative[0,0]>=np.cos(c.grasp_angle_tolerance) and relative[2,2]>=np.cos(c.grasp_angle_tolerance)
    row=dict(object_contained=bool(np.all(margin>=-1e-9)),orientation_ok=bool(orientation_ok),
             static_closure_possible=bool(np.all(static_margin>=-1e-9) and orientation_ok),
             sensor_overlap=bool(region_overlap(corners,relative[:3,:3],sensor_low,sensor_high)),
             min_margin_m=float(margin.min()),static_min_margin_m=float(static_margin.min()),
             escaped=bool(core.gripper.escaped),detected=bool(core.gripper.detected),
             closing_progress=float(core.gripper.progress),opening_m=float(core.gripper.opening),gripper=core.gripper.state)
    for prefix,values in [('object_center',relative[:3,3]),('object_rpy',rpy(relative[:3,:3])),
                          ('detector_low',detector_low),('detector_high',detector_high),('sensor_low',sensor_low),('sensor_high',sensor_high),
                          ('grasp_low',grasp_low),('grasp_high',grasp_high),('static_grasp_low',static_low),('static_grasp_high',static_high)]:
        row.update({f'{prefix}_{axis}':float(v) for axis,v in zip('xyz',values)})
    for side,values in zip(('lower','upper'),margin):row.update({f'margin_{axis}_{side}_m':float(v) for axis,v in zip('xyz',values)})
    for i,p in enumerate(corners):row.update({f'corner_{i}_{axis}':float(v) for axis,v in zip('xyz',p)})
    return row


def initial_signature(core):
    return dict(base=core.drive.base_pose.tolist(),q=core.joints.q.tolist(),qd=core.joints.velocity.tolist(),
                object_world=core.object_world().tolist(),scene=core.scene.to_dict())


def run_case(config,scene,policy,mode,seed,script_q=None,snapshot=None):
    if snapshot is None:
        core=JointPositionCore(config,scene);core.reset(seed=seed);rows=[];next_policy_time=0.
        initial=initial_signature(core);raw=std=action=None;policy_time=0.
    else:
        core=copy.deepcopy(snapshot['core']);rows=copy.deepcopy(snapshot['rows']);next_policy_time=snapshot['next_policy_time']
        initial=snapshot['initial'];raw=snapshot['raw'].copy();std=snapshot['std'].copy();action=snapshot['action'].copy();policy_time=snapshot['policy_time']
    if mode=='no_detection_timeout':fixed=encoded_q(core,config.initial_q)
    elif mode=='script_success':fixed=encoded_q(core,script_q)
    elif mode=='hold_detection_target':fixed=encoded_q(core,core.joint_target)
    elif mode=='hold_detection_actual':fixed=encoded_q(core,core.joints.q)
    else:fixed=None
    captured=None
    while not core._needs_reset:
        before=float(core.drive.time);update=False
        if fixed is not None:action=fixed;raw=std=None
        elif before>=next_policy_time-1e-9:
            raw,std,action=policy_output(policy,core.observation());policy_time=before;update=True
            next_policy_time+=config.dt
        previous_q=core.joints.q.copy();previous_v=core.joints.velocity.copy();opening=core.gripper.opening
        previous_relative=(np.linalg.inv(core.ee_world())@core.object_world())[:3,3]
        target=core.map_joint_action(np.asarray(action,np.float32))
        h=min(config.arm_dt,config.max_episode_seconds-before)
        audit=reference_audit(core.joints,target,h)
        # Stage 1 is fixed-base; the production implementation is called without
        # altering any reward/geometry/controller code. Only grouping is split.
        core.config=replace(config,dt=config.arm_dt)
        try:_,reward,terminated,truncated,info=core.step(action)
        finally:core.config=config
        np.testing.assert_allclose(audit['q_reference'],core.joints.q,atol=1e-12)
        row=dict(t=float(core.drive.time),time_before=before,control_index=int(np.floor((before+1e-9)/config.dt)),
                 policy_time=policy_time if fixed is None else None,policy_update=update,action_source='ppo' if fixed is None else mode,
                 reward=float(reward),terminated=terminated,truncated=truncated,reason=info['reason'],
                 collision_parts=json.dumps(info['collision_parts']),
                 relative_speed_m_s=float(core.trace[-1]['relative_speed_m_s']),
                 **geometry_row(core,opening))
        relative=np.array([row[f'object_center_{axis}'] for axis in 'xyz'])
        row.update({f'relative_velocity_{axis}_m_s':float(v) for axis,v in zip('xyz',(relative-previous_relative)/h)})
        for prefix,values in [('raw_mean',raw),('gaussian_std',std),('applied_action',action),('joint_target',core.joint_target),
                              ('q_reference',audit['q_reference']),('q_actual',core.joints.q),('qd_actual',core.joints.velocity),
                              ('qdd_actual',core.last_joint_acceleration),('q_before',previous_q),('qd_before',previous_v)]:
            for i in range(5):row[f'{prefix}_{i+1}']=None if values is None else float(values[i])
        for name,values in audit.items():
            if name=='q_reference':continue
            for i,v in enumerate(values):row[f'{name}_{i+1}']=bool(v) if values.dtype==bool else float(v)
        for i in range(5):
            row[f'policy_outside_box_{i+1}']=None if raw is None else bool(abs(raw[i])>1)
            row[f'action_clip_active_{i+1}']=None if raw is None else bool(abs(raw[i]-action[i])>1e-7)
            row[f'target_at_limit_{i+1}']=bool(abs(core.joint_target[i]-core.arm.lower[i])<1e-6 or abs(core.joint_target[i]-core.arm.upper[i])<1e-6)
            row[f'actual_speed_at_limit_{i+1}']=bool(abs(core.joints.velocity[i])>=config.joint_speed-1e-8)
            row[f'actual_acceleration_at_limit_{i+1}']=bool(abs(core.last_joint_acceleration[i])>=config.joint_acceleration-1e-8)
        row.update({f'reward_{k}':float(v) for k,v in info['reward_components'].items()});rows.append(row)
        if captured is None and mode=='ppo' and core.gripper.ever_detected:
            captured=dict(core=copy.deepcopy(core),rows=copy.deepcopy(rows),next_policy_time=next_policy_time,
                          initial=initial,raw=raw.copy(),std=std.copy(),action=action.copy(),policy_time=policy_time)
        if terminated or truncated:break
    return core,rows,captured,initial


def controls(rows):
    result=[]
    for index in dict.fromkeys(r['control_index'] for r in rows):
        group=[r for r in rows if r['control_index']==index];last=dict(group[-1])
        last['control_start_s']=group[0]['time_before'];last['policy_update']=any(r['policy_update'] for r in group)
        for key in (k for r in group for k in r if k.startswith('reward_')):
            last[key]=sum(r.get(key,0.) for r in group)
        last['reward']=sum(r['reward'] for r in group);result.append(last)
    return result


def discounted_timeout_bootstrap(gamma,steps,terminal_value,truncated):
    """SB3 adds gamma*V(terminal_obs) to the last time-limit reward only."""
    return float(gamma**steps*terminal_value) if truncated else 0.


def summarize(core,rows,gamma,initial):
    grouped=controls(rows);components={k.removeprefix('reward_'):sum(r.get(k,0.) for r in rows) for k in rows[-1] if k.startswith('reward_')}
    detection=next((r for r in rows if r['gripper']!='OPEN'),None)
    total=sum(r['reward'] for r in rows)
    np.testing.assert_allclose(total,core.episode_return,atol=1e-9)
    closing=[r for r in rows if detection is not None and r['t']>=detection['t']-1e-9]
    policy_updates=[r for r in rows if r['policy_update']]
    saturation=float(np.mean([r[f'policy_outside_box_{i}'] for r in policy_updates for i in range(1,6)])) if policy_updates else None
    return dict(outcome=core.last_info['reason'],duration_s=float(core.drive.time),return_value=float(total),
                discounted_return=float(sum(gamma**r['control_index']*r['reward'] for r in rows)),gamma=gamma,
                raw_policy_outside_box_fraction=saturation,
                closure_relative_center_change_m=None if detection is None else [rows[-1][f'object_center_{a}']-detection[f'object_center_{a}'] for a in 'xyz'],
                best_closing_margin_xyz_m=None if not closing else [max(min(r[f'margin_{a}_lower_m'],r[f'margin_{a}_upper_m']) for r in closing) for a in 'xyz'],
                reward_components=components,
                discounted_components={name:sum(gamma**r['control_index']*r.get('reward_'+name,0.) for r in rows) for name in components},
                detection=detection,final=rows[-1],initial_signature=initial,
                ppo_control_steps=len(grouped),physics_samples=len(rows))


def production_check(config,scene,policy,seed,diagnostic_core,rows,saved_csv=None):
    core=JointPositionCore(config,scene);obs,_=core.reset(seed=seed)
    while True:
        action,_=policy.predict(obs,deterministic=True);obs,_,te,tr,_=core.step(action)
        if te or tr:break
    actual=core.trace;diagnostic=diagnostic_core.trace
    np.testing.assert_allclose([r['q'] for r in actual],[r['q'] for r in diagnostic],atol=1e-10)
    np.testing.assert_allclose([r['t'] for r in actual],[r['t'] for r in diagnostic],atol=1e-10)
    np.testing.assert_allclose(core.episode_return,sum(r['reward'] for r in rows),atol=1e-9)
    result={'ordinary_100ms_rollout_matches_split_diagnostic':True,'return_value':float(core.episode_return)}
    if saved_csv:
        old=Trajectory.load(saved_csv).metadata['whole_body_trace']
        np.testing.assert_allclose([r['q'] for r in old],[r['q'] for r in actual],atol=1e-8)
        np.testing.assert_allclose([r['t'] for r in old],[r['t'] for r in actual],atol=1e-8)
        result['saved_evaluation_trace_matches']=True
    return result


def load_script(path):
    with Path(path).open() as f:rows=list(csv.DictReader(line for line in f if not line.startswith('#')))
    targets=np.array([[float(r[f'q{i+1}_target']) for i in range(5)] for r in rows if float(r['t'])>0])
    if not len(targets) or not np.allclose(targets,targets[0],atol=1e-8):raise ValueError('known script must contain a constant joint goal after t=0')
    return targets[0]


def run(model,output,seed=1000,script_arm='runs/joint_camera_smoke_20261115_complete/stage1_scripted_arm.csv',saved_csv='runs/joint_stage1_eval/base_000.csv'):
    import torch
    torch.set_num_threads(1)
    config,settings,scene,config_path=policy_experiment(model)
    if config.observation_mode!='joint_camera_stage1_v1':raise ValueError('Stage 1 model required')
    if abs(config.dt/config.arm_dt-round(config.dt/config.arm_dt))>1e-8:raise ValueError('diagnostic requires integer substeps per control step')
    policy=load_ppo(model,'cpu',56)
    if policy.action_space.shape!=(5,):raise ValueError('five joint actions required')
    out=Path(output);out.mkdir(parents=True,exist_ok=False)
    inputs={str(Path(p).resolve()):hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in (model,config_path,script_arm,*([saved_csv] if saved_csv else []))}
    script_q=load_script(script_arm);cases={};summaries={};snapshot=None
    for mode in ('ppo','no_detection_timeout','script_success'):
        core,rows,snap,initial=run_case(config,scene,policy,mode,seed,script_q)
        cases[mode]=(core,rows);summaries[mode]=summarize(core,rows,settings.gamma,initial)
        if mode=='ppo':snapshot=snap
    if snapshot is None:raise ValueError('PPO did not trigger detection; closure comparison cannot be performed')
    for mode in ('hold_detection_target','hold_detection_actual'):
        core,rows,_,initial=run_case(config,scene,policy,mode,seed,script_q,snapshot)
        cases[mode]=(core,rows);summaries[mode]=summarize(core,rows,settings.gamma,initial)
    for name,(core,rows) in cases.items():
        with torch.no_grad():
            tensor,_=policy.policy.obs_to_tensor(core.observation())
            value=float(policy.policy.predict_values(tensor).cpu().item())
        s=summaries[name]
        bootstrap=discounted_timeout_bootstrap(settings.gamma,s['ppo_control_steps'],value,rows[-1]['truncated'])
        s.update(terminal_critic_value_estimate=value,timeout_bootstrap_contribution=bootstrap,
                 discounted_return_with_timeout_bootstrap=s['discounted_return']+bootstrap)
    signatures=[json.dumps(s['initial_signature'],sort_keys=True) for s in summaries.values()]
    if len(set(signatures))!=1:raise AssertionError('comparison initial states differ')
    check=production_check(config,scene,policy,seed,*cases['ppo'],saved_csv)
    for name,(core,rows) in cases.items():
        cumulative={}
        for row in rows:
            for key,value in list(row.items()):
                if key.startswith('reward_'):
                    cumulative[key]=cumulative.get(key,0.)+value;row['cumulative_'+key]=cumulative[key]
        csv_write(out/(name+'_physics.csv'),rows);csv_write(out/(name+'_controls.csv'),controls(rows))
        core.trajectory().save(out/(name+'_base.csv'))
    reward_table=[]
    for name,s in summaries.items():
        reward_table.append(dict(case=name,outcome=s['outcome'],duration_s=s['duration_s'],return_value=s['return_value'],discounted_return=s['discounted_return'],
                                 terminal_critic_value_estimate=s['terminal_critic_value_estimate'],timeout_bootstrap_contribution=s['timeout_bootstrap_contribution'],
                                 discounted_return_with_timeout_bootstrap=s['discounted_return_with_timeout_bootstrap'],
                                 **s['reward_components'],**{'discounted_'+k:v for k,v in s['discounted_components'].items()}))
    csv_write(out/'reward_comparison.csv',reward_table)
    events=[]
    for name,s in summaries.items():
        for event,r in [('detection',s['detection']),('final',s['final'])]:
            if r is not None:events.append({'case':name,'event':event,**r})
    csv_write(out/'events.csv',events)
    summary=dict(model=str(model),seed=seed,gamma=settings.gamma,control_dt=config.dt,physics_dt=config.arm_dt,verification=check,cases=summaries,
                 branching_time_s=snapshot['core'].drive.time,
                 branch_signature={'q':snapshot['core'].joints.q.tolist(),'qd':snapshot['core'].joints.velocity.tolist(),
                                   'target':snapshot['core'].joint_target.tolist(),'closing_elapsed':snapshot['core'].gripper.elapsed,
                                   'next_policy_time':snapshot['next_policy_time']},
                 interpretation_limits=['Kinematic q_reference equals q_actual; no independent motor/servo dynamics.',
                    'Discount uses gamma per original 100 ms PPO step, including short terminal step.',
                    'No-detection timeout is the explicit initial-joint hold baseline, not every possible timeout path.',
                    'Holding actual q retains current velocity: ordinary acceleration limits still apply.',
                    'Gripper regions shrink during closure; log margins use the actual current aperture.',
                    'Reward ordering among these paths does not prove global PPO optimality.'])
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
    if any(hashlib.sha256(Path(p).read_bytes()).hexdigest()!=h for p,h in inputs.items()):raise AssertionError('input asset changed')
    (out/'input_hashes.json').write_text(json.dumps(inputs,indent=2))
    plots(out,cases,summaries)
    write_report(out,summary)
    print(json.dumps({k:{x:v[x] for x in ('outcome','duration_s','return_value','discounted_return')} for k,v in summaries.items()},indent=2))
    return summary


def plots(out,cases,summaries):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle,Polygon
    rows=cases['ppo'][1];times=[r['t'] for r in rows];detection=summaries['ppo']['detection']['t']
    fig,axes=plt.subplots(5,3,figsize=(15,15),sharex=True)
    for i in range(5):
        for key,label in [('raw_mean','PPO Gaussian mean'),('applied_action','clipped action')]:axes[i,0].plot(times,[r[f'{key}_{i+1}'] for r in rows],label=label)
        for key,label in [('joint_target','absolute target'),('q_reference','reference = actual')]:axes[i,1].plot(times,[r[f'{key}_{i+1}'] for r in rows],label=label)
        for key in ('qd_actual','qdd_actual'):axes[i,2].plot(times,[r[f'{key}_{i+1}'] for r in rows],label=key)
        axes[i,0].set_ylabel(f'joint {i+1}')
    for ax in axes.flat:ax.axvline(detection,color='black',ls=':');ax.grid();ax.legend(fontsize=6)
    for ax in axes[-1]:ax.set_xlabel('time [s]')
    fig.tight_layout();fig.savefig(out/'d1_joint_actions.png');plt.close(fig)
    fig,axes=plt.subplots(3,2,figsize=(13,10),sharex=True)
    for name in ('ppo','hold_detection_target','hold_detection_actual'):
        rr=cases[name][1];tt=[r['t'] for r in rr]
        for j,axis in enumerate('xyz'):
            axes[j,0].plot(tt,[1000*min(r[f'margin_{axis}_lower_m'],r[f'margin_{axis}_upper_m']) for r in rr],label=name)
            axes[j,0].set_ylabel(f'{axis} signed whole-object margin [mm]')
            axes[j,1].plot(tt,[1000*r[f'object_center_{axis}'] for r in rr],label=name);axes[j,1].set_ylabel(f'object EE-relative {axis} [mm]')
    for ax in axes.flat:ax.axvline(detection,color='black',ls=':');ax.axhline(0,color='gray');ax.grid();ax.legend(fontsize=7)
    for ax in axes[-1]:ax.set_xlabel('time [s]')
    fig.tight_layout();fig.savefig(out/'d2_d4_margins.png');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for name in ('ppo','no_detection_timeout','script_success'):
        rr=cases[name][1];rewards=np.array([r['reward'] for r in rr]);tt=[r['t'] for r in rr]
        axes[0].plot(tt,np.cumsum(rewards),label=name);axes[1].plot(tt,np.cumsum([summaries[name]['gamma']**r['control_index']*r['reward'] for r in rr]),label=name)
    for ax,title in zip(axes,('undiscounted return','PPO-step discounted return')):ax.set(xlabel='time [s]',title=title);ax.legend();ax.grid()
    fig.tight_layout();fig.savefig(out/'d3_rewards.png');plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(15,9))
    eventrows=[('detection',summaries['ppo']['detection']),('closing',min(rows,key=lambda r:abs(r['t']-(detection+.18)))),('closure complete',rows[-1])]
    for column,(label,r) in enumerate(eventrows):
        for row,(a,b) in enumerate(((0,1),(1,2))):
            ax=axes[row,column]
            for prefix,color in [('sensor','cyan'),('grasp','green'),('static_grasp','purple')]:
                lo=np.array([r[f'{prefix}_low_{axis}'] for axis in 'xyz'])*1000;hi=np.array([r[f'{prefix}_high_{axis}'] for axis in 'xyz'])*1000
                ax.add_patch(Rectangle((lo[a],lo[b]),hi[a]-lo[a],hi[b]-lo[b],fill=False,color=color,label=prefix,ls='--' if prefix=='static_grasp' else '-'))
            points=np.array([[r[f'corner_{i}_{axis}']*1000 for axis in 'xyz'] for i in range(8)])
            from .camera import convex_hull
            ax.add_patch(Polygon(convex_hull(points[:,[a,b]]),color='orange',alpha=.5,label='object OBB projection'))
            ax.scatter(1000*r[f'object_center_{"xyz"[a]}'],1000*r[f'object_center_{"xyz"[b]}'],color='red',s=15)
            ax.autoscale_view();ax.set(aspect='equal',xlabel=f'{"xyz"[a]} [mm]',ylabel=f'{"xyz"[b]} [mm]',title=f'{label}: {r["t"]:.2f} s');ax.legend(fontsize=6);ax.grid()
    fig.tight_layout();fig.savefig(out/'d5_regions.png');plt.close(fig)


def write_report(out,s):
    a=s['cases']['ppo'];detect=a['detection'];last=a['final']
    lines=['# Stage 1 D1–D6 failure diagnostics','',
        'Production models, settings, rewards and controller sources were not changed. No PPO learning.',
        '',f"Verification: {s['verification']}",
        'q_reference equals q_actual in the current kinematic plant; there is no independently simulated motor tracking delay.',
        '', '## Reward comparison', '', '| Case | Outcome | Time [s] | Return | Discounted return |','|---|---|---:|---:|---:|']
    for name,v in s['cases'].items():lines.append(f"| {name} | {v['outcome']} | {v['duration_s']:.3f} | {v['return_value']:.6f} | {v['discounted_return']:.6f} |")
    lines += ['',f"Discount: gamma={s['gamma']} per {s['control_dt']} s PPO step. Physics samples are grouped before discounting. Potential progress terms in joint_core are plain differences without gamma inside the shaping term.",
              'Timeout has no separate failure penalty in the current environment; closing failure has the configured failure penalty. Check the component CSV, rather than assuming all failures have the same penalty.',
              '', '## Detection and closure geometry', '']
    for name,r in [('detection',detect),('closure complete',last)]:
        centre=[r[f'object_center_{x}'] for x in 'xyz'];margin=[min(r[f'margin_{x}_lower_m'],r[f'margin_{x}_upper_m']) for x in 'xyz']
        lines.append(f"- {name} at {r['t']:.3f} s: relative centre {centre} m; whole-object xyz margins {margin} m; static closure possible={r['static_closure_possible']}; orientation_ok={r['orientation_ok']}; escaped={r['escaped']}.")
    lines += ['',f"PPO raw Gaussian means outside [-1,1]: {a['raw_policy_outside_box_fraction']:.1%} of control-update/joint pairs. Clipping precedes the linear joint mapping; the mapping itself adds no unintended saturation."]
    b=s['cases']['no_detection_timeout'];c=s['cases']['script_success']
    lines += [f"Success reward ordering confirmed: {c['return_value']>a['return_value'] and c['return_value']>b['return_value']}. Early failure beats the explicit no-detection hold baseline: {a['return_value']>b['return_value']} (undiscounted), {a['discounted_return']>b['discounted_return']} (discounted)."]
    lines += [f"SB3 time-limit handling: terminal critic estimate {b['terminal_critic_value_estimate']:.6f}; gamma^N bootstrap {b['timeout_bootstrap_contribution']:.6f}; adjusted timeout return {b['discounted_return_with_timeout_bootstrap']:.6f}. This is an estimate from the saved critic, not a true future return or a reconstruction of training-time advantages."]
    lines += ['', '## Interpretation',
        '- Detection tests overlap of object geometry with a larger region; grasp requires containment of every corner in a smaller, closing aperture. Detection is not proof of immediate grasp readiness.',
        '- Detection starts physical closure immediately, as specified. The diagnostic holds do not modify this state machine or the production policy.',
        '- Compare hold_detection_target with ppo for goal-update effects; compare hold_detection_actual for acceleration-limited braking, not instantaneous freezing.',
        '- Joint saturation must be attributed using raw_mean, applied_action and target_at_limit columns; do not infer it from q_target alone.',
        '- A return higher than one explicit timeout path only supports a local reward tradeoff hypothesis. It is not a proof of globally optimal early failure.',
        '- Candidate improvements after review: retain immediate sensor-triggered closing, train feasible centering/velocity control during closing, improve task initialization/target range, then audit the reward tradeoff. None enabled here.',
        '', '## Data',
        '- *_physics.csv: 20 ms states, raw PPO means/std, action clipping, joint goals/reference/actual, limits, object corners, signed margins, regions and rewards.',
        '- *_controls.csv: original 100 ms control grouping and reward sums.',
        '- reward_comparison.csv: each component undiscounted and discounted totals.',
        '- summary.json: event states and exact cloned-branch signature.',
        '- d1_joint_actions.png, d2_d4_margins.png, d3_rewards.png, d5_regions.png.',
        '', '## Limits']+[f'- {x}' for x in s['interpretation_limits']]
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',default='runs/joint_stage1_run/best/best_model.zip')
    p.add_argument('--output',required=True);p.add_argument('--seed',type=int,default=1000)
    p.add_argument('--script-arm',default='runs/joint_camera_smoke_20261115_complete/stage1_scripted_arm.csv')
    p.add_argument('--saved-csv',default='runs/joint_stage1_eval/base_000.csv',help='use empty string to skip saved-trace equality check')
    a=p.parse_args();run(a.model,a.output,a.seed,a.script_arm,a.saved_csv)


if __name__=='__main__':main()
