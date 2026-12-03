"""Offline D1--D5 diagnostics. Never modifies the production controller or PPO.

All transforms are base_link -> Gripper_Base_Link, R = Rz(yaw) Ry(pitch)
Rx(roll). Lengths: m, angles: rad, time: s. Numerical failure is not a
certificate of infeasibility. Run with --help; no learning or simulator rollout.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from .arm import ArmModel, transform, rpy, rotation_log
from .config import WholeBodyConfig
from .motion import PoseTrajectory, JointTrajectory
from ...manipulator_environment import wrap_angle


def residual(arm, q, target):
    actual = arm.fk(q)
    return np.r_[target[:3, 3] - actual[:3, 3],
                 rotation_log(target[:3, :3] @ actual[:3, :3].T)]


def measures(arm, q, target):
    e = residual(arm, q, target)
    angles = np.array([wrap_angle(x) for x in rpy(arm.fk(q)[:3, :3]) - rpy(target[:3, :3])])
    return dict(position_error_m=float(np.linalg.norm(e[:3])),
                orientation_error_rad=float(np.linalg.norm(e[3:])),
                roll_error_rad=float(angles[0]), pitch_error_rad=float(angles[1]),
                yaw_error_rad=float(angles[2]))


def dls(arm, target, seed, iterations=22, weights=(1, 1, 1, .08, .25, .25), primary=False):
    """Instrumented production-equivalent DLS; full target can retain FK roll.

    primary=True is an experimental five-coordinate residual (xyz,pitch,yaw),
    explicitly drops roll and is NOT a production replacement.
    Returns final search q even on failure, unlike the safe production return.
    """
    q = np.clip(np.asarray(seed, float), arm.lower, arm.upper)
    weights = np.asarray(weights, float)
    def errors(value):
        if not primary:
            return residual(arm, value, target)
        actual = arm.fk(value)
        angles = rpy(actual[:3, :3]); desired = rpy(target[:3, :3])
        return np.r_[target[:3, 3]-actual[:3, 3],
                     wrap_angle(desired[1]-angles[1]), wrap_angle(desired[2]-angles[2])]
    if primary:
        weights = np.array([1, 1, 1, .25, .25])
    outside = np.linalg.norm(target[:3, 3]-arm.mount[:3, 3]) > arm.outer_radius+1e-9
    if outside:
        iterations = 0
    reason = 'outside_bound' if outside else 'iteration_limit'; used = 0
    for used in range(1, iterations+1):
        error = errors(q); norm = np.linalg.norm(error*weights)
        if norm < 1e-6:
            reason = 'weighted_tolerance'; break
        jac = np.column_stack([(errors(q+np.eye(5)[i]*1e-5)-error)/1e-5 for i in range(5)])*weights[:, None]
        try:
            step = -np.linalg.solve(jac.T@jac+1e-4*np.eye(5), jac.T@(error*weights))
        except np.linalg.LinAlgError:
            reason = 'linear_solve_failure'; break
        if not np.isfinite(step).all():
            reason = 'nonfinite_step'; break
        step *= min(1., .2/max(np.linalg.norm(step), 1e-15))
        for scale in (1., .5, .2, .05):
            candidate = np.clip(q+step*scale, arm.lower, arm.upper)
            if np.linalg.norm(errors(candidate)*weights) < norm:
                q = candidate; break
        else:
            reason = 'no_descent'; break
    m = measures(arm, q, target)
    c = arm.config
    primary_ok = m['position_error_m'] <= c.ik_position_tolerance and np.hypot(m['pitch_error_rad'], m['yaw_error_rad']) <= c.ik_angle_tolerance
    m.update(q=q, primary_ok=bool(primary_ok), strict_ok=bool(primary_ok and abs(m['roll_error_rad']) <= c.roll_tolerance),
             iterations=used, stop_reason=reason,
             joint_bound_active=bool(np.any(np.isclose(q, arm.lower, atol=1e-5) | np.isclose(q, arm.upper, atol=1e-5))))
    return m


def csv_write(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(rows)


def flat_result(result):
    return {**{k: v for k, v in result.items() if k != 'q'},
            **{f'candidate_q{i+1}': float(v) for i, v in enumerate(result['q'])}}


def load_targets(path, count):
    """Read recorded policy outputs, not newly sampled actions or new PPO rollouts."""
    with Path(path).open(encoding='utf-8') as f:
        rows = list(csv.DictReader(line for line in f if not line.startswith('#')))
    indices = np.unique(np.linspace(1, len(rows)-1, min(count, len(rows)-1), dtype=int))
    targets = []
    for i in indices:
        row = rows[i]
        for stage, prefix in [('raw', 'raw_target_'), ('smoothed', 'command_')]:
            pose = np.array([float(row[prefix+n]) for n in ('x','y','z','pitch','yaw')])
            targets.append(dict(index=int(i), t=float(row['t']), stage=stage, pose=pose,
                                q=np.array([float(row[f'q{j+1}']) for j in range(5)])))
    return targets


def reachable_endpoint(arm, sign):
    """Construct a local FK witness, keeping height/roll by joint projection.

    Shoulder yaw and elbow twist vary; shoulder bend and wrist twist correct
    height/roll. This is an offline test fixture, not a new arm controller.
    """
    q=np.array(arm.config.initial_q);q[0]+=.12*sign;q[3]+=.06*sign
    home=arm.fk(arm.config.initial_q);height=home[2,3]
    def constraint(value):
        t=arm.fk(value)
        return np.array([t[2,3]-height,wrap_angle(rpy(t[:3,:3])[0])])
    for _ in range(20):
        error=constraint(q)
        if np.linalg.norm(error)<1e-10:break
        j=np.column_stack([(constraint(q+np.eye(5)[i]*1e-5)-error)/1e-5 for i in (1,4)])
        q[[1,4]]-=np.linalg.solve(j,error)
    if np.linalg.norm(constraint(q))>1e-8 or np.any(q<arm.lower) or np.any(q>arm.upper):
        raise RuntimeError('Reachable tracking fixture failed height/roll validation')
    return q


def tracking(arm, seconds=4.):
    """Known reachable FK endpoints with changed pitch/yaw, same height/roll.

    First half holds a positive perturbation, second half a negative one.
    Smoother paths between reachable endpoints need not be reachable.
    The oracle bypasses Cartesian interpolation and IK, NOT the joint limiter.
    """
    c=arm.config; dt=c.arm_dt; rows=[]
    endpoints={sign:reachable_endpoint(arm,sign) for sign in (-1,1)}
    for mode in ('production', 'extended_dls', 'extended_fast_joints', 'joint_oracle'):
        q=np.array(c.initial_q); initial=arm.fk(q); angles=rpy(initial[:3,:3])
        smoother=PoseTrajectory(np.r_[initial[:3,3],angles[1:]],c)
        joints=JointTrajectory(q,arm.lower,arm.upper,c.joint_speed*(4 if mode=='extended_fast_joints' else 1),
                               c.joint_acceleration*(4 if mode=='extended_fast_joints' else 1))
        for i in range(int(round(seconds/dt))):
            t=(i+1)*dt; endpoint=endpoints[1 if t<=seconds/2 else -1]
            raw=arm.fk(endpoint); ra=rpy(raw[:3,:3]); pose=np.r_[raw[:3,3],ra[1:]]
            command, cv, ca=smoother.step(pose,dt); target=transform(command[:3],(0,command[3],command[4]))
            result=dls(arm,target,joints.q,iterations=22 if mode=='production' else 100)
            if mode=='production':
                prod=arm.solve(command,joints.q); accepted=prod['accepted']; desired=prod['q']
            else:
                accepted=result['primary_ok'] and (c.allow_roll_residual or result['strict_ok'])
                desired=result['q'] if accepted else joints.q.copy()
            if mode=='joint_oracle':
                desired=endpoint; accepted=True
            q,qd,qdd=joints.step(desired,dt); actual=arm.fk(q)
            row=dict(mode=mode,t=t,accepted=bool(accepted),candidate_position_error_m=result['position_error_m'],
                     candidate_orientation_error_rad=result['orientation_error_rad'],
                     actual_roll_rad=float(rpy(actual[:3,:3])[0]),
                     raw_position_error_m=float(np.linalg.norm(raw[:3,3]-actual[:3,3])),
                     command_speed=float(np.linalg.norm(cv[:3])), command_acceleration=float(np.linalg.norm(ca[:3])),
                     joint_speed=float(np.max(abs(qd))),joint_acceleration=float(np.max(abs(qdd))),
                     **measures(arm,q,target))
            for prefix, value in [('raw',pose),('command',command),('q',q),('qd',qd),('qdd',qdd),('ik_q',desired)]:
                row.update({f'{prefix}_{j}':float(v) for j,v in enumerate(value)})
            actual_pose=np.r_[actual[:3,3],rpy(actual[:3,:3])]
            row.update({f'actual_{j}':float(v) for j,v in enumerate(actual_pose)})
            rows.append(row)
    return rows


def distribution(values):
    a=np.asarray(values,float)
    return dict(mean=float(np.mean(a)),median=float(np.median(a)),p95=float(np.percentile(a,95)),maximum=float(np.max(a)))


def run(output, arm_csv, samples=12, seed=42, seconds=4., config_path=None):
    out=Path(output)
    out.mkdir(parents=True,exist_ok=False)  # protect past diagnostic outputs
    if config_path:
        from ..configs import load_config
        c=load_config(config_path)[0]
        if not isinstance(c,WholeBodyConfig):raise ValueError('whole-body configuration required')
    else:
        c=WholeBodyConfig()
    arm=ArmModel(c);rng=np.random.default_rng(seed)
    qset=rng.uniform(arm.lower,arm.upper,(samples,5)); qset[0]=c.initial_q
    np.savez(out/'fixed_inputs.npz',q=qset,seed=seed)
    fkrows=[]; reach=[]
    for i,q in enumerate(qset):
        target=arm.fk(q);angles=rpy(target[:3,:3])
        reach.append(dict(index=i,**{f'q{j+1}':float(v) for j,v in enumerate(q)},
                          **dict(zip(('x','y','z','roll','pitch','yaw'),map(float,np.r_[target[:3,3],angles])))))
        for initial_name, initial in [('exact',q),('perturbed',np.clip(q+rng.normal(0,.1,5),arm.lower,arm.upper)),('home',np.array(c.initial_q)),('home_extended',np.array(c.initial_q))]:
            for constraint in ('full_fk_pose','production_roll_zero'):
                desired=target if constraint=='full_fk_pose' else transform(target[:3,3],(0,angles[1],angles[2]))
                result=dls(arm,desired,initial,iterations=150 if initial_name=='home_extended' else 22)
                fkrows.append(dict(index=i,initial=initial_name,constraint=constraint,
                    source_roll_rad=float(angles[0]),joint_angle_error_rad=float(np.linalg.norm([wrap_angle(x) for x in result['q']-q])),
                    **flat_result(result)))
    csv_write(out/'d1_fk_ik.csv',fkrows);csv_write(out/'fk_pose_samples.csv',reach)
    targets=load_targets(arm_csv,samples);comparison=[];targetrows=[]
    with Path(arm_csv).open(encoding='utf-8') as f:
        all_count=sum(1 for line in f if not line.startswith('#'))-1
    all_targets=load_targets(arm_csv,all_count)
    fullrows=[]
    for item in all_targets:
        pose=item['pose']
        fullrows.append(dict(index=item['index'],t=item['t'],stage=item['stage'],roll=0.,
            outside_bound=bool(np.linalg.norm(pose[:3]-arm.mount[:3,3])>arm.outer_radius+1e-9),
            **dict(zip(('x','y','z','pitch','yaw'),map(float,pose)))))
    csv_write(out/'all_recorded_targets.csv',fullrows)
    for item in targets:
        pose=item['pose'];target=transform(pose[:3],(0,pose[3],pose[4]));outside=np.linalg.norm(pose[:3]-arm.mount[:3,3])>arm.outer_radius+1e-9
        targetrows.append(dict(index=item['index'],t=item['t'],stage=item['stage'],roll=0.,
                              **dict(zip(('x','y','z','pitch','yaw'),map(float,pose)))))
        for variant in ('production', 'extended_dls', 'multistart', 'equal_orientation', 'relaxed_roll', 'position_only'):
            if variant=='production':
                result=dls(arm,target,item['q']); prod=arm.solve(pose,item['q'])
                status=prod['status']; accepted=prod['accepted']
                # Both residuals must describe the same final search point.
                if not np.isclose(result['position_error_m'],prod['position_error_m'],atol=1e-10):
                    raise AssertionError('Instrumented DLS differs from production')
            else:
                seeds=[item['q']]
                if variant=='multistart':seeds += [np.array(c.initial_q),qset[item['index']%samples]]
                results=[dls(arm,target,s,iterations=100,
                             weights=(1,1,1,0,0,0) if variant=='position_only' else (1,1,1,.25,.25,.25) if variant=='equal_orientation' else (1,1,1,.08,.25,.25),
                             primary=variant=='relaxed_roll') for s in seeds]
                result=min(results,key=lambda r:(not r['strict_ok'],not r['primary_ok'],r['position_error_m']+.25*r['orientation_error_rad']))
                accepted=result['primary_ok'] and (c.allow_roll_residual or result['strict_ok']) and not outside
                status='outside_bound' if outside else 'strict_witness' if result['strict_ok'] else 'roll_relaxed_witness' if accepted else 'unresolved_numerical'
            comparison.append(dict(index=item['index'],t=item['t'],stage=item['stage'],variant=variant,
                                   outside_bound=bool(outside),accepted=bool(accepted),status=status,**flat_result(result)))
    csv_write(out/'policy_targets.csv',targetrows);csv_write(out/'d2_d3_ik_comparison.csv',comparison)
    classification=[]
    for item in targets:
        group=[r for r in comparison if r['index']==item['index'] and r['stage']==item['stage']]
        category=('proven_outer_bound' if group[0]['outside_bound'] else
                  'strict_solution_found' if any(r['strict_ok'] for r in group) else
                  'roll_constraint_conflict_supported' if any(r['primary_ok'] for r in group) else
                  'position_witness_orientation_unresolved' if any(r['position_error_m']<=c.ik_position_tolerance for r in group) else 'unresolved_numerical_or_constraints')
        classification.append(dict(index=item['index'],stage=item['stage'],category=category,
                                   bound_active_any=any(r['joint_bound_active'] for r in group)))
    csv_write(out/'d2_evidence_categories.csv',classification)
    track=tracking(arm,seconds);csv_write(out/'d4_tracking.csv',track)
    rollrows=[]
    home=arm.fk(c.initial_q);home_angles=rpy(home[:3,:3])
    for pitch in (-.15,0.,.15):
        for yaw in (-.3,0.,.3):
            target=transform(home[:3,3],(0,pitch,home_angles[2]+yaw))
            result=dls(arm,target,c.initial_q,iterations=100)
            rollrows.append(dict(target_pitch=pitch,target_yaw=home_angles[2]+yaw,
                                 actual_roll=float(rpy(arm.fk(result['q'])[:3,:3])[0]),**flat_result(result)))
    csv_write(out/'d5_roll_grid.csv',rollrows)
    # Full 6x5 task Jacobian rank and local left-nullspace incompatibility.
    q=np.array(c.initial_q);base=arm.fk(q);jac=np.column_stack([-residual(arm,q+np.eye(5)[j]*1e-5,base)/1e-5 for j in range(5)])
    u,s,_=np.linalg.svd(jac,full_matrices=True)
    def height_roll(value):
        t=arm.fk(value);return np.array([t[2,3],rpy(t[:3,:3])[0]])
    constraints=np.column_stack([(height_roll(q+np.eye(5)[j]*1e-5)-height_roll(q))/1e-5 for j in range(5)])
    summary=dict(seed=seed,samples=samples,source=str(Path(arm_csv).resolve()),
        source_sha256=hashlib.sha256(Path(arm_csv).read_bytes()).hexdigest(),urdf_sha256=arm.hash,
        config_source=str(config_path) if config_path else 'WholeBodyConfig defaults',
        all_recorded_target_count=len(fullrows),all_recorded_outer_bound_count=sum(r['outside_bound'] for r in fullrows),
        frame='base_link -> Gripper_Base_Link',rotation='Rz(yaw) Ry(pitch) Rx(roll); roll=0 in base_link',
        limits='URDF continuous; +/-pi operational limits, not hardware limits',
        d1={},d2_categories=dict(Counter(r['category'] for r in classification)),d3={},d4={},
        d5=dict(strict_success_rate=float(np.mean([r['strict_ok'] for r in rollrows])),
                actual_roll=distribution([abs(r['actual_roll']) for r in rollrows])),
        jacobian_rank=int(np.linalg.matrix_rank(jac,tol=1e-6)),singular_values=s.tolist(),left_nullspace=u[:,5].tolist(),
        height_roll_constraint_rank=int(np.linalg.matrix_rank(constraints,tol=1e-6)),
        limitations=['Small finite sample; no global infeasibility proof except outer sphere.',
                      'FK targets with nonzero roll are changed by production roll=0 interface.',
                      'Full SO(3) log minimized with world-axis weights; acceptance uses Euler pitch/yaw.',
                      'Joint angle difference is not a unique IK correctness criterion.',
                      'Fixed-base kinematics only; collision and physical grasp not evaluated.',
                      'Tracking uses reachable fixed-height endpoints; interpolated Cartesian path may leave manifold.'])
    for constraint in ('full_fk_pose','production_roll_zero'):
        summary['d1'][constraint]={}
        for initial in ('exact','perturbed','home','home_extended'):
            rows=[r for r in fkrows if r['constraint']==constraint and r['initial']==initial]
            summary['d1'][constraint][initial]=dict(strict_success_rate=float(np.mean([r['strict_ok'] for r in rows])),
                position_error=distribution([r['position_error_m'] for r in rows]),orientation_error=distribution([r['orientation_error_rad'] for r in rows]))
    for variant in dict.fromkeys(r['variant'] for r in comparison):
        rows=[r for r in comparison if r['variant']==variant]
        summary['d3'][variant]=dict(acceptance_rate=float(np.mean([r['accepted'] for r in rows])),
            strict_rate=float(np.mean([r['strict_ok'] and not r['outside_bound'] for r in rows])),
            statuses=dict(Counter(r['status'] for r in rows)),position_error=distribution([r['position_error_m'] for r in rows]),
            orientation_error=distribution([r['orientation_error_rad'] for r in rows]))
    for mode in dict.fromkeys(r['mode'] for r in track):
        rows=[r for r in track if r['mode']==mode]
        summary['d4'][mode]=dict(ik_acceptance_rate=float(np.mean([r['accepted'] for r in rows])),
            command_tracking_error=distribution([r['position_error_m'] for r in rows]),
            endpoint_tracking_error=distribution([r['raw_position_error_m'] for r in rows]),
            roll_error=distribution([abs(r['actual_roll_rad']) for r in rows]),
            joint_speed_max=max(r['joint_speed'] for r in rows),joint_acceleration_max=max(r['joint_acceleration'] for r in rows))
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
    plots(out,reach,targetrows,comparison,track)
    report(out,summary)
    return summary


def plots(out, reach, targets, comparison, track):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for rows,label in [(reach,'sampled FK (not exhaustive)'),([r for r in targets if r['stage']=='raw'],'policy raw'),([r for r in targets if r['stage']=='smoothed'],'smoothed')]:
        axes[0].scatter([r['x'] for r in rows],[r['y'] for r in rows],label=label,s=15)
        axes[1].scatter([r['pitch'] for r in rows],[wrap_angle(r['yaw']) for r in rows],label=label,s=15)
    axes[0].set(xlabel='body x [m]',ylabel='body y [m]');axes[1].set(xlabel='pitch [rad]',ylabel='yaw [rad]')
    for ax in axes:ax.legend(fontsize=7);ax.grid()
    fig.tight_layout();fig.savefig(out/'d2_pose_distribution.png');plt.close(fig)
    fig,axes=plt.subplots(2,1,figsize=(10,7))
    for variant in dict.fromkeys(r['variant'] for r in comparison):
        rows=[r for r in comparison if r['variant']==variant]
        for ax,key in zip(axes,('position_error_m','orientation_error_rad')):
            ax.plot([r[key] for r in rows],'.-',label=variant);ax.set_ylabel(key);ax.grid();ax.legend(fontsize=7)
    axes[-1].set_xlabel('same target index (raw / smoothed interleaved)');fig.tight_layout();fig.savefig(out/'d3_residuals.png');plt.close(fig)
    fig,axes=plt.subplots(4,2,figsize=(13,12))
    keys=['position_error_m','raw_position_error_m','pitch_error_rad','yaw_error_rad','actual_roll_rad','candidate_position_error_m','joint_speed','joint_acceleration']
    for mode in dict.fromkeys(r['mode'] for r in track):
        rows=[r for r in track if r['mode']==mode]
        for ax,key in zip(axes.flat,keys):
            ax.plot([r['t'] for r in rows],[r[key] for r in rows],label=mode);ax.set(xlabel='time [s]',ylabel=key);ax.grid()
    axes[0,0].legend(fontsize=7);fig.tight_layout();fig.savefig(out/'d4_tracking.png');plt.close(fig)
    fig,axes=plt.subplots(5,1,figsize=(11,12),sharex=True)
    rows=[r for r in track if r['mode']=='production']
    for j,(ax,label) in enumerate(zip(axes,('x [m]','y [m]','z [m]','pitch [rad]','yaw [rad]'))):
        for prefix,idx in [('raw',j),('command',j),('actual',j if j<3 else j+1)]:
            values=[r[f'{prefix}_{idx}'] for r in rows]
            if j==4:values=np.unwrap(values)
            ax.plot([r['t'] for r in rows],values,label=prefix)
        ax.set_ylabel(label);ax.grid();ax.legend(fontsize=7)
    axes[-1].set_xlabel('time [s]');fig.tight_layout();fig.savefig(out/'d4_pose_stages.png');plt.close(fig)


def report(out,s):
    lines=['# Fixed-base arm diagnostics D1–D5','',
           'No production controller, PPO settings, rewards, or models changed. No learning performed.',
           '',f"Frame: {s['frame']}. Rotation: {s['rotation']}.",
           f"Jacobian rank: {s['jacobian_rank']} / 6 constraints, 5 joints. Height/roll constraint rank at home: {s['height_roll_constraint_rank']}.",
           'At home, fixed height and roll impose two independent constraints on five joints, leaving three local freedoms. Four independent x/y/pitch/yaw commands therefore generally overparameterize the feasible local manifold. This local rank argument does not prove infeasibility of an individual target.',
           '', '## D1 FK / IK', '']
    for constraint,groups in s['d1'].items():
        for name,value in groups.items():lines.append(f"- {constraint}, {name}: strict success {value['strict_success_rate']:.1%}; mean position residual {value['position_error']['mean']:.6f} m; SO(3) {value['orientation_error']['mean']:.6f} rad.")
    lines+=['','Full FK pose tests retain source roll. Production tests replace it with zero; these are different tasks. Full-FK exact seed must reproduce all samples. Different IK joint solutions are not necessarily incorrect.','', '## D2 / D3 policy targets','',str(s['d2_categories']),'']
    for name,v in s['d3'].items():lines.append(f"- {name}: accepted {v['acceptance_rate']:.1%}; strict {v['strict_rate']:.1%}; mean final search residual {v['position_error']['mean']:.4f} m / {v['orientation_error']['mean']:.4f} rad.")
    lines+=['','Only outer-sphere rejection proves infeasibility here. Active operational bounds are evidence, not proof of a joint-limit-caused failure. Relaxed-roll success supports constraint competition, not global impossibility. Extended iterations, multiple starts, and equal orientation weights are compared separately.','', '## D4 tracking','']
    for name,v in s['d4'].items():lines.append(f"- {name}: IK accepted {v['ik_acceptance_rate']:.1%}; mean command / endpoint error {v['command_tracking_error']['mean']:.5f} / {v['endpoint_tracking_error']['mean']:.5f} m; max roll {v['roll_error']['maximum']:.5f} rad; joint speed / acceleration maxima {v['joint_speed_max']:.4f} / {v['joint_acceleration_max']:.4f}.")
    lines+=['','The joint oracle bypasses smoothing/IK; fast-joint mode changes limits only for diagnosis. Neither is a proposed deployment controller. All targets and signals are in d4_tracking.csv.',
            '', '## D5 Roll', '',f"Fixed-position pitch/yaw grid strict success: {s['d5']['strict_success_rate']:.1%}; maximum actual roll: {s['d5']['actual_roll']['maximum']:.5f} rad. All 9 residuals in d5_roll_grid.csv. Failure is not an infeasibility proof.",
            '', '## Implementation issues and next steps','',
            '- Production residual weights act on base-frame rotation-vector axes, while acceptance uses Euler pitch/yaw and optional roll relaxation. These are different objectives.',
            '- Production solve returns safe previous q on failure; reported residual belongs to the discarded final search candidate. Diagnostic CSV preserves both the candidate and applied IK command.',
            '- IK is re-seeded from actual joint q each 20 ms, with 22 iterations. Independent Cartesian smoothing may leave the reachable manifold even between feasible endpoints.',
            '- Joint slew may lag IK and transiently violate roll; Cartesian command speed limits do not bound actual FK speed/acceleration.',
            '- Next: verify constrained reachable targets first, then compare consistent pose residual/acceptance and continuity-aware IK with explicit task priority. Do not tune PPO until this execution chain is validated.',
            '- No production fix is enabled by this diagnostic. Check actual residual and tracking distributions before selecting a solver.',
            '', '## Limits','']+[f'- {x}' for x in s['limitations']]
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm-csv',default='runs/b1_eval/policy_only/arm_000.csv')
    parser.add_argument('--output',default='runs/arm_diagnostics')
    parser.add_argument('--config',default='runs/b1_run/experiment.json',help='recorded experiment configuration')
    parser.add_argument('--samples',type=int,default=12)
    parser.add_argument('--seconds',type=float,default=4.)
    parser.add_argument('--seed',type=int,default=42)
    args=parser.parse_args()
    if args.samples<2 or not np.isfinite(args.seconds) or args.seconds<.1:parser.error('samples >= 2, seconds >= .1 required')
    summary=run(args.output,args.arm_csv,args.samples,args.seed,args.seconds,args.config)
    print(json.dumps({k:summary[k] for k in ('d2_categories','d3','d4')},indent=2))


if __name__=='__main__':main()
