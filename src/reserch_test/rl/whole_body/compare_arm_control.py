"""Four-way offline comparison on the original D1--D5 inputs. No PPO learning."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from .arm import ArmModel,transform,rpy,rotation_log
from .feasible_arm import PoseProjector,ConsistentIK,FeasibleArmController,pose5
from .motion import JointTrajectory
from .arm_diagnostics import load_targets,csv_write,distribution,dls,measures
from ..configs import load_config
from ...manipulator_environment import wrap_angle


VARIANTS={'current':(False,False),'projection_only':(True,False),
          'ik_only':(False,True),'projection_and_ik':(True,True)}


def compare_fk(arm,fk_inputs):
    qset=np.load(fk_inputs)['q'];rng=np.random.default_rng(42);rows=[];ik=ConsistentIK(arm)
    # Repeat the original random draw before perturbations, for a reproducible
    # near-seed test with the same +/-0.1 rad normal perturbation convention.
    rng.uniform(arm.lower,arm.upper,qset.shape)
    for i,q in enumerate(qset):
        target=arm.fk(q)
        for initial_name,seed in [('exact',q),('perturbed',np.clip(q+rng.normal(0,.1,5),arm.lower,arm.upper)),('home',np.array(arm.config.initial_q))]:
            for variant in ('current','improved'):
                begin=time.perf_counter()
                if variant=='current':
                    result=dls(arm,target,seed);accepted=result['strict_ok'];solution=result['q']
                else:
                    result=ik.solve(target,seed);accepted=result['accepted'];solution=result['q']
                rows.append(dict(index=i,variant=variant,initial=initial_name,accepted=bool(accepted),seconds=time.perf_counter()-begin,
                                 **measures(arm,solution,target)))
    return rows


def run(output,config,arm_csv,fk_inputs,samples=12,hold_seconds=.2):
    out=Path(output);out.mkdir(parents=True,exist_ok=False)
    c=load_config(config)[0];arm=ArmModel(c);projector=PoseProjector(arm);ik=ConsistentIK(arm)
    targets=load_targets(arm_csv,samples);snapshot=[];track=[];roundtrips=[]
    for variant,(use_projection,use_ik) in VARIANTS.items():
        for item in targets:
            begin=time.perf_counter();raw=item['pose'];q=item['q']
            projection=projector.project(raw,q,np.array(c.initial_q)) if use_projection else None
            command=projection['pose'] if use_projection else raw
            t=projection['transform'] if use_projection else transform(raw[:3],(0,*raw[3:]))
            solved=ik.solve(t,q,witness=projection['q'] if use_projection else None) if use_ik else arm.solve(command,q)
            actual=arm.fk(solved['q']);a=rpy(actual[:3,:3])
            residual=measures(arm,solved['q'],t);raw_errors=measures(arm,solved['q'],transform(raw[:3],(0,*raw[3:])))
            row=dict(variant=variant,index=item['index'],stage=item['stage'],source_time=item['t'],accepted=solved['accepted'],
                status=solved['status'],seconds=time.perf_counter()-begin,**residual,
                height_error_m=float(actual[2,3]-c.ee_height),actual_roll_rad=float(a[0]),
                raw_position_error_m=raw_errors['position_error_m'],raw_orientation_error_rad=raw_errors['orientation_error_rad'],
                projection_change_m=0. if projection is None else projection['position_change_m'],
                projection_pitch_change_rad=0. if projection is None else projection['pitch_change_rad'],
                projection_yaw_change_rad=0. if projection is None else projection['yaw_change_rad'],
                certified=False if projection is None else projector.certified(projection['q']),
                joint_command_delta_rad=float(np.linalg.norm(solved['q']-q)))
            for prefix,values in [('raw',raw),('reference',command),('actual',np.r_[actual[:3,3],a]),('ik_q',solved['q'])]:
                row.update({f'{prefix}_{j}':float(v) for j,v in enumerate(values)})
            snapshot.append(row)
        # Same fixed base and same initial joints, replay same sampled raw outputs.
        # This is a short synthetic hold sequence, NOT the original time-scale rollout.
        controller=FeasibleArmController(arm,c.initial_q,use_projection,use_ik)
        joints=JointTrajectory(c.initial_q,arm.lower,arm.upper,c.joint_speed,c.joint_acceleration)
        previous_q=np.array(c.initial_q);steps=max(1,int(round(hold_seconds/c.arm_dt)));i=0
        for item in [x for x in targets if x['stage']=='raw']:
            for _ in range(steps):
                previous_velocity=controller.velocity.copy()
                result=controller.step(item['pose'],joints.q,c.arm_dt)
                desired=result['ik']['q'];q,qd,qdd=joints.step(desired,c.arm_dt);actual=arm.fk(q)
                reference=transform(result['command'][:3],(0,*result['command'][3:]))
                # With projection, reference has tiny nonzero certified roll.
                if use_projection:reference=arm.fk(controller.reference_q)
                rawt=transform(item['pose'][:3],(0,*item['pose'][3:]))
                m=measures(arm,q,reference);rawm=measures(arm,q,rawt)
                projection=result['projected'];post=result['post_projection'];i+=1
                row=dict(variant=variant,t=i*c.arm_dt,source_time=item['t'],accepted=result['ik']['accepted'],status=result['ik']['status'],
                    **m,raw_position_error_m=rawm['position_error_m'],raw_orientation_error_rad=rawm['orientation_error_rad'],
                    height_error_m=float(actual[2,3]-c.ee_height),actual_roll_rad=float(rpy(actual[:3,:3])[0]),
                    reference_height_error_m=float(reference[2,3]-c.ee_height),reference_roll_rad=float(rpy(reference[:3,:3])[0]),
                    projection_change_m=0. if projection is None else projection['position_change_m'],
                    reference_hold=result['reference_hold'],reference_acceleration_exception=result['reference_acceleration_exception'],
                    seconds=result['seconds'],joint_command_delta_rad=float(np.linalg.norm(desired-previous_q)),
                    joint_speed_max=float(np.max(abs(qd))),joint_acceleration_max=float(np.max(abs(qdd))),
                    command_speed=float(np.linalg.norm(result['velocity'][:3])),command_acceleration=float(np.linalg.norm(result['acceleration'][:3])),
                    command_angular_speed=float(np.linalg.norm(result['angular_velocity'])),
                    command_angular_acceleration=float(np.linalg.norm(result['angular_acceleration'])))
                for prefix,values in [('raw',item['pose']),('projected',item['pose'] if projection is None else projection['pose']),
                                      ('smoothed',result['smoothed']),('reference',result['command']),('q',q),('ik_q',desired),
                                      ('actual',np.r_[actual[:3,3],rpy(actual[:3,:3])])]:
                    row.update({f'{prefix}_{j}':float(v) for j,v in enumerate(values)})
                track.append(row);previous_q=desired.copy()
    # Identical FK target angles from D1 diagnostic, without giving the witness to
    # the improved solver. Both solvers start from the same home configuration.
    roundtrips=compare_fk(arm,fk_inputs)
    csv_write(out/'snapshot_comparison.csv',snapshot);csv_write(out/'tracking_comparison.csv',track);csv_write(out/'fk_roundtrip.csv',roundtrips)
    summary=dict(source=str(arm_csv),source_sha256=hashlib.sha256(Path(arm_csv).read_bytes()).hexdigest(),
                 fk_inputs=str(fk_inputs),urdf_sha256=arm.hash,samples=samples,
                 snapshot={},tracking={},fk_roundtrip={},
                 notes=['Snapshot residuals use applied q, not discarded search candidate.',
                        'Tracking starts at same home with fixed base, sampled raw targets held for '+str(hold_seconds)+' seconds each.',
                        'Projection residual is target modification, not tracking success.',
                        'Actual FK can violate height/roll during joint-limited transient motion.',
                        'Reference safety hold can cause a flagged reference acceleration exception; actual joint limits remain enforced.',
                        'Projection is local, not a global nearest-pose proof. No collision feasibility or grasp feasibility guarantee.'])
    for variant in VARIANTS:
        rows=[r for r in snapshot if r['variant']==variant]
        summary['snapshot'][variant]=dict(ik_success_rate=float(np.mean([r['accepted'] for r in rows])),
            certified_fraction=float(np.mean([r['certified'] for r in rows])),
            **{k:distribution([r[k] for r in rows]) for k in ('position_error_m','orientation_error_rad','raw_position_error_m','projection_change_m','seconds')})
        rows=[r for r in track if r['variant']==variant]
        summary['tracking'][variant]=dict(ik_success_rate=float(np.mean([r['accepted'] for r in rows])),
            reference_holds=sum(r['reference_hold'] for r in rows),acceleration_exceptions=sum(r['reference_acceleration_exception'] for r in rows),
            **{k:distribution([abs(r[k]) for r in rows]) for k in ('position_error_m','raw_position_error_m','pitch_error_rad','yaw_error_rad','height_error_m','actual_roll_rad','reference_height_error_m','reference_roll_rad','joint_command_delta_rad','command_speed','command_acceleration','command_angular_speed','command_angular_acceleration','seconds')})
    for variant in ('current','improved'):
        rows=[r for r in roundtrips if r['variant']==variant and r['initial']=='home']
        summary['fk_roundtrip'][variant]=dict(success_rate=float(np.mean([r['accepted'] for r in rows])),seconds=sum(r['seconds'] for r in rows),
            by_initial={initial:float(np.mean([r['accepted'] for r in roundtrips if r['variant']==variant and r['initial']==initial])) for initial in ('exact','perturbed','home')})
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    plot(out,track)
    print(json.dumps({k:summary[k] for k in ('fk_roundtrip',)},indent=2))
    for variant in VARIANTS:
        a=summary['snapshot'][variant];b=summary['tracking'][variant]
        print(variant,'snapshot success',a['ik_success_rate'],'tracking',b['ik_success_rate'],'mean tracking error',b['position_error_m']['mean'],'holds',b['reference_holds'])
    return summary


def plot(out,rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(4,2,figsize=(13,12),sharex=True)
    keys=('position_error_m','raw_position_error_m','pitch_error_rad','yaw_error_rad','actual_roll_rad','height_error_m','joint_command_delta_rad','seconds')
    for variant in VARIANTS:
        rr=[r for r in rows if r['variant']==variant]
        for ax,key in zip(axes.flat,keys):ax.plot([r['t'] for r in rr],[r[key] for r in rr],label=variant);ax.set_ylabel(key);ax.grid()
    axes[0,0].legend(fontsize=7)
    for ax in axes[-1]:ax.set_xlabel('fixed-base sequence time [s]')
    fig.tight_layout();fig.savefig(out/'comparison.png');plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True)
    parser.add_argument('--config',default='runs/b1_run/experiment.json')
    parser.add_argument('--arm-csv',default='runs/b1_eval/policy_only/arm_000.csv')
    parser.add_argument('--fk-inputs',default='runs/arm_diagnostics_20261115_complete/fixed_inputs.npz')
    parser.add_argument('--samples',type=int,default=12)
    parser.add_argument('--hold-seconds',type=float,default=.2)
    args=parser.parse_args()
    if args.samples<2 or not np.isfinite(args.hold_seconds) or args.hold_seconds<=0:parser.error('samples>=2, hold-seconds>0')
    run(args.output,args.config,args.arm_csv,args.fk_inputs,args.samples,args.hold_seconds)


if __name__=='__main__':main()
