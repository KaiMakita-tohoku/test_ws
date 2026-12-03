"""Bounded, non-mutating investigation of zero-scale arm target projection.

Run with PYTHONPATH=src/reserch_test .venv/bin/python -m
single_ppo_curriculum.diagnose_projection --checkpoint ... --output ...
Only one deterministic CPU evaluation episode is replayed; no learning occurs.
"""
from pathlib import Path
from types import MethodType
import argparse,hashlib,json,time
import numpy as np
import torch
from .build_notebook import prepare
from transport_reuse.bundle import BundleLoader

def original_projection_methods():
    """Historical baseline methods for diagnosis/tests, never training runtime."""
    import ast
    from .build_notebook import TRANSPORT
    from transport_reuse.bundle import extract
    source=extract(TRANSPORT)[0]['inline_planar.rl.planar_grasp.twist_arm']
    cls=next(node for node in ast.parse(source).body if isinstance(node,ast.ClassDef) and node.name=='TwistArm')
    scope={'np':np,'perf_counter':time.perf_counter}
    for name in ('prepare_replan','finish_replan'):
        method=next(node for node in cls.body if isinstance(node,ast.FunctionDef) and node.name==name)
        exec(ast.get_source_segment(source,method),scope)
    return scope['prepare_replan'],scope['finish_replan']

def point_diagnostics(arm,u):
    try:arm.kin.full(u);valid=True;error=None
    except ValueError as exception:valid=False;error=str(exception)
    cc,a,b=arm.kin.coefficients(u[1],u[2]);radius=float(np.hypot(a,b))
    ratio=float((arm.config.height-cc)/radius)
    roots=[]
    if abs(ratio)<=1:
        phi=float(np.arctan2(b,a));angle=float(np.arccos(ratio))
        roots=[float((phi+sign*angle+np.pi)%(2*np.pi)-np.pi) for sign in (-1,1)]
    return {'valid':valid,'failure':error,'height_equation_ratio':ratio,
      'elbow_clearance_m':float(arm.kin.elbow_height(u[1])-arm.config.height),
      'elbow_candidates_rad':roots,'admissible_elbow_candidates':sum(abs(x)<=np.pi/2-1e-9 for x in roots)}

def precision_probes(arm,target):
    """Endpoint-only offline probes, never applied to the controller."""
    origin=arm.reference.q.copy();direction=np.clip(target,arm.lower,arm.upper)-origin
    result=[]
    for iterations in (16,24,32):
        lower=0.;upper=1.
        for _ in range(iterations):
            midpoint=(lower+upper)/2
            try:arm.kin.full(origin+midpoint*direction)
            except ValueError:upper=midpoint
            else:lower=midpoint
        scale=.9*lower;goal=origin+scale*direction
        result.append({'iterations':iterations,'scale':scale,
            'goal_displacement_rad':float(np.linalg.norm(goal-origin)),
            'goal_rad':goal.tolist(),'point':point_diagnostics(arm,goal)})
    return result

def investigate(checkpoint,output,seed=30000,max_seconds=45.):
    sources,packages,_,_=prepare();loader=BundleLoader(sources,packages).install()
    from single_pickplace.video import load_video_model
    from single_pickplace.env import MixedTaskEnv,Phase
    from single_pickplace.state import dump
    from single_pickplace.rl.planar_grasp.twist_arm import TwistArm,Quintic
    from single_pickplace.rl.gpu_certificate import DeviceArmCertifier
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    checkpoint=Path(checkpoint).resolve();before=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    model,config=load_video_model(checkpoint,'cpu');env=MixedTaskEnv(config,1,'cpu',Phase('diagnosis',(1.,0.,0.)),(),seed=seed,auto_reset=False)
    history=[];started=time.monotonic();last_notice=started
    try:
        env._reset_indices([0],[seed]);arm=env.references[0].arm
        original_prepare=arm.prepare_replan;original_finish=arm.finish_replan
        def prepare_audit(self,target):
            u=self.reference.q.copy();v=self.reference.velocity.copy();a=self.reference.acceleration.copy()
            requested,goal,duration=original_prepare(target)
            clipped=np.clip(requested,self.lower,self.upper)
            history.append({'t':float(env.time[0]),'origin_rad':u.tolist(),'velocity_rad_s':v.tolist(),
              'acceleration_rad_s2':a.tolist(),'requested_rad':requested.tolist(),'clipped_rad':clipped.tolist(),
              'projected_goal_rad':goal.tolist(),'projection_scale':float(self.goal_projection_scale),
              'projected_displacement_rad':float(np.linalg.norm(goal-u)),
              'requested_displacement_rad':float(np.linalg.norm(clipped-u)),
              'initial_candidate_duration_s':float(duration),'requested_point':point_diagnostics(self,clipped)})
            return requested,goal,duration
        def finish_audit(self,requested,goal,accepted,attempts,segments,start):
            original_finish(requested,goal,accepted,attempts,segments,start)
            history[-1].update(certificate_accepted=bool(accepted),certificate_attempts=attempts,
                certificate_segments=segments,accepted_target_rad=self.accepted_target.tolist())
        arm.prepare_replan=MethodType(prepare_audit,arm);arm.finish_replan=MethodType(finish_audit,arm)
        obs=env.observation().cpu().numpy();steps=[]
        while True:
            action=model.predict(obs,deterministic=True)[0]
            obs,_,done,infos=env.step(action)
            steps.append({'t':float(env.time[0]),'action':action[0].tolist(),
              'q_rad':arm.reference.q.tolist(),'joint_speed_max':float(np.max(abs(arm.qd))),
              'projection_scale':float(getattr(arm,'goal_projection_scale',1.)),
              'reason':infos[0]['reason']})
            if done[0] or float(env.time[0])>=max_seconds-1e-9:break
            if time.monotonic()-last_notice>10:
                print('diagnostic replay t=',round(float(env.time[0]),2),flush=True);last_notice=time.monotonic()
        zero=[row for row in history if row['projection_scale']==0. and row['requested_displacement_rad']>1e-3]
        stationary=[row for row in zero if max(abs(x) for x in row['velocity_rad_s'])<1e-6]
        witness=next((row for row in reversed(stationary) if abs(row['clipped_rad'][0]-row['origin_rad'][0])>.05),None)
        result={'checkpoint':str(checkpoint),'checkpoint_sha256':before,'seed':seed,'device':'cpu',
          'simulation_seconds':float(env.time[0]),'wall_seconds':time.monotonic()-started,
          'reason':infos[0]['reason'],'training_performed':False,'policy_steps':len(steps),
          'replan_requests':len(history),'zero_scale_requests':len(zero),
          'zero_scale_certificates_accepted':sum(row['certificate_accepted'] for row in zero),
          'first_zero_scale_t':zero[0]['t'] if zero else None,'witness':witness}
        if witness is not None:
            probe=TwistArm(config);u=np.array(witness['origin_rad']);v=np.array(witness['velocity_rad_s']);a=np.array(witness['acceleration_rad_s2'])
            probe.reset(u,v,a);target=np.array(witness['clipped_rad']);direction=target-u
            result['ray_probes']=[{'scale':scale,**point_diagnostics(probe,u+scale*direction)}
                for scale in (0.,1e-10,1e-8,2**-24,2**-18,2**-16,1e-4,.01,.1,.5,1.)]
            result['origin_point']=point_diagnostics(probe,u)
            result['precision_probes']=precision_probes(probe,target)
            original=probe.prepare_replan(target)
            result['stationary_reproduction']={'scale':float(probe.goal_projection_scale),
                'goal_displacement_rad':float(np.linalg.norm(original[1]-u)),'duration_s':original[2]}
            safe=u.copy();safe[0]+=np.sign(direction[0])*min(.05,abs(direction[0]))
            plan=Quintic(u,v,a,safe,.6)
            cpu_ok,nodes=probe.certify(plan)
            gpu_math=DeviceArmCertifier(probe,'cpu',compile_checks=False)
            tensor_ok,tensor_nodes=gpu_math.certify_many([plan])
            result['isolated_swivel_counterexample']={'goal_rad':safe.tolist(),
              'delta_rad':(safe-u).tolist(),'duration_s':.6,'point':point_diagnostics(probe,safe),
              'cpu_interval_accepted':bool(cpu_ok),'cpu_segments':nodes,
              'device_interval_algorithm_on_cpu_accepted':bool(tensor_ok[0]),'device_segments':int(tensor_nodes[0]),
              'actually_applied_to_policy_or_environment':False}
        dump(output/'summary.json',result);dump(output/'requests.json',history);dump(output/'steps.json',steps)
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=before:raise AssertionError('Checkpoint changed')
        return result
    finally:env.close();loader.uninstall()

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--checkpoint',required=True);parser.add_argument('--output',required=True)
    parser.add_argument('--seed',type=int,default=30000);parser.add_argument('--max-seconds',type=float,default=45.)
    args=parser.parse_args();torch.set_num_threads(1)
    result=investigate(args.checkpoint,args.output,args.seed,args.max_seconds)
    print(json.dumps(result,indent=2),flush=True)
