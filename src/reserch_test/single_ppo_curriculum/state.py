"""Numeric state snapshots, independent of every saved policy/checkpoint."""
from dataclasses import asdict,replace
from types import SimpleNamespace
import copy,json
import numpy as np
from .rl.planar_grasp.env import PlanarGraspEnv
from .rl.planar_grasp.twist_arm import Quintic
from .rl.planar_grasp.transport_task import goal_state
from .manipulator_environment import motion_collisions,rotation

ARM_FIELDS=('q','qd','qdd','target','accepted_target','last_requested','_velocity_intent','_acceleration_intent')
GRIP_FIELDS=('state','detected','ever_detected','progress','opening','escaped','closed','geometric_grasp',
 'normal_entry','penetration','previous_relative','previous_yaw','entry_state','attached_relative','attached_relative_yaw')
PHYSICS=('dt','arm_dt','max_speed','max_yaw_rate','acceleration','angular_acceleration','joint_speed',
 'joint_acceleration','shoulder_bend','shoulder_revolve','elbow_twist','table_size','table_height',
 'object_size','tool_offset','opening','detector_length','detector_height','pinch_length',
 'pinch_centre_tolerance','finger_thickness','finger_length','sweep_resolution','minimum_grasp_speed',
 'reference_max_seconds','reference_max_depth','allow_reverse')

def numeric(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,dict):return {k:numeric(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [numeric(v) for v in value]
    return value

def dump(path,value):
    from pathlib import Path
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(numeric(value),indent=2,allow_nan=False),encoding='utf-8')

def wrap(x):return np.arctan2(np.sin(x),np.cos(x))

def snapshot(env,origin,seed):
    env.state();grip=env.gripper;arm=env.arm
    if not grip.normal_entry or grip.penetration is not None or not grip.geometric_grasp or not grip.closed:
        raise ValueError('Only valid normal front-entry holds may be saved')
    if grip.attached_relative is None or env.grasp_speed is None or env.grasp_speed<env.c.minimum_grasp_speed-1e-9:
        raise ValueError('Invalid attached pose or capture speed')
    state={'schema':1,'origin':origin,'seed':int(seed),'physics':{k:getattr(env.c,k) for k in PHYSICS},
      'drive':copy.deepcopy(env.drive.__dict__),'arm':{k:copy.deepcopy(getattr(arm,k,None)) for k in ARM_FIELDS},
      'reference':{k:getattr(arm.reference,k).copy() for k in ('q','velocity','acceleration')},
      'plan':None if arm.plan is None else {'coeff':arm.plan.coeff.copy(),'goal':arm.plan.goal.copy(),'duration':arm.plan.duration},
      'elapsed':arm.elapsed,'audit':copy.deepcopy(arm.audit),'projection':getattr(arm,'goal_projection_scale',1.),
      'gripper':{k:copy.deepcopy(getattr(grip,k)) for k in GRIP_FIELDS},
      'object_xy':env.object_xy.copy(),'object_yaw':env.object_yaw,'previous_action':env.previous_action.copy(),
      'grasp_speed':env.grasp_speed,'grasp_time':env.grasp_time}
    state=numeric(state);json.dumps(state,allow_nan=False);return state

def restore(env,state):
    if state.get('schema')!=1:raise ValueError('Unknown held-state schema')
    for key,value in state['physics'].items():
        if not np.allclose(value,getattr(env.c,key),rtol=0,atol=1e-12):raise ValueError('Physics mismatch: '+key)
    for key,value in state['drive'].items():
        setattr(env.drive,key,np.array(value,float) if key in ('base_pose','axle_offset') else copy.deepcopy(value))
    arm=env.arm
    for key,value in state['arm'].items():setattr(arm,key,None if value is None else np.array(value,float))
    arm.reference=SimpleNamespace(**{k:np.array(v,float) for k,v in state['reference'].items()})
    arm.elapsed=float(state['elapsed']);arm.audit=copy.deepcopy(state['audit']);arm.goal_projection_scale=state['projection']
    arm.plan=None
    if state['plan'] is not None:
        arm.plan=object.__new__(Quintic)
        for key,value in state['plan'].items():setattr(arm.plan,key,float(value) if key=='duration' else np.array(value,float))
    for key,value in state['gripper'].items():
        setattr(env.gripper,key,np.array(value,float) if key in ('attached_relative','previous_relative') and value is not None else copy.deepcopy(value))
    env.object_xy=np.array(state['object_xy'],float);env.object_yaw=float(state['object_yaw'])
    env.previous_action=np.array(state['previous_action'],float)
    env.grasp_speed=float(state['grasp_speed']);env.grasp_time=float(state['grasp_time'])
    env.picked_up=True;env.delivered=False;env.placed=False;env.placement_elapsed=0.
    env.done=False;env.reason='running';env.parts=[];env.length=0.;env.episode_return=0.;env.trace=[];env.base_rows=[]
    env.last_object_speed=0.;env.last_object_angular_speed=0.
    env.sync();env.state()
    validate_hold(env,state)
    # The outgoing velocity comes from the actual continued arm reference.
    h=1e-5;q=arm.peek(h)[0];matrix=arm.model.fk(q)
    local=matrix[:3,3]+matrix[:3,0]*env.c.tool_offset
    pose=env.drive.predict(env.drive.speed,env.drive.yaw_rate,h)[0]
    yaw=pose[2]+np.arctan2(matrix[1,0],matrix[0,0])
    xy=pose[:2]+rotation(pose[2])@local[:2]+rotation(yaw)@env.gripper.attached_relative
    env.last_object_speed=float(np.linalg.norm(xy-env.object_xy)/h)
    env.last_object_angular_speed=float(abs(wrap(yaw+env.gripper.attached_relative_yaw-env.object_yaw))/h)
    return env

def validate_hold(env,state=None,sweep=0.):
    grip=env.gripper
    if not grip.normal_entry or grip.penetration is not None or not grip.geometric_grasp or not grip.closed or grip.state!='HOLD':
        raise ValueError('Invalid normal hold flags')
    if grip.attached_relative is None or grip.attached_relative_yaw is None:raise ValueError('Missing attachment')
    if not np.isfinite(grip.attached_relative).all() or not np.isfinite(grip.attached_relative_yaw):raise ValueError('Nonfinite attachment')
    # Re-run the original exact finger audit from the recorded front-entry path.
    from .rl.planar_grasp.fingers import audit
    relative=grip.attached_relative;angle=grip.attached_relative_yaw
    opening=env.c.opening
    start=relative.copy();start[0]=max(.15,float(relative[0])+.1)
    normal,penetration=audit(env.c,start,angle,relative,angle,opening,False,
        {'departing':False,'entry_count':0,'exit_count':0,'post_entry_contact':False,'contact_parts':[]})
    if not normal or penetration is not None:raise ValueError('Attachment fails original front-entry audit')
    q,v,a=env.arm.kin.motion(env.arm.reference.q,env.arm.reference.velocity,env.arm.reference.acceleration)
    for actual,expected in ((env.arm.q,q),(env.arm.qd,v),(env.arm.qdd,a)):
        np.testing.assert_allclose(actual,expected,atol=1e-7,rtol=0)
    if max(abs(v))>env.c.joint_speed+1e-7 or max(abs(a))>env.c.joint_acceleration+1e-7:raise ValueError('Joint rate violation')
    if env.arm.plan is not None:
        for actual,expected in zip((env.arm.reference.q,env.arm.reference.velocity,env.arm.reference.acceleration),env.arm.plan.at(env.arm.elapsed)):
            np.testing.assert_allclose(actual,expected,atol=1e-7,rtol=0)
    if env.grasp_speed<env.c.minimum_grasp_speed-1e-9:raise ValueError('Capture speed not met')
    if state is not None:
        np.testing.assert_allclose(env.object_xy,state['object_xy'],atol=1e-8,rtol=0)
        if abs(wrap(env.object_yaw-state['object_yaw']))>1e-8:raise ValueError('Object yaw mismatch')
    x,y=env.drive.base_pose[:2];xmin,xmax,ymin,ymax=env.c.workspace
    if not xmin<x<xmax or not ymin<y<ymax:raise ValueError('Initial root outside workspace')
    if motion_collisions(env.robot,env.drive,env.scene,env.drive.speed,env.drive.yaw_rate,max(sweep,1e-9),max_translation=.01,max_rotation=.01)['collision']:
        raise ValueError('Held reset collides with a table')
    return True

def reference_state(sample,config):
    """Reconstruct a feasible state distribution, never an old policy.

    Logs lack the original quintic coefficients. Re-certify a braking plan
    from their exact final q/v/a rather than claiming bit-exact replay.
    """
    env=PlanarGraspEnv(config)
    try:
        env.reset(seed=sample['seed']);final=sample['final']
        ids=[0,1,3]
        env.arm.reset(np.array(final['q'])[ids],np.array(final['qd'])[ids],np.array(final['qdd'])[ids])
        env.drive.reset(final['base']);env.drive.speed=final['v'];env.drive.yaw_rate=final['omega'];env.drive.time=final['t']
        # Absolute wheel phase is absent from the logs and has no geometric
        # effect; zero is a consistent initial phase, with measured base rates.
        wheels=list(env.drive.wheel_angles)
        for key in wheels:env.drive.wheel_angles[key]=sample.get('wheel_angles',{}).get(key,0.)
        grip=env.gripper;grip.reset()
        rows=sample['entry_path']
        for previous,current in zip(rows,rows[1:]):
            grip.prime(previous['object_relative'],config.object_yaw-previous['yaw'])
            grip.update(current['object_relative'],config.object_yaw-current['yaw'],current['t']-previous['t'])
        env.grasp_speed=final['v'];env.grasp_time=final['t']
        speed_action=final['v']/config.max_speed if config.allow_reverse else 2*final['v']/config.max_speed-1
        env.previous_action=np.r_[speed_action,final['omega']/config.max_yaw_rate,
            2*(env.arm.reference.q-env.arm.lower)/(env.arm.upper-env.arm.lower)-1]
        env.sync();env.state();validate_hold(env,sweep=config.arm_dt)
        return snapshot(env,'archived_geometry_recertified',sample['seed'])
    finally:env.close()

def relocate(state,config,distance,rng,attempts=200):
    if distance is None:
        candidate=copy.deepcopy(state)
        env=PlanarGraspEnv(config)
        try:restore(env,candidate);validate_hold(env,candidate,sweep=config.arm_dt)
        finally:env.close()
        return candidate
    last_error=None
    for _ in range(attempts):
        candidate=copy.deepcopy(state);delta=float(rng.uniform(-np.pi,np.pi))
        angle=candidate['object_yaw']+delta-config.destination_table_pose[2]
        ext=np.abs(rotation(angle))@np.asarray(config.object_size[:2])/2
        limit=np.asarray(config.table_size)/2-config.placement_margin-ext
        axis=int(rng.integers(2));local=rng.uniform(-limit,limit)
        local[axis]=float(rng.choice([-1.,1.]))*(limit[axis]+distance)
        desired=np.asarray(config.destination_table_pose[:2])+rotation(config.destination_table_pose[2])@local
        old=np.array(candidate['object_xy']);pose=np.array(candidate['drive']['base_pose'])
        pose[:2]=desired+rotation(delta)@(pose[:2]-old);pose[2]+=delta
        candidate['drive']['base_pose']=pose.tolist();candidate['object_xy']=desired.tolist()
        candidate['object_yaw']=float(wrap(candidate['object_yaw']+delta))
        env=PlanarGraspEnv(config)
        try:
            restore(env,candidate);validate_hold(env,candidate,sweep=config.dt)
            gap=goal_state(config,env.object_xy,env.object_yaw)[0]
            if abs(gap-distance)>1e-7:raise AssertionError('Object-goal reset distance mismatch')
            return candidate
        except (ValueError,AssertionError) as error:last_error=str(error)
        finally:env.close()
    raise ValueError(f'No valid held reset (seed={state["seed"]}, distance={distance}); last rejection: {last_error}')
