"""Numeric state snapshots, independent of every saved policy/checkpoint."""
from dataclasses import asdict,replace
from .experiment_logs import emit,scope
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

def snapshot(env,origin,seed,*,unheld=False):
    env.state();grip=env.gripper;arm=env.arm
    if not unheld and (not grip.normal_entry or grip.penetration is not None or not grip.geometric_grasp or not grip.closed):
        raise ValueError('Only valid normal front-entry holds may be saved')
    if not unheld and (grip.attached_relative is None or env.grasp_speed is None or env.grasp_speed<env.c.minimum_grasp_speed-1e-9):
        raise ValueError('Invalid attached pose or capture speed')
    state={'schema':2 if unheld else 1,'origin':origin,'seed':int(seed),'physics':{k:getattr(env.c,k) for k in PHYSICS},
      'drive':copy.deepcopy(env.drive.__dict__),'arm':{k:copy.deepcopy(getattr(arm,k,None)) for k in ARM_FIELDS},
      'reference':{k:getattr(arm.reference,k).copy() for k in ('q','velocity','acceleration')},
      'plan':None if arm.plan is None else {'coeff':arm.plan.coeff.copy(),'goal':arm.plan.goal.copy(),'duration':arm.plan.duration},
      'elapsed':arm.elapsed,'audit':copy.deepcopy(arm.audit),'projection':getattr(arm,'goal_projection_scale',1.),
      'gripper':{k:copy.deepcopy(getattr(grip,k)) for k in GRIP_FIELDS},
      'object_xy':env.object_xy.copy(),'object_yaw':env.object_yaw,'previous_action':env.previous_action.copy(),
      'grasp_speed':env.grasp_speed,'grasp_time':env.grasp_time,
      'last_object_speed':env.last_object_speed,'last_object_angular_speed':env.last_object_angular_speed,
      'arm_internal':{k:copy.deepcopy(getattr(arm,k,None)) for k in ('requested_goal_feasible','goal_projection_scales','bend_twist_projection_scale')},
      'rng_state':copy.deepcopy(env.np_random.bit_generator.state)}
    state=numeric(state);json.dumps(state,allow_nan=False);return state

def restore(env,state):
    if state.get('schema') not in (1,2):raise ValueError('Unknown held-state schema')
    for key,value in state['physics'].items():
        if not np.allclose(value,getattr(env.c,key),rtol=0,atol=1e-12):raise ValueError('Physics mismatch: '+key)
    for key,value in state['drive'].items():
        setattr(env.drive,key,np.array(value,float) if key in ('base_pose','axle_offset') else copy.deepcopy(value))
    # Reset all controller/gripper/statistical scratch state before applying the codec.
    with scope(reset_role='validator_reinitialization'):env.reset(seed=0)
    if 'rng_state' in state:env.np_random.bit_generator.state=copy.deepcopy(state['rng_state'])
    for key,value in state['drive'].items():
        setattr(env.drive,key,np.array(value,float) if key in ('base_pose','axle_offset') else copy.deepcopy(value))
    arm=env.arm
    for key,value in state['arm'].items():setattr(arm,key,None if value is None else np.array(value,float))
    arm.reference=SimpleNamespace(**{k:np.array(v,float) for k,v in state['reference'].items()})
    for key,value in state.get('arm_internal',{}).items():
        if value is not None:setattr(arm,key,np.array(value,float) if key=='goal_projection_scales' else copy.deepcopy(value))
    arm.elapsed=float(state['elapsed']);arm.audit=copy.deepcopy(state['audit']);arm.goal_projection_scale=state['projection']
    arm.plan=None
    if state['plan'] is not None:
        arm.plan=object.__new__(Quintic)
        for key,value in state['plan'].items():setattr(arm.plan,key,float(value) if key=='duration' else np.array(value,float))
    for key,value in state['gripper'].items():
        setattr(env.gripper,key,np.array(value,float) if key in ('attached_relative','previous_relative') and value is not None else copy.deepcopy(value))
    env.object_xy=np.array(state['object_xy'],float);env.object_yaw=float(state['object_yaw'])
    env.previous_action=np.array(state['previous_action'],float)
    held=state['schema']==1
    env.grasp_speed=float(state['grasp_speed']) if held else None;env.grasp_time=float(state['grasp_time']) if held else None
    env.picked_up=held;env.delivered=False;env.placed=False;env.placement_elapsed=0.
    env.done=False;env.reason='running';env.parts=[];env.length=0.;env.episode_return=0.;env.trace=[];env.base_rows=[]
    env.last_object_speed=0.;env.last_object_angular_speed=0.
    env.sync();env.state()
    if not held:return env
    validate_hold(env,state)
    # The outgoing velocity comes from the actual continued arm reference.
    h=1e-5;q=arm.peek(h)[0];matrix=arm.model.fk(q)
    local=matrix[:3,3]+matrix[:3,0]*env.c.tool_offset
    pose=env.drive.predict(env.drive.speed,env.drive.yaw_rate,h)[0]
    yaw=pose[2]+np.arctan2(matrix[1,0],matrix[0,0])
    xy=pose[:2]+rotation(pose[2])@local[:2]+rotation(yaw)@env.gripper.attached_relative
    env.last_object_speed=float(state.get('last_object_speed',np.linalg.norm(xy-env.object_xy)/h))
    env.last_object_angular_speed=float(state.get('last_object_angular_speed',abs(wrap(yaw+env.gripper.attached_relative_yaw-env.object_yaw))/h))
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
        state=snapshot(env,'archived_geometry_recertified',sample['seed'])
        # Historical logs omit object velocity: reconstruct it from the same
        # outgoing arm/base reference, rather than storing reset's zero speed.
        state.pop('last_object_speed',None);state.pop('last_object_angular_speed',None)
        restore(env,state)
        return snapshot(env,'archived_geometry_recertified',sample['seed'])
    finally:env.close()

class ResetGenerationError(ValueError):
    """Expected geometric/temporal candidate rejection; programmer errors propagate."""


def transport_time_bound(env):
    """Optimistic necessary bound, NOT a collision-free reachability certificate."""
    c=env.c;reported_gap=float(goal_state(c,env.object_xy,env.object_yaw)[0])
    # Allow any supported orientation when bounding required center travel.
    # Current-yaw goal gap alone can overstate necessary translation.
    local=rotation(c.destination_table_pose[2]).T@(env.object_xy-np.asarray(c.destination_table_pose[:2]))
    optimistic_limit=np.asarray(c.table_size)/2-c.placement_margin-min(c.object_size[:2])/2
    gap=float(np.linalg.norm(np.maximum(np.abs(local)-optimistic_limit,0)))
    dofs=sum(j['type']!='fixed' for j in env.arm.model.chain)
    reach=sum(float(np.linalg.norm(j['origin'][:3,3])) for j in env.arm.model.chain)+abs(c.tool_offset)+float(np.linalg.norm(env.gripper.attached_relative))
    axle=float(np.linalg.norm(env.drive.axle_offset));radius=reach+axle
    speed_limit=c.max_speed+c.max_yaw_rate*radius+dofs*c.joint_speed*reach
    acceleration=c.acceleration+c.angular_acceleration*radius+c.max_yaw_rate**2*radius+dofs*c.joint_acceleration*reach+dofs**2*c.joint_speed**2*reach+2*dofs*c.max_yaw_rate*c.joint_speed*reach
    initial=min(speed_limit,abs(env.drive.speed)+abs(env.drive.yaw_rate)*radius+sum(abs(env.arm.qd))*reach)
    acceleration=max(acceleration,1e-12);ramp=max(0.,(speed_limit-initial)/acceleration)
    ramp_distance=initial*ramp+.5*acceleration*ramp*ramp
    travel=((np.sqrt(initial**2+2*acceleration*gap)-initial)/acceleration if gap<=ramp_distance else ramp+(gap-ramp_distance)/max(speed_limit,1e-12))
    braking=max(max(0.,abs(env.drive.speed)-c.placement_speed)/c.acceleration,
                max(0.,abs(env.drive.yaw_rate)-c.placement_angular_speed)/c.angular_acceleration)
    # Translation/rotation/arm motion can overlap; summing them would reject
    # feasible states. Free object yaw and reversible arm motion imply a zero
    # universally-required base turn. Rates still enter the speed/braking bound.
    minimum=max(travel,braking)+c.placement_hold_seconds
    return {'minimum_seconds':float(minimum),'travel_lower_seconds':float(travel),
      'base_braking_lower_seconds':float(braking),'required_turn_lower_seconds':0.,
      'placement_seconds':c.placement_hold_seconds,'remaining_seconds':float(c.duration-env.drive.time),
      'object_goal_distance_m':reported_gap,'center_travel_lower_m':gap,'object_speed_upper_m_s':float(speed_limit),
      'limitation':'optimistic kinematic necessary condition; obstacles, steering and certified arm reachability not guaranteed'}


def validate_remaining_time(env):
    result=transport_time_bound(env)
    if result['remaining_seconds']+1e-9<result['minimum_seconds']:
        raise ResetGenerationError('Insufficient remaining transport/placement time')
    return result


def relocate(state,config,distance,rng,attempts=200,validator=None):
    if attempts<=0:raise ValueError('positive attempts required')
    if distance is not None and (not np.isfinite(distance) or distance<=0):raise ValueError('positive finite distance required')
    if float(state['drive']['time'])+config.placement_hold_seconds>config.duration+1e-9:
        emit('relocate_candidate',status='failed',candidate_attempt=0,reason='Insufficient remaining placement time',distance=distance)
        raise ResetGenerationError('Insufficient remaining placement time')
    owned=validator is None;env=PlanarGraspEnv(config) if owned else validator
    last_error=None
    try:
        for candidate_index in range(1 if distance is None else attempts):
            candidate=copy.deepcopy(state)
            if distance is not None:
                delta=float(rng.uniform(-np.pi,np.pi))
                angle=candidate['object_yaw']+delta-config.destination_table_pose[2]
                ext=np.abs(rotation(angle))@np.asarray(config.object_size[:2])/2
                limit=np.asarray(config.table_size)/2-config.placement_margin-ext
                if (limit<=0).any():raise ResetGenerationError('Object does not fit destination support')
                axis=int(rng.integers(2));local=rng.uniform(-limit,limit)
                local[axis]=float(rng.choice([-1.,1.]))*(limit[axis]+distance)
                desired=np.asarray(config.destination_table_pose[:2])+rotation(config.destination_table_pose[2])@local
                old=np.array(candidate['object_xy']);pose=np.array(candidate['drive']['base_pose'])
                pose[:2]=desired+rotation(delta)@(pose[:2]-old);pose[2]+=delta
                candidate['drive']['base_pose']=pose.tolist();candidate['object_xy']=desired.tolist()
                candidate['object_yaw']=float(wrap(candidate['object_yaw']+delta))
            try:
                restore(env,candidate);validate_hold(env,candidate,sweep=config.dt)
                gap=float(goal_state(config,env.object_xy,env.object_yaw)[0])
                if distance is not None and abs(gap-distance)>1e-7:raise AssertionError('Object-goal reset distance mismatch')
                candidate['time_feasibility']=validate_remaining_time(env)
                emit('relocate_candidate',status='passed',candidate_attempt=candidate_index+1,distance=distance,remaining_time_s=candidate['time_feasibility']['remaining_seconds'])
                return candidate
            except ResetGenerationError as error:
                last_error=str(error)
                emit('relocate_candidate',status='failed',candidate_attempt=candidate_index+1,reason=last_error,distance=distance)
            except ValueError as error:
                # Only known candidate geometry failures are recoverable.
                if str(error) not in ('Held reset collides with a table','Initial root outside workspace'):raise
                last_error=str(error)
                emit('relocate_candidate',status='failed',candidate_attempt=candidate_index+1,reason=last_error,distance=distance)
        raise ResetGenerationError(f'No valid held reset (seed={state["seed"]}, distance={distance}); last rejection: {last_error}')
    finally:
        if owned:env.close()
