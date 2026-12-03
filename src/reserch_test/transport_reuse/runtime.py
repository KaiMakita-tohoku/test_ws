"""Immutable grasp policy, exact capture-state codec, and reset-free handoff."""
from dataclasses import asdict,replace,fields
from pathlib import Path
from types import SimpleNamespace
import copy,hashlib,json,math,random
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv,VecNormalize
from reuse_grasp.rl.planar_grasp.config import TwistConfig as GraspConfig
from reuse_grasp.rl.planar_grasp.env import PlanarGraspEnv as GraspEnv
from reuse_transport.rl.planar_grasp.config import TwistConfig as TransportConfig
from reuse_transport.rl.planar_grasp.env import PlanarGraspEnv as TransportEnv
from reuse_transport.rl.planar_grasp.twist_arm import Quintic
from reuse_transport.manipulator_environment import motion_collisions,rotation
from reuse_transport.rl.planar_grasp.transport_task import goal_state
from reuse_grasp.manipulator_environment import motion_collisions as grasp_collisions,Table as GraspTable

PHYSICS_FIELDS=('dt','arm_dt','max_speed','max_yaw_rate','acceleration','angular_acceleration',
    'joint_speed','joint_acceleration','shoulder_bend','shoulder_revolve','elbow_twist',
    'table_pose','table_size','table_height','object_xy','object_size','object_yaw','tool_offset',
    'opening','detector_length','detector_height','pinch_length','pinch_centre_tolerance',
    'finger_thickness','finger_length','sweep_resolution','camera_offset','camera_yaw',
    'camera_fov_degrees','camera_max_depth','camera_near','minimum_grasp_speed',
    'reference_max_seconds','reference_max_depth','arm_mode')
ARM_ARRAYS=('q','qd','qdd','target','accepted_target','last_requested','_velocity_intent','_acceleration_intent')
GRIP_FIELDS=('state','detected','ever_detected','progress','opening','escaped','closed','geometric_grasp',
    'normal_entry','penetration','previous_relative','previous_yaw','entry_state','attached_relative','attached_relative_yaw')


def jsonable(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,dict):return {k:jsonable(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [jsonable(v) for v in value]
    return value


def dump(path,value):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(jsonable(value),indent=2,allow_nan=False),encoding='utf-8')


def file_hash(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def state_hash(policy):
    h=hashlib.sha256()
    for name,value in sorted(policy.state_dict().items()):h.update(name.encode());h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def wrap(angle):return np.arctan2(np.sin(angle),np.cos(angle))


def check_physics(grasp_config,transport_config):
    differences={}
    for key in PHYSICS_FIELDS:
        a,b=getattr(grasp_config,key),getattr(transport_config,key)
        equal=a==b if isinstance(a,str) else np.allclose(a,b,atol=1e-12,rtol=0)
        if not equal:differences[key]={'grasp':jsonable(a),'transport':jsonable(b)}
    if differences:raise ValueError('Grasp/transport physical or normalization mismatch: '+json.dumps(differences))
    return True


def compatible_transport_config(grasp_config,**overrides):
    values={key:copy.deepcopy(getattr(grasp_config,key)) for key in PHYSICS_FIELDS}
    values.update({key:copy.deepcopy(getattr(grasp_config,key)) for key in ('initial_arm','arm_jitter','start','start_jitter')})
    values.update(duration=45.,workspace=(-3.,5.,-4.,3.),allow_reverse=True,release_at_delivery=True)
    values.update(overrides)
    cfg=TransportConfig(**values);check_physics(grasp_config,cfg);return cfg


class FrozenGrasp:
    def __init__(self,checkpoint,config_path=None,config=None,normalizer_path=None,device='cpu',reference=None):
        self.checkpoint=Path(checkpoint).resolve()
        self.checkpoint_hash=file_hash(self.checkpoint)
        if config is None:
            path=Path(config_path) if config_path else self.checkpoint.parent/'config.json'
            if not path.exists():raise FileNotFoundError('The exact grasp config.json is required: '+str(path))
            values=json.loads(path.read_text());config=GraspConfig(**values)
        self.config=config;self.model=PPO.load(self.checkpoint,device=device)
        probe=GraspEnv(config)
        self.names=tuple(probe.observation_names)
        if self.model.observation_space.shape!=(len(self.names),) or len(self.names)!=86:
            raise ValueError('Checkpoint does not have the original named 86-dimensional grasp observation')
        if self.model.action_space.shape!=(5,) or not np.all(self.model.action_space.low==-1) or not np.all(self.model.action_space.high==1):
            raise ValueError('Checkpoint does not use the preserved five grasp actions')
        probe.close()
        for value in self.model.policy.parameters():value.requires_grad_(False)
        self.model.policy.set_training_mode(False)
        self.weight_hash=state_hash(self.model.policy)
        self.normalizer=None;self.normalizer_path=None;self.normalizer_hash=None
        if normalizer_path:
            self.normalizer_path=Path(normalizer_path).resolve();self.normalizer_hash=file_hash(self.normalizer_path)
            self.normalizer=VecNormalize.load(self.normalizer_path,DummyVecEnv([lambda:GraspEnv(config)]))
            self.normalizer.training=False;self.normalizer.norm_reward=False
        self.reference=reference if reference and reference.get('checkpoint_sha256')==self.checkpoint_hash else None

    def predict(self,raw_observation,deterministic=True):
        observation=np.asarray(raw_observation,dtype=np.float32)
        if observation.shape[-1]!=86:raise ValueError('Frozen grasp observation must be generated by the original environment')
        if self.normalizer is not None:observation=self.normalizer.normalize_obs(observation)
        return self.model.predict(observation,deterministic=deterministic)[0]

    def normalization(self):
        if self.normalizer is None or not self.normalizer.norm_obs:return {'enabled':False}
        rms=self.normalizer.obs_rms
        if isinstance(rms,dict):raise ValueError('Dictionary VecNormalize is not a native grasp checkpoint')
        return {'enabled':True,'mean':rms.mean.copy(),'var':rms.var.copy(),'epsilon':self.normalizer.epsilon,'clip':self.normalizer.clip_obs}

    def assert_unchanged(self):
        if state_hash(self.model.policy)!=self.weight_hash or file_hash(self.checkpoint)!=self.checkpoint_hash:
            raise AssertionError('Frozen grasp weights were modified')
        if self.normalizer_path and file_hash(self.normalizer_path)!=self.normalizer_hash:raise AssertionError('Normalization file was modified')

    def reproduce(self,seeds,record=False):
        rows=[];env=GraspEnv(self.config,record=record)
        try:
            for seed in seeds:
                obs,_=env.reset(seed=int(seed))
                while True:
                    obs,_,te,tr,info=env.step(self.predict(obs))
                    if te or tr:break
                row={'seed':int(seed),'reason':info['reason'],'success':info['success'],
                    'grasp_speed_m_s':info['grasp_speed_m_s'],'duration_s':info['duration_s'],
                    'ee_distance_m':info['ee_distance_m']}
                expected=(self.reference or {}).get('episodes',{}).get(str(seed))
                if expected:
                    row['expected_reason']=expected['reason'];row['matches_reference']=row['reason']==expected['reason']
                    if not row['matches_reference']:raise AssertionError('Grasp replay mismatch: '+str(row))
                rows.append(row)
        finally:env.close();self.assert_unchanged()
        return {'episodes':rows,'sample_success_rate':float(np.mean([r['success'] for r in rows])) if rows else None,
            'full_reference_rate_reproduced':bool(self.reference and len(seeds)==len(self.reference['episodes']) and set(map(str,seeds))==set(self.reference['episodes']) and abs(float(np.mean([r['success'] for r in rows]))-self.reference['success_rate'])<1e-12),
            'recorded_reference_success_rate':(self.reference or {}).get('success_rate')}


def capture_payload(env,checkpoint_hash,seed,test_only=False):
    info=env.info({});env.state()
    if info['reason']!='success' or not info['normal_entry'] or info['finger_penetration'] is not None:
        raise ValueError('Only a certified normal front-entry grasp may enter transport')
    if env.grasp_speed is None or env.grasp_speed<env.c.minimum_grasp_speed-1e-9:raise ValueError('Grasp speed condition was not met')
    if env.gripper.attached_relative is None or not env.gripper.closed:raise ValueError('Object is not held')
    if abs(env.drive.time-env.grasp_time)>1e-8:raise ValueError('Capture bank must be sampled at the actual policy handoff')
    arm=env.arm
    plan=None if arm.plan is None else {'coeff':arm.plan.coeff.copy(),'goal':arm.plan.goal.copy(),'duration':arm.plan.duration}
    payload={'version':1,'checkpoint_sha256':checkpoint_hash,'seed':int(seed),'test_only':bool(test_only),
        'source_config':asdict(env.c),'drive':copy.deepcopy(env.drive.__dict__),
        'arm':{key:copy.deepcopy(getattr(arm,key,None)) for key in ARM_ARRAYS},
        'reference':{key:np.array(getattr(arm.reference,key),copy=True) for key in ('q','velocity','acceleration')},
        'arm_elapsed':arm.elapsed,'arm_plan':plan,'arm_audit':copy.deepcopy(arm.audit),
        'goal_projection_scale':getattr(arm,'goal_projection_scale',1.),
        'gripper':{key:copy.deepcopy(getattr(env.gripper,key)) for key in GRIP_FIELDS},
        'object_xy':env.object_xy.copy(),'object_yaw':env.object_yaw,
        'previous_action':env.previous_action.copy(),'grasp_speed':env.grasp_speed,'grasp_time':env.grasp_time}
    # The exact drive snapshot is numeric only; reject future object-valued fields.
    payload=jsonable(payload);json.dumps(payload,allow_nan=False);return payload


def restore_payload(env,payload):
    if payload.get('version')!=1:raise ValueError('Unknown capture-bank schema')
    check_physics(GraspConfig(**payload['source_config']),env.c)
    for key,value in payload['drive'].items():
        if key in ('base_pose','axle_offset'):value=np.array(value,float)
        setattr(env.drive,key,copy.deepcopy(value))
    arm=env.arm
    for key,value in payload['arm'].items():setattr(arm,key,None if value is None else np.array(value,float))
    arm.reference=SimpleNamespace(**{key:np.array(value,float) for key,value in payload['reference'].items()})
    arm.elapsed=float(payload['arm_elapsed']);arm.audit=copy.deepcopy(payload['arm_audit'])
    arm.goal_projection_scale=payload['goal_projection_scale']
    plan=payload['arm_plan'];arm.plan=None
    if plan is not None:
        arm.plan=object.__new__(Quintic);arm.plan.coeff=np.array(plan['coeff'],float)
        arm.plan.goal=np.array(plan['goal'],float);arm.plan.duration=float(plan['duration'])
    for key,value in payload['gripper'].items():
        if key in ('previous_relative','attached_relative') and value is not None:value=np.array(value,float)
        setattr(env.gripper,key,copy.deepcopy(value))
    env.object_xy=np.array(payload['object_xy'],float);env.object_yaw=float(payload['object_yaw'])
    env.previous_action=mapped_grasp_action(np.array(payload['previous_action'],float))
    env.grasp_speed=float(payload['grasp_speed']);env.grasp_time=float(payload['grasp_time'])
    env.sync();env.state()
    q,qd,qdd=arm.kin.motion(arm.reference.q,arm.reference.velocity,arm.reference.acceleration)
    for actual,expected in [(arm.q,q),(arm.qd,qd),(arm.qdd,qdd)]:np.testing.assert_allclose(actual,expected,atol=1e-7,rtol=0)
    if np.max(abs(qd))>env.c.joint_speed+1e-7 or np.max(abs(qdd))>env.c.joint_acceleration+1e-7:raise ValueError('Captured full-joint rate violation')
    np.testing.assert_allclose(env.object_xy,payload['object_xy'],atol=1e-8,rtol=0)
    if abs(wrap(env.object_yaw-payload['object_yaw']))>1e-8:raise ValueError('Capture object pose is inconsistent')
    return env


def mapped_grasp_action(action):
    result=np.array(action,copy=True)
    result[...,0]=(np.clip(result[...,0],-1,1)+1)/2
    return result


def initialize_carry_bookkeeping(env,carry_horizon):
    env.phase_origin=float(env.drive.time);env.carry_horizon=float(carry_horizon)
    env.c=replace(env.c,duration=env.carry_horizon)
    if env.phase_origin>=env.c.duration:raise ValueError("No task time remains after capture")
    env.picked_up=True;env.delivered=False;env.placed=False;env.placement_elapsed=0.
    env.arrived=False;env.arrival_time=None;env.holding_failed=False
    env.reason='running';env.done=False;env.parts=[];env.episode_return=0.;env.length=0.
    env.trace=[];env.base_rows=[];env.last_object_speed=0.;env.last_object_angular_speed=0.
    env.scene=replace(env.scene,object=replace(env.scene.object,pose=(*env.object_xy,env.object_yaw),z=env.c.height))
    env.sync();env.state()
    # Compute the outgoing held-object twist from the actual plan continuation.
    h=1e-5;q=env.arm.peek(h)[0];tool=env.arm.model.fk(q)
    local=tool[:3,3]+tool[:3,0]*env.c.tool_offset;local_yaw=np.arctan2(tool[1,0],tool[0,0])
    pose=env.drive.predict(env.drive.speed,env.drive.yaw_rate,h)[0];yaw=pose[2]+local_yaw
    xy=rotation(pose[2])@local[:2]+pose[:2]+rotation(yaw)@env.gripper.attached_relative
    env.last_object_speed=float(np.linalg.norm(xy-env.object_xy)/h)
    env.last_object_angular_speed=float(abs(wrap(yaw+env.gripper.attached_relative_yaw-env.object_yaw))/h)
    return env


def remaining_failure_cost(config,seconds):
    steps=max(0.,float(seconds)/config.dt)
    flow=(config.reward_distance*config.distance_cost_cap+config.reward_time)*config.dt
    tail=steps if abs(config.gamma-1)<1e-12 else (1-config.gamma**steps)/(1-config.gamma)
    return float(flow*tail)


class CarryEnv(TransportEnv):
    def __init__(self,config,record=False):
        self.phase_origin=0.;self.carry_horizon=config.duration
        self.arrived=False;self.arrival_time=None;self.holding_failed=False
        super().__init__(config,record=record)

    def observation(self):
        obs=super().observation()
        obs[self.observation_names.index('time_remaining_0')]=max(0.,1-self.drive.time/self.carry_horizon)
        return obs

    def reset(self,**kwargs):
        self.phase_origin=0.;self.arrived=False;self.arrival_time=None;self.holding_failed=False
        return super().reset(**kwargs)

    def step(self,action):
        if self.picked_up and not self.delivered and (self.gripper.attached_relative is None or not self.gripper.geometric_grasp):
            self.reason='holding_failure';self.done=True;self.holding_failed=True
            penalty=-abs(self.c.reward_failure)-remaining_failure_cost(self.c,self.c.duration-self.drive.time)
            penalty-=self.c.reward_transport*float(goal_state(self.c,self.object_xy,self.object_yaw)[2])
            self.episode_return+=penalty
            return self.observation(),penalty,True,False,self.info({'holding_failure':penalty})
        obs,reward,te,tr,info=super().step(action)
        if te and not info['success']:
            extra=-remaining_failure_cost(self.c,self.c.duration-self.drive.time)
            reward+=extra;self.episode_return+=extra
            info=self.info({**info['reward_components'],'failure_tail':extra})
        return obs,reward,te,tr,info

    def info(self,rewards):
        info=super().info(rewards)
        info.update(arrived=bool(self.arrived),arrival_time_s=self.arrival_time,holding_failure=bool(self.holding_failed),
            phase_elapsed_s=float(self.drive.time-self.phase_origin),physical_time_s=float(self.drive.time))
        return info


def handoff(source,transport_config,carry_horizon=45.,record=False):
    check_physics(source.c,transport_config)
    # Validate through the same gate used by bank creation; no permissive fallback.
    capture_payload(source,'handoff-validation',0,test_only=True)
    before={'pose':source.drive.base_pose.copy(),'velocity':np.array([source.drive.speed,source.drive.yaw_rate]),
        'q':source.arm.q.copy(),'qd':source.arm.qd.copy(),'qdd':source.arm.qdd.copy(),
        'object':source.object_xy.copy(),'relative':source.gripper.attached_relative.copy(),
        'time':source.drive.time,'wheel_angles':copy.deepcopy(source.drive.wheel_angles)}
    target=CarryEnv(transport_config,record=record)
    # These are the SAME physical objects, not reinitialized copies. No reset()
    # or drive.reset()/arm.reset() occurs on the policy-switch path.
    target.robot=source.robot;target.drive=source.drive;target.arm=source.arm;target.gripper=source.gripper
    target.object_xy=source.object_xy.copy();target.object_yaw=source.object_yaw
    target.previous_action=mapped_grasp_action(source.previous_action)
    target.grasp_speed=source.grasp_speed;target.grasp_time=source.grasp_time
    initialize_carry_bookkeeping(target,carry_horizon)
    after={'pose':target.drive.base_pose,'velocity':np.array([target.drive.speed,target.drive.yaw_rate]),
        'q':target.arm.q,'qd':target.arm.qd,'qdd':target.arm.qdd,'object':target.object_xy,
        'relative':target.gripper.attached_relative,'time':target.drive.time,'wheel_angles':target.drive.wheel_angles}
    for key in ('pose','velocity','q','qd','qdd','object','relative'):np.testing.assert_array_equal(before[key],after[key])
    if before['time']!=after['time'] or before['wheel_angles']!=after['wheel_angles']:raise AssertionError('Handoff reset drive state')
    target.handoff_report={'reset_called':False,'physical_objects_shared':True,'object_pose_jump_m':0.,
        'relative_pose_jump_m':0.,'physical_time_s':target.drive.time,'base_speed_m_s':target.drive.speed,
        'normal_front_entry':True,'speed_gate_passed':True}
    return target


def step_grasp_with_destination_guard(env,action,transport_config):
    # Preserve the original observation/capture code. Only the new, otherwise
    # unseen physical obstacle is added as a separate guard for the A/B task.
    probe=copy.deepcopy(env.drive);before=env.drive.time
    result=env.step(action);elapsed=env.drive.time-before
    scene=replace(env.scene,table=GraspTable(transport_config.destination_table_pose,transport_config.table_size,transport_config.table_height))
    hit=grasp_collisions(env.robot,probe,scene,env.drive.speed,env.drive.yaw_rate,elapsed,max_translation=.01,max_rotation=.01)
    if hit['collision']:
        env.reason='body_collision';env.parts=hit['parts'];env.done=True
        return env.observation(),transport_config.reward_collision,True,False,env.info({'collision':transport_config.reward_collision})
    return result


class CaptureBank:
    def __init__(self,payloads,checkpoint_hash,purpose='train'):
        if not payloads:raise ValueError('No successful normal captures were collected')
        self.payloads=copy.deepcopy(payloads);self.checkpoint_hash=checkpoint_hash;self.purpose=purpose
        for state in self.payloads:
            if state['checkpoint_sha256']!=checkpoint_hash:raise ValueError('Mixed grasp checkpoints in capture bank')
            if purpose=='train' and state.get('test_only'):raise ValueError('Reproduction/test captures cannot be used as training data')
    def save(self,path):dump(path,{'version':1,'checkpoint_sha256':self.checkpoint_hash,'purpose':self.purpose,'captures':self.payloads})
    @classmethod
    def load(cls,path,provider,purpose=None):
        d=json.loads(Path(path).read_text());return cls(d['captures'],provider.checkpoint_hash,purpose or d['purpose'])


def collect_bank(provider,seeds,transport_config,max_successes=64,purpose='train',test_only=False):
    captures=[];attempts=[];steps=0
    if purpose=='train' and test_only:raise ValueError('Test-only captures cannot enter the training bank')
    env=GraspEnv(provider.config)
    try:
        for seed in seeds:
            obs,_=env.reset(seed=int(seed))
            while True:
                obs,_,te,tr,info=step_grasp_with_destination_guard(env,provider.predict(obs),transport_config);steps+=1
                if te or tr:break
            attempts.append({'seed':int(seed),'reason':info['reason']})
            if info['success']:captures.append(capture_payload(env,provider.checkpoint_hash,seed,test_only))
            if len(captures)>=max_successes:break
    finally:env.close();provider.assert_unchanged()
    return CaptureBank(captures,provider.checkpoint_hash,purpose),{'attempts':attempts,'capture_count':len(captures),'environment_steps':steps}


def relocate_capture(payload,config,distance,rng,max_attempts=256):
    if distance is None:return copy.deepcopy(payload)
    for _ in range(max_attempts):
        state=copy.deepcopy(payload);delta=float(rng.uniform(-np.pi,np.pi))
        angle=state['object_yaw']+delta-config.destination_table_pose[2]
        ext=np.abs(rotation(angle))@np.asarray(config.object_size[:2])/2
        limit=np.asarray(config.table_size)/2-config.placement_margin-ext
        axis=int(rng.integers(2));sign=float(rng.choice([-1.,1.]))
        local=rng.uniform(-limit,limit);local[axis]=sign*(limit[axis]+distance)
        desired=np.asarray(config.destination_table_pose[:2])+rotation(config.destination_table_pose[2])@local
        old=np.asarray(state['object_xy']);pose=np.asarray(state['drive']['base_pose'])
        pose[:2]=desired+rotation(delta)@(pose[:2]-old);pose[2]+=delta
        state['drive']['base_pose']=pose.tolist();state['object_xy']=desired.tolist();state['object_yaw']=float(wrap(state['object_yaw']+delta))
        xmin,xmax,ymin,ymax=config.workspace
        if not xmin<pose[0]<xmax or not ymin<pose[1]<ymax:continue
        env=CarryEnv(config)
        try:
            restore_payload(env,state)
            hit=motion_collisions(env.robot,env.drive,env.scene,env.drive.speed,env.drive.yaw_rate,config.dt,max_translation=.01,max_rotation=.01)
            if hit['collision']:continue
            actual=goal_state(config,env.object_xy,env.object_yaw)[0]
            if abs(actual-distance)>1e-7:raise AssertionError('Object-distance curriculum is inconsistent')
            state['curriculum_distance_m']=distance;return state
        finally:env.close()
    raise RuntimeError('No collision-free curriculum transform; add diverse normal capture states or expand the workspace')
