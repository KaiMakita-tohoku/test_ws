"""Lightweight moving geometric grasp. No mesh contacts, IK, or grasp physics."""
import numpy as np
from ...experiment_logs import emit
from dataclasses import replace
import gymnasium as gym
from gymnasium import spaces
from .reward_shapes import entry_potential
from .transport_task import GOAL_OBSERVATION_NAMES,goal_state,goal_observation
from .config import Config
from .arm import HeightArm
from ...mobile_manipulator_2d import MobileManipulator2D,DifferentialDrive2D,ARM_JOINTS,HOME_SLIDE
from ...manipulator_environment import Scene,Table,GraspObject,Box2D,motion_collisions,rotation
from ..lidar_observation import PlanarLidar
from ..whole_body.grasp import box_corners,region_overlap
from .camera import observe as camera_observe
from .fingers import audit,polygon as object_polygon


class Pinch:
    """Front entry immediately captures the object; no delayed pinch test.

    CLOSING and the progress/opening channels remain reserved for checkpoint
    shape compatibility. HOLD/closed/progress=1 describe an instantaneous
    symbolic close, not measured mechanical closure or physical grasp.
    """
    states=('OPEN','CLOSING','HOLD','FAILED')
    def __init__(self,c):self.c=c;self.reset()
    def reset(self):
        self.state='OPEN';self.detected=False;self.ever_detected=False;self.progress=0.
        self.opening=self.c.opening;self.escaped=False;self.closed=False;self.geometric_grasp=False
        self.normal_entry=False;self.penetration=None;self.previous_relative=None;self.previous_yaw=0.
        self.entry_state={'departing':False,'entry_count':0,'exit_count':0,'post_entry_contact':False,'contact_parts':[]}
        self.attached_relative=None;self.attached_relative_yaw=None

    def prime(self,relative,yaw):
        self.previous_relative=np.array(relative,float);self.previous_yaw=float(yaw)

    def sensor(self,relative,relative_yaw):
        c=self.c;r=np.eye(3);r[:2,:2]=rotation(relative_yaw)
        corners=box_corners(np.r_[relative,0.],r,c.object_size)
        half=np.array([c.detector_length,self.opening,c.detector_height])/2
        detected=region_overlap(corners,r,-half,half)
        potential=float(np.exp(-np.sum((relative/np.array([.06,.03]))**2)))
        return bool(detected),potential

    def update(self,relative,yaw,dt):
        if not np.isfinite(dt) or dt<=0:raise ValueError('positive finite dt required')
        if self.state=='FAILED':return self.sensor(relative,yaw)[1]
        if self.geometric_grasp:return self.sensor(self.attached_relative,self.attached_relative_yaw)[1]
        if self.previous_relative is None:self.prime(relative,yaw)
        self.normal_entry,self.penetration=audit(self.c,self.previous_relative,self.previous_yaw,
            relative,yaw,self.opening,self.normal_entry,self.entry_state)
        self.escaped=self.entry_state['entry_count']>0 and not self.normal_entry
        self.prime(relative,yaw)
        detected,potential=self.sensor(relative,yaw);self.detected=detected
        if self.penetration is not None:
            self.state='FAILED';return potential
        if self.normal_entry:
            self.attached_relative=np.array(relative,float).copy();self.attached_relative_yaw=float(yaw)
            self.state='HOLD';self.geometric_grasp=True;self.closed=True;self.progress=1.
            self.ever_detected=bool(detected)
            outline=object_polygon(self.c,relative,yaw)
            self.opening=min(self.c.opening,2*max(abs(outline[:,1])))
        return potential


GROUPS=(('base_velocity',2),('joint',2),('joint_velocity',2),('joint_target',2),('previous_action',4),
        ('ee_body_xy',2),('object_body_xy',2),('object_ee_xy',2),('object_size_xy',2),
        ('ee_yaw_sincos',2),('object_yaw_sincos',2),('gripper_state',4),('sensor_progress_opening',3),
        ('elbow_height_angle_velocity',3),('escaped',1),('time_remaining',1),('lidar',36))
OBSERVATION_NAMES=tuple(f'{name}_{i}' for name,n in GROUPS for i in range(n))
OBSERVATION_NAMES+=('camera_detected','camera_u','camera_depth')
TWIST_GROUPS=tuple((name,3 if name in ('joint','joint_velocity','joint_target') else 5 if name=='previous_action' else n) for name,n in GROUPS)
TWIST_OBSERVATION_NAMES=tuple(f'{name}_{i}' for name,n in TWIST_GROUPS for i in range(n))+('camera_detected','camera_u','camera_depth')
TWIST_OBSERVATION_NAMES+=tuple(f'reference_acceleration_{i}' for i in range(3))+tuple(f'accepted_joint_target_{i}' for i in range(3))+('reference_time_remaining',)


class PlanarGraspEnv(gym.Env):
    metadata={'render_modes':[]}
    def __init__(self,config=None,record=False):
        self.c=config or Config();self.record=record;self.twist=self.c.arm_mode=='three'
        if self.twist:
            from .twist_arm import TwistArm
            self.arm=TwistArm(self.c)
        else:self.arm=HeightArm(self.c)
        self.observation_names=(TWIST_OBSERVATION_NAMES if self.twist else OBSERVATION_NAMES)+GOAL_OBSERVATION_NAMES
        self.robot=MobileManipulator2D();self.drive=DifferentialDrive2D(self.robot);self.lidar=PlanarLidar()
        c=self.c
        self.scene=Scene(Table(c.table_pose,c.table_size,c.table_height),
            GraspObject((*c.object_xy,c.object_yaw),tuple(c.object_size[:2]),c.height),Box2D(c.destination_table_pose,c.table_size),
            additional_tables=(Table(c.destination_table_pose,c.table_size,c.table_height),))
        self.tables=(self.scene.table,*self.scene.additional_tables)
        if not np.all(abs(self.scene.table.to_local(np.array(c.object_xy)))+np.abs(rotation(c.object_yaw-c.table_pose[2]))@np.array(c.object_size[:2])/2<=np.array(c.table_size)/2+1e-9):
            raise ValueError('object is not supported by tabletop')
        self.gripper=Pinch(c);self.action_space=spaces.Box(-1.,1.,(5 if self.twist else 4,),np.float32)
        self.object_xy=np.array(c.object_xy,float);self.object_yaw=float(c.object_yaw)
        self.observation_space=spaces.Box(-np.inf,np.inf,(len(self.observation_names),),np.float32)
        self.done=True

    def sync(self):
        self.robot.set_state(self.drive.base_pose,{**dict(zip(ARM_JOINTS,self.arm.q)),**self.drive.wheel_angles,
            'Left_Slide_Unit':HOME_SLIDE,'Right_Slide_Unit':HOME_SLIDE})

    def state(self):
        tool,yaw,points=self.arm.fk();base=self.drive.base_pose;r=rotation(base[2])
        ee=r@tool[:2]+base[:2];angle=base[2]+yaw
        if self.gripper.attached_relative is not None:
            self.object_xy=ee+rotation(angle)@self.gripper.attached_relative
            self.object_yaw=float(np.arctan2(np.sin(angle+self.gripper.attached_relative_yaw),np.cos(angle+self.gripper.attached_relative_yaw)))
            self.scene=replace(self.scene,object=replace(self.scene.object,pose=(*self.object_xy,self.object_yaw),z=self.c.height))
        relative=rotation(angle).T@(self.object_xy-ee)
        return tool,ee,angle,relative,points

    def observation(self):
        c=self.c;tool,ee,yaw,relative,points=self.state();q=self.arm.reference.q
        norm=lambda a:2*(a-self.arm.lower)/(self.arm.upper-self.arm.lower)-1
        body=rotation(self.drive.base_pose[2]).T@(self.object_xy-self.drive.base_pose[:2])
        scan=self.lidar.scan(self.drive.base_pose,self.tables,self.drive.time)
        values=np.r_[[self.drive.speed/c.max_speed,self.drive.yaw_rate/c.max_yaw_rate],norm(q),
            self.arm.reference.velocity/c.joint_speed,norm(self.arm.target),self.previous_action,
            tool[:2],body,relative,np.array(c.object_size[:2])/.1,
            np.sin(yaw-self.drive.base_pose[2]),np.cos(yaw-self.drive.base_pose[2]),
            np.sin(self.object_yaw-yaw),np.cos(self.object_yaw-yaw),
            [float(self.gripper.state==s) for s in self.gripper.states],
            float(self.gripper.detected),self.gripper.progress,self.gripper.opening/c.opening,
            points[4,2]-c.height,self.arm.q[2]/(np.pi/2),self.arm.qd[2]/c.joint_speed,
            float(self.gripper.escaped),max(0,1-self.drive.time/c.duration),scan.ranges/5.,
            camera_observe(c,ee,yaw,self.object_xy,self.object_yaw).vector()].astype(np.float32)
        if self.twist:
            values=np.r_[values,self.arm.reference.acceleration/c.joint_acceleration,
                norm(self.arm.accepted_target),self.arm.remaining/c.reference_max_seconds].astype(np.float32)
        values=np.r_[values,goal_observation(c,self.drive.base_pose,self.object_xy,self.picked_up and self.gripper.attached_relative is not None,self.placement_elapsed)].astype(np.float32)
        if values.shape!=self.observation_space.shape or not np.isfinite(values).all():raise RuntimeError('observation shape/finite')
        return values

    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        if options:raise ValueError('initialization is controlled by configuration and seed')
        c=self.c;self.gripper.reset();self.previous_action=np.zeros(self.action_space.shape[0]);self.episode_return=0.
        self.object_xy=np.array(c.object_xy,float);self.object_yaw=float(c.object_yaw)
        self.picked_up=False;self.delivered=False;self.placed=False;self.placement_elapsed=0.
        self.last_object_speed=0.;self.last_object_angular_speed=0.
        self.scene=replace(self.scene,object=replace(self.scene.object,pose=(*self.object_xy,self.object_yaw),z=c.height))
        self.trace=[];self.base_rows=[];self.length=0.;self.reason='running';self.parts=[];self.grasp_speed=None;self.grasp_time=None
        for reset_candidate in range(100):
            pose=np.array(c.start)+self.np_random.uniform(-np.array(c.start_jitter),np.array(c.start_jitter))
            self.drive.reset(pose)
            q=np.array(c.initial_arm)+self.np_random.uniform(-np.array(c.arm_jitter),np.array(c.arm_jitter))
            self.arm.reset(q);self.sync()
            if motion_collisions(self.robot,self.drive,self.scene,0.,0.,c.arm_dt)['collision']:
                emit('base_reset_candidate',candidate_attempt=reset_candidate+1,status='failed',reason='body_collision')
                continue
            _,_,yaw,relative,_=self.state()
            # No initial detection/success; policy must produce the approach.
            if not self.gripper.sensor(relative,self.object_yaw-yaw)[0]:
                emit('base_reset_candidate',candidate_attempt=reset_candidate+1,status='passed')
                break
            emit('base_reset_candidate',candidate_attempt=reset_candidate+1,status='failed',reason='initial_detection')
        else:raise ValueError('cannot generate noncolliding undetected initial state')
        self.gripper.prime(relative,self.object_yaw-yaw)
        self.done=False;self.log({});return self.observation(),self.info({})

    def info(self,rewards):
        _,ee,yaw,_,_=self.state();camera=camera_observe(self.c,ee,yaw,self.object_xy,self.object_yaw)
        result={'camera_detected':camera.camera_detected,'camera_u':camera.camera_u,'camera_depth':camera.camera_depth,
            'reason':self.reason,'success':self.reason=='success','collision':self.reason=='body_collision',
            'collision_parts':list(self.parts),'reward_components':dict(rewards),'gripper':self.gripper.state,
            'normal_entry':self.gripper.normal_entry,'finger_penetration':self.gripper.penetration,
            'ever_normal_entry':self.gripper.entry_state['entry_count']>0,
            'normal_entry_count':self.gripper.entry_state['entry_count'],'normal_exit_count':self.gripper.entry_state['exit_count'],
            'post_entry_contact':self.gripper.entry_state['post_entry_contact'],
            'ever_post_entry_contact':self.gripper.entry_state.get('ever_post_entry_contact',False),
            'detected':self.gripper.detected,'closure_complete':self.gripper.closed,'geometric_grasp':self.gripper.geometric_grasp,
            'physical_grasp':False,'grasp_speed_m_s':self.grasp_speed,'duration_s':float(self.drive.time),
            'object_attached':self.gripper.attached_relative is not None,'grasp_rule':'instant_front_entry',
            'grasp_time_s':self.grasp_time,
            'closure_mode':'instant_symbolic','object_pose_world':[*self.object_xy,self.object_yaw],
            'ee_distance_m':float(np.linalg.norm(self.state()[3])),
            'path_length_m':float(self.length),'episode_return':float(self.episode_return)}
        gap,supported,_=goal_state(self.c,self.object_xy,self.object_yaw)
        result.update(pickup_success=self.picked_up,delivered=self.delivered,placed=self.placed,
            task_phase='placed' if self.placed else 'delivered' if self.delivered else 'transport' if self.picked_up else 'pickup',
            transport_distance_m=float(gap),destination_supported=bool(supported),
            destination_table_pose=list(self.c.destination_table_pose),placement_elapsed_s=self.placement_elapsed,
            object_speed_m_s=self.last_object_speed,object_angular_speed_rad_s=self.last_object_angular_speed)
        if self.twist:result['reference_diagnostics']=dict(self.arm.audit)
        return result

    def log(self,rewards):
        if not self.record:return
        tool,ee,yaw,relative,points=self.state();r=rotation(self.drive.base_pose[2])
        self.trace.append({'t':float(self.drive.time),'base':self.drive.base_pose.tolist(),'v':self.drive.speed,'omega':self.drive.yaw_rate,
            'q':self.arm.q.tolist(),'qd':self.arm.qd.tolist(),'qdd':self.arm.qdd.tolist(),'joint_target':self.arm.target.tolist(),
            'ee':[float(ee[0]),float(ee[1]),self.c.height],'yaw':float(yaw),'object_relative':relative.tolist(),
            'arm_points':np.column_stack((points[:,:2]@r.T+self.drive.base_pose[:2],points[:,2])).tolist(),
            'gripper':self.gripper.state,'detected':self.gripper.detected,'progress':self.gripper.progress,
            'opening':self.gripper.opening,'reason':self.reason,'collision_parts':list(self.parts),'reward_components':dict(rewards)})
        self.trace[-1].update(camera=camera_observe(self.c,ee,yaw,self.object_xy,self.object_yaw).to_dict(),
            normal_entry=self.gripper.normal_entry,finger_penetration=self.gripper.penetration)
        self.trace[-1].update(object_pose_world=[*self.object_xy,self.object_yaw],object_attached=self.gripper.attached_relative is not None,
            grasp_rule='instant_front_entry',closure_mode='instant_symbolic')
        self.trace[-1].update(pickup_success=self.picked_up,delivered=self.delivered,placed=self.placed,
            destination_table_pose=list(self.c.destination_table_pose),placement_elapsed_s=self.placement_elapsed,
            task_phase='placed' if self.placed else 'delivered' if self.delivered else 'transport' if self.picked_up else 'pickup',
            transport_distance_m=float(goal_state(self.c,self.object_xy,self.object_yaw)[0]),object_z=self.c.height)
        self.trace[-1]['entry_state']=dict(self.gripper.entry_state)
        if self.twist:self.trace[-1]['reference']={**self.arm.audit,'remaining_s':self.arm.remaining,
            'accepted_target_rad':self.arm.accepted_target.tolist(),'independent_acceleration_rad_s2':self.arm.reference.acceleration.tolist()}

    def release_object(self):
        """Symbolic placement at unchanged table height; not contact dynamics."""
        self.state()  # Freeze the last attached world pose before detaching.
        grip=self.gripper;grip.attached_relative=None;grip.attached_relative_yaw=None
        grip.geometric_grasp=False;grip.closed=False;grip.state='OPEN';grip.opening=self.c.opening
        grip.normal_entry=False;grip.progress=0.;self.placed=True
        self.last_object_speed=0.;self.last_object_angular_speed=0.

    def step(self,action):
        if self.done:raise RuntimeError('reset required')
        c=self.c;action=np.asarray(action,float)
        if action.shape!=self.action_space.shape or not np.isfinite(action).all():raise ValueError('finite action required')
        action=np.clip(action,-1,1);self.previous_action=action.copy()
        speed=action[0]*c.max_speed if c.allow_reverse else (action[0]+1)*c.max_speed/2
        desired=np.array([speed,action[1]*c.max_yaw_rate])
        target=self.arm.lower+(action[2:]+1)*(self.arm.upper-self.arm.lower)/2
        duration=min(c.dt,c.duration-self.drive.time);current=np.array([self.drive.speed,self.drive.yaw_rate])
        applied=current+np.clip(desired-current,-np.array([c.acceleration,c.angular_acceleration])*duration,
                               np.array([c.acceleration,c.angular_acceleration])*duration)
        remaining=duration;totals={}
        while remaining>1e-10:
            h=min(c.arm_dt,remaining);_,_,old_yaw,old_relative,_=self.state()
            was_picked=self.picked_up;old_xy=self.object_xy.copy();old_object_yaw=self.object_yaw
            old_insertion=0. if was_picked else entry_potential(c,old_relative,self.object_yaw-old_yaw)
            old_transport=goal_state(c,self.object_xy,self.object_yaw)[2] if was_picked else 0.
            hit=motion_collisions(self.robot,self.drive,self.scene,*applied,h,max_translation=.01,max_rotation=.01)
            pose=self.drive.base_pose.copy();time=float(self.drive.time)
            self.arm.step(target,h);self.drive.step(*applied,h);self.sync();self.length+=abs(applied[0])*h
            self.base_rows.append([time,*pose,*applied])
            _,_,yaw,relative,_=self.state()
            if not was_picked and not hit['collision']:self.gripper.update(relative,self.object_yaw-yaw,h)
            self.state()  # Carry the captured object with the tool, including yaw.
            capture=not was_picked and self.gripper.geometric_grasp and not hit['collision'] and self.gripper.penetration is None
            valid_pickup=capture and applied[0]>=c.minimum_grasp_speed
            if capture:self.grasp_speed=float(applied[0]);self.grasp_time=float(self.drive.time)
            if valid_pickup:self.picked_up=True
            self.last_object_speed=float(np.linalg.norm(self.object_xy-old_xy)/h)
            dyaw=np.arctan2(np.sin(self.object_yaw-old_object_yaw),np.cos(self.object_yaw-old_object_yaw))
            self.last_object_angular_speed=float(abs(dyaw)/h)
            gap,supported,transport_potential=goal_state(c,self.object_xy,self.object_yaw)
            stable=(self.picked_up and supported and abs(applied[0])<=c.placement_speed and abs(applied[1])<=c.placement_angular_speed
                and self.last_object_speed<=c.placement_speed and self.last_object_angular_speed<=c.placement_angular_speed)
            self.placement_elapsed=self.placement_elapsed+h if stable else 0.
            x,y=self.drive.base_pose[:2];xmin,xmax,ymin,ymax=c.workspace
            if hit['collision']:self.reason='body_collision';self.parts=hit['parts']
            elif self.gripper.penetration is not None:self.reason='finger_penetration'
            elif capture and not valid_pickup:self.reason='stopped_grasp'
            elif not xmin<x<xmax or not ymin<y<ymax:self.reason='out_of_bounds'
            elif self.picked_up and self.placement_elapsed>=c.placement_hold_seconds-1e-9:
                self.delivered=True;self.reason='success'
                if c.release_at_delivery:self.release_object()
            elif self.drive.time>=c.duration-1e-9:self.reason='timeout'
            insertion=0. if self.picked_up else entry_potential(c,relative,self.object_yaw-yaw)
            transport_potential=float(transport_potential) if self.picked_up else 0.
            rewards={'reach':0. if was_picked else c.reward_reach*(np.linalg.norm(old_relative)-np.linalg.norm(relative)),
                'insertion':c.reward_insertion*(insertion-old_insertion),
                'pickup':c.reward_pickup if valid_pickup else 0.,
                'transport':c.reward_transport*(transport_potential-old_transport),
                'success':c.reward_success if self.reason=='success' else 0.,
                'collision':c.reward_collision if self.reason=='body_collision' else 0.,
                'timeout':c.reward_timeout if self.reason=='timeout' else 0.,
                'failure':c.reward_failure if self.reason in ('stopped_grasp','out_of_bounds') else 0.,
                'finger_penetration':c.reward_penetration if self.reason=='finger_penetration' else 0.,
                'distance':-c.reward_distance*min(float(gap) if self.picked_up else np.linalg.norm(relative),c.distance_cost_cap)*h,
                'time':-c.reward_time*h}
            if remaining-h<=1e-10 or self.reason!='running':
                terminal=self.reason!='running'
                rewards['insertion']+=c.reward_insertion*(-insertion if terminal else (c.gamma-1)*insertion)
                rewards['transport']+=c.reward_transport*(-transport_potential if terminal else (c.gamma-1)*transport_potential)
            for key,value in rewards.items():totals[key]=totals.get(key,0.)+float(value)
            self.episode_return+=sum(rewards.values());self.log(rewards);remaining-=h
            if self.reason!='running':break
        self.done=self.reason!='running';return self.observation(),float(sum(totals.values())),self.done,False,self.info(totals)

    def render(self):return None
    def close(self):pass
