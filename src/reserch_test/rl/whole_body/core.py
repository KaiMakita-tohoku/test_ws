"""Single-policy base+arm B1/B2 environment; all grasp outcomes are geometric."""
from dataclasses import asdict,replace
from collections import deque
import numpy as np
from ...mobile_manipulator_2d import MobileManipulator2D,DifferentialDrive2D,ARM_JOINTS,HOME_SLIDE,finger_displacement
from ...manipulator_environment import Scene,rotation,table_collisions,wrap_angle
from ...trajectory_tools import Trajectory
from ..lidar_observation import PlanarLidar
from .arm import ArmModel,transform,rpy,rotation_log
from .motion import PoseTrajectory,JointTrajectory
from .grasp import GeometricGripper,box_corners
from .geometry import WorldGeometry


GROUPS=(('base',4),('lidar',36),('joint_angle',5),('joint_velocity',5),('ee_position',3),
    ('ee_rpy_sincos',6),('command_position',3),('command_pitch_yaw_sincos',4),
    ('raw_target_position',3),('raw_target_pitch_yaw_sincos',4),('command_velocity',5),
    ('ik_errors',5),('object_body_position',3),('object_ee_position',3),('object_size',3),
    ('object_body_rpy_sincos',6),('gripper_state',4),('gripper_sensor',5),('previous_arm_action',4),
    ('safety',2),('motion_history',1))
OBSERVATION_NAMES=tuple(f'{name}_{i}' for name,count in GROUPS for i in range(count))


class WholeBodyCore:
    observation_names=OBSERVATION_NAMES
    def __init__(self,config,scene=None):
        self.config=config;self.base_scene=Scene() if scene is None else scene
        self.robot=MobileManipulator2D();self.drive=DifferentialDrive2D(self.robot)
        self.arm=ArmModel(config);self.lidar=PlanarLidar();self._needs_reset=True
        self.motor_angles=np.linspace(0.,1.3192307267785,200)
        self.finger_travel=np.array([finger_displacement(a) for a in self.motor_angles])

    def sync_robot(self):
        displacement=max(0.,(self.gripper.opening-.00005)/2)
        motor=float(np.interp(displacement,self.finger_travel,self.motor_angles))
        joints={**dict(zip(ARM_JOINTS,self.joints.q)),'Gripper_Robate':motor,
                'Left_Slide_Unit':HOME_SLIDE,'Right_Slide_Unit':HOME_SLIDE,**self.drive.wheel_angles}
        self.robot.set_state(self.drive.base_pose,joints)
        return motor

    def base_transform(self):return transform([*self.drive.base_pose[:2],0.],[0.,0.,self.drive.base_pose[2]])
    def ee_body(self):return self.arm.fk(self.joints.q)
    def ee_world(self):return self.base_transform()@self.ee_body()
    def object_world(self):return transform([*self.scene.object.pose[:2],self.scene.object.z],
        [self.config.object_rpy[0],self.config.object_rpy[1],self.scene.object.pose[2]+self.config.object_rpy[2]])

    def reset(self,seed=None,options=None,rng=None):
        c=self.config;rng=np.random.default_rng(seed) if rng is None else rng
        options={} if options is None else dict(options)
        if set(options)-{'start_pose','initial_speed'}:raise ValueError('whole-body reset supports start_pose/initial_speed')
        for _ in range(c.reset_attempts):
            table_delta=rng.uniform(-np.array(c.table_jitter),c.table_jitter)
            table_pose=np.array(self.base_scene.table.pose)+table_delta
            table=replace(self.base_scene.table,pose=tuple(table_pose))
            object_delta=rng.uniform(-np.array(c.object_jitter),c.object_jitter)
            local=self.base_scene.table.to_local(np.array(self.base_scene.object.pose[:2]))+object_delta[:2]
            obj_xy=table.to_world(local)
            obj=replace(self.base_scene.object,pose=(*obj_xy,self.base_scene.object.pose[2]+table_delta[2]+object_delta[3]),
                        z=self.base_scene.object.z+object_delta[2],size=tuple(c.object_size[:2]))
            self.scene=replace(self.base_scene,table=table,object=obj)
            pose=np.asarray(options.get('start_pose',np.array(c.start_pose)+rng.uniform(-np.array(c.start_jitter),c.start_jitter)),dtype=float)
            speed=float(options.get('initial_speed',rng.uniform(*c.initial_speed)))
            if pose.shape!=(3,) or not np.isfinite([*pose,speed]).all() or not 0<=speed<=c.max_speed:raise ValueError('invalid reset state')
            self.drive.reset(pose);self.drive.speed=speed
            self.joints=JointTrajectory(c.initial_q,self.arm.lower,self.arm.upper,c.joint_speed,c.joint_acceleration)
            self.gripper=GeometricGripper(c);self.sync_robot()
            sampled=[]
            for obstacle in c.obstacles:
                value=np.array(obstacle,dtype=float);jitter=rng.uniform(-np.array(c.obstacle_jitter),c.obstacle_jitter)
                value[[0,1,6]]+=jitter;sampled.append(tuple(value))
            self.sampled_obstacles=tuple(sampled)
            self.geometry=WorldGeometry(replace(c,obstacles=self.sampled_obstacles),self.scene)
            # Support/footprint use the entire oriented object, not its centre.
            object_t=self.object_world();corners=box_corners(object_t[:3,3],object_t[:3,:3],c.object_size)
            supported=corners[:,2].min()>=table.height-1e-6 and np.all(abs(table.to_local(corners[:,:2]))<=np.array(table.size)/2+1e-9)
            ee0,arm0=self.arm.fk(self.joints.q,points=True);base0=self.base_transform()
            arm_contact=self.geometry.arm_contacts(arm0@base0[:3,:3].T+base0[:3,3])
            gripper_contact=self.geometry.gripper_contacts(base0@ee0,self.gripper.opening,self.arm)
            xmin,xmax,ymin,ymax=c.workspace
            if supported and xmin<pose[0]<xmax and ymin<pose[1]<ymax and self.geometry.clearance(self.robot)[0]>0 and not arm_contact and not gripper_contact:break
            if options:raise ValueError('colliding start or unsupported object')
        else:raise ValueError('No valid whole-body reset; check table/object/start configuration')
        actual=self.ee_body();angles=rpy(actual[:3,:3])
        command_start=np.r_[actual[:3,3],angles[1:]];command_start[2]=c.ee_height
        self.command=PoseTrajectory(command_start,c)
        self.raw_target=np.r_[actual[:3,3],angles[1:]];self.raw_target[2]=c.ee_height
        self.arm_control=None;self.arm_control_log=None
        if c.arm_control_mode=='projected':
            from .feasible_arm import FeasibleArmController
            self.arm_control=FeasibleArmController(self.arm,self.joints.q)
        self.previous_action=np.zeros(6,dtype=np.float32);self.target_velocity=np.array([speed,0.])
        self.last_ik={'accepted':True,'status':'reset','position_error_m':0.,'orientation_error_rad':0.,'roll_residual_rad':float(angles[0]),'pitch_yaw_error_rad':0.}
        self.safety_info={'predicted_collision':None,'stopping_distance_m':speed*c.safety_reaction_seconds+speed**2/(2*c.max_acceleration),'near_obstacle':False}
        self.safety_intervened=False;self.safety_count=0;self.prediction_count=0
        self.seed=seed;self.steps=0;self.path_length=0.;self.episode_return=0.;self.ik_attempts=0;self.ik_failures=0
        self.ik_outside=0;self.ik_numerical=0;self.ik_roll_approximation=0
        self.rows=[];self.trace=[];self.pose_history=[pose.copy()];self.speed_history=deque();self.motion_duration=0.
        self.grasp_time=None;self.grasp_speed=None;self.pregrasp_mean_speed=None;self.joint_limit_violations=0
        self.last_joint_acceleration=np.zeros(5)
        self.max_command_speed=0.;self.max_command_acceleration=0.;self.max_command_angular_speed=0.;self.max_command_angular_acceleration=0.
        self.min_clearance=float('inf');self.min_lidar=5.;self.max_abs_omega=0.;self.last_relative=(np.linalg.inv(self.ee_world())@self.object_world())[:3,3]
        self.last_ee_position=self.ee_world()[:3,3].copy()
        heading=pose[2]+self.drive.heading_offset
        self.last_ee_velocity=np.array([speed*np.cos(heading),speed*np.sin(heading),0.])
        self.actual_ee_max_speed=float(speed);self.actual_ee_max_acceleration=0.
        self.diagnostics={'t':[],'lidar_ranges_m':[],'sensor_poses_world':[]}
        self._needs_reset=False;info=self._record('running',{},[],0.,np.zeros(5),np.zeros(5))
        return self.observation(),info

    def sensor_pose(self):
        pose=self.drive.base_pose;c=self.config
        return np.r_[pose[:2]+rotation(pose[2])@np.array(c.lidar_offset[:2]),pose[2]+c.lidar_offset[2]]

    def sensor_scan(self):return self.lidar.scan(self.sensor_pose(),self.geometry.lidar_boxes(),self.drive.time)

    def errors(self):
        ee=self.ee_world();obj=self.object_world();centre=ee[:3,3]+ee[:3,:3]@np.array([(sum(self.config.grasp_x))/2,0.,0.])
        distance=float(np.linalg.norm(obj[:3,3]-centre))
        alignment=float((np.dot(ee[:3,0],obj[:3,0])+np.dot(ee[:3,2],obj[:3,2]))/2)
        return distance,alignment

    def observation(self):
        c=self.config;ee=self.ee_body();object_body=np.linalg.inv(self.base_transform())@self.object_world()
        object_ee=np.linalg.inv(ee)@object_body
        trig=lambda a:np.ravel(np.column_stack([np.sin(a),np.cos(a)]))
        groups=[np.array([self.drive.speed/c.max_speed,self.drive.yaw_rate/c.max_yaw_rate,*self.previous_action[:2]]),
            self.sensor_scan().ranges/5.,2*(self.joints.q-self.arm.lower)/(self.arm.upper-self.arm.lower)-1,
            self.joints.velocity/c.joint_speed,ee[:3,3],trig(rpy(ee[:3,:3])),self.command.pose[:3],trig(self.command.pose[3:]),
            self.raw_target[:3],trig(self.raw_target[3:]),self.command.velocity/np.array([c.ee_speed]*3+[c.ee_angular_speed]*2),
            [float(np.linalg.norm(ee[:3,3]-self.command.pose[:3])),
             float(np.linalg.norm(rotation_log(transform(rpy=[0.,*self.command.pose[3:]])[:3,:3]@ee[:3,:3].T))),
             self.last_ik['position_error_m'],self.last_ik['orientation_error_rad'],float(self.last_ik['accepted'])],
            object_body[:3,3],object_ee[:3,3],c.object_size,trig(rpy(object_body[:3,:3])),
            [float(self.gripper.state==s) for s in self.gripper.states],
            [float(self.gripper.detected),self.gripper.progress,self.gripper.opening,float(self.gripper.escaped),float(self.gripper.ever_detected)],
            self.previous_action[2:],[float(c.safety_monitor),float(self.safety_intervened)],
            [min(1.,self.motion_duration/c.speed_history_seconds)]]
        observation=np.concatenate([np.atleast_1d(g) for g in groups]).astype(np.float32)
        if observation.shape!=(len(OBSERVATION_NAMES),) or not np.isfinite(observation).all():raise RuntimeError('Invalid whole-body observation')
        return observation

    def step(self,action):
        if self._needs_reset:raise RuntimeError('reset required')
        c=self.config;a=np.asarray(action,dtype=np.float32)
        if a.shape!=(6,) or not np.isfinite(a).all():raise ValueError('six finite actions required')
        a=np.clip(a,-1.,1.);dt=min(c.dt,c.max_episode_seconds-self.drive.time)
        target=np.array([(float(a[0])+1)*c.max_speed/2,float(a[1])*c.max_yaw_rate])
        self.target_velocity=target.copy();old=np.array([self.drive.speed,self.drive.yaw_rate]);limit=np.array([c.max_acceleration,c.max_yaw_acceleration])*dt
        applied=old+np.clip(target-old,-limit,limit);self.safety_intervened=False
        if c.safety_monitor:
            self.safety_info=self.geometry.safety(self.robot,self.drive,*applied)
            self.prediction_count+=int(self.safety_info['predicted_collision'])
            if self.safety_info['predicted_collision'] or self.safety_info['clearance_m']<.03:
                applied=old+np.clip(-old,-limit,limit);self.safety_intervened=True;self.safety_count+=1
        bounds=[c.ee_x,c.ee_y,c.ee_pitch,c.ee_yaw]
        mapped=[lo+(float(value)+1)*(hi-lo)/2 for value,(lo,hi) in zip(a[2:],bounds)]
        self.raw_target=np.array([mapped[0],mapped[1],c.ee_height,mapped[2],mapped[3]])
        self.previous_action=a.copy();totals={k:0. for k in ('reach','alignment','insertion','grasp','motion','collision','clearance','margin','time','failure','ik_failure')}
        remaining=dt;reason='running';parts=[]
        while remaining>1e-10:
            h=min(c.arm_dt,remaining);before_pose=self.drive.base_pose.copy();before_time=self.drive.time
            old_distance,old_alignment=self.errors()
            if self.arm_control is None:
                command,command_v,command_a=self.command.step(self.raw_target,h)
            else:
                self.arm_control_log=self.arm_control.step(self.raw_target,self.joints.q,h)
                command=self.arm_control_log['command'];command_v=self.arm_control_log['velocity'];command_a=self.arm_control_log['acceleration']
                self.command.pose=command.copy();self.command.velocity=command_v.copy()
            self.max_command_speed=max(self.max_command_speed,float(np.linalg.norm(command_v[:3])))
            self.max_command_acceleration=max(self.max_command_acceleration,float(np.linalg.norm(command_a[:3])))
            angular_speed=float(np.linalg.norm(command_v[3:])) if self.arm_control is None else float(np.linalg.norm(self.arm_control_log['angular_velocity']))
            self.max_command_angular_speed=max(self.max_command_angular_speed,angular_speed)
            physical_angular_acceleration=float(np.sqrt(np.sum(command_a[3:]**2)+(command_v[3]*command_v[4])**2)) if self.arm_control is None else float(np.linalg.norm(self.arm_control_log['angular_acceleration']))
            self.max_command_angular_acceleration=max(self.max_command_angular_acceleration,physical_angular_acceleration)
            self.last_ik=self.arm.solve(command,self.joints.q) if self.arm_control is None else self.arm_control_log['ik']
            self.ik_attempts+=1;self.ik_failures+=int(not self.last_ik['accepted'])
            self.ik_outside+=int(self.last_ik['status']=='outside_bound');self.ik_numerical+=int(self.last_ik['status']=='numerical_failure')
            self.ik_roll_approximation+=int(self.last_ik['status']=='roll_residual')
            q,qd,qdd=self.joints.step(self.last_ik['q'],h)
            self.last_joint_acceleration=qdd.copy()
            self.joint_limit_violations+=int(np.any(q<self.arm.lower-1e-9) or np.any(q>self.arm.upper+1e-9))
            parts=self.geometry.swept(self.robot,self.drive,*applied,h)
            pose,wheels=self.drive.step(*applied,h);self.sync_robot()
            self.rows.append([before_time,*before_pose,*applied]);self.path_length+=abs(float(applied[0]))*h;self.pose_history.append(pose.copy())
            ee=self.ee_world();ee_velocity=(ee[:3,3]-self.last_ee_position)/h
            self.actual_ee_max_speed=max(self.actual_ee_max_speed,float(np.linalg.norm(ee_velocity)))
            self.actual_ee_max_acceleration=max(self.actual_ee_max_acceleration,float(np.linalg.norm(ee_velocity-self.last_ee_velocity)/h))
            self.last_ee_position=ee[:3,3].copy();self.last_ee_velocity=ee_velocity
            relative=(np.linalg.inv(ee)@self.object_world())[:3,3]
            relative_speed=float(np.linalg.norm(relative-self.last_relative)/h);self.last_relative=relative
            detection=self.gripper.update(ee,self.object_world(),c.object_size,h,relative_speed);self.sync_robot()
            self.speed_history.append((float(self.drive.time),float(applied[0]),h))
            while self.speed_history and self.speed_history[0][0]<=self.drive.time-c.speed_history_seconds:self.speed_history.popleft()
            self.motion_duration=self.motion_duration+h if applied[0]>=c.minimum_grasp_speed else 0.
            _,arm_points=self.arm.fk(q,points=True);base=self.base_transform()
            arm_world=arm_points@base[:3,:3].T+base[:3,3]
            arm_contacts=self.geometry.arm_contacts(arm_world)
            gripper_contacts=self.geometry.gripper_contacts(ee,self.gripper.opening,self.arm)
            clearance,_=self.geometry.clearance(self.robot)
            self.min_clearance=min(self.min_clearance,clearance);self.min_lidar=min(self.min_lidar,float(self.sensor_scan().ranges.min()))
            self.max_abs_omega=max(self.max_abs_omega,abs(float(applied[1])))
            position=pose[:2];xmin,xmax,ymin,ymax=c.workspace
            object_body=(np.linalg.inv(base)@self.object_world())[:3,3]
            if parts:reason='body_collision'
            elif arm_contacts or gripper_contacts:reason='arm_collision'
            elif not xmin<position[0]<xmax or not ymin<position[1]<ymax:reason='out_of_bounds'
            elif self.gripper.state=='FAILED':reason='grasp_failed'
            elif self.gripper.state=='HOLD':
                self.grasp_time=float(self.drive.time);self.grasp_speed=float(applied[0])
                begin=max(0.,self.drive.time-c.speed_history_seconds)
                weighted=[(v,max(0.,end-max(begin,end-duration))) for end,v,duration in self.speed_history]
                self.pregrasp_mean_speed=sum(v*duration for v,duration in weighted)/max(sum(duration for _,duration in weighted),1e-12)
                reason='grasp_failed' if not (self.gripper.ever_detected and self.gripper.closed and self.gripper.geometric_grasp) else 'roll_constraint_failed' if abs(rpy(self.ee_body()[:3,:3])[0])>c.roll_tolerance else 'stopped_grasp' if applied[0]<c.minimum_grasp_speed else 'insufficient_motion_history' if c.require_speed_history and self.motion_duration<c.speed_history_seconds else 'success'
            elif object_body[0]<-c.missed_distance and np.linalg.norm(object_body-self.arm.mount[:3,3])>self.arm.outer_radius+np.linalg.norm(c.object_size)/2:reason='missed_object'
            elif self.drive.time>=c.max_episode_seconds-1e-9:reason='timeout'
            distance,alignment=self.errors();r=c.rewards
            rewards={'reach':r.reach*(old_distance-distance),
                'alignment':r.alignment*(alignment-old_alignment)*np.exp(-(distance/.4)**2),
                'insertion':r.insertion if detection['triggered'] else 0.,'grasp':r.grasp if reason=='success' else 0.,
                'motion':r.motion*min(float(applied[0])/c.minimum_grasp_speed,1.)*np.exp(-(distance/.5)**2)*h,
                'collision':r.collision if reason in ('body_collision','arm_collision') else 0.,
                'clearance':-r.clearance*max(0.,c.safe_clearance-clearance)**2*h,
                'margin':-r.margin*max(0.,1-clearance/c.safe_clearance)*h,'time':-r.time*h,
                'failure':r.failure if reason in ('out_of_bounds','grasp_failed','roll_constraint_failed','stopped_grasp','insufficient_motion_history','missed_object') else 0.,
                'ik_failure':-r.ik_failure*h if not self.last_ik['accepted'] else 0.}
            rewards={k:float(v) for k,v in rewards.items()}
            for k,v in rewards.items():totals[k]+=v
            self.episode_return+=sum(rewards.values());remaining-=h
            self.last_info=self._record(reason,rewards,parts+[f'arm_segment_{i}' for i in arm_contacts]+gripper_contacts,relative_speed,command_v,command_a)
            if reason!='running':break
        self.steps+=1;self._needs_reset=reason!='running';self.last_info['reward_components']=totals
        return self.observation(),float(sum(totals.values())),reason not in ('running','timeout'),reason=='timeout',self.last_info

    def _record(self,reason,rewards,parts,relative_speed,command_v,command_a):
        ee=self.ee_body();world=self.ee_world();angles=rpy(ee[:3,:3]);distance,alignment=self.errors()
        clearance,closest=self.geometry.clearance(self.robot);scan=self.sensor_scan()
        self.min_clearance=min(self.min_clearance,clearance);self.min_lidar=min(self.min_lidar,float(scan.ranges.min()))
        motor=self.sync_robot()
        row={'t':float(self.drive.time),'x':float(self.drive.base_pose[0]),'y':float(self.drive.base_pose[1]),'yaw':float(self.drive.base_pose[2]),
            'v':float(self.drive.speed),'omega':float(self.drive.yaw_rate),'q':self.joints.q.tolist(),'qd':self.joints.velocity.tolist(),
            'qdd':self.last_joint_acceleration.tolist(),
            'action':self.previous_action.tolist(),'base_target_velocity':self.target_velocity.tolist(),
            'ee_body':np.r_[ee[:3,3],angles].tolist(),'ee_world':world[:3,3].tolist(),'ee_rotation_world':world[:3,:3].tolist(),
            'command':self.command.pose.tolist(),'raw_target':self.raw_target.tolist(),'command_velocity':command_v.tolist(),'command_acceleration':command_a.tolist(),
            'command_roll_rad':0.,
            'gripper':self.gripper.state,'gripper_motor':motor,'opening':self.gripper.opening,'closing_progress':self.gripper.progress,
            'detected':bool(self.gripper.detected),'geometric_grasp':self.gripper.geometric_grasp,'physical_grasp':False,
            'close_command':self.gripper.close_command,'closure_complete':self.gripper.closed,
            'clearance_m':clearance,'closest_part':closest,'lidar_min_m':float(scan.ranges.min()),
            'relative_speed_m_s':relative_speed,'reach_error_m':distance,'alignment':alignment,'ik_status':self.last_ik['status'],
            'ik_position_error_m':self.last_ik['position_error_m'],'ik_orientation_error_rad':self.last_ik['orientation_error_rad'],
            'roll_residual_rad':float(angles[0]),'actual_target_position_error_m':float(np.linalg.norm(ee[:3,3]-self.command.pose[:3])),
            'actual_target_orientation_error_rad':float(np.linalg.norm(rotation_log(transform(rpy=[0.,*self.command.pose[3:]])[:3,:3]@ee[:3,:3].T))),
            'reason':reason,'safety_intervened':self.safety_intervened,'reward_components':dict(rewards)}
        row['safety_prediction']=dict(self.safety_info) if self.config.safety_monitor else None
        if self.arm_control_log is not None:
            control=self.arm_control_log
            projection=control['projected'];post=control['post_projection']
            row['arm_control']={'mode':self.config.arm_control_mode,'projected_pose':projection['pose'].tolist(),
                'projected_q':projection['q'].tolist(),'projection_accepted':projection['accepted'],
                'projection_position_change_m':projection['position_change_m'],
                'projection_pitch_change_rad':projection['pitch_change_rad'],'projection_yaw_change_rad':projection['yaw_change_rad'],
                'smoothed_pose':control['smoothed'].tolist(),'post_projection_pose':post['pose'].tolist(),
                'reference_pose':control['command'].tolist(),'projection_height_error_m':post['height_error_m'],
                'projection_roll_error_rad':post['roll_error_rad'],'reference_hold':control['reference_hold'],
                'reference_angular_velocity':control['angular_velocity'].tolist(),
                'reference_angular_acceleration':control['angular_acceleration'].tolist(),
                'reference_acceleration_exception':control['reference_acceleration_exception'],'compute_seconds':control['seconds']}
        self.trace.append(row)
        self.diagnostics['t'].append(float(self.drive.time));self.diagnostics['lidar_ranges_m'].append(scan.ranges.tolist());self.diagnostics['sensor_poses_world'].append(self.sensor_pose().tolist())
        return {'is_success':reason=='success','collision':reason in ('body_collision','arm_collision'),'timeout':reason=='timeout','reason':reason,
            'time_s':float(self.drive.time),'position_error_m':distance,'yaw_error_rad':float(abs(wrap_angle(angles[2]-self.raw_target[4]))),
            'actual_velocity':np.array([self.drive.speed,self.drive.yaw_rate]),'target_velocity':self.target_velocity.copy(),
            'reward_components':rewards,'collision_parts':parts,'clearance_m':clearance,'safety_intervened':self.safety_intervened,
            'ik_failed':not self.last_ik['accepted'],'finger_detected':self.gripper.detected,'closing_progress':self.gripper.progress,
            'geometric_grasp':self.gripper.geometric_grasp,'physical_grasp':False,'ik_status':self.last_ik['status']}

    def episode_metrics(self):
        t=np.array([r['t'] for r in self.trace]);v=np.array([r['v'] for r in self.trace]);reason=self.last_info['reason']
        metrics={'seed':self.seed,'success':reason=='success','collision':self.last_info['collision'],'timeout':reason=='timeout','outcome':reason,
            'body_collision':reason=='body_collision','arm_collision':reason=='arm_collision',
            'geometric_grasp':self.gripper.geometric_grasp,'physical_grasp':False,'finger_entry':self.gripper.ever_detected,
            'closure_complete':self.gripper.closed,'grasp_failed':self.gripper.state=='FAILED','grasp_time_s':self.grasp_time,
            'grasp_speed_m_s':self.grasp_speed,'pregrasp_mean_speed_m_s':self.pregrasp_mean_speed,
            'motion_history_duration_s':float(self.motion_duration),'duration_s':float(self.drive.time),'path_length_m':self.path_length,
            'zero_speed_time_fraction':float(np.sum(np.diff(t)*(abs(v[1:])<=1e-6))/max(float(t[-1]),1e-12)),
            'minimum_clearance_m':self.min_clearance,'minimum_lidar_m':self.min_lidar,'max_abs_yaw_rate':self.max_abs_omega,
            'final_position_error_m':self.last_info['position_error_m'],'final_yaw_error_rad':self.last_info['yaw_error_rad'],
            'actual_target_position_error_m':self.trace[-1]['actual_target_position_error_m'],
            'actual_target_orientation_error_rad':self.trace[-1]['actual_target_orientation_error_rad'],
            'final_roll_residual_rad':self.trace[-1]['roll_residual_rad'],
            'roll_constraint_violation_fraction':float(np.mean([abs(r['roll_residual_rad'])>self.config.roll_tolerance for r in self.trace])),
            'ik_failure_rate':self.ik_failures/max(1,self.ik_attempts),'joint_limit_violations':self.joint_limit_violations,
            'ik_outside_bound_rate':self.ik_outside/max(1,self.ik_attempts),
            'ik_numerical_failure_rate':self.ik_numerical/max(1,self.ik_attempts),
            'ik_roll_approximation_rate':self.ik_roll_approximation/max(1,self.ik_attempts),
            'margin_violation_fraction':float(np.mean([r['clearance_m']<self.config.safe_clearance for r in self.trace])),
            'max_joint_speed':float(np.max(np.abs([r['qd'] for r in self.trace]))),
            'max_joint_acceleration':float(np.max(np.abs([r['qdd'] for r in self.trace]))),
            'max_ee_command_speed':self.max_command_speed,'max_ee_command_acceleration':self.max_command_acceleration,
            'max_ee_command_angular_speed':self.max_command_angular_speed,'max_ee_command_angular_acceleration':self.max_command_angular_acceleration,
            'max_actual_ee_speed':self.actual_ee_max_speed,'max_actual_ee_acceleration':self.actual_ee_max_acceleration,
            'entry_relative_speed_m_s':self.gripper.insertion_relative_speed,'safety_interventions':self.safety_count,
            'predicted_collisions':self.prediction_count,'safety_monitor_enabled':self.config.safety_monitor,'return':self.episode_return,
            'arrival_speed_m_s':self.grasp_speed if reason=='success' else None,'arrival_yaw_rate_rad_s':float(self.drive.yaw_rate) if reason=='success' else None}
        if self.arm_control is not None:
            control=[r['arm_control'] for r in self.trace if 'arm_control' in r]
            if control:
                metrics.update(projection_mean_position_change_m=float(np.mean([r['projection_position_change_m'] for r in control])),
                    projection_max_position_change_m=max(r['projection_position_change_m'] for r in control),
                    projection_failure_fraction=float(np.mean([not r['projection_accepted'] for r in control])),
                    reference_hold_fraction=float(np.mean([r['reference_hold'] for r in control])),
                    reference_acceleration_exception_fraction=float(np.mean([r['reference_acceleration_exception'] for r in control])),
                    arm_control_mean_compute_seconds=float(np.mean([r['compute_seconds'] for r in control])))
        return metrics

    def trajectory(self):
        rows=[*self.rows,[float(self.drive.time),*self.drive.base_pose,0.,0.]]
        return Trajectory(rows,{'source':self.config.task,'scene':self.scene.to_dict(),'environment':asdict(self.config),
            'episode':self.episode_metrics(),'arm_mode':'recorded','arm_joint_history':{'t':[r['t'] for r in self.trace],
            'q':[r['q'] for r in self.trace],'gripper_motor':[r['gripper_motor'] for r in self.trace]},
            'whole_body_trace':self.trace,'diagnostics':self.diagnostics,'physical_grasp':False,'model_urdf_sha256':self.arm.hash,
            'sampled_obstacles':self.sampled_obstacles,
            'object_state_source':'simulation_ground_truth','observation_mode':self.config.observation_mode})
