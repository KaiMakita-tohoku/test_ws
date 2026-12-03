"""Joint-position PPO: fixed-base Stage 1 and monolithic moving Stage 2.

Uses existing FK, bounded JointTrajectory, geometry and automatic gripper.
No IK or Cartesian Pose projection is called by this module.
"""
import numpy as np
from .core import WholeBodyCore
from .arm import rpy
from .camera import PinholeCamera,CameraObservation
from .joint_motion import JointReference


COMMON_GROUPS=(('joint_angle',5),('joint_velocity',5),('joint_target',5),('ee_position',3),('ee_rpy_sincos',6),
    ('previous_joint_action',5),('object_body_position',3),('object_ee_position',3),('object_body_rpy_sincos',6),
    ('object_size',3),('camera',5),('gripper_state',4),('gripper_sensor',3))
COMMON_NAMES=tuple(f'{name}_{i}' for name,count in COMMON_GROUPS for i in range(count))
STAGE2_NAMES=COMMON_NAMES+tuple(f'base_{i}' for i in range(4))+tuple(f'lidar_{i}' for i in range(36))


class JointPositionCore(WholeBodyCore):
    def __init__(self,config,scene=None,camera_provider=None):
        super().__init__(config,scene)
        self.observation_names=COMMON_NAMES if config.stage==1 else STAGE2_NAMES
        self.action_dimension=5 if config.stage==1 else 7
        self.camera_sensor=PinholeCamera(config.camera)
        # Optional real detector: callable(now_s) -> CameraObservation. It does
        # not receive truth object coordinates; the 3D truth channel is separate.
        self.camera_provider=camera_provider

    def reset(self,seed=None,options=None,rng=None):
        rng=np.random.default_rng(seed) if rng is None else rng
        self.initial_conditions=None
        if self.config.stage==1 and options:
            if 'start_pose' in options and tuple(options['start_pose'])!=tuple(self.config.start_pose):raise ValueError('Stage 1 base is fixed')
            if options.get('initial_speed',0.)!=0.:raise ValueError('Stage 1 starts at rest')
        self.joint_target=np.array(self.config.initial_q);self.joint_previous_action=np.zeros(5)
        self.base_previous_action=np.zeros(2);self.actual_action=np.zeros(self.action_dimension)
        self.joint_motion_integral=0.;self.camera_visible_samples=0;self.camera_samples=0
        obs,info=super().reset(seed,options,rng)
        c=self.config
        self.joints=JointReference(c.initial_q,self.arm.lower,self.arm.upper,c.joint_speed,c.joint_acceleration)
        from .closure_curriculum import sample_initial,describe
        attempts=0
        if c.curriculum_phase!='C':
            q,attempts=sample_initial(self,rng)
            self.joints=JointReference(q,self.arm.lower,self.arm.upper,c.joint_speed,c.joint_acceleration)
            self.joint_target=q.copy();self.sync_robot()
            if c.curriculum_phase=='A':self.gripper.update(self.ee_world(),self.object_world(),c.object_size,c.arm_dt)
            actual=self.ee_body();self.command.pose=np.r_[actual[:3,3],rpy(actual[:3,:3])[1:]];self.raw_target=self.command.pose.copy()
            self.last_ee_position=self.ee_world()[:3,3].copy();self.last_ee_velocity=np.zeros(3)
            self.last_relative=(np.linalg.inv(self.ee_world())@self.object_world())[:3,3]
            self.trace=[];self.diagnostics={k:[] for k in self.diagnostics};self.camera_samples=0;self.camera_visible_samples=0
            info=self._record('running',{},[],0.,np.zeros(5),np.zeros(5))
        self.initial_conditions=describe(self,attempts)
        self.trace[-1]['initial_conditions']=self.initial_conditions
        info['initial_conditions']=self.initial_conditions
        self.last_info=info
        return self.observation() if c.curriculum_phase!='C' else obs,info

    def camera_observation(self):
        if self.camera_provider is not None:
            result=self.camera_provider(float(self.drive.time))
            if not isinstance(result,CameraObservation):raise TypeError('camera provider must return CameraObservation')
            return result
        return self.camera_sensor.observe(self.ee_world(),self.object_world(),self.config.object_size,self.drive.time)

    def observation(self):
        c=self.config;ee=self.ee_body();body=np.linalg.inv(self.base_transform())@self.object_world();relative=np.linalg.inv(ee)@body
        trig=lambda a:np.ravel(np.column_stack((np.sin(a),np.cos(a))))
        normalize_q=lambda q:2*(q-self.arm.lower)/(self.arm.upper-self.arm.lower)-1
        groups=[normalize_q(self.joints.q),self.joints.velocity/c.joint_speed,normalize_q(self.joint_target),
                ee[:3,3]/c.position_scale,trig(rpy(ee[:3,:3])),self.joint_previous_action,
                body[:3,3]/c.position_scale,relative[:3,3]/c.position_scale,trig(rpy(body[:3,:3])),
                np.array(c.object_size)/c.object_size_scale,self.camera_observation().policy_vector(),
                [float(self.gripper.state==s) for s in self.gripper.states],
                [float(self.gripper.detected),self.gripper.progress,self.gripper.opening/c.gripper_opening]]
        if c.stage==2:groups += [[self.drive.speed/c.max_speed,self.drive.yaw_rate/c.max_yaw_rate,*self.base_previous_action],self.sensor_scan().ranges/5.]
        obs=np.concatenate([np.atleast_1d(x) for x in groups]).astype(np.float32)
        if obs.shape!=(len(self.observation_names),) or not np.isfinite(obs).all():raise RuntimeError('invalid joint-camera observation')
        return obs

    def map_joint_action(self,action):
        action=np.asarray(action,float)
        if action.shape!=(5,) or not np.isfinite(action).all():raise ValueError('five finite joint actions required')
        return self.arm.lower+(np.clip(action,-1,1)+1)*(self.arm.upper-self.arm.lower)/2

    def camera_potential(self):
        obs=self.camera_observation()
        return float(obs.detected)*(1-np.linalg.norm(obs.normalized_center)/np.sqrt(2))

    def success_reason(self):
        if not (self.gripper.ever_detected and self.gripper.closed and self.gripper.geometric_grasp):return 'grasp_failed'
        if self.config.stage==1:return 'success'
        if self.drive.speed<self.config.minimum_grasp_speed:return 'stopped_grasp'
        if self.config.require_speed_history and self.motion_duration<self.config.speed_history_seconds:return 'insufficient_motion_history'
        return 'success'

    def step(self,action):
        if self._needs_reset:raise RuntimeError('reset required')
        c=self.config;a=np.asarray(action,np.float32)
        if a.shape!=(self.action_dimension,) or not np.isfinite(a).all():raise ValueError(f'{self.action_dimension} finite actions required')
        a=np.clip(a,-1,1);self.actual_action=a.copy();ja=a if c.stage==1 else a[2:]
        self.joint_previous_action=ja.copy();self.joint_target=self.map_joint_action(ja)
        dt=min(c.dt,c.max_episode_seconds-self.drive.time)
        applied=np.zeros(2);self.target_velocity=np.zeros(2);self.safety_intervened=False
        if c.stage==2:
            self.base_previous_action=a[:2].copy()
            self.target_velocity=np.array([(float(a[0])+1)*c.max_speed/2,float(a[1])*c.max_yaw_rate])
            old=np.array([self.drive.speed,self.drive.yaw_rate]);limit=np.array([c.max_acceleration,c.max_yaw_acceleration])*dt
            applied=old+np.clip(self.target_velocity-old,-limit,limit)
            if c.safety_monitor:
                self.safety_info=self.geometry.safety(self.robot,self.drive,*applied)
                self.prediction_count+=int(self.safety_info['predicted_collision'])
                if self.safety_info['predicted_collision'] or self.safety_info['clearance_m']<.03:
                    applied=old+np.clip(-old,-limit,limit);self.safety_intervened=True;self.safety_count+=1
        remaining=dt;reason='running';totals={}
        while remaining>1e-10:
            h=min(c.arm_dt,remaining);before_time=self.drive.time;before_pose=self.drive.base_pose.copy()
            old_distance,old_alignment=self.errors();old_camera=self.camera_potential()
            if c.containment_reward:
                from .closure_curriculum import features,closure_rewards
                before_closure=features(self);was_closing=self.gripper.state=='CLOSING'
            q,qd,qdd=self.joints.step(self.joint_target,h);self.last_joint_acceleration=qdd.copy()
            self.joint_limit_violations+=int(np.any(q<self.arm.lower-1e-9) or np.any(q>self.arm.upper+1e-9))
            self.joint_motion_integral+=float(np.sum((qd/c.joint_speed)**2)*h)
            parts=self.geometry.swept(self.robot,self.drive,*applied,h) if c.stage==2 else []
            self.drive.step(*applied,h);self.sync_robot()
            self.rows.append([before_time,*before_pose,*applied]);self.path_length+=abs(float(applied[0]))*h;self.pose_history.append(self.drive.base_pose.copy())
            ee=self.ee_world();velocity=(ee[:3,3]-self.last_ee_position)/h
            self.actual_ee_max_speed=max(self.actual_ee_max_speed,float(np.linalg.norm(velocity)))
            self.actual_ee_max_acceleration=max(self.actual_ee_max_acceleration,float(np.linalg.norm(velocity-self.last_ee_velocity)/h))
            self.last_ee_position=ee[:3,3].copy();self.last_ee_velocity=velocity
            relative=(np.linalg.inv(ee)@self.object_world())[:3,3];relative_speed=float(np.linalg.norm(relative-self.last_relative)/h);self.last_relative=relative
            detection=self.gripper.update(ee,self.object_world(),c.object_size,h,relative_speed);self.sync_robot()
            self.speed_history.append((float(self.drive.time),float(applied[0]),h))
            while self.speed_history and self.speed_history[0][0]<=self.drive.time-c.speed_history_seconds:self.speed_history.popleft()
            self.motion_duration=self.motion_duration+h if applied[0]>=c.minimum_grasp_speed else 0.
            _,points=self.arm.fk(q,points=True);base=self.base_transform()
            contacts=self.geometry.arm_contacts(points@base[:3,:3].T+base[:3,3])
            gripper_contacts=self.geometry.gripper_contacts(ee,self.gripper.opening,self.arm)
            clearance,_=self.geometry.clearance(self.robot)
            self.min_clearance=min(self.min_clearance,clearance);self.min_lidar=min(self.min_lidar,float(self.sensor_scan().ranges.min()))
            self.max_abs_omega=max(self.max_abs_omega,abs(float(applied[1])))
            xmin,xmax,ymin,ymax=c.workspace;xy=self.drive.base_pose[:2]
            if parts or clearance<=0:reason='body_collision'
            elif contacts or gripper_contacts:reason='arm_collision'
            elif not xmin<xy[0]<xmax or not ymin<xy[1]<ymax:reason='out_of_bounds'
            elif self.gripper.state=='FAILED':reason='grasp_failed'
            elif self.gripper.state=='HOLD':
                self.grasp_time=float(self.drive.time);self.grasp_speed=float(applied[0]);begin=max(0.,self.drive.time-c.speed_history_seconds)
                weighted=[(v,max(0.,end-max(begin,end-duration))) for end,v,duration in self.speed_history]
                self.pregrasp_mean_speed=sum(v*d for v,d in weighted)/max(sum(d for _,d in weighted),1e-12)
                reason=self.success_reason()
            elif c.stage==2 and (np.linalg.inv(base)@self.object_world())[0,3]<-c.missed_distance and np.linalg.norm((np.linalg.inv(base)@self.object_world())[:3,3]-self.arm.mount[:3,3])>self.arm.outer_radius+np.linalg.norm(c.object_size)/2:reason='missed_object'
            elif self.drive.time>=c.max_episode_seconds-1e-9:reason='timeout'
            distance,alignment=self.errors();r=c.joint_rewards
            # Stage 1 has no velocity reward, speed gate or non-stop requirement.
            normalized=abs(2*(q-self.arm.lower)/(self.arm.upper-self.arm.lower)-1)
            limit_cost=float(np.sum(np.maximum(0.,(normalized-(1-c.joint_limit_margin))/c.joint_limit_margin)**2))
            rewards=dict(reach=r.reach*(old_distance-distance),alignment=r.alignment*(alignment-old_alignment),
                insertion=r.insertion if detection['triggered'] else 0.,grasp=r.grasp if reason=='success' else 0.,
                collision=r.collision if reason in ('body_collision','arm_collision') else 0.,
                joint_limit=-r.joint_limit*limit_cost*h,joint_motion=-r.joint_motion*float(np.sum((qd/c.joint_speed)**2))*h,
                time=-r.time*h,camera_center=r.camera_center*(self.camera_potential()-old_camera),
                failure=r.failure if reason in ('grasp_failed','stopped_grasp','insufficient_motion_history','out_of_bounds','missed_object') else 0.)
            if c.stage==2:
                rewards.update(clearance=-r.clearance*max(0.,c.safe_clearance-clearance)**2*h,
                    margin=-r.margin*max(0.,1-clearance/c.safe_clearance)*h,
                    motion=r.motion*min(float(applied[0])/c.minimum_grasp_speed,1.)*np.exp(-(distance/.5)**2)*h)
            if c.containment_reward:
                rewards.update(closure_rewards(c,before_closure,features(self),was_closing or self.gripper.state=='CLOSING',h))
            for name,value in rewards.items():totals[name]=totals.get(name,0.)+float(value)
            self.episode_return+=sum(rewards.values());remaining-=h
            # Compatibility log fields only: these FK poses do not drive control.
            actual=self.ee_body();target=self.arm.fk(self.joint_target)
            self.command.pose=np.r_[actual[:3,3],rpy(actual[:3,:3])[1:]]
            self.raw_target=np.r_[target[:3,3],rpy(target[:3,:3])[1:]]
            self.last_info=self._record(reason,rewards,parts+[f'arm_segment_{i}' for i in contacts]+gripper_contacts,relative_speed,np.zeros(5),np.zeros(5))
            if reason!='running':break
        self.steps+=1;self._needs_reset=reason!='running';self.last_info['reward_components']=totals
        return self.observation(),float(sum(totals.values())),reason not in ('running','timeout'),reason=='timeout',self.last_info

    def _record(self,reason,rewards,parts,relative_speed,command_v,command_a):
        info=super()._record(reason,rewards,parts,relative_speed,command_v,command_a)
        camera=self.camera_observation();self.camera_samples+=1;self.camera_visible_samples+=int(camera.detected)
        row=self.trace[-1];row.update(action=self.actual_action.tolist(),joint_target=self.joint_target.tolist(),
            camera=camera.to_dict(),camera_transform_world=self.camera_sensor.world_transform(self.ee_world()).tolist(),
            controller='joint_position',ik_status='not_used')
        from .closure_curriculum import features
        closure=features(self)
        row['containment_margin_m']=closure['margin'].tolist();row['containment_orientation_ok']=closure['orientation_ok']
        row['curriculum_phase']=self.config.curriculum_phase
        for i,axis in enumerate('xyz'):info['containment_margin_'+axis+'_m']=float(closure['margin'][i])
        info['closure_complete']=self.gripper.closed
        if self.initial_conditions is not None:info['initial_conditions']=self.initial_conditions
        info.update(camera_detected=camera.detected,camera_center_error=float(np.linalg.norm(camera.normalized_center)) if camera.detected else None,
                    joint_tracking_error_rad=float(np.linalg.norm(self.joint_target-self.joints.q)),ik_used=False)
        info.pop('ik_failed',None);info.pop('ik_status',None)
        return info

    def episode_metrics(self):
        reason=self.last_info['reason'];t=np.array([r['t'] for r in self.trace]);v=np.array([r['v'] for r in self.trace])
        metrics=dict(seed=self.seed,stage=self.config.stage,success=reason=='success',outcome=reason,collision=self.last_info['collision'],
            body_collision=reason=='body_collision',arm_collision=reason=='arm_collision',timeout=reason=='timeout',
            geometric_grasp=self.gripper.geometric_grasp,physical_grasp=False,finger_entry=self.gripper.ever_detected,
            closure_complete=self.gripper.closed,grasp_failed=self.gripper.state=='FAILED',grasp_time_s=self.grasp_time,
            grasp_speed_m_s=self.grasp_speed,pregrasp_mean_speed_m_s=self.pregrasp_mean_speed,
            duration_s=float(self.drive.time),path_length_m=self.path_length,
            zero_speed_time_fraction=float(np.sum(np.diff(t)*(abs(v[1:])<=1e-6))/max(t[-1],1e-12)),
            minimum_clearance_m=self.min_clearance,minimum_lidar_m=self.min_lidar,max_abs_yaw_rate=self.max_abs_omega,
            final_position_error_m=self.last_info['position_error_m'],joint_tracking_error_rad=float(np.linalg.norm(self.joint_target-self.joints.q)),
            camera_detection_fraction=self.camera_visible_samples/max(1,self.camera_samples),joint_limit_violations=self.joint_limit_violations,
            max_joint_speed=float(np.max(abs(np.array([r['qd'] for r in self.trace])))),
            max_joint_acceleration=float(np.max(abs(np.array([r['qdd'] for r in self.trace])))),
            max_actual_ee_speed=self.actual_ee_max_speed,max_actual_ee_acceleration=self.actual_ee_max_acceleration,
            safety_interventions=self.safety_count,safety_monitor_enabled=self.config.safety_monitor,return_value=self.episode_return)
        from .closure_curriculum import features
        f=features(self)
        metrics.update(curriculum_phase=self.config.curriculum_phase,close_seconds=self.config.close_seconds,
            initial_static_contained=self.initial_conditions['static_contained'],initial_gripper_closing=self.initial_conditions['gripper']=='CLOSING',
            initial_sampling_attempts=self.initial_conditions['attempts'])
        for i,axis in enumerate('xyz'):
            metrics['closure_margin_'+axis+'_m']=float(f['margin'][i]) if self.gripper.closed else None
            metrics['initial_object_relative_'+axis+'_m']=self.initial_conditions['object_relative'][i]
            metrics['initial_static_margin_'+axis+'_m']=self.initial_conditions['static_margin'][i]
        return metrics

    def trajectory(self):
        trajectory=super().trajectory()
        trajectory.metadata.update(controller='joint_position',stage=self.config.stage,camera_calibration='provisional_pinhole_not_C270_calibration',
                                   observation_names=list(self.observation_names),object_state_source='simulation_ground_truth_known_3d')
        return trajectory
