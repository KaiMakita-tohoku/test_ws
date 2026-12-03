"""T1 line merge and T2 first-crossing passage, using existing robot/drive/SAT."""
from dataclasses import asdict,replace
import numpy as np
from ..mobile_manipulator_2d import ARM_JOINTS,HOME_SLIDE,MobileManipulator2D,DifferentialDrive2D
from ..manipulator_environment import Scene,rotation,wrap_angle,table_collisions,motion_collisions
from ..trajectory_tools import Trajectory
from .lidar_observation import PlanarLidar

OBSERVATION_NAMES=('distance_to_section_s','line_lateral_error','sin_line_yaw_error','cos_line_yaw_error',
    'speed','yaw_rate','previous_speed_action','previous_yaw_action',*(f'lidar_{i:02d}' for i in range(36)))


def line_coordinates(pose,line_pose):
    xy=rotation(line_pose[2]).T@(np.asarray(pose[:2])-line_pose[:2])
    return float(xy[0]),float(xy[1]),float(wrap_angle(pose[2]-line_pose[2]))


class PassageCore:
    observation_names=OBSERVATION_NAMES
    def __init__(self,config,scene=None):
        self.config=config
        scene=Scene() if scene is None else scene
        marker=np.array(config.line_pose);marker[:2]+=rotation(marker[2])@np.array([config.pass_s,0.])
        self.scene=replace(scene,goal=replace(scene.goal,pose=tuple(marker)))
        self.robot=MobileManipulator2D();self.drive=DifferentialDrive2D(self.robot)
        self.fixed_joints={**dict.fromkeys(ARM_JOINTS,0.),'Shoulder_Bend':.65,'Elbow_Bend':-1.1,
            'Gripper_Robate':0.,'Left_Slide_Unit':HOME_SLIDE,'Right_Slide_Unit':HOME_SLIDE}
        self.lidar=PlanarLidar();self._needs_reset=True

    def coordinates(self,pose=None):
        return line_coordinates(self.drive.base_pose if pose is None else pose,self.config.line_pose)

    def conditions(self,e,yaw,speed):
        c=self.config
        return {'position':bool(abs(e)<c.lateral_tolerance),'yaw':bool(abs(yaw)<c.yaw_tolerance),'speed':bool(speed>=c.minimum_speed)}

    def reset(self,seed=None,options=None,rng=None):
        c=self.config; rng=np.random.default_rng(seed) if rng is None else rng
        options={} if options is None else dict(options)
        if set(options)-{'start_pose','initial_speed'}:raise ValueError('Passage reset supports start_pose/initial_speed; set the line in config')
        for _ in range(c.reset_attempts):
            s=rng.uniform(*c.start_s);e=rng.uniform(*c.start_lateral)
            yaw=np.deg2rad(rng.uniform(*c.start_yaw_degrees))
            pose=np.r_[np.array(c.line_pose[:2])+rotation(c.line_pose[2])@np.array([s,e]),c.line_pose[2]+yaw]
            pose=np.asarray(options.get('start_pose',pose),dtype=float)
            speed=float(options.get('initial_speed',rng.uniform(*c.start_speed)))
            if pose.shape!=(3,) or not np.isfinite([*pose,speed]).all() or not 0<=speed<=c.max_speed:raise ValueError('invalid initial state')
            s,e,yaw=self.coordinates(pose)
            valid=c.s_bounds[0]<s<c.s_bounds[1] and abs(e)<c.maximum_lateral
            if 'start_pose' not in options:valid=valid and abs(e)>=c.start_lateral_min_abs
            if c.task=='t1':
                # Reject already-aligned geometry even if its initial speed is zero.
                valid=valid and not (abs(e)<c.lateral_tolerance and abs(yaw)<c.yaw_tolerance)
            else:
                distance=c.pass_s-s
                valid=valid and distance>0 and speed**2+2*c.max_acceleration*distance>=c.minimum_speed**2
            self.robot.set_state(pose,self.fixed_joints)
            valid=valid and not table_collisions(self.robot,self.scene)
            if valid:break
            if 'start_pose' in options:raise ValueError('Invalid, colliding or already-successful passage reset')
        else:raise ValueError('No valid initial state; check scene/line/reset bounds')
        self.drive.reset(pose);self.drive.speed=speed;self.drive.yaw_rate=0.
        self.previous_action=np.zeros(2,dtype=np.float32);self.target_velocity=np.array([speed,0.])
        self.pose_history=[pose.copy()];self._rows=[];self.trace=[];self.path_length=0.;self.episode_return=0.
        self.steps=0;self.seed=seed;self.pass_event=None;self._needs_reset=False
        self.diagnostics={k:[] for k in ('t','lidar_ranges_m')}
        info=self._info('running',{},[])
        return self.observation(),info

    def sensor_scan(self):
        return self.lidar.scan(self.drive.base_pose,(self.scene.table,) if self.scene.table_enabled else (),self.drive.time)

    def observation(self):
        s,e,yaw=self.coordinates()
        return np.array([self.config.pass_s-s,e,np.sin(yaw),np.cos(yaw),self.drive.speed,self.drive.yaw_rate,
                         *self.previous_action,*self.sensor_scan().ranges],dtype=np.float32)

    def crossing(self,s_before,predicted,dt,v,w):
        c=self.config
        if not s_before<c.pass_s<=self.coordinates(predicted)[0]:return None
        low,high=0.,dt
        for _ in range(40):
            mid=(low+high)/2
            if self.coordinates(self.drive.predict(v,w,mid)[0])[0]>=c.pass_s:high=mid
            else:low=mid
        pose=self.drive.predict(v,w,high)[0];s,e,yaw=self.coordinates(pose)
        conditions=self.conditions(e,yaw,v)
        return {'time_s':float(self.drive.time+high),'offset_s':float(high),'s':s,
            'lateral_error_m':e,'yaw_error_rad':yaw,'speed_m_s':float(v),'yaw_rate_rad_s':float(w),
            'pose':pose.tolist(),'conditions':conditions,'failure_reasons':[k for k,ok in conditions.items() if not ok]}

    def step(self,action):
        if self._needs_reset:raise RuntimeError('reset required')
        c=self.config;a=np.asarray(action,dtype=np.float32)
        if a.shape!=(2,) or not np.isfinite(a).all():raise ValueError('finite 2D action required')
        a=np.clip(a,-1.,1.);dt=min(c.dt,c.max_episode_seconds-self.drive.time)
        target=np.array([(float(a[0])+1)*c.max_speed/2,float(a[1])*c.max_yaw_rate])
        old=np.array([self.drive.speed,self.drive.yaw_rate]);limits=np.array([c.max_acceleration,c.max_yaw_acceleration])*dt
        v,w=old+np.clip(target-old,-limits,limits)
        before=self.drive.base_pose.copy();t_before=self.drive.time;s0,e0,y0=self.coordinates()
        predicted=self.drive.predict(v,w,dt)[0]
        event=self.crossing(s0,predicted,dt,v,w) if c.task=='t2' else None
        if event is not None:dt=event['offset_s']
        collision=motion_collisions(self.robot,self.drive,self.scene,v,w,dt,
            c.collision_translation_resolution,c.collision_rotation_resolution)
        pose,wheels=self.drive.step(v,w,dt);self.robot.set_state(pose,{**self.fixed_joints,**wheels})
        self.previous_action=a.copy();self.target_velocity=target;self.steps+=1
        self._rows.append([t_before,*before,float(v),float(w)]);self.pose_history.append(pose.copy())
        self.path_length+=abs(float(v))*dt
        s,e,yaw=self.coordinates();conditions=self.conditions(e,yaw,v)
        outside=not c.s_bounds[0]<s<c.s_bounds[1] or abs(e)>=c.maximum_lateral
        if collision['collision']:reason='collision'
        elif outside:reason='out_of_bounds'
        elif event is not None:reason='success' if all(event['conditions'].values()) else 'pass_failure'
        elif c.task=='t1' and all(conditions.values()):reason='success'
        elif self.drive.time>=c.max_episode_seconds-1e-10:reason='timeout'
        else:reason='running'
        if event is not None:self.pass_event=event
        r=c.rewards;gate=np.exp(-(e/c.alignment_scale)**2)*max(0.,np.cos(yaw))**2
        rewards={'lateral_progress':r.lateral_progress*(abs(e0)-abs(e)),
            'yaw_progress':r.yaw_progress*(np.cos(yaw)-np.cos(y0)),
            'longitudinal_progress':r.longitudinal_progress*(s-s0)*(gate if c.task=='t1' else 1.),
            'lateral_tracking':-r.lateral_cost*e*e*dt,'yaw_tracking':-r.yaw_cost*(1-np.cos(yaw))*dt,
            'speed':r.speed*gate*(1-((v-c.target_speed)/c.target_speed)**2)*dt,
            'time':-r.time_per_second*dt,'success':r.success if reason=='success' else 0.,
            'collision':r.collision if reason=='collision' else 0.,
            'failure':r.failure if reason in ('out_of_bounds','pass_failure') else 0.}
        rewards={k:float(x) for k,x in rewards.items()};reward=sum(rewards.values());self.episode_return+=reward
        info=self._info(reason,rewards,collision['parts']);self._needs_reset=reason!='running'
        return self.observation(),float(reward),reason not in ('running','timeout'),reason=='timeout',info

    def _info(self,reason,rewards,parts):
        s,e,yaw=self.coordinates();scan=self.sensor_scan()
        row={'t':float(self.drive.time),'s':s,'distance_to_section_m':self.config.pass_s-s,
            'lateral_error_m':e,'yaw_error_rad':yaw,'v':float(self.drive.speed),'omega':float(self.drive.yaw_rate),
            'action_v':float(self.previous_action[0]),'action_omega':float(self.previous_action[1]),
            'v_target':float(self.target_velocity[0]),'omega_target':float(self.target_velocity[1]),
            'reason':reason,**{'reward_'+k:v for k,v in rewards.items()}}
        self.trace.append(row)
        self.diagnostics['t'].append(float(self.drive.time));self.diagnostics['lidar_ranges_m'].append(scan.ranges.tolist())
        self.last_info={'is_success':reason=='success','collision':reason=='collision','timeout':reason=='timeout',
            'reason':reason,'time_s':float(self.drive.time),'position_error_m':abs(e),'yaw_error_rad':abs(yaw),
            'actual_velocity':np.array([self.drive.speed,self.drive.yaw_rate]),'target_velocity':self.target_velocity.copy(),
            'base_pose':self.drive.base_pose.copy(),'reward_components':rewards,'collision_parts':parts,
            'line_s':s,'lateral_error_m':e,'distance_to_section_m':self.config.pass_s-s,'pass_event':self.pass_event}
        return self.last_info

    def episode_metrics(self):
        i=self.last_info;t=np.array([r['t'] for r in self.trace]);v=np.array([r['v'] for r in self.trace])
        # Applied velocity belongs to the interval ENDING at each trace row.
        stop=float(np.sum(np.diff(t)*(abs(v[1:])<=1e-6))/max(t[-1],1e-12))
        event=self.pass_event
        return {'seed':self.seed,'success':i['is_success'],'collision':i['collision'],'timeout':i['timeout'],
            'outcome':i['reason'],'duration_s':float(self.drive.time),'path_length_m':self.path_length,
            'final_position_error_m':i['position_error_m'],'final_yaw_error_rad':i['yaw_error_rad'],
            'final_speed_m_s':float(self.drive.speed),'final_yaw_rate_rad_s':float(self.drive.yaw_rate),
            'zero_speed_time_fraction':stop,'return':self.episode_return,
            'arrival_speed_m_s':float(self.drive.speed) if i['is_success'] else None,
            'arrival_yaw_rate_rad_s':float(self.drive.yaw_rate) if i['is_success'] else None,
            'pass_time_s':event['time_s'] if event else None,'pass_speed_m_s':event['speed_m_s'] if event else None,
            'pass_lateral_error_m':event['lateral_error_m'] if event else None,
            'pass_yaw_error_rad':event['yaw_error_rad'] if event else None,
            'pass_failure_reasons':'|'.join(event['failure_reasons']) if event and not i['is_success'] else ''}

    def trajectory(self):
        rows=[*self._rows,[float(self.drive.time),*self.drive.base_pose,0.,0.]]
        return Trajectory(rows,{'source':self.config.task,'scene':self.scene.to_dict(),
            'environment':asdict(self.config),'episode':self.episode_metrics(),'arm_mode':'fixed',
            'fixed_joint_values':dict(self.fixed_joints),'pass_event':self.pass_event,
            'passage_trace':self.trace,'diagnostics':self.diagnostics,
            'observation_mode':self.config.observation_mode})
