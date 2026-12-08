"""Sensor-based pick and transport, using v5's certified physics."""
from .progress_v11 import LABELS as V11_LABELS, CANDIDATES, adjustments
from .grasp_progress import MODES as V9_MODES, bounds, grasp_distance, gate_values, V10_MODES, progress_parts
from dataclasses import dataclass, replace
import math
import numpy as np
import torch
from gymnasium import spaces

from .safety import ENTRY_DISTANCES, entry_hazard, entry_increment, directional_risk, entry_velocity, predicted_clearance, trajectory_risk
from .env import MixedTaskEnv, DEFAULT_PHASES
from .sensors import Sensors, camera, ir_break, lidar, estimate, rotate, beam_positions, dual_estimate


@dataclass(frozen=True)
class Reward:
    variant: str='R1'
    study_v11: str=""
    progress_rule: str="record_signed"
    grasp_metric: bool=False
    progress_gate: str="none"
    gate_distance: float=.07
    entry_distance: float=.12
    entry_weight: float=0.
    clearance_scale: float=1.
    motion_only: bool=False
    cancel_rate: float=0.
    cancel_mode: str='discounted'
    cancel_cap: float=25.
    cancel_timeout: bool=False
    success_time_weight: float=0.
    grasp_time_weight: float=0.
    prediction_horizon: float=.5
    prediction_margin: float=.12
    prediction_weight: float=.35
    prediction_command: bool=False
    failure_time_cost: float=0.
    risk_weight: float=.35
    risk_sigma: float=.12
    dynamic_weight: float=2.
    relative_velocity_weight: float=0.
    entry_speed_low: float=.08
    entry_speed_high: float=.60
    linear_base: float | None=None
    linear_ee: float=6.
    linear_transport: float=8.
    stall_after: float=2.
    stall_cost: float=.08
    goal: tuple=(1.5,-2.)
    radius: float=.15
    base: float=8.
    ee: float=8.
    orientation: float=3.
    insertion: float=5.
    transport: float=15.
    grasp: float=30.
    goal_reward: float=60.
    ir_first: float=1.
    collision: float=-20.
    penetration: float=-20.
    holding_failure: float=-20.
    outside: float=-10.
    timeout: float=-5.
    time: float=.02
    clearance: float=0.1
    camera_first: float=0.
    camera_center: float=0.
    camera_loss: float=0.
    pixel_target: tuple=(0.,0.)
    velocity_weight: float=1.
    camera_obstacles: tuple=()  # (world x, world y, yaw, length, width), opaque at EE height

    def __post_init__(self):
        if self.study_v11 and (self.study_v11 not in V11_LABELS or
                self.progress_rule!='record_positive' or self.progress_gate!='none'):
            raise ValueError('Invalid v11 treatment configuration')
        if self.progress_rule not in ('record_signed','signed','record_positive'):
            raise ValueError('Invalid progress rule')
        if self.progress_rule!='record_signed' and self.progress_gate!='none':
            raise ValueError('Progress rule comparison uses no clearance gate')
        if self.progress_gate not in ('none','distance','entry') or self.gate_distance not in (.07,.12):
            raise ValueError('Invalid progress gate settings')
        if self.entry_distance not in ENTRY_DISTANCES or not math.isfinite(self.entry_weight) or self.entry_weight<0:
            raise ValueError('Invalid obstacle entry settings')
        if self.entry_weight and (not self.motion_only or self.clearance_scale!=0.):
            raise ValueError('Obstacle entry must replace the previous clearance costs')
        if not 0<=self.clearance_scale<=1:
            raise ValueError('Invalid clearance scale')
        if not (0<=self.cancel_rate<=1 and self.cancel_mode in ('raw','discounted')
                and math.isfinite(self.cancel_cap) and self.cancel_cap>0):
            raise ValueError('Invalid cancellation settings')
        if any(not math.isfinite(v) or v<0 for v in (self.success_time_weight,self.grasp_time_weight)):
            raise ValueError('Invalid time bonus')
        if self.linear_base is None:
            coefficient={'R5a':2.5,'R5b':0.,'R5c':0.}.get(self.variant,5.)
            object.__setattr__(self,'linear_base',coefficient)
        if not (math.isfinite(self.prediction_horizon) and 0<self.prediction_horizon<=5
                and math.isfinite(self.prediction_margin) and self.prediction_margin>0):
            raise ValueError('Invalid trajectory forecast settings')
        positive=(self.prediction_weight,self.failure_time_cost,self.base,self.ee,self.orientation,self.insertion,self.transport,self.grasp,self.goal_reward,
                  self.ir_first,self.time,self.clearance,self.camera_first,self.camera_center,self.camera_loss,self.velocity_weight,self.linear_base,self.linear_ee,self.linear_transport,self.stall_cost,self.risk_weight,self.dynamic_weight,self.relative_velocity_weight)
        if self.variant not in ('R0','R1','R2','R3','R3-stop','R4a','R4b','R5a','R5b','R5c') or not math.isfinite(self.radius) or self.radius<=0:
            raise ValueError('Invalid reward mode or goal radius')
        if not math.isfinite(self.stall_after) or self.stall_after<=0:
            raise ValueError('Positive finite stall window required')
        if not math.isfinite(self.risk_sigma) or self.risk_sigma<=0 or not 0<self.entry_speed_low<self.entry_speed_high:
            raise ValueError('Invalid risk scale or entry speed interval')
        if len(self.goal)!=2 or len(self.pixel_target)!=2 or not all(math.isfinite(x) for x in (*self.goal,*self.pixel_target)):
            raise ValueError('Expected two finite coordinates')
        if any(not math.isfinite(x) or x<0 for x in positive):
            raise ValueError('Reward magnitudes must be finite and nonnegative')


def pbrs(previous,current,gamma,terminal,last):
    return torch.where(terminal,0.,torch.where(last,gamma,1.)*current)-previous


def record_progress(previous,best,current):
    return (current-best).clamp_min(0)+(current-previous).clamp_max(0)


REACH_CACHE={}


class TransportEnv(MixedTaskEnv):
    reward_names=('base','ee','orientation','insertion','transport','camera_center','ir_first',
                  'camera_first','grasp','goal','terminal','time','clearance','camera_loss','velocity','legacy_tail','stall','prediction','progress_cancel','success_time','grasp_time','clearance_static','clearance_linear','clearance_angular','obstacle_entry')
    sensor_observations=True

    def __init__(self,config,n,device,region,reward=None,sensors=None,*,capture_trace=False,**kwargs):
        self.reward_cfg=reward or Reward()
        self.sensor_cfg=sensors or Sensors()
        self.linear=self.reward_cfg.variant.startswith(("R3","R4","R5"))
        self.region_source=None if self.linear else np.asarray(region)
        if not self.linear and (self.region_source.ndim!=2 or self.region_source.shape[1]!=3
                               or not len(self.region_source) or not np.isfinite(self.region_source).all()):
            raise ValueError('A finite nonempty (N,3) kinematic region is required')
        if self.reward_cfg.cancel_rate and self.sensor_cfg.ir_mode!='dual':
            raise ValueError('Progress cancellation requires the dual-IR observation layout')
        self.capture_trace=capture_trace
        self.r4=self.reward_cfg.variant.startswith(('R4','R5'))
        self.sensor_ready=False
        super().__init__(replace(config,release_at_delivery=False),n,device,
                         phase=replace(DEFAULT_PHASES[0],name='transport',pickup_only=False),**kwargs)
        self.sensor_observation_dimension=53+self.sensor_cfg.lidar_beams+int(self.linear)
        self.observation_space=spaces.Box(-np.inf,np.inf,(self.sensor_observation_dimension,),np.float32)

    def _allocate(self):
        g=self.geometry
        self.region=None if self.linear else g.tensor(self.region_source)
        self.goal=g.tensor(self.reward_cfg.goal)
        self.known=g.tensor(self.c.object_xy)
        if self.linear:
            from .region import mechanism_reach
            # Shared across evaluation resets; no scene coordinates in the key.
            key=(tuple(self.c.shoulder_bend),tuple(self.c.shoulder_revolve),tuple(self.c.elbow_twist),self.c.height,self.c.tool_offset)
            if key not in REACH_CACHE:
                root,radius=mechanism_reach(self)
                REACH_CACHE[key]=(root.cpu().tolist(),radius)
            root,self.arm_max_reach=REACH_CACHE[key]
            self.arm_root=g.tensor(root)
        footprint=torch.cat(g.polygons)
        self.foot_min,self.foot_max=footprint.amin(0),footprint.amax(0)
        obstacles=g.tensor(np.asarray(self.reward_cfg.camera_obstacles).reshape(-1,5))
        self.occlusion=(obstacles[:,:2],obstacles[:,2],obstacles[:,3:]/2)
        def zero(width=None):
            return torch.zeros(self.n if width is None else (self.n,width),device=g.device,dtype=g.dtype)
        self.flags={key:zero().bool() for key in ('ir','ir_tip','ir_rear','held','moving','ever_ir','ever_camera','ever_grasp','grasp_now','step_grasp','grasp_blocked','ir_now','camera_now','lost')}
        self.camera_output=zero(3)
        self.camera_clock=zero()
        self.dwell=zero()
        self.previous_phi=zero(6)
        self.previous_distance=zero()
        self.risk=zero()
        self.motion_shares=zero(2)
        self.legacy_motion=zero(2)
        self.corrected_motion=zero(2)
        self.positive_progress=zero()
        self.step_positive=zero(6)
        self.clearance_audit=zero(5)
        self.stall_audit=zero()
        self.predicted_clearance=zero()
        self.prediction_risk=zero()
        self.min_transport_gap=zero()
        self.closing_speed=zero()
        self.tangent_speed=zero()
        self.previous_ee_linear=zero()
        self.best_ee_linear=zero()
        self.relative_ee_speed=zero(2)
        self.previous_progress=zero(5)
        self.best_progress=zero(5)
        self.missing=zero()
        self.idle=zero()
        self.ir_tip,self.ir_rear=beam_positions(self.c,self.sensor_cfg)
        self.close_request=zero().bool()
        self.ee_speed=zero(2)
        self.previous_ee=zero(2)
        self.relative_cache=zero(2)
        self.region_error=zero()
        self.clearance=zero()
        self.previous_clearance=zero()
        self.grasp_previous=zero()
        self.grasp_best=zero()
        self.v11_audit=zero(len(V11_LABELS))
        self.v11_index=V11_LABELS.index(self.reward_cfg.study_v11) if self.reward_cfg.study_v11 else None
        self.v11_table=g.tensor([(int(metric=='grasp'),('control','a','b','c').index(rule),a,b)
                                 for metric,rule,a,b in CANDIDATES])
        self.progress_audit=zero(7)
        self.recovery_audit=zero(8)
        self.approach_audit=zero(len(V9_MODES)*2)
        self.gate_margins=g.tensor((.07,.12))
        self.grasp_limits=bounds(self.c)
        self.approach_index=V9_MODES.index(
            ('R9c' if self.reward_cfg.grasp_metric else 'R9b')+
            f'_{self.reward_cfg.progress_gate}_{round(self.reward_cfg.gate_distance*100):02d}'
            if self.reward_cfg.progress_gate!='none' else ('R9a' if self.reward_cfg.grasp_metric else 'R8c'))
        self.entry_margins=g.tensor(ENTRY_DISTANCES)
        self.entry_record=zero(len(ENTRY_DISTANCES))
        self.entry_step=zero(len(ENTRY_DISTANCES))
        self.rays=zero(self.sensor_cfg.lidar_beams)
        self.grasp_sensor_speed=zero()
        self.reached_region=zero().bool()
        self.sensor_ready=True

    def _reset_indices(self,indices,seeds=None):
        super()._reset_indices(indices,seeds)
        if not self.sensor_ready:
            self._allocate()
        ids=torch.as_tensor(indices,device=self.geometry.device,dtype=torch.long)
        for values in self.flags.values():
            values[ids]=False
        self.dwell[ids]=0
        self.missing[ids]=0
        self.idle[ids]=0
        self.positive_progress[ids]=0
        self.min_transport_gap[ids]=torch.inf
        self.camera_output[ids]=0
        self.camera_clock[ids]=-torch.inf
        self.ee_speed[ids]=0
        self.grasp_sensor_speed[ids]=0
        self.reached_region[ids]=False
        mask=torch.zeros_like(self.flags['ir'])
        mask[ids]=True
        self.previous_ee[ids]=self.state()[3][ids]
        self._sense(mask,torch.zeros_like(self.time),reset=True)
        self.previous_clearance[ids]=self.clearance[ids]
        distance=grasp_distance(self.relative_cache[ids],self.grasp_limits)
        self.grasp_previous[ids]=distance
        self.grasp_best[ids]=distance
        self.entry_record[ids]=entry_hazard(self.clearance[ids],self.entry_margins)
        self.previous_phi[ids]=self._potential()[ids]
        self.previous_distance[ids]=self.relative_cache[ids].norm(dim=-1)
        self.reset_progress(ids)

    def _sense(self,active,h,reset=False):
        cfg=self.sensor_cfg
        g=self.geometry
        _,_,_,ee,yaw,physical_relative=self.state()
        self.ee_yaw=yaw
        self.relative_cache=rotate(self.known-ee,-yaw)
        self.ee_speed=torch.where(active[:,None],(ee-self.previous_ee)/h[:,None].clamp_min(1e-8),self.ee_speed)
        self.previous_ee=torch.where(active[:,None],ee,self.previous_ee)
        if self.linear:
            root=self.pose[:,:2]+rotate(self.arm_root,self.pose[:,2])
            self.region_error=((self.known-root).norm(dim=-1)-self.arm_max_reach).clamp_min(0)
        else:
            angles=self.pose[:,2,None]-self.region[None,:,2]
            spatial=(self.pose[:,None,:2]-self.region[None,:,:2]).square().sum(-1)/.45**2
            self.region_error=torch.sqrt((spatial+torch.atan2(angles.sin(),angles.cos()).square()/.75**2).amin(-1))
        rays,clearance=lidar(self.pose,g.table_centers,g.table_yaws,g.table_half,cfg,self.foot_min,self.foot_max)
        self.rays,self.clearance=rays,clearance
        if self.reward_cfg.variant=='R5c':
            r=self.reward_cfg
            command=None
            if r.prediction_command:
                drive=self.previous_action[:,0]
                drive=drive if self.c.allow_reverse else (drive+1)/2
                command=torch.stack((drive*self.c.max_speed,self.previous_action[:,1]*self.c.max_yaw_rate),-1)
            self.predicted_clearance,initial=predicted_clearance(rays,self.velocity,self.foot_min,self.foot_max,
                g,cfg,self.c,r.prediction_horizon,command)
            self.prediction_risk=trajectory_risk(self.predicted_clearance,initial,r.prediction_margin)
        if self.r4 or self.capture_trace:
            args=(rays,self.velocity,self.foot_min,self.foot_max,g.axle,g.heading,cfg,
                  self.c.max_speed,self.reward_cfg.risk_sigma)
            motion=directional_risk(*args,signed_inside=self.reward_cfg.motion_only,components=True)
            self.risk,self.closing_speed,self.tangent_speed=motion[:3]
            self.motion_shares=torch.stack(motion[3:],-1)
            if self.capture_trace:
                legacy=directional_risk(*args,components=True) if self.reward_cfg.motion_only else motion
                corrected=motion if self.reward_cfg.motion_only else directional_risk(*args,signed_inside=True,components=True)
                self.legacy_motion=torch.stack(legacy[3:],-1)
                self.corrected_motion=torch.stack(corrected[3:],-1)
            self.relative_ee_speed=rotate(self.ee_speed,-yaw)
        self.reached_region|=active&(self.region_error<=(1e-6 if self.linear else 1.))
        update=active&(self.time-self.camera_clock>=cfg.camera_period-1e-9)
        image=camera(ee,yaw,self.object_xy,*self.occlusion,cfg)
        self.camera_output=torch.where(update[:,None],image,self.camera_output)
        self.camera_clock=torch.where(update,self.time,self.camera_clock)
        object_size=g.tensor(self.c.object_size)
        angle=self.object_yaw-yaw
        f=self.flags
        if cfg.ir_mode=='single':
            tip=ir_break(physical_relative,angle,self.opening,object_size,cfg)
            rear=torch.zeros_like(tip)
        else:
            tip=ir_break(physical_relative,angle,self.opening,object_size,cfg,self.ir_tip)
            rear=ir_break(physical_relative,angle,self.opening,object_size,cfg,self.ir_rear)
        f['ir_tip']=torch.where(active,tip,f['ir_tip'])
        f['ir_rear']=torch.where(active,rear,f['ir_rear'])
        f['ir']=f['ir_tip']|f['ir_rear']
        self.close_request=torch.where(active,f['ir'],self.close_request)
        if cfg.ir_mode=='single':
            f['held'],self.dwell,f['moving']=estimate(f['ir'],self.opening,active,self.velocity[:,0],
                f['ever_grasp'],f['held'],self.dwell,f['moving'],h,cfg,self.c.opening,self.c.minimum_grasp_speed)
        else:
            f['held'],self.dwell,self.missing,_=dual_estimate(f['ir_tip'],f['ir_rear'],self.opening,f['held'],
                self.dwell,self.missing,active,self.velocity[:,0],h,cfg,self.c.opening,self.c.minimum_grasp_speed)
        f['lost']=active&f['ever_grasp']&~f['held']
        signals=(('ir',f['ir']),('camera',self.camera_output[:,0].bool()),('grasp',f['held']))
        for name,signal in signals:
            event=active&signal&~f['ever_'+name]
            f[name+'_now']=event if not reset else torch.zeros_like(event)
            f['ever_'+name]|=event
        f['step_grasp']|=f['grasp_now']
        self.grasp_sensor_speed=torch.where(f['grasp_now'],self.velocity[:,0],self.grasp_sensor_speed)

    def _potential(self, nominal=False):
        r=self.reward_cfg
        x,y=self.relative_cache.unbind(-1)
        distance=self.relative_cache.norm(dim=-1)
        active=(~self.flags['ever_grasp']).to(self.dtype)
        gap=(self.pose[:,:2]-self.goal).norm(dim=-1)
        heading=(1+x/distance.clamp_min(1e-9))/2
        gate=torch.exp(-distance/.18)
        # The entry corridor grades depth smoothly and narrows near the cavity.
        front=torch.sigmoid(x/.012)
        lateral=torch.exp(-(y/(.02+.18*x.clamp(0,.25))).square())
        insertion=front*lateral*torch.exp(-x.abs()/.11)
        ee=torch.exp(-((x-.04).square()+y.square()).sqrt()/.25)
        cam=self.camera_output[:,0]*torch.exp(-(self.camera_output[:,1:]-self.goal.new_tensor(r.pixel_target)).norm(dim=-1))
        if r.variant=='R0' and not nominal:
            base=torch.zeros_like(distance)
            ee=torch.zeros_like(distance)
            orientation=self.c.reward_heading*heading
            insertion=self.c.reward_insertion*torch.exp(-((x-.06)/.25).square()-(y/.08).square())
            carry=self.c.reward_transport*torch.exp(-gap/self.c.transport_reward_scale)
        else:
            base=r.base*torch.exp(-self.region_error)
            ee=r.ee*ee
            orientation=r.orientation*heading*gate
            insertion=r.insertion*insertion
            carry=r.transport*torch.exp(-gap/1.5)
        return torch.stack((base*active,ee*active,orientation*active,insertion*active,
                            carry*(1-active),r.camera_center*cam*active),-1)

    def _progress_scores(self):
        # Reuse bounded pre-grasp distance/angle improvements. Goal score
        # measures distance to the disk, not proximity to its center.
        phi=self._potential(nominal=True)[:,:5]
        gap=((self.pose[:,:2]-self.goal).norm(dim=-1)-self.reward_cfg.radius).clamp_min(0)
        if self.linear:
            r=self.reward_cfg
            x,y=self.relative_cache.unbind(-1)
            near=(1-self.relative_cache.norm(dim=-1)/.35).clamp(0,1)
            orient=near*phi[:,2]
            entry=near*r.insertion*(1-(y.abs()+(x-.04).abs())/.18).clamp(0,1)
            return torch.stack((-(5. if self.r4 else r.linear_base)*self.region_error,-r.linear_ee*self.relative_cache.norm(dim=-1),
                                orient,entry,-r.linear_transport*gap),-1)
        return torch.cat((phi[:,:4],(self.reward_cfg.transport*torch.exp(-gap/1.5))[:,None]),-1)

    def reset_progress(self,ids):
        scores=self._progress_scores()[ids]
        self.previous_progress[ids]=scores
        distance=self.relative_cache[ids].norm(dim=-1)
        self.previous_ee_linear[ids]=distance
        self.best_ee_linear[ids]=distance
        self.best_progress[ids]=scores

    def observation(self,state=None):
        g=self.geometry
        c=self.c
        _,angle,_,_,_,_=self.state() if state is None else state
        yaw=self.pose[:,2]
        obj=rotate(self.known-self.pose[:,:2],-yaw)
        goal=rotate(self.goal-self.pose[:,:2],-yaw)
        f=self.flags
        phase=lambda name:f[name][:,None].to(self.dtype)
        # Sensor cache is refreshed at physics steps, never after terminal reset.
        result=torch.cat((self.velocity/g.tensor((c.max_speed,c.max_yaw_rate)),
            self.wheel_angles.sin(),self.wheel_angles.cos(),self.q/math.pi,self.qd/c.joint_speed,
            self.previous_action,obj/3,self.relative_cache/3,goal/3,
            torch.stack((angle.sin(),angle.cos()),-1),rotate(self.ee_speed,-yaw)/3,
            (self.opening/c.opening)[:,None],phase('ir'),phase('held'),phase('ever_grasp'),
            phase('ever_ir'),phase('ever_camera'),(self.dwell/self.sensor_cfg.dwell).clamp_max(1)[:,None],
            ((self.episode_limit-self.time)/c.duration).clamp_min(0)[:,None],
            self.camera_output,phase('ir_tip'),phase('ir_rear'),
            self.close_request[:,None].to(self.dtype), (self.missing/.1).clamp(0,1)[:,None],
            self.best_progress/self.goal.new_tensor([max(1.,self.reward_cfg.base),max(1.,self.reward_cfg.ee),
                max(1.,self.reward_cfg.orientation),max(1.,self.reward_cfg.insertion),max(1.,self.reward_cfg.transport)]),
            ((self.best_ee_linear/3).clamp(0,3) if self.reward_cfg.study_v11 else
             self.positive_progress/self.reward_cfg.cancel_cap if self.sensor_cfg.ir_mode=='dual'
             else self.flags['moving'].to(self.dtype))[:,None],
            self.dwell.clamp(0,.2)[:,None]/.2,self.rays/self.sensor_cfg.lidar_range),-1)
        if self.linear:
            # Linear record distances can be negative; scale in metres.
            result=torch.cat((result,((self.grasp_best/3).clamp(0,3) if self.reward_cfg.study_v11 else
                (self.idle/self.reward_cfg.stall_after).clamp(0,1))[:,None]),-1)
        return result.float()

    def on_capture(self,mask,pre_relative):
        # Validation-only truth statistics. No snapshot bank or curriculum.
        return None

    def step_wait(self):
        self.step_positive.zero_()
        self.approach_audit.zero_()
        self.progress_audit.zero_()
        self.v11_audit.zero_()
        self.recovery_audit.zero_()
        self.entry_step.zero_()
        self.clearance_audit.zero_()
        self.stall_audit.zero_()
        if self.reward_cfg.cancel_rate and self.reward_cfg.cancel_mode=='discounted':
            self.positive_progress=torch.where(self.reason==0,
                (self.positive_progress/self.c.gamma).clamp_max(self.reward_cfg.cancel_cap),self.positive_progress)
        self.flags['step_grasp'].zero_()
        self.flags['grasp_blocked'].zero_()
        return super().step_wait()

    def _update_placement(self,active,applied,h,object_speed,angular_speed,hit):
        self._sense(active,h)
        r=self.reward_cfg
        f=self.flags
        gap=(self.pose[:,:2]-self.goal).norm(dim=-1)
        xmin,xmax,ymin,ymax=self.c.workspace
        x,y=self.pose[:,:2].unbind(-1)
        outside=(x<=xmin)|(x>=xmax)|(y<=ymin)|(y>=ymax)
        self.min_transport_gap=torch.where(active&f['held'],
            torch.minimum(self.min_transport_gap,(gap-r.radius).clamp_min(0)),self.min_transport_gap)
        reached=active&f['held']&f['ir']&(gap<=r.radius)
        self.arrived|=reached&~outside&~hit&~self.penetration
        return gap,torch.exp(-gap/1.5),reached,outside

    def _check_termination(self,valid_pickup,delivered,outside,capture,hit):
        result=torch.zeros_like(self.reason)
        for flag,code in ((self.time>=self.episode_limit-1e-9,6),(delivered,1),(outside,5),
                          (self.flags['lost'],7),(self.penetration,3),(hit,2)):
            result=torch.where(flag,code,result)
        return result

    def _compute_rewards(self,was_picked,valid_pickup,old_relative,relative,old_insertion,insertion,
                         old_heading,old_transport,transport_potential,transport_gap,remaining,h,new_reason,active):
        r=self.reward_cfg
        f=self.flags
        cfg=self.sensor_cfg
        current=self._potential()
        terminal=new_reason!=0
        last=(remaining-h<=1e-10)|terminal
        shaped=pbrs(self.previous_phi,current,self.c.gamma,terminal[:,None],last[:,None])
        self.previous_phi=torch.where(active[:,None],current,self.previous_phi)
        terminal_pay=torch.zeros_like(h)
        denied=f['grasp_now']&((new_reason==2)|(new_reason==3))
        f['grasp_blocked']|=active&denied
        grasp_now=f['grasp_now']&~denied
        for code,value in ((2,r.collision),(3,r.penetration),(5,r.outside),(6,r.timeout),(7,r.holding_failure)):
            terminal_pay=torch.where(new_reason==code,value,terminal_pay)
        legacy_tail=torch.zeros_like(h)
        time=-r.time*h/self.c.dt
        if r.variant=='R0':
            current_distance=self.relative_cache.norm(dim=-1)
            shaped[:,1]=self.c.reward_reach*(self.previous_distance-current_distance)*(~f['ever_grasp']|f['grasp_now'])
            self.previous_distance=torch.where(active,current_distance,self.previous_distance)
            for code,value in ((2,self.c.reward_collision),(3,self.c.reward_penetration),(5,self.c.reward_failure),
                               (6,self.c.reward_timeout),(7,self.c.reward_failure)):
                terminal_pay=torch.where(new_reason==code,value,terminal_pay)
            distance=torch.where(f['ever_grasp'],transport_gap,self.relative_cache.norm(dim=-1))
            time=-(self.c.reward_time+self.c.reward_distance*distance.clamp_max(self.c.distance_cost_cap))*h
            n=(self.episode_limit-self.time).clamp_min(0)/self.c.dt
            flow=(self.c.reward_distance*self.c.distance_cost_cap+self.c.reward_time)*self.c.dt
            tail=flow*(n if self.c.gamma==1 else (1-self.c.gamma**n)/(1-self.c.gamma))
            floor=max(abs(self.c.reward_timeout),abs(self.c.reward_failure))
            legacy_tail=torch.where(terminal&(new_reason!=1),-tail-(floor-terminal_pay.abs()).clamp_min(0),0.)
        speed=torch.zeros_like(h)
        stall=torch.zeros_like(h)
        prediction=torch.zeros_like(h)
        scores=self._progress_scores()
        pre=~f['ever_grasp']
        mask=torch.cat((pre[:,None].expand(-1,4),(f['held']&~f['grasp_now'])[:,None]),-1)
        if r.variant=='R2' or self.linear:
            delta=scores-self.previous_progress if r.variant=='R4b' else record_progress(self.previous_progress,self.best_progress,scores)
            if self.r4:
                delta[:,0]*=r.linear_base/5.
            shaped[:,:5]=torch.where(mask,delta,0.)
        if self.linear:
            # Record improvement anywhere (including stationary arm work or
            # rotation). A short maneuver may spend the grace window.
            improved=(mask&(scores>self.best_progress+1e-5)).any(-1)|f['grasp_now']
            self.idle=torch.where(active,torch.where(improved,0.,self.idle+h),self.idle)
            if r.variant in ('R3-stop','R4a','R4b','R5a','R5b','R5c'):
                stall=-r.stall_cost*(self.idle>=r.stall_after)*h/self.c.dt
        # Keep observation history identical even in PBRS comparisons.
        selected=active[:,None]&(mask|f['grasp_now'][:,None])
        self.previous_progress=torch.where(selected,scores,self.previous_progress)
        self.best_progress=torch.where(selected,torch.maximum(self.best_progress,scores),self.best_progress)
        self.best_progress[:,4]=torch.where(active&f['grasp_now'],scores[:,4],self.best_progress[:,4])
        clearance=-(0. if r.variant=='R0' else r.clearance)*(1-self.clearance/cfg.safe_clearance).clamp(0,1)*h/self.c.dt
        static=clearance
        motion_cost=torch.zeros_like(self.motion_shares)
        if self.capture_trace or r.progress_rule!='record_signed':
            old_ee_distance=self.previous_ee_linear
            old_ee_best=self.best_ee_linear
            raw_parts=progress_parts(old_ee_distance,old_ee_best,self.relative_cache.norm(dim=-1))
        if self.r4:
            if r.variant=='R5c':
                prediction=-r.prediction_weight*self.prediction_risk*h/self.c.dt
            else:
                motion_cost=-r.risk_weight*self.motion_shares*h[:,None]/self.c.dt
            d=self.relative_cache.norm(dim=-1)
            # Bonus is restricted to novel distance gains, even under R4b.
            novel=(self.best_ee_linear-d).clamp_min(0)
            step_gain=(self.previous_ee_linear-d).clamp_min(0)
            speed=r.dynamic_weight*(self.velocity[:,0].abs()/self.c.max_speed).clamp_max(1)*torch.minimum(novel,step_gain)*pre
            local=self.relative_ee_speed
            gate=(1-d/.18).clamp(0,1)
            speed-=r.relative_velocity_weight*entry_velocity(local,r.entry_speed_low,r.entry_speed_high)*gate*pre*h/self.c.dt
            self.previous_ee_linear=torch.where(active,d,self.previous_ee_linear)
            self.best_ee_linear=torch.where(active,torch.minimum(d,self.best_ee_linear),self.best_ee_linear)
        if self.capture_trace or self.approach_index or r.progress_rule!='record_signed':
            distance=grasp_distance(self.relative_cache,self.grasp_limits)
            novel=(self.grasp_best-distance).clamp_min(0)
            retreat=(self.grasp_previous-distance).clamp_max(0)
            grasp_gain=r.linear_ee*novel*pre
            grasp_loss=r.linear_ee*retreat*pre
            grasp_bonus=r.dynamic_weight*(self.velocity[:,0].abs()/self.c.max_speed).clamp_max(1)*torch.minimum(
                novel,(self.grasp_previous-distance).clamp_min(0))*pre
            ratios,entries=gate_values(self.clearance,self.previous_clearance,self.gate_margins)
            g=torch.stack((torch.ones_like(h),ratios[:,0],entries[:,0],ratios[:,1],entries[:,1]),-1)
            old_ee=shaped[:,1:2]
            ee=torch.cat((g*old_ee.clamp_min(0)+old_ee.clamp_max(0),
                          g*grasp_gain[:,None]+grasp_loss[:,None]),-1)
            bonus=torch.cat((g*speed[:,None].clamp_min(0)+speed[:,None].clamp_max(0),
                             g*grasp_bonus[:,None]),-1)
            # Audit order has both ungated variants first.
            order=(0,5,1,2,3,4,6,7,8,9)
            if self.capture_trace:
                self.approach_audit+=torch.cat((ee[:,order],bonus[:,order]),-1)*active[:,None]
            if self.capture_trace or r.progress_rule!='record_signed':
                grasp_parts=progress_parts(self.grasp_previous,self.grasp_best,distance)
                options=[]
                for (new,loss,recovery),motion in ((raw_parts,speed),(grasp_parts,grasp_bonus)):
                    options.extend((r.linear_ee*(new+loss)*pre+motion,
                                    r.linear_ee*(new+loss+recovery)*pre+motion,
                                    r.linear_ee*new*pre+motion))
                if self.capture_trace:
                    self.progress_audit+=torch.stack((*options,ee[:,7]+bonus[:,7]),-1)*active[:,None]
                    self.recovery_audit+=torch.stack((*raw_parts,*grasp_parts,
                        old_ee[:,0].clamp_min(0)-ee[:,2].clamp_min(0),
                        grasp_gain*(1-g[:,2])),-1)*(active&pre)[:,None]
            if self.capture_trace or self.v11_index is not None:
                specs=self.v11_table if self.capture_trace else self.v11_table[self.v11_index:self.v11_index+1]
                metric,rule,a,b=specs.unbind(-1)
                is_grasp=(metric==1)[None,:]
                now=torch.where(is_grasp,distance[:,None],self.relative_cache.norm(dim=-1)[:,None])
                before=torch.where(is_grasp,self.grasp_previous[:,None],old_ee_distance[:,None])
                best=torch.where(is_grasp,self.grasp_best[:,None],old_ee_best[:,None])
                adjustment=adjustments(now,before,best,h[:,None],rule,a,b)*pre[:,None]
                if self.capture_trace:
                    base=torch.where(is_grasp,(r.linear_ee*grasp_parts[0]*pre+grasp_bonus)[:,None],
                                             (r.linear_ee*raw_parts[0]*pre+speed)[:,None])
                    self.v11_audit+=(base+adjustment)*active[:,None]
                if self.v11_index is not None:
                    v11_payment=adjustment[:,self.v11_index if self.capture_trace else 0]
            chosen=order[self.approach_index]
            shaped[:,1]=ee[:,chosen]
            speed=bonus[:,chosen]
            if r.progress_rule!='record_signed':
                pieces=grasp_parts if r.grasp_metric else raw_parts
                new,loss,recovery=pieces
                payment=new+loss+recovery if r.progress_rule=='signed' else new
                shaped[:,1]=r.linear_ee*payment*pre
                if self.v11_index is not None:
                    shaped[:,1]+=v11_payment
            # Consume all geometric progress, including when payment is suppressed.
            self.grasp_previous=torch.where(active,distance,self.grasp_previous)
            self.grasp_best=torch.where(active,torch.minimum(distance,self.grasp_best),self.grasp_best)
        if r.failure_time_cost:
            n=(self.episode_limit-self.time).clamp_min(0)/self.c.dt
            annuity=n if self.c.gamma==1 else (1-self.c.gamma**n)/(1-self.c.gamma)
            legacy_tail-=r.failure_time_cost*annuity*((new_reason==2)|(new_reason==3))
        self.previous_clearance=torch.where(active,self.clearance,self.previous_clearance)
        cancellation=torch.zeros_like(h)
        if r.cancel_rate or self.capture_trace:
            positive=torch.cat((shaped[:,:5],speed[:,None]),dim=1).clamp_min(0)*active[:,None]
            if self.capture_trace:
                self.step_positive+=positive
        if r.cancel_rate:
            gain=positive.sum(-1)
            self.positive_progress=torch.where(active,(self.positive_progress+gain).clamp_max(r.cancel_cap),
                                              self.positive_progress)
            failed=(new_reason==2)|(new_reason==3)|(new_reason==5)|(new_reason==7)
            if r.cancel_timeout:
                failed|=new_reason==6
            cancellation=-r.cancel_rate*self.positive_progress*failed
        time_fraction=(1-self.time/self.episode_limit).clamp(0,1)
        bonus=r.success_time_weight*time_fraction*(new_reason==1)
        pickup_bonus=r.grasp_time_weight*time_fraction*grasp_now
        lost_camera=(self.camera_output[:,0]==0)&f['ever_camera']&~f['ever_grasp']&(self.relative_cache.norm(dim=-1)<.15)
        static_applied=static*(0. if r.motion_only else r.clearance_scale)
        motion_applied=motion_cost*r.clearance_scale
        clearance=torch.zeros_like(static)
        entry_cost=torch.zeros_like(static)
        if r.entry_weight or self.capture_trace:
            record,increment=entry_increment(self.clearance,self.entry_record,self.entry_margins)
            self.entry_record=torch.where(active[:,None],record,self.entry_record)
            increment=increment*active[:,None]
            if self.capture_trace:
                self.entry_step+=increment
            if r.entry_weight:
                entry_cost=-r.entry_weight*increment[:,ENTRY_DISTANCES.index(r.entry_distance)]
        if self.capture_trace:
            audit_weight=-r.risk_weight*h[:,None]/self.c.dt
            self.stall_audit+=-.08*(self.idle>=r.stall_after)*h/self.c.dt*active
            self.clearance_audit+=torch.cat((static[:,None],audit_weight*self.legacy_motion,
                                            audit_weight*self.corrected_motion),-1)*active[:,None]
        return torch.cat((shaped,torch.stack(((0. if r.variant=='R0' else r.ir_first)*f['ir_now'],r.camera_first*f['camera_now'],
            (self.c.reward_pickup if r.variant=='R0' else r.grasp)*grasp_now,
            (self.c.reward_success if r.variant=='R0' else r.goal_reward)*(new_reason==1),
            terminal_pay,time,clearance,-r.camera_loss*lost_camera*h/self.c.dt,speed,legacy_tail,stall,prediction,cancellation,bonus,pickup_bonus,static_applied,*motion_applied.unbind(-1),entry_cost),-1)),-1)

    def _augment_info(self,index,info,done):
        f=self.flags
        r=self.reward_cfg
        info.update(camera_detected=bool(self.camera_output[index,0]),camera_u=float(self.camera_output[index,1]),
            camera_v=float(self.camera_output[index,2]),ir_break_detected=bool(f['ir'][index]),
            ir_tip_detected=bool(f['ir_tip'][index]), ir_rear_detected=bool(f['ir_rear'][index]),
            close_request=bool(self.close_request[index]),
            sensor_grasp=bool(f['held'][index]), sensor_grasp_this_step=bool(f['step_grasp'][index]),sensor_grasp_ever=bool(f['ever_grasp'][index]),
            grasp_reward_blocked_by_safety=bool(f['grasp_blocked'][index]),
            truth_held=bool(self.carrying[index]),truth_goal=bool(self.carrying[index]) and
                float((self.pose[index,:2]-self.goal).norm())<=r.radius and info['reason'] not in ('body_collision','finger_penetration','out_of_bounds'),
            normal_pickup_new=bool(f['ever_grasp'][index]),initially_held=False,
            initial_kind='A',requested_initial_kind='A',phase=self.phase.name,
            initial_state=self.initial_metadata[index],
            region_reached=bool(self.reached_region[index]),region_error=float(self.region_error[index]),
            idle_seconds=float(self.idle[index]),
            base_goal_gap_m=float(((self.pose[index,:2]-self.goal).norm()-r.radius).clamp_min(0)),
            lidar_clearance_m=float(self.clearance[index]),base_speed=float(self.velocity[index,0]),
            grasp_speed_m_s=float(self.grasp_sensor_speed[index]) if bool(f['ever_grasp'][index]) else None,
            potential=self.previous_phi[index].cpu().tolist(),
            potential_terminal_adjusted=([0.]*6 if done else self.previous_phi[index].cpu().tolist()),
            ee_xyz=[*self.previous_ee[index].cpu().tolist(),self.c.height],
            ee_yaw_rad=float(self.ee_yaw[index]),opening_m=float(self.opening[index]),
            object_sensor_xy=self.object_xy[index].cpu().tolist(),object_shape_yaw_rad=float(self.object_yaw[index]),
            lidar_ranges_m=self.rays[index].cpu().tolist())
        info['initial_state']={**info['initial_state'],'destination':list(r.goal)}
        info['exploration_state']=[*self.pose[index].cpu().tolist(),*self.q[index].cpu().tolist(),float(self.opening[index])]
        relative=self.relative_cache[index]
        info['object_in_front']=bool(relative[0]>0 and relative[0]>=relative[1].abs())
        info['current_entry']=bool(self.normal[index])
        info['joint_velocity_rad_s']=self.qd[index].cpu().tolist()
        info['arm_reference_rad']=self.u[index].cpu().tolist()
        info['arm_reference_velocity_rad_s']=self.ud[index].cpu().tolist()
        info['transport_goal_xy']=list(r.goal)
        info['transport_distance_m']=float((self.pose[index,:2]-self.goal).norm())
        value=float(self.min_transport_gap[index])
        info['minimum_destination_distance_m']=value if math.isfinite(value) else None
        if self.capture_trace:
            info.update(v11_audit=self.v11_audit[index].cpu().tolist(),progress_audit=self.progress_audit[index].cpu().tolist(),
                recovery_audit=self.recovery_audit[index].cpu().tolist(),
                previous_minima=[float(self.best_ee_linear[index]),float(self.grasp_best[index])],
                grasp_relative_xy=self.relative_cache[index].cpu().tolist(),
                grasp_distance_m=float(grasp_distance(self.relative_cache[index],self.grasp_limits)),
                approach_audit=self.approach_audit[index].cpu().tolist(),
                entry_increment=self.entry_step[index].cpu().tolist(),
                v7_legacy_stall=float(self.stall_audit[index]),clearance_audit=self.clearance_audit[index].cpu().tolist(),
                v6_pbrs_state=self.previous_phi[index,:5].cpu().tolist(),
                positive_progress_components=dict(zip(('base','ee','orientation','insertion','transport','velocity'),
                                                      self.step_positive[index].cpu().tolist())),
                base_angular_velocity=float(self.velocity[index,1]),
                best_progress=self.best_progress[index].cpu().tolist(),
                predicted_clearance_m=float(self.predicted_clearance[index]),
                prediction_risk=float(self.prediction_risk[index]),
                directional_risk=float(self.risk[index]),obstacle_approach_m_s=float(self.closing_speed[index]),
                obstacle_tangent_m_s=float(self.tangent_speed[index]),
                braking_distance_m=float(self.closing_speed[index])**2/(2*self.c.acceleration),
                ee_relative_target_velocity=self.relative_ee_speed[index].cpu().tolist())
        # summarize() and v5 checkpoint code keep a compatibility success slot.
        info['placed']=info['reason']=='success'
        info['arrived']=info['placed']
        info['holding_failure']=info['reason']=='holding_failure'
        info['training_success']=info['placed']
        if done and not self._needs_reset[index]:
            self.completed.append({k:v for k,v in info.items() if k!='terminal_observation'})
