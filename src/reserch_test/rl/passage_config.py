"""T1/T2 parameters, separate from historical static-goal experiments."""
from dataclasses import dataclass,field
import numpy as np


@dataclass(frozen=True)
class PassageRewards:
    lateral_progress: float=5.
    yaw_progress: float=1.
    longitudinal_progress: float=2.
    lateral_cost: float=1.
    yaw_cost: float=.5
    speed: float=1.
    time_per_second: float=.1
    success: float=20.
    collision: float=-20.
    failure: float=-10.

    def __post_init__(self):
        if not np.isfinite(list(self.__dict__.values())).all():raise ValueError('finite reward coefficients required')


@dataclass(frozen=True)
class PassageConfig:
    task: str='t1'
    observation_mode: str='passage44_v1'
    dt: float=.1
    max_episode_seconds: float=15.
    max_speed: float=.6
    max_yaw_rate: float=1.2
    max_acceleration: float=.8
    max_yaw_acceleration: float=2.
    forward_only: bool=True
    line_pose: tuple=(.15,-1.05,0.)
    pass_s: float=0.
    lateral_tolerance: float=.1
    yaw_tolerance: float=float(np.deg2rad(10))
    minimum_speed: float=.15
    target_speed: float=.35
    alignment_scale: float=.25
    start_s: tuple=(-1.5,-.7)
    start_lateral: tuple=(-.45,.45)
    start_lateral_min_abs: float=.18
    start_yaw_degrees: tuple=(-60.,60.)
    start_speed: tuple=(0.,0.)
    s_bounds: tuple=(-3.,2.)
    maximum_lateral: float=1.5
    reset_attempts: int=200
    collision_translation_resolution: float=.01
    collision_rotation_resolution: float=.01
    rewards: PassageRewards=field(default_factory=PassageRewards)

    def __post_init__(self):
        if self.task not in ('t1','t2') or self.observation_mode!='passage44_v1' or not self.forward_only:
            raise ValueError('T1/T2 require passage44_v1 and forward-only actions')
        for name in ('start_s','start_lateral','start_yaw_degrees','start_speed','s_bounds'):
            value=np.asarray(getattr(self,name),dtype=float)
            if value.shape!=(2,) or not np.isfinite(value).all() or value[0]>value[1]:raise ValueError(name)
            object.__setattr__(self,name,tuple(value))
        pose=np.asarray(self.line_pose,dtype=float)
        if pose.shape!=(3,) or not np.isfinite(pose).all():raise ValueError('line_pose')
        object.__setattr__(self,'line_pose',tuple(pose))
        positive=[self.dt,self.max_episode_seconds,self.max_speed,self.max_yaw_rate,self.max_acceleration,
            self.max_yaw_acceleration,self.lateral_tolerance,self.yaw_tolerance,self.minimum_speed,
            self.target_speed,self.alignment_scale,self.maximum_lateral,
            self.collision_translation_resolution,self.collision_rotation_resolution]
        if not np.isfinite(positive).all() or min(positive)<=0:raise ValueError('positive finite limits required')
        if not np.isfinite([self.pass_s,self.start_lateral_min_abs]).all() or self.start_lateral_min_abs<0:raise ValueError('invalid offsets')
        if not 0<=self.start_speed[0]<=self.start_speed[1]<=self.max_speed or max(self.minimum_speed,self.target_speed)>self.max_speed:
            raise ValueError('speed outside limits')
        if self.start_lateral_min_abs>max(abs(np.array(self.start_lateral))):raise ValueError('empty lateral sampling interval')
        if not isinstance(self.reset_attempts,int) or self.reset_attempts<1:raise ValueError('reset_attempts')
        if self.task=='t2':
            if self.start_s[1]>=self.pass_s:raise ValueError('T2 starts must precede passage section')
            required=max(0.,(self.minimum_speed**2-self.start_speed[0]**2)/(2*self.max_acceleration))
            if self.pass_s-self.start_s[1]<required:
                raise ValueError('T2 start distance cannot reach required passage speed even in straight motion')
        if self.s_bounds[0]>=self.s_bounds[1] or not self.s_bounds[0]<self.pass_s<self.s_bounds[1]:raise ValueError('invalid travel bounds')
