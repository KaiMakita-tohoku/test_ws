from dataclasses import dataclass,asdict
import json
from pathlib import Path
import numpy as np


@dataclass(frozen=True)
class Config:
    dt:float=.1
    arm_dt:float=.02
    duration:float=10.
    max_speed:float=.6
    max_yaw_rate:float=1.2
    acceleration:float=.8
    angular_acceleration:float=2.
    joint_speed:float=1.
    joint_acceleration:float=2.
    shoulder_bend:tuple=(.2,1.1)
    shoulder_revolve:tuple=(-1.5,1.5)
    initial_arm:tuple=(-.55,.65)
    arm_jitter:tuple=(.05,.03)
    start:tuple=(-.55,-.72,0.)
    start_jitter:tuple=(.03,.015,.04)
    table_pose:tuple=(.15,0.,0.)
    table_size:tuple=(1.,.6)
    table_height:float=.75
    object_xy:tuple=(.15,-.275)
    object_size:tuple=(.04,.04,.09)
    object_yaw:float=1.5707963267948966
    tool_offset:float=.11
    close_seconds:float=.35
    opening:float=.09
    detector_length:float=.08
    detector_height:float=.07
    pinch_length:float=.05
    pinch_centre_tolerance:float=.008
    finger_thickness:float=.005
    finger_length:float=.07
    sweep_resolution:float=.002
    camera_offset:float=.1
    camera_yaw:float=0.
    camera_fov_degrees:float=60.
    camera_max_depth:float=2.
    camera_near:float=.001
    reward_penetration:float=-10.
    minimum_grasp_speed:float=.2
    workspace:tuple=(-2.,2.,-2.,1.5)
    reward_success:float=30.
    reward_reach:float=8.
    reward_insertion:float=2.
    reward_collision:float=-30.
    reward_timeout:float=-5.
    reward_failure:float=-5.
    reward_time:float=.1
    seed:int=42
    learning_rate:float=.0003
    n_steps:int=1024
    batch_size:int=64
    n_epochs:int=10
    gamma:float=.99
    clip_range:float=.2
    eval_freq:int=10000
    eval_episodes:int=5
    arm_mode:str='two'

    def __post_init__(self):
        if self.arm_mode not in ('two','three'):raise ValueError('arm_mode')
        positive=('dt','arm_dt','duration','max_speed','max_yaw_rate','acceleration','angular_acceleration',
                  'joint_speed','joint_acceleration','close_seconds','opening','detector_length','detector_height','pinch_length')
        if any(not np.isfinite(getattr(self,k)) or getattr(self,k)<=0 for k in positive):raise ValueError('positive finite limits required')
        if self.arm_dt>self.dt or self.minimum_grasp_speed<0 or self.minimum_grasp_speed>self.max_speed:raise ValueError('invalid periods/success speed')
        if len(self.object_size)!=3 or not np.isfinite(self.object_size).all() or min(self.object_size)<=0:raise ValueError('object size')
        for k in ('shoulder_bend','shoulder_revolve'):
            bounds=getattr(self,k)
            if len(bounds)!=2 or not np.isfinite(bounds).all() or bounds[0]>=bounds[1]:raise ValueError(k)
        if max(abs(np.array(self.shoulder_bend)))>np.pi/2:raise ValueError('Shoulder_Bend must remain within +/-90 degrees')
        if not 0<self.camera_fov_degrees<180 or not 0<self.camera_near<self.camera_max_depth:raise ValueError('camera FOV/depth')
        geometry=[self.finger_thickness,self.finger_length,self.sweep_resolution]
        if not np.isfinite(geometry).all() or min(geometry)<=0:raise ValueError('finger geometry')
        if not np.isfinite([self.camera_offset,self.camera_yaw,self.reward_penetration]).all():raise ValueError('camera mount/penalty')

    @property
    def height(self):return self.table_height+self.object_size[2]/2

    def save(self,path):Path(path).write_text(json.dumps(asdict(self),indent=2),encoding='utf-8')


@dataclass(frozen=True)
class TwistConfig(Config):
    arm_mode:str='three'
    initial_arm:tuple=(-.55,.65,0.)
    arm_jitter:tuple=(.05,.03,.03)
    elbow_twist:tuple=(-.5,.5)
    reference_max_seconds:float=6.
    reference_max_depth:int=9

    def __post_init__(self):
        super().__post_init__()
        if self.arm_mode!='three' or len(self.initial_arm)!=3 or len(self.arm_jitter)!=3:raise ValueError('three independent joints required')
        if len(self.elbow_twist)!=2 or not -np.pi<=self.elbow_twist[0]<self.elbow_twist[1]<=np.pi:raise ValueError('elbow twist limits')
        if self.reference_max_seconds<=0 or not 1<=self.reference_max_depth<=14:raise ValueError('reference certification settings')


def load(path=None):
    if path is None:return Config()
    data=json.loads(Path(path).read_text(encoding='utf-8'))
    return (TwistConfig if data.get('arm_mode','two')=='three' else Config)(**data)
