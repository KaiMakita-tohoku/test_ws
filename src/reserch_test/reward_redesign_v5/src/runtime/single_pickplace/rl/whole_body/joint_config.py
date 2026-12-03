"""Separate staged joint-position task settings; old EE task is unchanged."""
from dataclasses import dataclass,field
import numpy as np
from .config import WholeBodyConfig
from .camera import CameraConfig


@dataclass(frozen=True)
class JointRewards:
    reach:float=8.
    alignment:float=1.
    insertion:float=2.
    grasp:float=30.
    collision:float=-30.
    joint_limit:float=.1
    joint_motion:float=.01
    time:float=.1
    camera_center:float=0.
    failure:float=-5.
    clearance:float=2.
    margin:float=.5
    motion:float=.2  # used ONLY by Stage 2
    closing_progress_x:float=.5
    closing_progress_y:float=1.
    closing_progress_z:float=1.
    closing_deficit_x:float=1.
    closing_deficit_y:float=1.
    closing_deficit_z:float=1.
    closing_orientation:float=1.


@dataclass(frozen=True)
class JointControlConfig(WholeBodyConfig):
    task:str='joint_stage1'
    observation_mode:str='joint_camera_stage1_v1'
    start_pose:tuple=(.025,-.685,0.)
    start_jitter:tuple=(0.,0.,0.)
    initial_speed:tuple=(0.,0.)
    initial_q:tuple=(.3003331945221397,1.610610280897725,1.644928168090381,-1.5702780991029577,.034317702811937495)
    max_episode_seconds:float=8.
    camera:CameraConfig=field(default_factory=CameraConfig)
    joint_rewards:JointRewards=field(default_factory=JointRewards)
    position_scale:float=2.
    object_size_scale:float=.1
    joint_limit_margin:float=.1  # normalized fraction of half-range
    containment_reward:bool=False
    containment_scales:tuple=(.02,.01,.005)
    containment_clip:float=4.
    curriculum_phase:str='C'
    curriculum_offsets_lower:tuple=(-.4,-.03,-.03,-.03,-.03)
    curriculum_offsets_upper:tuple=(.05,.03,.03,.03,.03)
    curriculum_margin_lower:tuple=(-.015,-.012,-.003)
    curriculum_detector_gap:float=.02
    curriculum_attempts:int=3000
    curriculum_min_deficit:float=.001

    def __post_init__(self):
        super().__post_init__()
        if self.task not in ('joint_stage1','joint_stage2') or self.observation_mode!=f'joint_camera_stage{self.stage}_v1':raise ValueError('joint task/schema mismatch')
        if self.arm_control_mode!='legacy':raise ValueError('Joint-position tasks never use Pose projection / IK')
        if not self.arm_collision:raise ValueError('Arm collision detection is required')
        if self.stage==1 and (self.initial_speed!=(0.,0.) or any(self.start_jitter)):raise ValueError('Stage 1 requires a fixed base at rest')
        if not np.isfinite([self.position_scale,self.object_size_scale,self.joint_limit_margin]).all() or min(self.position_scale,self.object_size_scale,self.joint_limit_margin)<=0 or self.joint_limit_margin>1:raise ValueError('normalization/margin settings')
        if not np.isfinite(list(self.joint_rewards.__dict__.values())).all():raise ValueError('finite joint rewards')
        if self.curriculum_phase not in ('A','B','C') or (self.stage!=1 and self.curriculum_phase!='C'):raise ValueError('Stage 1 curriculum phase A/B/C required')
        if not isinstance(self.containment_reward,bool):raise ValueError('containment_reward')
        if not np.isfinite([self.containment_clip,self.curriculum_detector_gap,self.curriculum_min_deficit]).all() or self.curriculum_attempts<1 or self.containment_clip<=0 or self.curriculum_detector_gap<=0 or self.curriculum_min_deficit<0:raise ValueError('curriculum limits')
        for name,n in (('containment_scales',3),('curriculum_offsets_lower',5),('curriculum_offsets_upper',5),('curriculum_margin_lower',3)):
            value=np.asarray(getattr(self,name),float)
            if value.shape!=(n,) or not np.isfinite(value).all():raise ValueError(name)
            object.__setattr__(self,name,tuple(value))
        if min(self.containment_scales)<=0 or np.any(np.array(self.curriculum_offsets_lower)>self.curriculum_offsets_upper):raise ValueError('curriculum/scales bounds')

    @property
    def stage(self):return 1 if self.task=='joint_stage1' else 2
