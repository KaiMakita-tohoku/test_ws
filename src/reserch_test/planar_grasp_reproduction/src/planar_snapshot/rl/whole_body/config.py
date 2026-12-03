from dataclasses import dataclass,field
from pathlib import Path
import numpy as np

URDF=Path(__file__).resolve().parents[3]/'urdf_zentai/urdf/zentai3.urdf'


@dataclass(frozen=True)
class Rewards:
    reach:float=8.
    alignment:float=1.
    insertion:float=2.
    grasp:float=30.
    motion:float=.2
    collision:float=-30.
    clearance:float=2.
    margin:float=.5
    time:float=.1
    failure:float=-5.
    ik_failure:float=.05


@dataclass(frozen=True)
class WholeBodyConfig:
    task:str='b1'
    observation_mode:str='whole_body_v1'
    dt:float=.1
    arm_dt:float=.02
    max_episode_seconds:float=12.
    max_speed:float=.6
    max_yaw_rate:float=1.2
    max_acceleration:float=.8
    max_yaw_acceleration:float=2.
    forward_only:bool=True
    urdf:str=str(URDF)
    start_pose:tuple=(-.9,-.685,0.)
    start_jitter:tuple=(.08,.015,.08)
    initial_speed:tuple=(.2,.3)
    object_jitter:tuple=(0.,0.,0.,0.)
    table_jitter:tuple=(0.,0.,0.)
    object_size:tuple=(.04,.04,.06)
    object_rpy:tuple=(0.,0.,0.)
    initial_q:tuple=(.00033319452213972396,1.610610280897725,1.644928168090381,-1.5702780991029577,.034317702811937495)
    # URDF declares the arm continuous: these are OPERATIONAL defaults, not hardware limits.
    joint_lower:tuple=(-3.14159,)*5
    joint_upper:tuple=(3.14159,)*5
    joint_speed:float=1.
    joint_acceleration:float=2.
    ee_x:tuple=(-.3,.55)
    ee_y:tuple=(0.,.6)
    ee_height:float=.78
    ee_pitch:tuple=(-1.2,1.2)
    ee_yaw:tuple=(-1.5707963267948966,4.71238898038469)
    ee_speed:float=.25
    ee_acceleration:float=.6
    ee_angular_speed:float=.8
    ee_angular_acceleration:float=1.6
    ik_iterations:int=22
    ik_position_tolerance:float=.015
    ik_angle_tolerance:float=.15
    roll_tolerance:float=.1
    allow_roll_residual:bool=True
    arm_control_mode:str='legacy'  # old experiment files retain exact old behavior
    projection_height_tolerance:float=1e-7
    projection_roll_tolerance:float=1e-6
    projection_orientation_weight:float=.25
    projection_iterations:int=24
    consistent_ik_position_tolerance:float=.001
    consistent_ik_orientation_tolerance:float=.01
    consistent_ik_iterations:int=70
    gripper_opening:float=.09
    close_seconds:float=.35
    detector_x:tuple=(.07,.15)
    grasp_x:tuple=(.085,.135)
    detector_height:float=.07
    grasp_height:float=.065
    grasp_angle_tolerance:float=.5
    minimum_grasp_speed:float=.2
    speed_history_seconds:float=.5
    require_speed_history:bool=False
    lidar_offset:tuple=(0.,0.,0.)
    lidar_height:float=.45
    table_thickness:float=.05
    leg_width:float=.06
    safe_clearance:float=.08
    safety_monitor:bool=False
    safety_reaction_seconds:float=.1
    base_collision_height:float=.65
    arm_collision:bool=True
    arm_radius:float=.012
    workspace:tuple=(-2.5,2.5,-2.,1.5)
    missed_distance:float=1.2
    reset_attempts:int=100
    obstacles:tuple=()  # entries: centre xyz, size xyz, yaw; height-aware ray visibility
    obstacle_jitter:tuple=(0.,0.,0.)  # per-obstacle local world dx,dy,yaw ranges
    rewards:Rewards=field(default_factory=Rewards)

    def __post_init__(self):
        if self.arm_control_mode not in ('legacy','projected'):raise ValueError('arm_control_mode')
        if self.projection_iterations<1 or self.consistent_ik_iterations<1:raise ValueError('arm solver budget')
        for name in ('projection_height_tolerance','projection_roll_tolerance','projection_orientation_weight','consistent_ik_position_tolerance','consistent_ik_orientation_tolerance'):
            if not np.isfinite(getattr(self,name)) or getattr(self,name)<=0:raise ValueError(name)
        valid_schema=(self.task in ('b1','b2') and self.observation_mode=='whole_body_v1') or (self.task in ('joint_stage1','joint_stage2') and self.observation_mode==f'joint_camera_stage{1 if self.task=="joint_stage1" else 2}_v1')
        if not valid_schema or self.forward_only is not True:raise ValueError('whole-body forward-only task/schema required')
        for name,size in [('start_pose',3),('start_jitter',3),('initial_speed',2),('object_jitter',4),
            ('table_jitter',3),('obstacle_jitter',3),('object_size',3),('object_rpy',3),('initial_q',5),('joint_lower',5),('joint_upper',5),
            ('ee_x',2),('ee_y',2),('ee_pitch',2),('ee_yaw',2),('detector_x',2),('grasp_x',2),('lidar_offset',3),('workspace',4)]:
            value=np.asarray(getattr(self,name),dtype=float)
            if value.shape!=(size,) or not np.isfinite(value).all():raise ValueError(name)
            object.__setattr__(self,name,tuple(value))
        positive=['dt','arm_dt','max_episode_seconds','max_speed','max_yaw_rate','max_acceleration','max_yaw_acceleration',
            'joint_speed','joint_acceleration','ee_speed','ee_acceleration','ee_angular_speed','ee_angular_acceleration',
            'close_seconds','gripper_opening','detector_height','grasp_height','minimum_grasp_speed','speed_history_seconds',
            'safe_clearance','base_collision_height','arm_radius','missed_distance','ik_position_tolerance','ik_angle_tolerance',
            'roll_tolerance','table_thickness','leg_width','lidar_height']
        if not np.isfinite([getattr(self,n) for n in positive]).all() or min(getattr(self,n) for n in positive)<=0:raise ValueError('positive finite limits')
        if self.arm_dt>self.dt or self.ik_iterations<1 or self.reset_attempts<1:raise ValueError('invalid integration/IK budget')
        if not np.isfinite([self.ee_height,self.safety_reaction_seconds,self.grasp_angle_tolerance]).all() or self.safety_reaction_seconds<0:raise ValueError('finite sensor/pose parameters required')
        if not 0<self.grasp_angle_tolerance<=np.pi or self.workspace[0]>=self.workspace[1] or self.workspace[2]>=self.workspace[3]:raise ValueError('invalid angle/workspace bounds')
        for name in ('safety_monitor','allow_roll_residual','require_speed_history','arm_collision'):
            if not isinstance(getattr(self,name),bool):raise ValueError(name)
        for name in ('ee_x','ee_y','ee_pitch','ee_yaw','initial_speed','detector_x','grasp_x'):
            if getattr(self,name)[0]>getattr(self,name)[1]:raise ValueError(name)
        if np.any(np.array(self.joint_lower)>=self.joint_upper) or np.any(np.array(self.initial_q)<self.joint_lower) or np.any(np.array(self.initial_q)>self.joint_upper):raise ValueError('operational joint bounds')
        if min(self.object_size)<=0 or min(self.start_jitter+self.object_jitter+self.table_jitter+self.obstacle_jitter)<0:raise ValueError('invalid dimensions/jitter')
        if not 0<=self.initial_speed[0]<=self.initial_speed[1]<=self.max_speed or self.minimum_grasp_speed>self.max_speed:raise ValueError('speed bounds')
        if self.gripper_opening>.09505 or self.detector_x[0]>self.grasp_x[0] or self.detector_x[1]<self.grasp_x[1] or self.grasp_height>self.detector_height:raise ValueError('gripper geometry bounds')
        if not np.isfinite(list(self.rewards.__dict__.values())).all():raise ValueError('finite rewards')
