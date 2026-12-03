"""Ideal planar sensor kernels. Angles are radians, coordinates metres."""
from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class Sensors:
    camera_offset: tuple=(-.05,0.)
    camera_yaw: float=0.
    camera_fov: float=math.radians(75)
    camera_near: float=.03
    camera_far: float=3.
    camera_period: float=.1
    ir_x: float=.033
    ir_mode: str='dual'
    ir_tip_x: float | None=None
    ir_rear_x: float | None=None
    hold_loss_grace: float=.08
    shallow_extra_dwell: float=.02
    ir_height: float=0.
    dwell: float=.04
    closing_margin: float=.004
    lidar_offset: tuple=(0.,0.)
    lidar_yaw: float=0.
    lidar_range: float=5.
    lidar_beams: int=36
    safe_clearance: float=.07

    def __post_init__(self):
        if self.ir_mode not in ('single','dual') or any(x is not None and not math.isfinite(x)
                                                        for x in (self.ir_tip_x,self.ir_rear_x)):
            raise ValueError('Invalid IR mode or location')
        if not 0<=self.hold_loss_grace<=1 or not 0<=self.shallow_extra_dwell<=1:
            raise ValueError('Invalid IR debounce duration')
        limits=(*self.camera_offset,self.camera_yaw,self.camera_fov,self.camera_near,self.camera_far,
                self.camera_period,self.ir_x,self.ir_height,self.dwell,self.closing_margin,
                *self.lidar_offset,self.lidar_yaw,self.lidar_range,self.safe_clearance)
        if not all(math.isfinite(x) for x in limits):
            raise ValueError('Nonfinite sensor configuration')
        if not (0<self.camera_fov<math.pi and 0<self.camera_near<self.camera_far and
                self.camera_period>0 and self.dwell>0 and self.lidar_range>0 and
                isinstance(self.lidar_beams,int) and self.lidar_beams>=4 and self.safe_clearance>0 and self.closing_margin>0):
            raise ValueError('Sensor configuration out of range')


def rotate(vector,angle):
    x,y=vector.unbind(-1)
    c,s=angle.cos(),angle.sin()
    return torch.stack((c*x-s*y,s*x+c*y),-1)


def box_ray(origin,direction,half):
    """Entry parameter for ray to centered box, +inf if disjoint."""
    parallel=direction.abs()<1e-12
    safe=torch.where(parallel,torch.ones_like(direction),direction)
    a=(-half-origin)/safe
    b=(half-origin)/safe
    near=torch.where(parallel,-torch.inf,torch.minimum(a,b)).amax(-1).clamp_min(0)
    far=torch.where(parallel,torch.inf,torch.maximum(a,b)).amin(-1)
    missed=(parallel&(origin.abs()>half)).any(-1)|(far<near)
    return torch.where(missed,torch.inf,near)


def ir_break(relative,object_angle,opening,object_size,settings,position=None):
    start=torch.stack((torch.full_like(opening,settings.ir_x if position is None else position),-opening/2),-1)
    delta=torch.stack((torch.zeros_like(opening),opening),-1)
    ray=box_ray(rotate(start-relative,-object_angle),rotate(delta,-object_angle),object_size[:2]/2)
    return (ray<=1)&(abs(settings.ir_height)<=object_size[2]/2)&(opening>0)


def project(delta,settings,occluded):
    x,y=delta.unbind(-1)
    tangent=math.tan(settings.camera_fov/2)
    u=-y/x.clamp_min(1e-12)/tangent
    distance=delta.norm(dim=-1)
    seen=(x>0)&(distance>=settings.camera_near)&(distance<=settings.camera_far)&(u.abs()<=1+1e-12)&~occluded
    return torch.stack((seen.to(x.dtype),torch.where(seen,u.clamp(-1,1),0),torch.zeros_like(x)),-1)


def camera(ee,yaw,object_xy,centers,angles,half,settings):
    origin=ee+rotate(ee.new_tensor(settings.camera_offset),yaw)
    delta=object_xy-origin
    # Planar center-ray occlusion by an explicit opaque obstacle map.
    local=rotate(origin[:,None]-centers,-angles)
    direction=rotate(delta[:,None],-angles)
    occluded=(box_ray(local,direction,half)<1-1e-8).any(-1)
    return project(rotate(delta,-yaw-settings.camera_yaw),settings,occluded)


def lidar(pose,centers,angles,half,settings,footprint_min,footprint_max):
    heading=torch.arange(settings.lidar_beams,device=pose.device,dtype=pose.dtype)*(2*math.pi/settings.lidar_beams)+settings.lidar_yaw
    body_dir=torch.stack((heading.cos(),heading.sin()),-1)
    body_origin=pose.new_tensor(settings.lidar_offset)
    world_origin=pose[:,:2]+rotate(body_origin,pose[:,2])
    world_dir=rotate(body_dir[None],pose[:,None,2])
    local=rotate(world_origin[:,None,:]-centers,-angles)
    directions=rotate(world_dir[:,:,None,:],-angles)
    rays=box_ray(local[:,None,:,:],directions,half).amin(-1).clamp_max(settings.lidar_range)
    # Distance from each hit point to a conservative chassis/wheel AABB.
    hit=body_origin+rays[:,:,None]*body_dir[None]
    clearance=torch.maximum(footprint_min-hit,hit-footprint_max).clamp_min(0).norm(dim=-1)
    clearance=torch.where(rays<settings.lidar_range,clearance,settings.lidar_range).amin(-1)
    return rays,clearance


def estimate(ir,opening,active,drive_speed,exposure,hold,elapsed,moving,dt,settings,open_width,min_speed):
    candidate=ir&(opening<open_width-settings.closing_margin)
    elapsed=torch.where(active,torch.where(candidate,elapsed+dt,0),elapsed)
    moving=torch.where(active,torch.where(candidate,moving|(drive_speed>=min_speed),False),moving)
    hold=torch.where(active,candidate&(elapsed>=settings.dwell-1e-9)&((moving&(drive_speed>=min_speed))|exposure),hold)
    return hold,elapsed,moving

def beam_positions(config,settings):
    # Distal emitter uses a small forward bracket beyond the finger tip.
    half=config.finger_length/2
    tip=half+config.object_size[0]/4 if settings.ir_tip_x is None else settings.ir_tip_x
    rear=half-config.finger_thickness*.4 if settings.ir_rear_x is None else settings.ir_rear_x
    if settings.ir_mode=='dual' and rear>=tip:
        raise ValueError('Rear IR must be behind the distal IR')
    return tip,rear


def dual_estimate(tip,rear,opening,held,elapsed,missing,active,speed,h,settings,width,min_speed):
    """Automatic close request from the beams; actual closure is independently measured."""
    close_request=tip|rear
    closed=opening<width-settings.closing_margin
    candidate=close_request&closed
    delay=torch.where(rear,settings.dwell,settings.dwell+settings.shallow_extra_dwell)
    elapsed=torch.where(active,torch.where(candidate,elapsed+h,0.),elapsed)
    missing=torch.where(active,torch.where(close_request,0.,missing+h),missing)
    acquire=candidate&(elapsed>=delay-1e-9)&(speed>=min_speed)
    retain=held&closed&(close_request|((missing<settings.hold_loss_grace-1e-9)&(settings.hold_loss_grace>0)))
    held=torch.where(active,retain|(~held&acquire),held)
    return held,elapsed,missing,close_request
