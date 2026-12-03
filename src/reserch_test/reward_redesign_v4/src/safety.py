"""Directional motion risk calculated from LiDAR and chassis dimensions."""
import math

import torch


def directional_risk(rays,velocity,foot_min,foot_max,axle,heading,sensor,speed_limit,sigma):
    angle=torch.arange(rays.shape[1],device=rays.device,dtype=rays.dtype)
    angle=angle*(2*math.pi/rays.shape[1])+sensor.lidar_yaw
    direction=torch.stack((angle.cos(),angle.sin()),-1)
    hits=rays[:,:,None]*direction[None]+rays.new_tensor(sensor.lidar_offset)
    surface=hits.clamp(foot_min,foot_max)
    separation=hits-surface
    distance=separation.norm(dim=-1)
    normal=torch.where(distance[:,:,None]>1e-12,separation/distance[:,:,None].clamp_min(1e-12),direction[None])
    lever=surface-axle
    rotational=torch.stack((-lever[:,:,1],lever[:,:,0]),-1)*velocity[:,None,1:2]
    body_direction=rays.new_tensor((math.cos(heading),math.sin(heading)))
    linear=velocity[:,None,:1]*body_direction
    surface_speed=linear+rotational
    closing=(surface_speed*normal).sum(-1).clamp_min(0)
    valid=rays<sensor.lidar_range
    costs=torch.where(valid,(closing/speed_limit).square()*torch.exp(-distance/sigma),0.)
    risk=costs.amax(-1)
    # Tangential speed at the ray with the nearest returning point.
    nearest=torch.where(valid,distance,torch.inf).argmin(-1)
    along=(surface_speed-(surface_speed*normal).sum(-1,keepdim=True)*normal).norm(dim=-1)
    return risk,torch.where(valid,closing,0.).amax(-1),torch.where(valid.any(-1),along.gather(1,nearest[:,None])[:,0],0.)


def entry_velocity(local_velocity,lower=.08,upper=.60):
    longitudinal,lateral=local_velocity.unbind(-1)
    # Penalize insufficient inward movement and excessive lateral motion;
    # retain a nonzero interval of allowed inward speed.
    return ((lower-longitudinal).clamp_min(0)+(longitudinal-upper).clamp_min(0)+lateral.abs())
