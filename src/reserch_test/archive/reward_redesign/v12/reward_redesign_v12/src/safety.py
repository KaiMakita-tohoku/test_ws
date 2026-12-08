"""Directional motion risk calculated from LiDAR and chassis dimensions."""
import math

import torch


def directional_risk(rays,velocity,foot_min,foot_max,axle,heading,sensor,speed_limit,sigma,*,signed_inside=False,components=False):
    angle=torch.arange(rays.shape[1],device=rays.device,dtype=rays.dtype)
    angle=angle*(2*math.pi/rays.shape[1])+sensor.lidar_yaw
    direction=torch.stack((angle.cos(),angle.sin()),-1)
    hits=rays[:,:,None]*direction[None]+rays.new_tensor(sensor.lidar_offset)
    surface=hits.clamp(foot_min,foot_max)
    separation=hits-surface
    distance=separation.norm(dim=-1)
    normal=torch.where(distance[:,:,None]>1e-12,separation/distance[:,:,None].clamp_min(1e-12),direction[None])
    valid=rays<sensor.lidar_range
    if signed_inside:
        # Use the outward normal of the nearest face for overlapping returns.
        faces=torch.cat((hits-foot_min,foot_max-hits),dim=-1)
        normals=rays.new_tensor(((-1.,0.),(0.,-1.),(1.,0.),(0.,1.)))
        normal=torch.where(distance[:,:,None]>1e-12,normal,normals[faces.argmin(-1)])
        surface=torch.where(distance[:,:,None]>1e-12,surface,
                            hits+normal*faces.amin(-1,keepdim=True))
        # Neighboring returns estimate the local obstacle tangent within the
        # same scan. Do not associate rays across time or across a corner.
        left=hits-hits.roll(1,1)
        right=hits.roll(-1,1)-hits
        left_len=left.norm(dim=-1)
        right_len=right.norm(dim=-1)
        left_ok=valid.roll(1,1)&(left_len>1e-6)
        right_ok=valid.roll(-1,1)&(right_len>1e-6)
        a=left/left_len[:,:,None].clamp_min(1e-6)
        b=right/right_len[:,:,None].clamp_min(1e-6)
        aligned=(a*b).sum(-1)>.985
        use_wall=valid&(left_ok|right_ok)&(~(left_ok&right_ok)|aligned)
        tangent=torch.where((left_ok&right_ok)[:,:,None],a+b,torch.where(left_ok[:,:,None],a,b))
        wall=torch.stack((-tangent[:,:,1],tangent[:,:,0]),-1)
        wall=wall/wall.norm(dim=-1,keepdim=True).clamp_min(1e-6)
        facing=(wall*(hits-rays.new_tensor(sensor.lidar_offset))).sum(-1,keepdim=True)
        wall=torch.where(facing<0,-wall,wall)
        use_wall &= (facing[:,:,0].abs()>1e-6)
        normal=torch.where(use_wall[:,:,None],wall,normal)
    lever=surface-axle
    rotational=torch.stack((-lever[:,:,1],lever[:,:,0]),-1)*velocity[:,None,1:2]
    body_direction=rays.new_tensor((math.cos(heading),math.sin(heading)))
    linear=velocity[:,None,:1]*body_direction
    surface_speed=linear+rotational
    closing=(surface_speed*normal).sum(-1).clamp_min(0)
    costs=torch.where(valid,(closing/speed_limit).square()*torch.exp(-distance/sigma),0.)
    risk=costs.amax(-1)
    # Tangential speed at the ray with the nearest returning point.
    nearest=torch.where(valid,distance,torch.inf).argmin(-1)
    along=(surface_speed-(surface_speed*normal).sum(-1,keepdim=True)*normal).norm(dim=-1)
    result=(risk,torch.where(valid,closing,0.).amax(-1),
            torch.where(valid.any(-1),along.gather(1,nearest[:,None])[:,0],0.))
    if not components:
        return result
    # Split the combined cost by counterfactual axis removal. The shares
    # sum to the joint maximum, including the interaction and ray switching.
    factor=torch.where(valid,torch.exp(-distance/sigma)/speed_limit**2,0.)
    linear_only=((linear*normal).sum(-1).clamp_min(0).square()*factor).amax(-1)
    angular_only=((rotational*normal).sum(-1).clamp_min(0).square()*factor).amax(-1)
    linear_share=(risk+linear_only-angular_only)*.5
    return (*result,linear_share,risk-linear_share)


def entry_velocity(local_velocity,lower=.08,upper=.60):
    longitudinal,lateral=local_velocity.unbind(-1)
    # Penalize insufficient inward movement and excessive lateral motion;
    # retain a nonzero interval of allowed inward speed.
    return ((lower-longitudinal).clamp_min(0)+(longitudinal-upper).clamp_min(0)+lateral.abs())


def predicted_clearance(rays, velocity, foot_min, foot_max, geometry, sensor,
                        config, horizon, command=None):
    """Project observed points into future axle-driven chassis frames."""
    import torch
    n, beams = rays.shape
    theta = torch.arange(beams, device=rays.device, dtype=rays.dtype)
    theta = theta * (2 * math.pi / beams) + sensor.lidar_yaw
    points = rays[..., None] * torch.stack((theta.cos(), theta.sin()), -1)
    points = points + rays.new_tensor(sensor.lidar_offset)
    valid = rays < sensor.lidar_range

    def distances(local):
        delta = torch.maximum(foot_min - local, local - foot_max).clamp_min(0)
        return torch.where(valid, delta.norm(dim=-1), sensor.lidar_range).amin(-1)

    initial = distances(points)
    closest = initial
    pose = rays.new_zeros(n, 3)
    steps = max(1, math.ceil(horizon / config.dt - 1e-9))
    dt = horizon / steps
    limit = rays.new_tensor((config.acceleration, config.angular_acceleration)) * dt
    for _ in range(steps):
        if command is not None:
            velocity = velocity + (command - velocity).clamp(-limit, limit)
        pose = geometry.predict(pose, velocity, dt)
        local = geometry.rotate(points - pose[:, None, :2], -pose[:, None, 2])
        closest = torch.minimum(closest, distances(local))
    return closest, initial


def trajectory_risk(closest, initial, margin):
    # Charge predicted worsening only. Existing static clearance still applies.
    current = (1 - initial/margin).clamp(0, 1).square()
    future = (1 - closest/margin).clamp(0, 1).square()
    return (future-current).clamp_min(0)

ENTRY_DISTANCES=(.07,.12,.20)
ENTRY_WEIGHTS=(2.,5.,10.)


def entry_hazard(distance, margins):
    """Metric deadband suppresses shallow changes from scan jitter."""
    return (1-(distance[:,None]+.002)/margins).clamp(0,1)


def entry_increment(distance, record, margins):
    hazard=entry_hazard(distance,margins)
    increment=(hazard-record).clamp_min(0)
    record=torch.where(distance[:,None]>=margins+.004,0.,torch.maximum(record,hazard))
    return record,increment
