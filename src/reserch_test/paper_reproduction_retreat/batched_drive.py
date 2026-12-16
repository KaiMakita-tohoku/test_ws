"""Independent tensor-owned drive state for fixed-count physics substeps."""
from dataclasses import dataclass
import math
import torch

from tensor_physics import rotate, polygons_overlap


@dataclass(frozen=True)
class DriveConfig:
    max_speed: float
    max_yaw_rate: float
    acceleration: float
    angular_acceleration: float
    dt: float
    arm_dt: float
    duration: float
    workspace: tuple


class BatchedDrive:
    def __init__(self, pose, footprints, tables, *, axle_offset, heading_offset,
                 track, wheel_signs, wheel_radius, config):
        self.pose = pose.clone()
        self.wheels = pose.new_zeros((len(pose),2))
        self.velocity = torch.zeros_like(self.wheels)
        self.time = pose.new_zeros(len(pose))
        self.footprints,self.tables = footprints,tables
        self.axle_offset,self.heading_offset = axle_offset,heading_offset
        self.track,self.wheel_signs,self.wheel_radius = track,wheel_signs,wheel_radius
        self.cfg=config
        # Upper bound implied by the physical velocity and substep limits.
        max_count=max(1,math.ceil(config.max_speed*config.arm_dt/.01),
                      math.ceil(config.max_yaw_rate*config.arm_dt/.01))
        self.ticks=torch.arange(max_count+1,device=pose.device)
        self.limit=pose.new_tensor((config.max_speed,config.max_yaw_rate))
        self.accel=pose.new_tensor((config.acceleration,config.angular_acceleration))

    def reset(self, pose, mask):
        self.pose=torch.where(mask[:,None],pose,self.pose)
        self.wheels=torch.where(mask[:,None],0.,self.wheels)
        self.velocity=torch.where(mask[:,None],0.,self.velocity)
        self.time=torch.where(mask,0.,self.time)

    def begin_control(self, action):
        duration=(self.cfg.duration-self.time).clamp(0.,self.cfg.dt)
        desired=action[:,:2].clamp(-1.,1.)*self.limit
        change=(desired-self.velocity).clamp(-duration[:,None]*self.accel,
                                             duration[:,None]*self.accel)
        return self.velocity+change,duration

    def _predict(self, pose, wheels, velocity, duration):
        speed,omega=velocity.unbind(-1)
        yaw=pose[...,2]
        delta=omega*duration
        heading=yaw+self.heading_offset+delta/2
        length=speed*duration*torch.sinc(delta/(2*torch.pi))
        translation=length[...,None]*torch.stack((heading.cos(),heading.sin()),dim=-1)
        next_yaw=yaw+delta
        root=pose[...,:2]+rotate(yaw,self.axle_offset)+translation-rotate(next_yaw,self.axle_offset)
        sides=torch.stack((speed-omega*self.track/2,speed+omega*self.track/2),dim=-1)
        wheels=wheels+sides*self.wheel_signs*(duration[...,None]/self.wheel_radius)
        return torch.cat((root,next_yaw[...,None]),dim=-1),wheels

    def substep(self, velocity, duration, active):
        """Replicate the reference's endpoint-inclusive collision subdivisions."""
        speed,omega=velocity.unbind(-1)
        count=torch.maximum((speed.abs()*duration/.01).ceil(),
                            (omega.abs()*duration/.01).ceil()).clamp_min(1)
        sampled_time=duration[:,None]*(self.ticks/count[:,None]).clamp_max(1.)
        pose,_=self._predict(self.pose[:,None],self.wheels[:,None],
                             velocity[:,None],sampled_time)
        parts=rotate(pose[:,:,None,None,2],self.footprints[None,None])+pose[:,:,None,None,:2]
        collision=polygons_overlap(parts.unsqueeze(-3),self.tables)
        per_part=(collision.any(-1)&(self.ticks<=count[:,None])[:,:,None]).any(1)&active[:,None]
        target,wheels=self._predict(self.pose,self.wheels,velocity,duration)
        self.pose=torch.where(active[:,None],target,self.pose)
        self.wheels=torch.where(active[:,None],wheels,self.wheels)
        self.velocity=torch.where(active[:,None],velocity,self.velocity)
        self.time=self.time+torch.where(active,duration,0.)
        xmin,xmax,ymin,ymax=self.cfg.workspace
        x,y,_=self.pose.unbind(-1)
        outside=~((x>xmin)&(x<xmax)&(y>ymin)&(y<ymax))
        return per_part,active&outside,active&(self.time>=self.cfg.duration-1e-9)
