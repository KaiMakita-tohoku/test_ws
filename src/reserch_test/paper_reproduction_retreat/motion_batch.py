"""Joined motion substeps for diagnostics, before gripper/task integration."""
from dataclasses import dataclass
import math
import torch

from tensor_physics import relative_position_command, rotate


@dataclass
class MotionStep:
    base: torch.Tensor
    full_joints: torch.Tensor
    ee: torch.Tensor
    yaw: torch.Tensor
    collision_parts: torch.Tensor
    outside: torch.Tensor
    timeout: torch.Tensor
    unresolved: torch.Tensor


class MotionBatch:
    def __init__(self, drive, arm, *, node_budget):
        self.drive,self.arm=drive,arm
        self.node_budget=node_budget
        self.last=torch.full_like(arm.q,torch.nan)

    def step(self, action, active):
        """Drive, DLS and C2 in one call; unresolved lanes are reported explicitly."""
        d,arm=self.drive,self.arm
        full,_=arm.kin.constrained_angles(arm.q)
        transform,_,_=arm.kin(full)
        yaw=torch.atan2(transform[:,1,0],transform[:,0,0])
        command=relative_position_command(arm.kin,arm.q,yaw,action.clamp(-1.,1.))
        target=arm.kin.u_lower + (command[:,2:]+1.)*(arm.kin.u_upper-arm.kin.u_lower)*.5
        retry=~arm.has_plan&((target-arm.q).norm(dim=-1)>1e-7)
        changed=(~torch.isfinite(self.last).all(-1))|((target-self.last).abs()>1e-9).any(-1)
        wants=active&(changed|retry)
        _,pending=arm.propose(target,wants,node_budget=self.node_budget)
        self.last=torch.where((wants&~pending)[:,None],target,self.last)
        velo,total=d.begin_control(command)
        collision=torch.zeros((len(target),d.footprints.shape[0]),device=target.device,dtype=torch.bool)
        outside,timeout=collision[:,0].clone(),collision[:,0].clone()
        running=active&~pending
        for substep in range(math.ceil(d.cfg.dt/d.cfg.arm_dt)):
            dt=(total-substep*d.cfg.arm_dt).clamp(0.,d.cfg.arm_dt)
            moving=running&(dt>1e-10)
            hit,o,t=d.substep(velo,dt,moving)
            full,_,_,valid=arm.advance(dt,moving)
            pending|=moving&~valid
            collision|=hit
            outside|=o&~hit.any(-1)
            timeout|=t&~o&~hit.any(-1)
            running&=~(collision.any(-1)|outside|timeout|pending)
        transform,tool,_=arm.kin(full)
        yaw=d.pose[:,2]+torch.atan2(transform[:,1,0],transform[:,0,0])
        ee=d.pose[:,:2]+rotate(d.pose[:,2],tool[:,:2])
        return MotionStep(d.pose,full,ee,yaw,collision,outside,timeout,pending)
