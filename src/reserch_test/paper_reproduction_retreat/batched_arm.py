"""Tensor arm-reference state and actuator updates for certified plans."""
import torch

from c2_tensor import certify_masked, height_motion
from tensor_physics import quintic, quintic_at


class BatchedArm:
    def __init__(self, kin, checker, position):
        self.kin,self.checker = kin,checker
        self.q=position.clone()
        self.velocity=torch.zeros_like(self.q)
        self.acceleration=torch.zeros_like(self.q)
        self.coefficients=position.new_zeros((len(position),6,3))
        self.duration=position.new_ones(len(position))
        self.elapsed=position.new_zeros(len(position))
        self.has_plan=torch.zeros_like(self.elapsed,dtype=torch.bool)
        self.unresolved=torch.zeros_like(self.has_plan)

    def project(self, target):
        lower=self.kin.u_lower
        upper=self.kin.u_upper
        desired=target.clamp(lower,upper)
        swivel=desired[:,0].clamp(torch.maximum(lower[0],self.kin.lower[0]),
                                  torch.minimum(upper[0],self.kin.upper[0]))
        desired=torch.cat((swivel[:,None],desired[:,1:]),dim=-1)
        _,valid=self.kin.constrained_angles(desired)
        anchor=torch.cat((swivel[:,None],self.q[:,1:]),dim=-1)
        _,valid_anchor=self.kin.constrained_angles(anchor)
        direction=desired-anchor
        lo=torch.zeros_like(swivel)
        hi=torch.ones_like(lo)
        for _ in range(24):
            middle=(lo+hi)*.5
            _, feasible=self.kin.constrained_angles(anchor+direction*middle[:,None])
            lo=torch.where(feasible,middle,lo)
            hi=torch.where(feasible,hi,middle)
        inset=anchor+direction*(.9*lo[:,None])
        _,valid_inset=self.kin.constrained_angles(inset)
        goal=torch.where(valid[:,None],desired,torch.where(
            valid_inset[:,None],inset,anchor+direction*lo[:,None]))
        return goal,valid|valid_anchor

    def propose(self,target,requested,*,node_budget):
        goal,valid=self.project(target)
        full,_=self.kin.constrained_angles(goal)
        current,_=self.kin.constrained_angles(self.q)
        delta=(full-current).abs().amax(-1)
        cfg=self.checker.c
        minimum=torch.maximum(1.95*delta/cfg.joint_speed,
                              (6.*delta/cfg.joint_acceleration).sqrt()).clamp_min(.12)
        # A fixed candidate axis preserves the reference's first accepted duration.
        import math
        width=1+math.floor(math.log(cfg.reference_max_seconds/.12,1.18))
        scale=1.18**torch.arange(width,device=target.device,dtype=target.dtype)
        duration=minimum[:,None]*scale
        shape=(*duration.shape,3)
        coeff=quintic(self.q[:,None].expand(shape),self.velocity[:,None].expand(shape),
                      self.acceleration[:,None].expand(shape),goal[:,None].expand(shape),duration)
        accepted,pending=certify_masked(coeff.flatten(0,1),duration.flatten(),self.checker,
                                       depth=cfg.reference_max_depth,node_budget=node_budget)
        eligible=(duration<=cfg.reference_max_seconds)&valid[:,None]&requested[:,None]
        accepted=accepted.reshape_as(eligible)&eligible
        pending=pending.reshape_as(eligible)&eligible
        ordinal=torch.arange(width,device=target.device)
        first=torch.where(accepted,ordinal,width).amin(-1)
        unresolved=(pending&(ordinal<first[:,None])).any(-1)
        use=(first<width)&~unresolved
        index=first.clamp_max(width-1)
        lane=torch.arange(len(target),device=target.device)
        self.coefficients=torch.where(use[:,None,None],coeff[lane,index],self.coefficients)
        self.duration=torch.where(use,duration[lane,index],self.duration)
        self.elapsed=torch.where(use,0.,self.elapsed)
        self.has_plan=self.has_plan|use
        self.unresolved=torch.where(requested,unresolved,self.unresolved)
        return use,unresolved

    def advance(self, dt, active):
        elapsed=(self.elapsed+dt).minimum(self.duration)
        follow=active&self.has_plan&~self.unresolved
        q,v,a=quintic_at(self.coefficients,self.duration,elapsed)
        ended=follow&((self.duration-elapsed)<1e-10)
        self.q=torch.where(follow[:,None],q,self.q)
        self.velocity=torch.where(follow[:,None],torch.where(ended[:,None],0.,v),self.velocity)
        self.acceleration=torch.where(follow[:,None],torch.where(ended[:,None],0.,a),self.acceleration)
        self.elapsed=torch.where(follow,elapsed,self.elapsed)
        self.has_plan=self.has_plan&~ended
        return height_motion(self.q,self.velocity,self.acceleration,self.checker)
