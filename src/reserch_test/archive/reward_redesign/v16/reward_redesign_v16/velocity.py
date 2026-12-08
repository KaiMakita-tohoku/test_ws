"""Three-variable joint/twist projection and certified brake-complete C2 references."""
from functools import lru_cache
from itertools import combinations
from time import perf_counter

import numpy as np
import torch

from .action_space import jacobian, YAW_LEVER
from .rl.planar_grasp.twist_arm import Quintic

TWIST_SCALE=(.38,.38,1.15)
DAMPING=.045


@lru_cache(maxsize=24)
def faces(device, count, width):
    return torch.tensor(list(combinations(range(count),width)),device=device)


def qp(hessian,objective,rows,limits,tolerance=2e-7):
    """Exact enumeration of independent active faces for 3 variables."""
    unconstrained=torch.linalg.solve_ex(hessian,objective.unsqueeze(-1)).result.squeeze(-1)
    inverse_rows=torch.linalg.solve_ex(hessian,rows.transpose(1,2)).result
    proposals=[unconstrained[:,None]]
    for width in (1,2,3):
        ix=faces(rows.device,rows.shape[1],width)
        a=rows[:,ix]
        weighted=inverse_rows.transpose(1,2)[:,ix].transpose(-1,-2)
        gram=a@weighted
        rhs=(a@unconstrained[:,None,:,None])-limits[:,ix,None]
        solution=torch.linalg.solve_ex(gram,rhs)
        candidate=(unconstrained[:,None,:]-(weighted@solution.result).squeeze(-1))
        proposals.append(torch.where(solution.info[...,None]==0,candidate,torch.nan))
    candidates=torch.cat(proposals,dim=1)
    finite=candidates.isfinite().all(-1)
    feasible=finite&((rows@candidates.transpose(1,2))<=limits[:,:,None]+tolerance).all(1)
    delta=candidates-unconstrained[:,None]
    energy=((delta@hessian)*delta).sum(-1)
    energy=torch.where(feasible,energy,torch.inf)
    choice=energy.argmin(-1)
    success=feasible.any(-1)
    selected=candidates[torch.arange(len(rows),device=rows.device),choice]
    return torch.where(success[:,None],selected,0.),success,unconstrained


def limits_for(env,g):
    q=env.q[:,:4]
    qd=env.qd[:,:4]
    lower,upper=env.velocity_angle_lower,env.velocity_angle_upper
    dt=env.c.dt
    a=env.c.joint_acceleration
    # Include one reaction interval before braking. The bound solves
    # v*dt + v^2/(2a) <= remaining angle with constant a approximation.
    def stopping(distance):
        distance=distance.clamp_min(0)
        return (torch.sqrt((a*dt)**2+2*a*distance)-a*dt).clamp_max(env.c.joint_speed)
    brake_upper=stopping(upper-q)
    brake_lower=-stopping(q-lower)
    acceleration_lower=qd-a*dt
    acceleration_upper=qd+a*dt
    return (torch.maximum(brake_lower,acceleration_lower),
            torch.minimum(brake_upper,acceleration_upper),brake_lower,brake_upper)


def velocity_command(env,actions,workspace):
    started=perf_counter()
    j,dependent,valid=jacobian(env.geometry,env.q)
    eye=torch.eye(3,dtype=env.q.dtype,device=env.q.device).expand(len(env.q),3,3)
    g=torch.cat((eye[:,:2],dependent[:,None],eye[:,2:]),dim=1)
    lower,upper,brake_lo,brake_hi=limits_for(env,g)
    if workspace:
        wanted=actions*env.q.new_tensor(TWIST_SCALE)
        w=env.q.new_tensor((1.,1.,YAW_LEVER))
        weighted=j*w[None,:,None]
        t=weighted.transpose(1,2)
        h=t@weighted+DAMPING**2*eye
        b=(t@(wanted*w)[:,:,None]).squeeze(-1)
    else:
        wanted=actions*env.c.joint_speed
        h=eye
        b=wanted
    a=torch.cat((g,-g),dim=1)
    target,converged,raw=qp(h,b,a,torch.cat((upper,-lower),dim=1))
    solved=valid&converged&raw.isfinite().all(-1)
    target=torch.where(solved[:,None],target,0.)
    full=(g@target[:,:,None]).squeeze(-1)
    sing=torch.linalg.svdvals(j*env.q.new_tensor((1.,1.,YAW_LEVER))[None,:,None])
    bounds_margin=torch.minimum(full-lower,upper-full)
    metrics=dict(requested=wanted,raw_joint=raw.nan_to_num(),planned=target,full_command=full,
                 predicted=(j@target[:,:,None]).squeeze(-1),condition=sing[:,0]/sing[:,-1].clamp_min(1e-9),
                 damping=torch.full_like(sing[:,0],DAMPING if workspace else 0.),
                 constraint_margin=bounds_margin,brake_margin=torch.minimum(full-brake_lo,brake_hi-full),
                 acceleration_margin=env.c.joint_acceleration*env.c.dt-(full-env.qd[:,:4]).abs(),
                 angle_margin=torch.minimum(env.q[:,:4]-env.velocity_angle_lower,env.velocity_angle_upper-env.q[:,:4]),
                 active_constraints=bounds_margin.abs()<2e-6,
                 solver_converged=solved,solver_infeasible=valid&~converged,
                 numerical_fault=~valid|~raw.isfinite().all(-1),
                 speed_saturated=(raw-target).abs().amax(-1)>1e-6,
                 limit_saturated=(bounds_margin.abs()<2e-6).any(-1))
    # The enclosing environment times GPU-host synchronization separately.
    metrics['solver_dispatch_s']=torch.full_like(sing[:,0],perf_counter()-started)
    return target,solved,metrics


class VelocityPlan:
    """Ramp to nonzero velocity, followed by a pre-certified brake to rest."""
    def __init__(self,first,brake):
        self.first,self.brake=first,brake
        self.duration=first.duration+brake.duration
        self.goal=brake.goal

    def at(self,time):
        return self.first.at(time) if time<=self.first.duration else self.brake.at(time-self.first.duration)


def ramp(position,velocity,acceleration,end_velocity,duration):
    goal=position+.5*duration*(velocity+end_velocity)+duration**2*acceleration/12
    plan=Quintic(position,velocity,acceleration,goal,duration)
    # Cubic-Hermite velocity integral, equivalent to a quintic with end acceleration zero.
    delta=(end_velocity-velocity)*duration
    plan.coeff[3]=delta-4*plan.coeff[2]/3
    plan.coeff[4]=-.5*delta+.5*plan.coeff[2]
    plan.coeff[5]=0.
    plan.goal=plan.coeff.sum(0)
    return plan


def update_reference(arm,velocity,solved):
    ref=arm.reference
    start=perf_counter()
    total=attempts=0
    accepted=None
    chosen=ref.velocity
    reasons=[]
    if solved:
        for blend,duration in ((1.,.20),(.65,.24),(.35,.30)):
            chosen=ref.velocity+blend*(velocity-ref.velocity)
            first=ramp(ref.q,ref.velocity,ref.acceleration,chosen,duration)
            pose,v,a=first.at(first.duration)
            brake_time=max(.22,1.7*np.max(np.abs(chosen))/arm.config.joint_acceleration)
            brake=ramp(pose,v,a,np.zeros(3),brake_time)
            attempts+=1
            valid,n=arm.certify(first)
            total+=n
            if not valid:
                reasons.append('ramp_certificate')
                continue
            valid,n=arm.certify(brake)
            total+=n
            if not valid:
                reasons.append('braking_certificate')
                continue
            accepted=VelocityPlan(first,brake)
            arm.plan=accepted
            arm.elapsed=0.
            arm.accepted_target=accepted.goal.copy()
            break
    else:
        reasons.append('solver_unavailable')
    arm.target=ref.q+velocity*arm.config.dt
    arm.goal_projection_scale=blend if accepted else 0.
    arm.goal_projection_scales=np.full(3,arm.goal_projection_scale)
    arm.bend_twist_projection_scale=arm.goal_projection_scale
    arm.requested_goal_feasible=bool(accepted and blend==1.)
    arm.projection_rejections=reasons
    arm.finish_replan(arm.target.copy(),arm.accepted_target,accepted is not None,attempts,total,start)
    arm._velocity_intent=velocity.copy()
    arm.audit.update(local_velocity=True,velocity_before_certificate=velocity.tolist(),
        velocity_after_certificate=chosen.tolist() if accepted else None,
        qp_fallback=not solved,reference_fallback=accepted is None,projection_rejections=reasons)


def encode_plan(plan):
    if plan is None:
        return None
    if isinstance(plan,VelocityPlan):
        return {'segments':[encode_plan(plan.first),encode_plan(plan.brake)]}
    return {'coeff':plan.coeff.copy(),'goal':plan.goal.copy(),'duration':plan.duration}


def decode_plan(state):
    if state is None:
        return None
    if 'segments' in state:
        return VelocityPlan(*(decode_plan(segment) for segment in state['segments']))
    plan=object.__new__(Quintic)
    plan.coeff=np.array(state['coeff'],float)
    plan.goal=np.array(state['goal'],float)
    plan.duration=float(state['duration'])
    return plan
