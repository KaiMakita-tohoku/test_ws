"""Fixed-height batched arm with discrete position, velocity and acceleration constraints."""
import torch
import math


class BatchedConstrainedArm:
    def __init__(self, kin, initial, speed, accel, step_dt=.02, command_solver=None):
        self.kin,self.speed,self.accel=kin,speed,accel
        self.command_solver=command_solver
        self.q=initial.clone()
        self.full=kin.constrained_angles(initial)[0]
        self.velocity=torch.zeros_like(self.full)
        self.acceleration=torch.zeros_like(self.full)
        self.indices=(0,1,3)
        self.stop_ticks=math.ceil(2*speed/(accel*step_dt))+1
        self.brake_ticks=torch.arange(1,self.stop_ticks+1,device=initial.device,dtype=initial.dtype)
        self.brake_origin=initial.clone()
        self.brake_velocity=torch.zeros_like(initial)
        self.brake_length=initial.new_ones((len(initial),))
        self.brake_dt=initial.new_full((len(initial),),step_dt)
        self.brake_age=torch.zeros_like(self.brake_dt)
        self.brake_ready=torch.zeros_like(self.brake_dt,dtype=torch.bool)
        self.fractions=initial.new_tensor((1.,.875,.75,.625,.5,.375,.25,.125,0.))

    def reset(self, mask, initial):
        full,_=self.kin.constrained_angles(initial)
        self.q=torch.where(mask[:,None],initial,self.q)
        self.full=torch.where(mask[:,None],full,self.full)
        self.velocity=torch.where(mask[:,None],0.,self.velocity)
        self.acceleration=torch.where(mask[:,None],0.,self.acceleration)
        self.brake_ready &= ~mask

    def forward_kinematics(self):
        return self.kin(self.full)

    def target(self, command):
        transform,_,_=self.forward_kinematics()
        yaw=torch.atan2(transform[:,1,0],transform[:,0,0])
        if self.command_solver is None:
            raise ValueError('A task-space command solver must be supplied to target()')
        joint=self.command_solver(self.kin,self.q,yaw,command)[:,2:]
        return self.kin.u_lower+(joint+1.)*(self.kin.u_upper-self.kin.u_lower)/2.

    def step(self, target, dt, active):
        # Semi-implicit Euler. A conservative discrete stopping-distance margin
        # includes the movement during the first braking tick.
        h=dt.clamp_min(1e-12)[:,None]
        v=self.velocity[:,self.indices]
        lower=torch.maximum((self.kin.u_lower-self.q)/h,v-self.accel*h).clamp_min(-self.speed)
        upper=torch.minimum((self.kin.u_upper-self.q)/h,v+self.accel*h).clamp_max(self.speed)
        def stopping_speed(gap):
            a_dt=self.accel*h
            return 2*self.accel*gap.clamp_min(0)/(torch.sqrt(a_dt.square()+2*self.accel*gap.clamp_min(0))+a_dt)
        lower=torch.maximum(lower,-stopping_speed(self.q-self.kin.u_lower))
        upper=torch.minimum(upper,stopping_speed(self.kin.u_upper-self.q))
        requested=(target-self.q)/h
        bounded=requested.clamp(min=lower,max=upper)
        brake=torch.zeros_like(v).clamp(min=lower,max=upper)
        candidates=brake[:,None]+self.fractions[None,:,None]*(bounded-brake)[:,None]
        positions=self.q[:,None]+h[:,None]*candidates
        full,valid=self.kin.constrained_angles(positions)
        rates=(full-self.full[:,None])/h[:,None]
        acceleration=(rates-self.velocity[:,None])/h[:,None]
        valid &= (rates.abs()<=self.speed+1e-9).all(-1)
        valid &= (acceleration.abs()<=self.accel+1e-8).all(-1)
        valid &= (lower<=upper).all(-1)[:,None]
        # Every newly accepted velocity must admit a discrete braking tail on
        # the same fixed-height manifold. Reserve the tail for later use.
        length=(2*rates.abs().amax(-1)/(self.accel*h)).ceil().clamp(1,self.stop_ticks)
        t=self.brake_ticks[None,None]
        age=t.minimum(length[...,None])
        progress=age-age*(age+1)/(2*length[...,None])
        tail_q=positions[:,:,None]+(h[:,:,None]*progress)[...,None]*candidates[:,:,None]
        tail_full,tail_valid=self.kin.constrained_angles(tail_q)
        sequence=torch.cat((self.full[:,None,None].expand(-1,len(self.fractions),-1,-1),
                            full[:,:,None],tail_full),dim=2)
        sequence_v=sequence.diff(dim=2)/h[:,:,None,None]
        sequence_a=sequence_v.diff(dim=2)/h[:,:,None,None]
        valid &= tail_valid.all(-1)
        valid &= (sequence_v.abs()<=self.speed+1e-9).all(dim=(-1,-2))
        valid &= (sequence_a.abs()<=self.accel+1e-8).all(dim=(-1,-2))
        chosen=valid.long().argmax(-1)
        ids=torch.arange(len(v),device=v.device)
        accepted=active&valid.any(-1)
        age_next=(self.brake_age+1).minimum(self.brake_length)
        progress_next=age_next-age_next*(age_next+1)/(2*self.brake_length)
        prior_q=self.brake_origin+(self.brake_dt*progress_next)[:,None]*self.brake_velocity
        prior_full,prior_valid=self.kin.constrained_angles(prior_q)
        prior_rates=(prior_full-self.full)/h
        prior_accel=(prior_rates-self.velocity)/h
        use_brake=active&~accepted&self.brake_ready&prior_valid
        use_brake &= (prior_rates.abs()<=self.speed+1e-9).all(-1)
        use_brake &= (prior_accel.abs()<=self.accel+1e-8).all(-1)
        # Verify this tick again in case a shortened terminal tick changes dt.
        for name,value,continuation in (('q',positions,prior_q),('full',full,prior_full),
                ('velocity',rates,prior_rates),('acceleration',acceleration,prior_accel)):
            old=getattr(self,name)
            setattr(self,name,torch.where(accepted[:,None],value[ids,chosen],
                                          torch.where(use_brake[:,None],continuation,old)))
        self.brake_origin=torch.where(accepted[:,None],positions[ids,chosen],self.brake_origin)
        self.brake_velocity=torch.where(accepted[:,None],candidates[ids,chosen],self.brake_velocity)
        self.brake_length=torch.where(accepted,length[ids,chosen],self.brake_length)
        self.brake_dt=torch.where(accepted,dt,self.brake_dt)
        self.brake_age=torch.where(accepted,0.,torch.where(use_brake,age_next,self.brake_age))
        self.brake_ready |= accepted
        projected=(accepted&(((bounded-requested).abs()>1e-9).any(-1)|(chosen!=0)))|use_brake
        self.used_saved_brake=use_brake
        return active&~(accepted|use_brake),projected
