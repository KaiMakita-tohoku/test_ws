"""Phase-conditioned reward; transport physics and termination are inherited."""
import torch

from .transport import TransportEnv

FORMS=('legacy','R19-1','R19-2','R19-3','R19-4','range','carry_progress')
EXTRA=('pre_dense','grasp_dense','carry_dense','pbrs','safety_penalty')
UNSAFE=(2,3,5)


def first_safe_event(signal, paid, unsafe, active):
    return signal & ~paid & ~unsafe & active


def phase_next(phase, distance, grasp, success):
    near=(distance<=.15)|((phase==1)&(distance<.20))
    phase=torch.where(phase>=2,phase,near.long())
    phase=torch.where(grasp,2,phase)
    return torch.where(success,3,phase)


def scores(relative, opening, object_size, finger_length):
    x,y=relative.unbind(-1)
    radius_x,radius_y=(size/2 for size in object_size[:2])
    # The usable opening shrinks as the object approaches the sides of the aperture.
    # Nominal shape, estimated center and measured aperture only.
    width=(opening/2-radius_y).clamp_min(0)
    sx=max(radius_x,finger_length/3)
    sy=width.clamp_min(radius_y/4)
    longitudinal=(radius_x-x).clamp_min(0)+(x-(finger_length+radius_x)).clamp_min(0)
    lateral=(y.abs()-width).clamp_min(0)
    feasible_aperture=(opening>=2*radius_y)
    return torch.exp(-(longitudinal/sx)**2-(y/sy)**2-(lateral/sx)**2)*feasible_aperture


def potential_delta(previous, current, terminal, control_end, gamma):
    # Intermediate substeps telescope at unit discount. At the external
    # transition boundary apply gamma once. External truncation bootstraps.
    return torch.where(terminal,0.,torch.where(control_end,gamma,1.)*current)-previous


class PhaseEnv(TransportEnv):
    reward_names=(*TransportEnv.reward_names,*EXTRA)

    def __init__(self,*args,form='legacy',kappa=0.,**kwargs):
        if form not in FORMS:
            raise ValueError(form)
        self.form=form
        self.kappa=kappa
        super().__init__(*args,velocity_mode='qp_observed',**kwargs)
        from gymnasium.spaces import Box
        import numpy as np
        self.sensor_observation_dimension+=6
        self.observation_space=Box(-np.inf,np.inf,(self.sensor_observation_dimension,),np.float32)

    def _allocate(self):
        super()._allocate()
        self.task_phase=torch.zeros_like(self.reason,dtype=torch.long)
        self.ir_paid=torch.zeros_like(self.reason,dtype=torch.bool)
        self.grasp_paid=self.ir_paid.clone()
        self.previous_potential=torch.zeros_like(self.time)
        self.scored=self.time.new_zeros((self.n,len(FORMS),len(self.reward_names)))
        self.phase_time=self.time.new_zeros((self.n,4))
        self.phase_reward=self.time.new_zeros((self.n,4,len(FORMS)))

    def _reset_indices(self,indices,seeds=None):
        super()._reset_indices(indices,seeds)
        self.task_phase[indices]=0
        self.ir_paid[indices]=False
        self.grasp_paid[indices]=False
        self.previous_potential[indices]=self._rates()[0].sum(-1)[indices]

    def _rates(self):
        xy=self.relative_cache
        d=xy.norm(dim=-1)
        d_range=self._grasp_distance(xy)
        width=self.opening
        near=((.20-d)/.05).clamp(0,1)
        near=near.square()*(3-2*near)
        def approach(distance):
            return .5*torch.exp(-2*distance.square())+.5*torch.exp(-100*distance.square())
        grasp=scores(xy,width,self.c.object_size,self.c.finger_length)
        pre=(self.task_phase<2)
        carry=(self.task_phase==2)&self.flags['held']
        goal=(self.pose[:,:2]-self.goal).norm(dim=-1)
        rates=torch.stack((pre*(1-near)*approach(d),pre*near*grasp,carry*torch.exp(-2*goal.square())),-1)
        return rates,pre*(1-near)*approach(d_range)

    def observation(self,state=None):
        obs=super().observation(state)
        return torch.cat((obs,torch.nn.functional.one_hot(self.task_phase,4).float(),
                          self.ir_paid[:,None].float(),self.grasp_paid[:,None].float()),-1)

    def step_wait(self):
        self.scored.zero_()
        self.phase_time.zero_()
        self.phase_reward.zero_()
        return super().step_wait()

    def _compute_rewards(self,was_picked,valid_pickup,old_relative,relative,old_insertion,insertion,
                         old_heading,old_transport,transport_potential,transport_gap,remaining,h,new_reason,active):
        old=super()._compute_rewards(was_picked,valid_pickup,old_relative,relative,old_insertion,insertion,
            old_heading,old_transport,transport_potential,transport_gap,remaining,h,new_reason,active)
        f=self.flags
        ix={name:i for i,name in enumerate(TransportEnv.reward_names)}
        unsafe=(new_reason==2)|(new_reason==3)|(new_reason==5)
        first_ir=first_safe_event(f['ir_now'],self.ir_paid,unsafe,active)
        first_grasp=first_safe_event(f['grasp_now'],self.grasp_paid,unsafe,active)
        self.ir_paid|=first_ir
        self.grasp_paid|=first_grasp
        self.task_phase=torch.where(active,phase_next(self.task_phase,self.relative_cache.norm(dim=-1),
                                            first_grasp,new_reason==1),self.task_phase)
        rates,range_rate=self._rates()
        raw_phi=rates.sum(-1)
        pf=potential_delta(self.previous_potential,raw_phi,new_reason!=0,remaining-h<=1e-10,self.c.gamma)
        self.previous_potential=torch.where(active,raw_phi,self.previous_potential)
        all_rewards=[]
        for form in FORMS:
            base=old.clone()
            extra=old.new_zeros((self.n,len(EXTRA)))
            if form!='legacy':
                if form!='R19-3':
                    base[:,[ix[k] for k in ('base','ee','orientation','insertion','velocity','transport')]]=0
                base[:,ix['ir_first']]=first_ir*self.reward_cfg.ir_first
                base[:,ix['grasp']]=first_grasp*self.reward_cfg.grasp
                if form=='R19-4':
                    extra[:,3]=pf
                else:
                    extra[:,:3]=rates*h[:,None]*(~unsafe[:,None])
                    if form=='R19-2':
                        extra[:,0]-=.2*h*(self.task_phase<2)
                    if form=='R19-3':
                        extra[:,:3]*=.5
                    if form=='range':
                        extra[:,0]=range_rate*h*(~unsafe)
                    if form=='carry_progress':
                        extra[:,2]=0
                        base[:,ix['transport']]=old[:,ix['transport']]
            all_rewards.append(torch.cat((base,extra),-1))
        packet=torch.stack(all_rewards,dim=1)*active[:,None,None]
        self.scored+=packet
        one=torch.nn.functional.one_hot(self.task_phase,4)*active[:,None]
        self.phase_time+=one*h[:,None]
        self.phase_reward+=one[:,:,None]*packet.sum(-1)[:,None,:]
        result=packet[:,FORMS.index(self.form)].clone()
        result[:,-1]=-self.kappa*unsafe*active
        return result

    def _augment_info(self,index,info,done):
        super()._augment_info(index,info,done)
        info.update(task_phase=int(self.task_phase[index]),phase_seconds=self.phase_time[index].cpu().tolist(),
            phase_rewards=self.phase_reward[index].cpu().tolist(),
            v19_scores=self.scored[index].cpu().tolist(),ir_paid=bool(self.ir_paid[index]),
            grasp_paid=bool(self.grasp_paid[index]))
