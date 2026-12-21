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
        # Independent joints are ordered shoulder swivel, shoulder bend, wrist.
        # Basic tensor slices create no CPU index tensors during capture.
        self.lanes=torch.arange(len(initial),device=initial.device)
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

    def independent_velocity(self):
        return torch.cat((self.velocity[:,:2],self.velocity[:,3:4]),dim=1)

    def forward_kinematics(self):
        return self.kin(self.full,frames_needed=False)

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
        v=self.independent_velocity()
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
        if getattr(self,'legacy_brake_rounding',False):
            ratio=2*rates.abs().amax(-1)/(self.accel*h)
            length=ratio.ceil().clamp(1,self.stop_ticks)
        else:
            ratio,length=braking_tick_count(rates,h,self.accel,self.stop_ticks)
        if getattr(self,'trace_arm',False):
            self.arm_trace=dict(h=h,q=self.q,full_before=self.full,v=v,
                velocity_before=self.velocity,target=target,lower=lower,upper=upper,
                stopping_lower=stopping_speed(self.q-self.kin.u_lower),
                stopping_upper=stopping_speed(self.kin.u_upper-self.q),
                requested=requested,bounded=bounded,candidates=candidates,
                positions=positions,full=full,rates=rates,accelerations=acceleration,
                position_slack=torch.minimum(full-self.kin.lower,self.kin.upper-full),
                velocity_slack=self.speed-rates.abs(),acceleration_slack=self.accel-acceleration.abs(),
                ratio=ratio,length=length,prevalid=valid.clone(),
                brake_velocity_before=self.brake_velocity,brake_age_before=self.brake_age,
                brake_length_before=self.brake_length,brake_origin_before=self.brake_origin,
                brake_dt_before=self.brake_dt)
        t=self.brake_ticks[None,None]
        age=t.minimum(length[...,None])
        progress=age-age*(age+1)/(2*length[...,None])
        tail_q=positions[:,:,None]+(h[:,:,None]*progress)[...,None]*candidates[:,:,None]
        tail_full,tail_valid=self.kin.constrained_angles(tail_q)
        if getattr(self,'dedicated_certificate',False):
            valid &= certify_braking(self.full,full,tail_full,tail_valid,h,self.speed,self.accel,prevalid=valid)
        else:
            sequence=torch.cat((self.full[:,None,None].expand(-1,len(self.fractions),-1,-1),
                                full[:,:,None],tail_full),dim=2)
            sequence_v=sequence.diff(dim=2)/h[:,:,None,None]
            sequence_a=sequence_v.diff(dim=2)/h[:,:,None,None]
            valid &= tail_valid.all(-1)
            valid &= (sequence_v.abs()<=self.speed+1e-9).all(dim=(-1,-2))
            valid &= (sequence_a.abs()<=self.accel+1e-8).all(dim=(-1,-2))
        chosen=valid.long().argmax(-1)
        ids=self.lanes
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
        if getattr(self,'trace_arm',False):
            trace_sequence=torch.cat((self.full[:,None,None].expand(-1,len(self.fractions),-1,-1),
                                      full[:,:,None],tail_full),dim=2)
            trace_rates=trace_sequence.diff(dim=2)/h[:,:,None,None]
            self.arm_trace.update(tail_q=tail_q,tail_full=tail_full,tail_valid=tail_valid,
                tail_velocity_slack=self.speed-trace_rates.abs(),
                tail_acceleration_slack=self.accel-(trace_rates.diff(dim=2)/h[:,:,None,None]).abs(),
                valid=valid,chosen=chosen,accepted=accepted,fallback=use_brake,
                infeasible=active&~(accepted|use_brake),prior_rates=prior_rates,
                prior_acceleration=prior_accel,age_next=age_next)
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
        if getattr(self,'trace_arm',False):
            self.arm_trace.update(brake_velocity_after=self.brake_velocity,brake_age_after=self.brake_age,
                                  brake_length_after=self.brake_length,q_after=self.q)
        return active&~(accepted|use_brake),projected

"""Planar swept object against the reference finger and cavity geometry."""
import torch


def rectangle(centre,yaw,size):
    x,y=size.unbind(-1)
    local=torch.stack((-x,-y,x,-y,x,y,-x,y)).reshape(4,2)/2
    return rotate(yaw[...,None],local)+centre[...,None,:]


def boxes(low,high):
    lx,ly=low.unbind(-1)
    hx,hy=(low+(high-low)).unbind(-1)
    return torch.stack((lx,ly,hx,ly,hx,hy,lx,hy),-1).reshape(*low.shape[:-1],4,2)


class FingerSweep:
    def __init__(self,template,c,ticks=32):
        self.ticks=ticks
        pairs=torch.triu_indices(8,8,1,device=template.device)
        self.first,self.second=pairs.unbind()
        self.tick_groups=tuple(torch.arange(begin,min(ticks+1,begin+8),device=template.device)
                               for begin in range(1,ticks+1,8))
        self.size=template.new_tensor(c.object_size[:2])
        self.radius=float((c.object_size[0]**2+c.object_size[1]**2)**.5/2)
        self.tip=c.finger_length/2
        self.thick=c.finger_thickness
        self.resolution=c.sweep_resolution

    def audit(self,old,old_yaw,new,new_yaw,opening,entry,departing,active):
        dy=(new_yaw-old_yaw+torch.pi).remainder(2*torch.pi)-torch.pi
        delta=new-old
        count=((delta.norm(dim=-1)+self.radius*dy.abs())/self.resolution).ceil().clamp_min(1)
        alpha=(-(old*delta).sum(-1)/delta.square().sum(-1).clamp_min(1e-30)).clamp(0,1)
        distance=(old+alpha[:,None]*delta).norm(dim=-1)
        half=opening/2
        near=distance<=torch.hypot(half+self.thick,half.new_full(half.shape,self.tip+self.thick))+self.radius
        overflow=active&near&(count>self.ticks)
        failed=torch.zeros_like(active)
        tip=half.new_full(half.shape,self.tip)
        thick=self.thick
        low=torch.stack((torch.stack((-tip,half),-1),torch.stack((-tip,-half-thick),-1),
                         torch.stack((-tip-thick,-half-thick),-1)),-2)
        high=torch.stack((torch.stack((tip,half+thick),-1),torch.stack((tip,-half),-1),
                          torch.stack((-tip,half+thick),-1)),-2)
        cavity_half=half.clamp_min(1e-9)
        gap=boxes(torch.stack((-tip,-cavity_half),-1),torch.stack((tip,cavity_half),-1))
        obstacles=boxes(low,high)
        sag=self.radius*(1-(dy.abs()/(2*count)).cos())
        padded_low=low-sag[:,None,None]+1e-9
        padded_high=high+sag[:,None,None]-1e-9
        # Hull SAT. Axes of every point pair include every hull edge normal.
        # Extra axes preserve correctness because the projection uses all points.
        def swept(hull, axes, box_low, box_high):
            if getattr(self,'dedicated_sat',False):
                return swept_sat(hull,axes,box_low,box_high,active&near&~overflow)
            p=hull@axes.mT
            a=box_low@axes.clamp_min(0).mT+box_high@axes.clamp_max(0).mT
            b=box_high@axes.clamp_min(0).mT+box_low@axes.clamp_max(0).mT
            return ~((p.amax(-2).unsqueeze(-2)<a-1e-12)|(b<p.amin(-2).unsqueeze(-2)-1e-12)).any(-1)

        for ticks in self.tick_groups:
            fraction=(ticks/count[:,None]).clamp_max(1.)
            previous=((ticks-1)/count[:,None]).clamp_max(1.)
            last=rectangle(old[:,None]+delta[:,None]*previous[...,None],
                           old_yaw[:,None]+dy[:,None]*previous,self.size)
            current=rectangle(old[:,None]+delta[:,None]*fraction[...,None],
                              old_yaw[:,None]+dy[:,None]*fraction,self.size)
            inside=polygons_overlap(current,gap[:,None])
            front=(last[...,0].amin(-1)>tip[:,None]-1e-9)&(current[...,0].amin(-1)<=tip[:,None])
            front&=(new[:,None,0]<old[:,None,0]-1e-10)
            front&=(current[...,1].amin(-1)>=-half[:,None]-1e-9)&(current[...,1].amax(-1)<=half[:,None]+1e-9)
            hull=torch.cat((last,current),dim=-2)
            edge=hull.index_select(-2,self.second)-hull.index_select(-2,self.first)
            axes=torch.stack((-edge[...,1],edge[...,0]),-1)
            basis=torch.eye(2,device=axes.device,dtype=axes.dtype).expand(*axes.shape[:2],2,2)
            axes=torch.cat((axes,basis),dim=-2)
            reentry=inside|swept(hull,axes,gap.amin(-2)[:,None,None],gap.amax(-2)[:,None,None]).squeeze(-1)
            crossing=swept(hull,axes,padded_low[:,None],padded_high[:,None]).any(-1)
            touching=polygons_overlap(current[:,:,None],obstacles[:,None]).any(-1)
            for j in range(len(ticks)):
                live=active&near&~overflow&~failed&(ticks[j]<=count)
                invalid=live&~entry&departing&~front[:,j]&reentry[:,j]
                departing_update=live&~entry&departing&~front[:,j]&~reentry[:,j]
                working=live&~entry&(~departing|front[:,j])
                hit=working&crossing[:,j]
                failed|=invalid|hit
                leaving=live&entry&~inside[:,j]
                departing=(departing&~(working|departing_update&~touching[:,j]))|leaving
                entry=(entry&~leaving)|(working&front[:,j]&~hit)
        departing=departing&(~active|near)
        entry=entry&(~active|near)
        return entry,departing,failed,overflow

"""Device-resident planar C-I/C-IR environment."""
import math
import torch
import numpy as np
from gymnasium import spaces


class BatchedMobileManipEnv:
    # Order mirrors the termination priority in the original environment.
    REASONS=('running','body_collision','finger_penetration','out_of_bounds',
             'hold_lost','success','timeout','arm_infeasible','sweep_overflow','reset_infeasible')

    def __init__(self,n,device,config,kin,geometry,mode,seed=42):
        if mode not in ('C_IR_AUTO_FORWARD','C_IR_AUTO_FORWARD_V2','C_IR_AUTO_FORWARD_V3',
                        'C_IR_AUTO_FORWARD_V4'):
            raise ValueError(mode)
        self.num_envs,self.device,self.c,self.mode=n,torch.device(device),config,mode
        self.retreat=RetreatConfig()
        self.action_space=spaces.Box(-1.,1.,(4,),np.float32)
        self.observation_space=spaces.Box(-np.inf,np.inf,(16,),np.float32)
        z=torch.zeros(n,dtype=torch.float64,device=device)
        t=self.tensor
        pose=z[:,None].expand(-1,3).clone()
        self.initial_q=t(config.initial_arm)
        self.initial_pose=t(config.start)
        self.pose_jitter=t(config.start_jitter)
        self.arm_jitter=t(config.arm_jitter)
        self.initial_object=t((*config.object_xy,config.object_yaw))
        self.drive=ForwardDrive(pose,t(geometry['footprints']),t(geometry['tables']),
            axle_offset=t(geometry['axle_offset']),heading_offset=geometry['heading_offset'],
            track=geometry['track'],wheel_signs=t(geometry['wheel_signs']),
            wheel_radius=geometry['wheel_radius'],
            config=DriveConfig(**{k:getattr(config,k) for k in DriveConfig.__annotations__}))
        self.arm=BatchedConstrainedArm(kin,self.initial_q.expand(n,-1),config.joint_speed,config.joint_acceleration,config.arm_dt,relative_position_command)
        self.sweep=FingerSweep(z,config)
        self.generator=torch.Generator(device=device).manual_seed(seed)
        self.opening=z.clone()
        self.object_pose=pose.clone()
        self.attached_pose=pose.clone()
        self.grasp_base=pose.clone()
        self.pick_speed=z.clone()
        self.pick_omega=z.clone()
        self.pick_time=z.clone()
        self.phi=z.clone()
        self.episode_return=z.clone()
        self.elapsed_stop=z.clone()
        self.episode_steps=z.long()
        self.episode_components=z[:,None].expand(-1,6).clone()
        self.reason=z.long()
        self.invalid_total=z.long()
        self.projection_total=z.long()
        self.entry=z.bool()
        self.departing=z.bool()
        self.grasped=z.bool()
        self.normal_grasp=z.bool()
        self.automatic_closure_count=z.long()
        self.auto_v2=mode.endswith(('_V2','_V3','_V4'))
        self.auto_v3=mode.endswith(('_V3','_V4'))
        self.auto_v4=mode.endswith('_V4')
        self.step_distance_weight=float(globals().get('STEP_DISTANCE_WEIGHT',.03)) if self.auto_v4 else 0.
        if not 0<=self.step_distance_weight<=1:
            raise ValueError('STEP_DISTANCE_WEIGHT must be in [0, 1]')
        self.approach_phi=z.clone()  # v3: Phi=-|gripper-object distance| of the last step
        self.closing_prev=z.bool()
        self.ir_broken=z.bool()
        self.ir_beam_from_tip=float(globals().get('IR_BEAM_FROM_TIP',.045))
        if not 0<self.ir_beam_from_tip<=config.finger_length:
            raise ValueError(f'IR_BEAM_FROM_TIP must be in (0, {config.finger_length}]')
        self.phase=z.bool()
        self.arm.kin.register_buffer("dls_eye",torch.eye(3,device=self.device,dtype=torch.float64))
        self.reset_sensor=boxes(t((-config.detector_length/2,-config.opening/2)),
                                t((config.detector_length/2,config.opening/2)))
        self.reset()

    def tensor(self,x):
        return torch.as_tensor(x,device=self.device,dtype=torch.float64)

    def reset(self,mask=None, *, seed=None):
        if seed is not None:
            self.generator.manual_seed(seed)
        if mask is None:
            mask=torch.ones_like(self.phase)
        c=self.c
        # All lanes use the same fixed proposal count. Select the first valid
        # proposal without transferring masks to the host.
        noise=getattr(self,'rollout_reset_noise',None)
        if noise is None or seed is not None:
            noise=torch.rand((self.num_envs,32,6),generator=self.generator,
                             device=self.device,dtype=torch.float64)*2-1
        selected_pose,selected_q,valid=self.reset_candidates(noise)
        self.drive.reset(selected_pose,mask)
        self.arm.reset(mask,selected_q)
        self.object_pose=torch.where(mask[:,None],self.initial_object,self.object_pose)
        for name in ('attached_pose','grasp_base','episode_components','pick_speed','pick_omega',
                     'pick_time','phi','episode_return','elapsed_stop','episode_steps','entry',
                     'departing','grasped','normal_grasp','phase','automatic_closure_count',
                     'closing_prev','ir_broken'):
            value=getattr(self,name)
            setattr(self,name,torch.where(mask.reshape(-1,*([1]*(value.ndim-1))),torch.zeros_like(value),value))
        self.opening=torch.where(mask,c.opening,self.opening)
        self.reason=torch.where(mask,torch.where(valid.any(-1),0,9),self.reason)
        if self.auto_v3:
            _,_,_,start=self.kinematics()
            self.approach_phi=torch.where(mask,-start.norm(dim=-1),self.approach_phi)
        return self.observe()

    def reset_candidates(self,noise):
        pose=self.initial_pose+self.pose_jitter*noise[...,:3]
        independent=self.initial_q+self.arm_jitter*noise[...,3:]
        q,valid=self.arm.kin.constrained_angles(independent)
        tf,tool,_=self.arm.kin(q.nan_to_num(),frames_needed=False)
        yaw=pose[...,2]+torch.atan2(tf[...,1,0],tf[...,0,0])
        ee=pose[...,:2]+rotate(pose[...,2],tool[...,:2])
        box=rectangle(rotate(-yaw,self.initial_object[:2]-ee),self.initial_object[2]-yaw,self.sweep.size)
        sensor=self.reset_sensor
        parts=rotate(pose[...,None,None,2],self.drive.footprints)+pose[...,None,None,:2]
        collision=polygons_overlap(parts.unsqueeze(-3),self.drive.tables).any(dim=(-1,-2))
        valid &= ~collision&~polygons_overlap(box,sensor)
        choice=valid.long().argmax(-1)
        ids=self.arm.lanes
        selected_pose=torch.where(valid.any(-1)[:,None],pose[ids,choice],self.initial_pose)
        selected_q=torch.where(valid.any(-1)[:,None],independent[ids,choice],self.initial_q)
        return selected_pose,selected_q,valid

    def kinematics(self):
        tf,tool,_=self.arm.forward_kinematics()
        base=self.drive.pose
        ee=base[:,:2]+rotate(base[:,2],tool[:,:2])
        yaw=base[:,2]+torch.atan2(tf[:,1,0],tf[:,0,0])
        rel=rotate(-yaw,self.object_pose[:,:2]-ee)
        return tool,ee,yaw,rel

    def observe(self):
        tool,_,_,rel=self.kinematics()
        pose=self.drive.pose
        body=rotate(-pose[:,2],self.object_pose[:,:2]-pose[:,:2])
        obs=(tool[:,:2],rel,body,self.arm.q,self.arm.independent_velocity(),
             self.opening[:,None]/self.c.opening)
        if self.mode.startswith('C_IR_AUTO_FORWARD'):
            anchor=rotate(-pose[:,2],self.grasp_base[:,:2]-pose[:,:2])
            obs+= (self.phase[:,None].to(anchor.dtype),torch.where(self.phase[:,None],anchor,0.))
        return torch.cat(obs,-1).float()

    def clearance(self):
        pose=self.drive.pose
        parts=rotate(pose[:,None,None,2],self.drive.footprints)+pose[:,None,None,:2]
        return clearance_to_table(parts,self.drive.tables[0])

    def step(self,action,*,record_fault=False):
        c=self.c
        action=action.to(dtype=self.opening.dtype).clamp(-1.,1.)
        was_phase=self.phase.clone()
        closure_starts=torch.zeros_like(self.automatic_closure_count)
        current=self.reason
        target=self.arm.target(action)
        speed,total=self.drive.begin_control(action)
        min_speed=torch.full_like(self.drive.time, float('inf'))
        negative_speed_substeps=torch.zeros_like(self.episode_steps)
        arm_counts=torch.zeros(4,device=self.device,dtype=torch.int64)
        arm_errors=self.opening.new_zeros(3)
        _,ee,old_yaw,_=self.kinematics()
        if getattr(self,'trace_arm',False):
            self.arm_substeps=[]
        for k in range(math.ceil(c.dt/c.arm_dt)):
            h=(total-k*c.arm_dt).clamp(0.,c.arm_dt)
            alive=(current==0)&(h>1e-10)
            old=rotate(-old_yaw,self.object_pose[:,:2]-ee)
            old_relative_yaw=self.object_pose[:,2]-old_yaw
            bad,projected=self.arm.step(target,h,alive)
            if getattr(self,'trace_arm',False):
                self.arm_substeps.append(self.arm.arm_trace)
            arm_counts+=torch.stack((alive.sum(),projected.sum(),self.arm.used_saved_brake.sum(),bad.sum()))
            arm_errors=torch.maximum(arm_errors,torch.stack((
                torch.maximum(self.arm.kin.lower-self.arm.full,self.arm.full-self.arm.kin.upper).clamp_min(0).amax(),
                (self.arm.velocity.abs()-self.arm.speed).clamp_min(0).amax(),
                (self.arm.acceleration.abs()-self.arm.accel).clamp_min(0).amax(),
            )))
            move=alive&~bad
            parts,outside,timeout=self.drive.substep(speed,h,move)
            actual=self.drive.velocity[:,0]
            min_speed=torch.where(move,torch.minimum(min_speed,actual),min_speed)
            negative_speed_substeps+=(move&(actual<0)).long()
            hit=parts.any(-1)
            self.invalid_total+=bad.long()
            self.projection_total+=projected.long()
            self.elapsed_stop+=h*(move&(speed[:,0].abs()<.05))
            _,ee,yaw,relative=self.kinematics()
            old_yaw=yaw
            relative_yaw=self.object_pose[:,2]-yaw
            can_pinch=move&~hit&~self.phase
            was_entered=self.entry
            self.entry,self.departing,penetration,overflow=self.sweep.audit(old,old_relative_yaw,
                relative,relative_yaw,self.opening,self.entry,self.departing,can_pinch)
            outline=rectangle(relative,relative_yaw,self.sweep.size)
            width=2*outline[...,1].abs().amax(-1)
            fits=(outline[...,0].amin(-1)>=-self.sweep.tip)&(outline[...,0].amax(-1)<=self.sweep.tip)
            valid=self.entry&fits&(width<=c.opening)
            if self.auto_v2:
                # IR break-beam across the gap, ir_beam_from_tip behind the fingertips: the
                # fingers close while the object cuts it and reopen if it clears before capture.
                beam_x=self.sweep.tip-self.ir_beam_from_tip
                half=self.opening/2
                beam=boxes(torch.stack((torch.full_like(half,beam_x-1e-9),-half),-1),
                           torch.stack((torch.full_like(half,beam_x+1e-9),half),-1))
                self.ir_broken=torch.where(can_pinch,polygons_overlap(outline,beam)&(self.opening>0),self.ir_broken)
                closing=self.ir_broken
                started=can_pinch&~penetration&~overflow&~outside&closing&~self.closing_prev
                self.closing_prev=torch.where(can_pinch&~penetration&~overflow,closing,self.closing_prev)
                # While the object lies between the fingers they stop at its width.
                span=(outline[...,0].amax(-1)>=-self.sweep.tip)&(outline[...,0].amin(-1)<=self.sweep.tip)
                floor=torch.where(valid|span,width,0.)
            else:
                # Start only after the shared swept front-entry audit accepts entry.
                # Leaving the cavity reopens the fingers at the existing rate.
                closing=self.entry
                started=can_pinch&~penetration&~overflow&~outside&closing&~was_entered
                floor=torch.where(valid,width,0.)
            closure_starts+=started.long()
            delta=c.opening*h/c.close_seconds
            updated=torch.where(closing,torch.minimum(self.opening,torch.maximum(
                floor,self.opening-delta)),(self.opening+delta).clamp_max(c.opening))
            self.opening=torch.where(can_pinch&~penetration&~overflow,updated,self.opening)
            new=can_pinch&~penetration&~overflow&~outside&closing&valid&(self.opening<=width+1e-8)
            self.phase|=new
            self.grasped|=new
            self.pick_speed=torch.where(new,speed[:,0],self.pick_speed)
            self.pick_omega=torch.where(new,speed[:,1],self.pick_omega)
            self.pick_time=torch.where(new,self.drive.time,self.pick_time)
            self.grasp_base=torch.where(new[:,None],self.drive.pose,self.grasp_base)
            self.attached_pose=torch.where(new[:,None],torch.cat((relative,relative_yaw[:,None]),-1),self.attached_pose)
            carry=move&self.grasped
            obj_xy=ee+rotate(yaw,self.attached_pose[:,:2])
            obj_yaw=(yaw+self.attached_pose[:,2]+torch.pi).remainder(2*torch.pi)-torch.pi
            self.object_pose=torch.where(carry[:,None],torch.cat((obj_xy,obj_yaw[:,None]),-1),self.object_pose)
            if self.mode.startswith('C_IR_AUTO_FORWARD'):
                disp=(self.drive.pose[:,:2]-self.grasp_base[:,:2]).norm(dim=-1)
                clear=self.clearance()
                success=self.grasped&(disp>=self.retreat.distance)&(clear>=self.retreat.clearance)
            else:
                # Original C checks grasp at the control boundary. Keep the
                # remaining substeps active to capture a subsequent collision.
                success=torch.zeros_like(new)
            reason=torch.where(timeout,6,0)
            for flag,code in ((success,5),(outside,3),(penetration,2),
                              (hit,1),(overflow,8),(bad,7)):
                reason=torch.where(flag,code,reason)
            current=torch.where(alive,reason,current)
        if self.mode=='C_I':
            current=torch.where(self.grasped&((current==0)|(current==6)),5,current)
        self.automatic_closure_count+=closure_starts
        term=(current!=0)&(current!=6)
        trunc=current==6
        unsafe=(current>=1)&(current<=3)
        _,_,_,relative=self.kinematics()
        distance=torch.where(was_phase,0.,-relative.norm(dim=-1))
        if self.auto_v3:
            # Potential difference: the episode sum is Phi(end)-Phi(reset); stopping pays 0.
            phi=-relative.norm(dim=-1)
            distance=torch.where(was_phase,0.,phi-self.approach_phi)
            if self.auto_v4:
                # Small per-step pressure toward the object; phi=-distance.
                distance=distance+torch.where(was_phase,0.,self.step_distance_weight*phi)
            self.approach_phi=phi
        control=-.01*action.square().sum(-1)
        grasp=10.*(self.phase&~was_phase&(~unsafe if self.mode.startswith('C_IR_AUTO_FORWARD') else torch.ones_like(unsafe)))
        penalty=-10.*unsafe
        displacement=(self.drive.pose[:,:2]-self.grasp_base[:,:2]).norm(dim=-1)
        clearance=self.clearance()
        progress=potential(displacement,clearance,self.retreat)
        next_phi=torch.where(term,0.,progress)
        shaping=5.*torch.where(self.phase,.99*next_phi-self.phi,0.) if self.mode.startswith('C_IR_AUTO_FORWARD') else torch.zeros_like(distance)
        self.phi=torch.where(self.phase,next_phi,0.)
        bonus=10.*(current==5) if self.mode.startswith('C_IR_AUTO_FORWARD') else torch.zeros_like(distance)
        components=torch.stack((distance,control,grasp,penalty,shaping,bonus),-1)
        reward=components.sum(-1)
        self.episode_return+=reward
        self.episode_components+=components
        self.episode_steps+=1
        grasp_flag=self.phase&~was_phase
        new_normal=grasp_flag&~unsafe&(current!=7)&(current!=8)&(current!=9)
        self.normal_grasp |= new_normal
        self.reason=current
        final=self.observe()
        done=term|trunc
        extras=dict(reason=current,episode_return=self.episode_return,episode_steps=self.episode_steps,
            components=self.episode_components,grasped=self.normal_grasp,phase=self.phase,pick_speed=self.pick_speed,
            pick_omega=self.pick_omega,pick_time=self.pick_time,displacement=displacement,
            clearance=clearance,stopped_seconds=self.elapsed_stop,time=self.drive.time,
            base=self.drive.pose,ee=ee,joints=self.arm.full,
            object_pose=self.object_pose,opening=self.opening,velocity=self.drive.velocity,
            held=self.grasped,grasp_base=self.grasp_base,arm_counts=arm_counts,arm_errors=arm_errors,
            min_speed=torch.where(min_speed.isfinite(),min_speed,self.drive.velocity[:,0]),
            negative_speed_substeps=negative_speed_substeps,new_normal_grasp=new_normal,grasp_with_unsafe=grasp_flag&unsafe,
            collision_after_grasp=(current==1)&was_phase,
            automatic_closure_starts=closure_starts,automatic_closure_count=self.automatic_closure_count)
        if record_fault:
            extras['before_reset']=capture(self)
        obs=self.reset(done)
        extras['reset_failed']=done&(self.reason==9)
        return obs,reward.float(),term,trunc,final,extras

"""Fixed-shape execution for the forward-only task."""

class ForwardDrive(BatchedDrive):
    def begin_control(self, action):
        # Transform a temporary drive command. The PPO sample and reward input
        # retain the original four normalized components.
        linear = (action[:, :1].clamp(-1., 1.) + 1.) * .5
        return super().begin_control(torch.cat((linear, action[:, 1:]), dim=-1))


def state_slots(env):
    return [(obj, key) for obj, names in ((env, ENV_FIELDS), (env.drive, DRIVE_FIELDS),
            (env.arm, ARM_FIELDS)) for key in names]


def clone_tree(value):
    if isinstance(value, torch.Tensor):
        return value.clone()
    if isinstance(value, dict):
        return {key: clone_tree(item) for key, item in value.items()}
    return tuple(clone_tree(item) for item in value)


class GraphPhysics:
    """Replay a single environment step with stable recurrent state slots."""
    def __init__(self, env, step):
        self.env, self.step = env, step
        self.graph = None

    @torch.no_grad()
    def __call__(self, action, *, record_fault=False):
        env = self.env
        if not record_fault:
            return self.step(action, record_fault=False)
        if self.graph is None:
            slots = state_slots(env)
            self.slots=slots
            original = [getattr(obj, key) for obj, key in slots]
            self.inputs = [x.clone() for x in original]
            self.action = action.clone()
            self.reset_noise=torch.zeros((env.num_envs,32,6),device=env.device,dtype=torch.float64)
            old_reset_noise=getattr(env,'rollout_reset_noise',None)
            env.rollout_reset_noise=self.reset_noise
            stream = torch.cuda.Stream(device=env.device)
            caller = torch.cuda.current_stream(env.device)
            stream.wait_stream(caller)
            try:
                with torch.cuda.stream(stream):
                    for (obj, key), tensor in zip(slots, original):
                        setattr(obj, key, tensor.clone())
                    self.step(self.action, record_fault=True)
                caller.wait_stream(stream)
                caller.synchronize()
                graph = torch.cuda.CUDAGraph()
                for (obj, key), value in zip(slots, self.inputs):
                    setattr(obj, key, value)
                capture_started=perf_counter()
                with torch.cuda.graph(graph, stream=stream):
                    self.outputs = clone_tree(self.step(self.action, record_fault=True))
                    next_state = [getattr(obj, key) for obj, key in slots]
                    for destination, source in zip(self.inputs, next_state):
                        if destination is not source:
                            destination.copy_(source)
                for (obj, key), value in zip(slots, self.inputs):
                    setattr(obj, key, value)
                self.capture_seconds=perf_counter()-capture_started
                self.graph = graph
            except Exception:
                for (obj, key), value in zip(slots, original):
                    setattr(obj, key, value)
                raise
            finally:
                env.rollout_reset_noise=old_reset_noise
        # A caller may have restored state or copied it into different buffers.
        # Adopt its latest values before replay and publish the recurrent graph slots.
        for (obj,key),slot in zip(self.slots,self.inputs):
            current=getattr(obj,key)
            if current is not slot:
                slot.copy_(current)
                setattr(obj,key,slot)
        self.action.copy_(action)
        supplied=getattr(env,'rollout_reset_noise',None)
        if supplied is None:
            supplied=torch.rand(self.reset_noise.shape,device=env.device,
                                dtype=torch.float64,generator=env.generator)*2-1
        self.reset_noise.copy_(supplied)
        self.graph.replay()
        return self.outputs


def enable_backend(env, backend):
    if backend == 'EAGER':
        return
    if env.device.type != 'cuda':
        raise ValueError('Accelerated backends require CUDA')
    prepare_v2_physics(env,backend)
    if backend in ('COMPILE', 'FUSED', 'FULL_GRAPH', 'COMPILE_GRAPH'):
        # Compile the expensive, fixed-shape pieces independently. Keep
        # generator sampling and reporting outside the compiled regions.
        def compile_kernel(fn):
            return torch.compile(fn, fullgraph=True, dynamic=False,
                                 options={'triton.cudagraphs': False})
        if backend=='FULL_GRAPH':
            env.arm.dedicated_certificate=True
            env.sweep.dedicated_sat=True
            env.drive.substep=DedicatedDrive.substep.__get__(env.drive)
        env.arm.step = compile_kernel(env.arm.step)
        env.sweep.audit = compile_kernel(env.sweep.audit)
        if backend in ('COMPILE_GRAPH','FULL_GRAPH'):
            env.arm.target = compile_kernel(env.arm.target)
        env.drive.substep = compile_kernel(env.drive.substep)
        env.clearance = compile_kernel(env.clearance)
    if backend in ('CUDA_GRAPH','COMPILE_GRAPH'):
        env.step = GraphPhysics(env, env.step)
    env.execution_backend = backend


def triton_gae(storage, gamma, lam):
    adv = torch.empty_like(storage['value'])
    ret = torch.empty_like(adv)
    t, n = adv.shape
    gae_kernel[(triton.cdiv(n, 64),)](
        storage['reward'], storage['value'], storage['next_value'],
        storage['terminated'], storage['truncated'], adv, ret, n, t, gamma, lam, 64,
        enable_fp_fusion=False,
    )
    return adv, ret


if torch.cuda.is_available():
    try:
        import triton
        import triton.language as tl
    except ImportError:
        triton = None
else:
    triton = None


if triton is not None:
    @triton.jit
    def gae_kernel(reward, value, next_value, terminated, truncated, adv, ret,
                   n: tl.constexpr, t: tl.constexpr, gamma: tl.constexpr,
                   lam: tl.constexpr, block: tl.constexpr):
        lane = tl.program_id(0) * block + tl.arange(0, block)
        mask = lane < n
        accumulator = tl.full((block,), 0., tl.float32)
        for reverse in range(t):
            i = (t - 1 - reverse) * n + lane
            v = tl.load(value + i, mask, 0)
            r = tl.load(reward + i, mask, 0)
            nv = tl.load(next_value + i, mask, 0)
            ended = tl.load(terminated + i, mask, 0)!=0
            timeout = tl.load(truncated + i, mask, 0)!=0
            delta = r + gamma * nv * (~ended).to(tl.float32) - v
            accumulator = delta + (gamma * lam) * (~(ended | timeout)).to(tl.float32) * accumulator
            tl.store(adv + i, accumulator, mask)
            tl.store(ret + i, accumulator + v, mask)


def enable_optimizer(trainer, backend):
    if backend not in ('CUDA_GRAPH','COMPILE_GRAPH','FULL_GRAPH','FUSED'):
        return
    optimizer=trainer.policy.optimizer
    for group in optimizer.param_groups:
        group['capturable']=True
        group['fused']=backend in ('FUSED','FULL_GRAPH')
        for parameter in group['params']:
            state=optimizer.state[parameter]
            if not state:
                state.update(step=parameter.new_zeros((),dtype=torch.float32),
                             exp_avg=torch.zeros_like(parameter),
                             exp_avg_sq=torch.zeros_like(parameter))
            else:
                state['step']=state['step'].to(parameter.device)
    if backend in ('CUDA_GRAPH','COMPILE_GRAPH','FULL_GRAPH'):
        trainer.graph_optimizer={}


def optimizer_minibatch(trainer, batch, *, indices=None):
    def update(inputs, *, step):
        optimizer=trainer.policy.optimizer
        p,v,ratio,entropy,log_ratio=loss(trainer.policy,*inputs,trainer.config.clip,return_log_ratio=True)
        optimizer.zero_grad(set_to_none=True)
        (p+.5*v).backward()
        torch.nn.utils.clip_grad_norm_(trainer.policy.parameters(),.5)
        if step:
            optimizer.step()
        with torch.no_grad():
            l=log_ratio.double()
            return torch.stack((p,v,entropy.mean(),(torch.expm1(l)-l).mean(),
                                (ratio.sub(1.).abs()>trainer.config.clip).float().mean()))

    graphs=getattr(trainer,'graph_optimizer',None)
    if graphs is None:
        return update(batch,step=True)
    arguments=batch if indices is None else (indices,)
    size=(len(arguments[0]),indices is not None)
    def gather(inputs):
        return inputs if indices is None else tuple(x[inputs[0]] for x in trainer.optimizer_data)
    if size not in graphs:
        buffers=tuple(x.clone() for x in arguments)
        stream=torch.cuda.Stream(device=trainer.device)
        caller=torch.cuda.current_stream(trainer.device)
        stream.wait_stream(caller)
        with torch.cuda.stream(stream):
            update(gather(buffers),step=False)
        caller.wait_stream(stream)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):
            metrics=update(gather(buffers),step=True)
        graphs[size]=(graph,buffers,metrics)
    graph,buffers,metrics=graphs[size]
    for dst,src in zip(buffers,arguments):
        dst.copy_(src)
    graph.replay()
    return metrics

"""Dedicated FP64 Triton kernels for quadrilateral SAT and braking checks."""

if triton is not None:
    @triton.jit
    def div64(numerator,denominator):
        return tl.inline_asm_elementwise(
            'div.rn.f64 $0, $1, $2;', '=d,d,d', [numerator,denominator],
            dtype=tl.float64,is_pure=True,pack=1)

    @triton.jit
    def quad_sat_kernel(P, Q, OUT, pairs: tl.constexpr, tables: tl.constexpr,
                        block: tl.constexpr):
        pair = tl.program_id(0)*block+tl.arange(0,block)
        left = pair//tables*8
        right = pair%tables*8
        separated = tl.full((block,),False,tl.int1)
        for axis in tl.static_range(8):
            if axis == 0:
                any_unresolved = True
            if axis == 4:
                any_unresolved = tl.sum(((pair<pairs)&~separated).to(tl.int32),0)>0
            if any_unresolved:
                edge = axis%4
                start = edge*2
                end = ((edge+1)%4)*2
                if axis >= 4:
                    dx=tl.load(P+left+end,pair<pairs,0)-tl.load(P+left+start,pair<pairs,0)
                    dy=tl.load(P+left+end+1,pair<pairs,0)-tl.load(P+left+start+1,pair<pairs,0)
                else:
                    dx=tl.load(Q+right+end,pair<pairs,0)-tl.load(Q+right+start,pair<pairs,0)
                    dy=tl.load(Q+right+end+1,pair<pairs,0)-tl.load(Q+right+start+1,pair<pairs,0)
                pmin=tl.full((block,),float('inf'),tl.float64)
                pmax=-pmin
                qmin=pmin
                qmax=-qmin
                for vertex in tl.static_range(4):
                    x=vertex*2
                    p=tl.load(P+left+x,pair<pairs,0)*(-dy)+tl.load(P+left+x+1,pair<pairs,0)*dx
                    q=tl.load(Q+right+x,pair<pairs,0)*(-dy)+tl.load(Q+right+x+1,pair<pairs,0)*dx
                    pmin=tl.minimum(pmin,p)
                    pmax=tl.maximum(pmax,p)
                    qmin=tl.minimum(qmin,q)
                    qmax=tl.maximum(qmax,q)
                separated=separated|(pmax<qmin-1.e-12)|(qmax<pmin-1.e-12)
        tl.store(OUT+pair,~separated,pair<pairs)

    @triton.jit
    def brake_certificate_kernel(FULL, FIRST, TAIL, VALID, TIMESTEP, PREVALID, OUT,
                                 n: tl.constexpr, candidates: tl.constexpr,
                                 ticks: tl.constexpr, joints: tl.constexpr,
                                 speed: tl.constexpr, accel: tl.constexpr,
                                 width: tl.constexpr):
        candidate=tl.program_id(0)
        prevalid=tl.load(PREVALID+candidate)
        if prevalid==0:
            tl.store(OUT+candidate,False)
        else:
            lane=candidate//candidates
            i=tl.arange(0,width)
            tick=i//joints
            joint=i%joints
            valid_tick=tick<=ticks
            start=tl.load(FULL+lane*joints+joint)
            first=tl.load(FIRST+candidate*joints+joint)
            offset=candidate*ticks*joints+joint
            q=tl.where(tick==0,first,tl.load(TAIL+offset+(tick-1)*joints,(tick>0)&valid_tick,0))
            previous=tl.where(tick==0,start,tl.where(tick==1,first,tl.load(
                TAIL+offset+(tick-2)*joints,(tick>1)&valid_tick,0)))
            older=tl.where(tick<=1,start,tl.where(tick==2,first,tl.load(
                TAIL+offset+(tick-3)*joints,(tick>2)&valid_tick,0)))
            h=tl.load(TIMESTEP+lane)
            # IEEE division keeps both differencing operations at FP64 precision.
            v=div64(q-previous,h)
            prev_v=div64(previous-older,h)
            a=div64(v-prev_v,h)
            valid_q=(tl.load(VALID+candidate*ticks+tick-1,(tick>0)&valid_tick,1)!=0)
            good=(~valid_tick)|(valid_q&(tl.abs(v)<=speed+1.e-9)&
                               ((tick==0)|(tl.abs(a)<=accel+1.e-8)))
            tl.store(OUT+candidate,tl.min(good.to(tl.int32),0)!=0)


def drive_sat(parts,tables):
    """Cartesian product of world-frame body parts and table polygons."""
    if parts.shape[-2:]!=(4,2) or tables.ndim!=3 or tables.shape[-2:]!=(4,2):
        return polygons_overlap(parts.unsqueeze(-3),tables)
    shape=(*parts.shape[:-2],len(tables))
    output=torch.empty(shape,device=parts.device,dtype=torch.bool)
    pairs=output.numel()
    quad_sat_kernel[(triton.cdiv(pairs,64),)](
        parts.contiguous(),tables.contiguous(),output,pairs,len(tables),64,
        enable_fp_fusion=False)
    return output


def certify_braking(full,first,tail,valid,h,speed,accel,*,prevalid=None):
    """Reduce all intervals in the existing braking sequence without materializing rates."""
    n,candidates,ticks,joints=tail.shape
    output=torch.empty((n,candidates),dtype=torch.bool,device=tail.device)
    if prevalid is None:
        prevalid=torch.ones_like(output)
    brake_certificate_kernel[(n*candidates,)](
        full.contiguous(),first.contiguous(),tail.contiguous(),valid.contiguous(),
        h.contiguous(),prevalid.contiguous(),output,n,candidates,ticks,joints,speed,accel,
        triton.next_power_of_2((ticks+1)*joints),enable_fp_fusion=False)
    return output


if triton is not None:
    @triton.jit
    def swept_sat_kernel(HULL, AXES, LOW, HIGH, ACTIVE, OUT,
                         ticks: tl.constexpr, boxes: tl.constexpr,
                         axes: tl.constexpr, width: tl.constexpr):
        pair=tl.program_id(0)
        lane=pair//(ticks*boxes)
        hit=False
        if tl.load(ACTIVE+lane)!=0:
            hull=pair//boxes*16
            axis=tl.arange(0,width)
            offset=pair//boxes*axes*2+axis*2
            x=tl.load(AXES+offset,axis<axes,0.)
            y=tl.load(AXES+offset+1,axis<axes,0.)
            lo=lane*boxes*2+(pair%boxes)*2
            lx=tl.load(LOW+lo)
            ly=tl.load(LOW+lo+1)
            hx=tl.load(HIGH+lo)
            hy=tl.load(HIGH+lo+1)
            xp=tl.maximum(x,0.)
            xn=tl.minimum(x,0.)
            yp=tl.maximum(y,0.)
            yn=tl.minimum(y,0.)
            a=(lx*xp+ly*yp)+(hx*xn+hy*yn)
            b=(hx*xp+hy*yp)+(lx*xn+ly*yn)
            minimum=tl.full((width,),float('inf'),tl.float64)
            maximum=-minimum
            for k in tl.static_range(8):
                p=tl.load(HULL+hull+2*k)*x+tl.load(HULL+hull+2*k+1)*y
                minimum=tl.minimum(minimum,p)
                maximum=tl.maximum(maximum,p)
            sep=((maximum<a-1.e-12)|(b<minimum-1.e-12))&(axis<axes)
            hit=tl.max(sep.to(tl.int32),0)==0
        tl.store(OUT+pair,hit)


def swept_sat(hull,axes,low,high,active):
    n,ticks,axis_count,_=axes.shape
    boxes=low.shape[-2]
    result=torch.empty((n,ticks,boxes),device=hull.device,dtype=torch.bool)
    swept_sat_kernel[(result.numel(),)](
        hull.contiguous(),axes.contiguous(),low.contiguous(),high.contiguous(),
        active.contiguous(),result,ticks,boxes,axis_count,
        triton.next_power_of_2(axis_count),enable_fp_fusion=False)
    return result

class DedicatedDrive(ForwardDrive):
    def substep(self, velocity, duration, active):
        """Replicate the reference's endpoint-inclusive collision subdivisions."""
        speed,omega=velocity.unbind(-1)
        count=torch.maximum((speed.abs()*duration/.01).ceil(),
                            (omega.abs()*duration/.01).ceil()).clamp_min(1)
        sampled_time=duration[:,None]*(self.ticks/count[:,None]).clamp_max(1.)
        pose,_=self._predict(self.pose[:,None],self.wheels[:,None],
                             velocity[:,None],sampled_time)
        parts=rotate(pose[:,:,None,None,2],self.footprints[None,None])+pose[:,:,None,None,:2]
        collision=drive_sat(parts,self.tables)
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

def graph_position_command(kin, q, local_yaw, action):
    """The same clipped finite difference DLS, with an FP64 2x2 solve."""
    eye=kin.dls_eye
    hi=(q[:,None]+eye*1e-5).clamp(kin.u_lower,kin.u_upper)
    lo=(q[:,None]-eye*1e-5).clamp(kin.u_lower,kin.u_upper)
    samples,valid=kin.constrained_angles(torch.stack((hi,lo)))
    xy=kin(samples.nan_to_num(),frames_needed=False)[1][...,:2]
    span=(hi-lo).diagonal(dim1=-2,dim2=-1).clamp_min(1e-12)
    jac=torch.where(valid.all(0)[...,None],(xy[0]-xy[1])/span[...,None],0).transpose(-1,-2)
    x,y=action[:,2:4].unbind(-1)
    c,s=local_yaw.cos(),local_yaw.sin()
    dx,dy=(c*x-s*y)*.04,(s*x+c*y)*.04
    jac_x,jac_y=jac.unbind(-2)
    xx=jac_x.square().sum(-1)+.045**2
    yy=jac_y.square().sum(-1)+.045**2
    cross=(jac_x*jac_y).sum(-1)
    # Regularization makes the normal matrix positive definite even at singular poses.
    det=xx*yy-cross.square()
    u=(yy*dx-cross*dy)/det
    v=(xx*dy-cross*dx)/det
    target=(q+jac_x*u[:,None]+jac_y*v[:,None]).clamp(kin.u_lower,kin.u_upper)
    return torch.cat((action[:,:2],2*(target-kin.u_lower)/(kin.u_upper-kin.u_lower)-1),-1)


def prepare_v2_physics(env,backend):
    if backend in ('CUDA_GRAPH','COMPILE_GRAPH','FULL_GRAPH'):
        env.arm.command_solver=graph_position_command
    if backend in ('COMPILE','FUSED','COMPILE_GRAPH','FULL_GRAPH'):
        # Reset consumes exactly the original proposals; randomness stays outside the compiled kernel.
        env.reset_candidates=torch.compile(env.reset_candidates,fullgraph=True,dynamic=False,
            options={'triton.cudagraphs':False})

"""Braking-tail length that does not flip on FP64 rounding at integer ratios.

ratio=2*max|rate|/(accel*h). Under maximum acceleration from rest the rate is
k*accel*h, so ratio=2k is an exact integer in real arithmetic. ceil() then decided
between k and k+1 from the last-bit rounding, which differs between EAGER and
torch.compile. Fixture COMPILE_64lanes_rollout0, step 6, lane 43:
27.000000000000025 (EAGER) gave 28 and 26.999999999999986 (COMPILE) gave 27.

Values within BRAKE_RATIO_TOLERANCE above an integer are treated as that integer,
which moves the discontinuity from n to n+tolerance, away from the integers where
ratios accumulate. The tail decelerates by v/(L*h) and L>=ratio-tolerance>=1-tolerance,
so the deceleration is at most accel/2*(1+tolerance) < accel. The physical limit is not
relaxed, and the tail certificate still checks every tick.
"""
BRAKE_RATIO_TOLERANCE=1e-8


def braking_tick_count(rates, h, accel, stop_ticks):
    ratio=2*rates.abs().amax(-1)/(accel*h)
    length=(ratio-BRAKE_RATIO_TOLERANCE).ceil().clamp(1,stop_ticks)
    return ratio,length
