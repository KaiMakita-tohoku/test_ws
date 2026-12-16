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
        if mode not in ('C_I','C_IR'):
            raise ValueError(mode)
        self.num_envs,self.device,self.c,self.mode=n,torch.device(device),config,mode
        self.retreat=RetreatConfig()
        self.action_space=spaces.Box(-1.,1.,(5,),np.float32)
        self.observation_space=spaces.Box(-np.inf,np.inf,(16 if mode=='C_IR' else 13,),np.float32)
        z=torch.zeros(n,dtype=torch.float64,device=device)
        t=self.tensor
        pose=z[:,None].expand(-1,3).clone()
        self.initial_q=t(config.initial_arm)
        self.initial_pose=t(config.start)
        self.pose_jitter=t(config.start_jitter)
        self.arm_jitter=t(config.arm_jitter)
        self.initial_object=t((*config.object_xy,config.object_yaw))
        self.drive=BatchedDrive(pose,t(geometry['footprints']),t(geometry['tables']),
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
        self.phase=z.bool()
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
        noise=torch.rand((self.num_envs,32,6),generator=self.generator,
                         device=self.device,dtype=torch.float64)*2-1
        pose=self.initial_pose+self.pose_jitter*noise[...,:3]
        independent=self.initial_q+self.arm_jitter*noise[...,3:]
        q,valid=self.arm.kin.constrained_angles(independent)
        tf,tool,_=self.arm.kin(q.nan_to_num())
        yaw=pose[...,2]+torch.atan2(tf[...,1,0],tf[...,0,0])
        ee=pose[...,:2]+rotate(pose[...,2],tool[...,:2])
        box=rectangle(rotate(-yaw,self.initial_object[:2]-ee),self.initial_object[2]-yaw,self.sweep.size)
        sensor=boxes(self.tensor((-c.detector_length/2,-c.opening/2)),
                     self.tensor((c.detector_length/2,c.opening/2)))
        parts=rotate(pose[...,None,None,2],self.drive.footprints)+pose[...,None,None,:2]
        collision=polygons_overlap(parts.unsqueeze(-3),self.drive.tables).any(dim=(-1,-2))
        valid &= ~collision&~polygons_overlap(box,sensor)
        choice=valid.long().argmax(-1)
        ids=torch.arange(self.num_envs,device=self.device)
        selected_pose=torch.where(valid.any(-1)[:,None],pose[ids,choice],self.initial_pose)
        selected_q=torch.where(valid.any(-1)[:,None],independent[ids,choice],self.initial_q)
        self.drive.reset(selected_pose,mask)
        self.arm.reset(mask,selected_q)
        self.object_pose=torch.where(mask[:,None],self.initial_object,self.object_pose)
        for name in ('attached_pose','grasp_base','episode_components','pick_speed','pick_omega',
                     'pick_time','phi','episode_return','elapsed_stop','episode_steps','entry',
                     'departing','grasped','normal_grasp','phase'):
            value=getattr(self,name)
            setattr(self,name,torch.where(mask.reshape(-1,*([1]*(value.ndim-1))),torch.zeros_like(value),value))
        self.opening=torch.where(mask,c.opening,self.opening)
        self.reason=torch.where(mask,torch.where(valid.any(-1),0,9),self.reason)
        return self.observe()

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
        obs=(tool[:,:2],rel,body,self.arm.q,self.arm.velocity[:,self.arm.indices],
             self.opening[:,None]/self.c.opening)
        if self.mode=='C_IR':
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
        closing=action[:,4]>0
        released=self.grasped&~closing&(self.reason==0)
        self.grasped=self.grasped&~released
        current=self.reason
        target=self.arm.target(action)
        speed,total=self.drive.begin_control(action)
        arm_counts=torch.zeros(4,device=self.device,dtype=torch.int64)
        arm_errors=self.opening.new_zeros(3)
        for k in range(math.ceil(c.dt/c.arm_dt)):
            h=(total-k*c.arm_dt).clamp(0.,c.arm_dt)
            alive=(current==0)&(h>1e-10)
            _,_,old_yaw,old=self.kinematics()
            old_relative_yaw=self.object_pose[:,2]-old_yaw
            bad,projected=self.arm.step(target,h,alive)
            arm_counts+=torch.stack((alive.sum(),projected.sum(),self.arm.used_saved_brake.sum(),bad.sum()))
            arm_errors=torch.maximum(arm_errors,torch.stack((
                torch.maximum(self.arm.kin.lower-self.arm.full,self.arm.full-self.arm.kin.upper).clamp_min(0).amax(),
                (self.arm.velocity.abs()-self.arm.speed).clamp_min(0).amax(),
                (self.arm.acceleration.abs()-self.arm.accel).clamp_min(0).amax(),
            )))
            move=alive&~bad
            parts,outside,timeout=self.drive.substep(speed,h,move)
            hit=parts.any(-1)
            self.invalid_total+=bad.long()
            self.projection_total+=projected.long()
            self.elapsed_stop+=h*(move&(speed[:,0].abs()<.05))
            _,ee,yaw,relative=self.kinematics()
            relative_yaw=self.object_pose[:,2]-yaw
            can_pinch=move&~hit&~self.phase&~released
            self.entry,self.departing,penetration,overflow=self.sweep.audit(old,old_relative_yaw,
                relative,relative_yaw,self.opening,self.entry,self.departing,can_pinch)
            outline=rectangle(relative,relative_yaw,self.sweep.size)
            width=2*outline[...,1].abs().amax(-1)
            fits=(outline[...,0].amin(-1)>=-self.sweep.tip)&(outline[...,0].amax(-1)<=self.sweep.tip)
            valid=self.entry&fits&(width<=c.opening)
            delta=c.opening*h/c.close_seconds
            updated=torch.where(closing,torch.minimum(self.opening,torch.maximum(
                torch.where(valid,width,0.),self.opening-delta)),(self.opening+delta).clamp_max(c.opening))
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
            if self.mode=='C_IR':
                disp=(self.drive.pose[:,:2]-self.grasp_base[:,:2]).norm(dim=-1)
                clear=self.clearance()
                success=self.grasped&(disp>=self.retreat.distance)&(clear>=self.retreat.clearance)
            else:
                # Original C checks grasp at the control boundary. Keep the
                # remaining substeps active to capture a subsequent collision.
                success=torch.zeros_like(new)
            reason=torch.where(timeout,6,0)
            for flag,code in ((success,5),(released,4),(outside,3),(penetration,2),
                              (hit,1),(overflow,8),(bad,7)):
                reason=torch.where(flag,code,reason)
            # The reference applies an open command once per control step,
            # then processes all substeps before reporting hold loss.
            reason=torch.where((reason==4)&(k+1<math.ceil(c.dt/c.arm_dt)),0,reason)
            current=torch.where(alive,reason,current)
        if self.mode=='C_I':
            current=torch.where(self.grasped&((current==0)|(current==6)),5,current)
        current=torch.where(released&(current==0),4,current)
        term=(current!=0)&(current!=6)
        trunc=current==6
        unsafe=(current>=1)&(current<=3)
        _,_,_,relative=self.kinematics()
        distance=torch.where(was_phase,0.,-relative.norm(dim=-1))
        control=-.01*action.square().sum(-1)
        grasp=10.*(self.phase&~was_phase&(~unsafe if self.mode=='C_IR' else torch.ones_like(unsafe)))
        penalty=-10.*unsafe
        displacement=(self.drive.pose[:,:2]-self.grasp_base[:,:2]).norm(dim=-1)
        clearance=self.clearance()
        progress=potential(displacement,clearance,self.retreat)
        next_phi=torch.where(term,0.,progress)
        shaping=5.*torch.where(self.phase,.99*next_phi-self.phi,0.) if self.mode=='C_IR' else torch.zeros_like(distance)
        self.phi=torch.where(self.phase,next_phi,0.)
        bonus=10.*(current==5) if self.mode=='C_IR' else torch.zeros_like(distance)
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
            base=self.drive.pose,ee=self.kinematics()[1],joints=self.arm.full,
            object_pose=self.object_pose,opening=self.opening,velocity=self.drive.velocity,
            held=self.grasped,grasp_base=self.grasp_base,arm_counts=arm_counts,arm_errors=arm_errors,
            new_normal_grasp=new_normal,grasp_with_unsafe=grasp_flag&unsafe,
            collision_after_grasp=(current==1)&was_phase)
        if record_fault:
            extras['before_reset']=capture(self)
        obs=self.reset(done)
        extras['reset_failed']=done&(self.reason==9)
        return obs,reward.float(),term,trunc,final,extras
