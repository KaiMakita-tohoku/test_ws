"""Task-specific Tensor adapters for Jung and FastGrasp."""
def wrap_angle(x):
    return (x+torch.pi).remainder(2*torch.pi)-torch.pi


class BatchedPaperAB(BatchedMobileManipEnv):
    def __init__(self,n,device,config,kin,geometry,mode,seed=42):
        mode=mode.removesuffix("_I")
        self.paper=mode
        z=torch.zeros(n,dtype=torch.float64,device=device)
        self.stage=z.long()
        self.hold=z.clone()
        self.released=z.bool()
        self.detected=z.bool()
        self.previous=z[:,None].expand(-1,6).clone()
        self.history=self.previous.clone()
        self.stage_seen=self.previous.bool()
        self.min_distance=torch.full_like(z,float('inf'))
        self.guide=z[:,None].expand(-1,4).clone()
        self.guide_distance=z.clone()
        self.guide_angle_error=z.clone()
        self.guide_pose_error_min=torch.full_like(z,float('inf'))
        self.curriculum=z.new_tensor(.1 if mode=='A' else 1.)
        self.curriculum_window=z.new_zeros(3)
        self.angles=(torch.arange(150,device=device,dtype=z.dtype)* (2*torch.pi/150)-torch.pi)
        self.stage_ids=torch.arange(6,device=device)
        self.destination=z.new_tensor(config.destination_table_pose[:2])
        self.destination_half=z.new_tensor(config.table_size)/2-config.placement_margin
        super().__init__(n,device,config,kin,geometry,'C_I',seed)
        self.mode=mode+'_I'
        self.action_space=spaces.Box(-1.,1.,(6,),np.float32)
        self.observation_space=spaces.Box(-np.inf,np.inf,(36 if mode=='A' else 23,),np.float32)

    def reset_distribution(self):
        if self.paper=='B':
            return self.initial_pose,self.pose_jitter
        level=self.curriculum
        zero=torch.zeros_like(level)
        centre=torch.stack((-.55-.45*level,-.72-.28*level,zero))
        jitter=torch.stack((.08+.42*level,.08+.42*level,.15+1.42*level))
        return centre,jitter

    def reset_task(self,mask):
        for name in ('stage','hold','released','detected','previous','history','stage_seen',
                     'min_distance','guide_distance','guide_angle_error','guide_pose_error_min'):
            x=getattr(self,name)
            fill=torch.full_like(x,float('inf')) if name in ('min_distance','guide_pose_error_min') else torch.zeros_like(x)
            setattr(self,name,torch.where(mask.reshape(-1,*([1]*(x.ndim-1))),fill,x))
        self.stage_seen=self.stage_seen | (mask[:,None]&(self.stage_ids==0))
        if self.paper=='B':
            toward=self.object_pose[:,:2]-self.drive.pose[:,:2]
            along=toward[:,0,None]*self.angles.cos()+toward[:,1,None]*self.angles.sin()
            delta=self.object_pose[:,2,None]-self.angles
            width=delta.sin().abs()*self.c.object_size[0]+delta.cos().abs()*self.c.object_size[1]
            depth=delta.cos().abs()*self.c.object_size[0]+delta.sin().abs()*self.c.object_size[1]
            # All feasible candidates have quality 1 in the reference ranking.
            feasible=(along>0)&(width<=self.c.opening)&(depth<=self.c.finger_length)
            score=along.masked_fill(~feasible,-torch.inf)
            # CPU tuple max prefers the largest angle on alignment ties.
            index=149-score.flip(-1).argmax(-1)
            w=width.gather(1,index[:,None])
            g=torch.cat((self.object_pose[:,:2],self.angles[index,None],w),-1)
            self.guide=torch.where(mask[:,None],g,self.guide)
            self.reason=torch.where(mask&~feasible.any(-1),9,self.reason)

    def support(self):
        local=rotate(-self.c.destination_table_pose[2]+torch.zeros_like(self.opening),
                     self.object_pose[:,:2]-self.destination)
        delta=self.object_pose[:,2]-self.c.destination_table_pose[2]
        co,si=delta.cos().abs(),delta.sin().abs()
        x,y=self.sweep.size.unbind()
        extent=torch.stack((co*x+si*y,si*x+co*y),-1)/2
        return (local.abs()+extent<=self.destination_half+1e-10).all(-1)

    def task_begin(self,action,was_phase,released):
        old_stage=self.stage.clone()
        old_ee=self.kinematics()[1]
        self.released|=released
        if self.paper=='A':
            self.stage=torch.where(released,torch.where(self.support(),4,5),self.stage)
        else:
            self.stage=torch.where(released,5,self.stage)
        self.opening=torch.where(released,self.c.opening,self.opening)
        self.entry=self.entry&~released
        return old_stage,old_ee

    def arm_target(self,action):
        lo,hi=self.arm.kin.u_lower,self.arm.kin.u_upper
        return lo+(action[:,2:5]+1.)*(hi-lo)/2

    def drive_command(self,action):
        if self.paper=='A':
            return action[:,:2]
        return torch.stack(((action[:,0]+1.)*.5,action[:,1]),-1)

    def camera(self,ee,yaw):
        c=self.c
        origin=ee-rotate(yaw,ee.new_tensor((c.camera_offset,0.)))
        angle=yaw+c.camera_yaw
        centre=rotate(-angle,self.object_pose[:,:2]-origin)
        obj=rectangle(centre,self.object_pose[:,2]-angle,self.sweep.size)
        # Clip against the reference near/far and lateral rectangle, then
        # test projected horizontal interval overlap.
        tan=math.tan(math.radians(c.camera_fov_degrees)/2)
        lim=c.camera_max_depth*tan
        lo=obj.new_tensor((c.camera_near,-lim))
        hi=obj.new_tensor((c.camera_max_depth,lim))
        corners=boxes(lo,hi).expand(len(obj),4,2)
        edge=obj.roll(-1,dims=1)-obj
        rect_edge=corners.roll(-1,dims=1)-corners
        def cross(a,b):
            return a[...,0]*b[...,1]-a[...,1]*b[...,0]
        diff=corners[:,None]-obj[:,:,None]
        den=cross(edge[:,:,None],rect_edge[:,None])
        safe=torch.where(den==0,1.,den)
        u=cross(diff,rect_edge[:,None])/safe
        v=cross(diff,edge[:,:,None])/safe
        intersection=obj[:,:,None]+u[...,None]*edge[:,:,None]
        valid_edges=(den!=0)&(u>=0)&(u<=1)&(v>=0)&(v<=1)
        corners_inside=(cross(edge[:,:,None],diff)>=0).all(1)
        clipped=torch.cat((obj,corners,intersection.flatten(1,2)),1)
        valid=torch.cat((((obj>=lo)&(obj<=hi)).all(-1),corners_inside,valid_edges.flatten(1)),1)
        angular=-clipped[...,1]/(clipped[...,0].clamp_min(c.camera_near)*tan)
        visible=(valid.sum(-1)>=3)&((angular>=-1)&valid).any(-1)&((angular<=1)&valid).any(-1)
        lateral=(-centre[:,1]/(centre[:,0].clamp_min(c.camera_near)*tan)).clamp(-1,1)
        depth=(centre[:,0]/c.camera_max_depth).clamp(0,1)
        return torch.stack((visible,torch.where(visible,lateral,0.),torch.where(visible,depth,0.)),-1)

    def observe(self):
        tool,ee,yaw,rel=self.kinematics()
        base=self.drive.pose
        q=self.arm.q
        qd=self.arm.velocity[:,self.arm.indices]
        grip=self.opening[:,None]/self.c.opening
        if self.paper=='B':
            g=rotate(-yaw,self.guide[:,:2]-ee)
            angle=self.guide[:,2]-yaw
            fields=(q,qd,grip,self.drive.velocity,self.camera(ee,yaw),rel.norm(dim=-1,keepdim=True),
                    self.detected[:,None],self.grasped[:,None],g,angle.sin()[:,None],angle.cos()[:,None],
                    self.guide[:,3:4]/self.c.opening,self.previous[:,:3])
        else:
            body=rotate(-base[:,2],self.object_pose[:,:2]-base[:,:2])
            goal=rotate(-base[:,2],self.destination-base[:,:2])
            fields=(tool[:,:2],rel,body,q,qd,grip,self.drive.velocity,goal,
                    self.stage[:,None]==self.stage_ids,self.previous,self.history,self.grasped[:,None])
        return torch.cat(fields,-1).float()

    def task_finish(self,action,was_phase,context,current):
        c=self.c
        old_stage,old_ee=context
        tool,ee,yaw,rel=self.kinematics()
        base=self.drive.pose
        d=rel.norm(dim=-1)
        self.min_distance=torch.minimum(self.min_distance,d)
        held=self.grasped
        fresh=held&~was_phase
        self.hold=torch.where(held,self.hold+c.dt,0.)
        if self.paper=='A':
            supported=self.support()
            self.stage=torch.where((self.stage==0)&(d<.10),1,self.stage)
            self.stage=torch.where(held&(self.stage<2),2,self.stage)
            self.stage=torch.where(held&supported&(self.stage==2),3,self.stage)
            self.stage=torch.where(held&~supported&(self.stage==3),2,self.stage)
            approach=old_stage<2
            transport=(old_stage==2)|(old_stage==3)
            retreat=~approach&~transport&(self.stage==4)
            goal=self.destination-base[:,:2]
            heading=wrap_angle(torch.atan2(goal[:,1],goal[:,0])-base[:,2])
            success=retreat&(d>.25)&((self.arm.q-self.initial_q).norm(dim=-1)<.4)
            terms=(approach*(.5*torch.exp(-25*d.square())+.5*torch.exp(-d.square())),
                   .2*approach*self.detected,10.*approach*fresh,
                   transport*(.2*heading.cos()+torch.exp(-2*(self.object_pose[:,:2]-self.destination).square().sum(-1))
                     +.5*torch.exp(-goal.square().sum(-1))+5.*((self.stage==3)&(old_stage==2))+10.*(self.stage==4)),
                   retreat*(d.clamp_max(.5)+(base[:,:2]-self.object_pose[:,:2]).norm(dim=-1).clamp_max(1.))+20.*success,
                   -.01*self.arm.velocity[:,self.arm.indices].square().sum(-1)-.01*(action-self.previous).square().sum(-1))
        else:
            gd=(ee-self.guide[:,:2]).norm(dim=-1)
            angle=wrap_angle(yaw-self.guide[:,2]).abs()
            self.guide_distance=gd
            self.guide_angle_error=angle
            self.guide_pose_error_min=torch.minimum(self.guide_pose_error_min,gd)
            radius=tool[:,:2].norm(dim=-1)
            goal=self.guide[:,:2]-torch.stack((torch.zeros_like(radius),radius),-1)-base[:,:2]
            hand=1-self.opening/c.opening
            target=1-self.guide[:,3]/c.opening
            velocity=(ee-old_ee).norm(dim=-1)/c.dt
            success=held&(self.hold>=2.)&((self.object_pose[:,:2]-self.guide[:,:2]).norm(dim=-1)>.15)
            self.stage=torch.where(held,torch.where(self.hold>=2.,3,2),self.stage)
            self.stage=torch.where(success,4,self.stage)
            terms=(.2*radius+.2*self.drive.velocity.abs().sum(-1),
                   -.2*wrap_angle(torch.atan2(goal[:,1],goal[:,0])-base[:,2]).abs(),
                   torch.where(gd<=.1,-(angle+10*gd),0.),
                   torch.where(gd>.2,.2/(1+2*hand.abs()),1/(1+2*(hand-target).abs())),
                   torch.where(gd<=.25,.1*velocity.clamp_max(3.).exp(),0.)+2*self.hold+.2*held,
                   -.01*action.square().sum(-1))
        unsafe=(current>=1)&(current<=3)
        terms=(*terms[:-1],terms[-1]-10.*unsafe)
        released=self.released&(self.stage!=4) if self.paper=='A' else self.released
        current=torch.where((current==0)|(current==6),torch.where(success,5,torch.where(released,4,current)),current)
        self.previous=action
        self.history=torch.cat((self.history[:,3:],self.drive.velocity,d[:,None]),-1)
        self.stage_seen=self.stage_seen|(self.stage[:,None]==self.stage_ids)
        return current,torch.stack(terms,-1)
