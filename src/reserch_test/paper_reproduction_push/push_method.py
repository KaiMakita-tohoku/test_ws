    # --- Object push (TASK_MODE suffix _PUSH; paper_reproduction_push/push_method.py) -------------
    # Finger contact before a capture moves the object instead of ending the episode as a finger
    # penetration. Quasi-static planar pushing, frictionless finger contact, ellipsoidal limit
    # surface of a uniform-pressure object: a contact normal n at arm p (contact minus object
    # centre) moves the object by f*n and turns it by f*(p x n)/c^2 with
    # f=depth/(1+(p x n)^2/c^2), so the contact point leaves the finger along n by the depth.
    # c is the mean distance of the object's footprint from its centre. Evaluated on
    # PUSH_SUBSTEPS points of every arm substep's relative motion (2.5 mm or less below the
    # sweep overflow limit), so a 5 mm finger is not crossed. The object falls when its centre
    # leaves the tabletop after a push.
    def init_push(self):
        import numpy as np
        c=self.c
        sx,sy=(float(v) for v in c.object_size[:2])
        self.push_half=(sx/2,sy/2)
        grid=(np.arange(400)+.5)/400-.5
        gx,gy=np.meshgrid(grid*sx,grid*sy)
        self.push_c2=float(np.hypot(gx,gy).mean())**2
        self.push_substeps=int(globals().get('PUSH_SUBSTEPS',32))
        if self.push_substeps<1:
            raise ValueError('PUSH_SUBSTEPS must be >= 1')
        tx,ty,tyaw=(float(v) for v in c.table_pose[:3])
        self.push_table=(tx,ty,math.cos(tyaw),math.sin(tyaw),float(c.table_size[0])/2,float(c.table_size[1])/2)
        # Device constants (no host-to-device copy inside a captured step).
        self.push_signs=torch.tensor([[1.,1.],[1.,-1.],[-1.,-1.],[-1.,1.]],device=self.device,dtype=torch.float64)

    def push_fingers(self,opening):
        # Finger boxes in the gripper frame: left, right, root (as FingerSweep.audit).
        half=opening/2
        tip=torch.full_like(half,self.sweep.tip)
        thick=self.sweep.thick
        low=torch.stack((torch.stack((-tip,half),-1),torch.stack((-tip,-half-thick),-1),
                         torch.stack((-tip-thick,-half-thick),-1)),-2)
        high=torch.stack((torch.stack((tip,half+thick),-1),torch.stack((tip,-half),-1),
                          torch.stack((-tip,half+thick),-1)),-2)
        return (low+high)/2,(high-low)/2

    def push_contact(self,p,th,centre,extent):
        """Overlap depth, normal (finger to object) and contact arm of the object (p, th) per finger."""
        hx,hy=self.push_half
        cos,sin=th.cos(),th.sin()
        u=torch.stack((cos,sin),-1)
        v=torch.stack((-sin,cos),-1)
        ex=torch.zeros_like(u); ex[:,0]=1.
        ey=torch.zeros_like(u); ey[:,1]=1.
        axes=torch.stack((ex,ey,u,v),-2)[:,None]                      # (N,1,4,2)
        ro=hx*(axes*u[:,None,None]).sum(-1).abs()+hy*(axes*v[:,None,None]).sum(-1).abs()
        rb=extent[:,:,None,0]*axes[...,0].abs()+extent[:,:,None,1]*axes[...,1].abs()
        s=((p[:,None]-centre)[:,:,None]*axes).sum(-1)                  # (N,3,4)
        overlap=ro+rb-s.abs()
        depth,k=overlap.min(-1)
        # Overlaps at rounding level (1e-12 m) are contact, not penetration.
        depth=torch.where(depth>1e-12,depth,0.)
        axis=axes.expand(-1,centre.shape[1],-1,-1).gather(2,k[...,None,None].expand(-1,-1,1,2)).squeeze(2)
        sign=torch.where(s.gather(2,k[...,None]).squeeze(-1)>=0,1.,-1.)
        normal=axis*sign[...,None]
        signs=self.push_signs
        corners=p[:,None]+signs[None,:,0,None]*hx*u[:,None]+signs[None,:,1,None]*hy*v[:,None]   # (N,4,2)
        box=centre[:,:,None]+extent[:,:,None]*signs                                            # (N,3,4,2)
        # Object corners inside a finger, and finger corners inside the object.
        local=(corners[:,None]-centre[:,:,None]).abs()
        inside_box=(local<=extent[:,:,None]+1e-12).all(-1)                                     # (N,3,4)
        rel=box-p[:,None,None]
        inside_obj=((rel*u[:,None,None]).sum(-1).abs()<=hx+1e-12)&((rel*v[:,None,None]).sum(-1).abs()<=hy+1e-12)
        count=inside_box.sum(-1,keepdim=True)+inside_obj.sum(-1,keepdim=True)
        total=(corners[:,None]*inside_box[...,None]).sum(-2)+(box*inside_obj[...,None]).sum(-2)
        # Fallback without a corner inside: the object's deepest point along -normal.
        depthwise=(corners[:,None]*normal[:,:,None]).sum(-1)
        deepest=depthwise<=depthwise.amin(-1,keepdim=True)+1e-9
        fallback=(corners[:,None]*deepest[...,None]).sum(-2)/deepest.sum(-1,keepdim=True)
        contact=torch.where(count>0,total/count.clamp_min(1),fallback)
        return depth,normal,contact-p[:,None]

    def push_object(self,old,old_yaw,new,new_yaw,ee,yaw,active):
        """Resolve finger contact along this substep's relative motion; returns the new relative pose."""
        dy=(new_yaw-old_yaw+torch.pi).remainder(2*torch.pi)-torch.pi
        centre,extent=self.push_fingers(self.opening)
        shift=torch.zeros_like(old)
        turn=torch.zeros_like(old_yaw)
        deepest=torch.zeros_like(old_yaw)
        for i in range(1,self.push_substeps+1):
            fraction=i/self.push_substeps
            p=old+(new-old)*fraction+shift
            th=old_yaw+dy*fraction+turn
            depth,normal,arm=self.push_contact(p,th,centre,extent)
            depth=torch.where(active[:,None],depth,0.)
            deepest=torch.maximum(deepest,depth.amax(-1))
            cross=arm[...,0]*normal[...,1]-arm[...,1]*normal[...,0]
            force=depth/(1+cross.square()/self.push_c2)
            shift=shift+(force[...,None]*normal).sum(-2)
            turn=turn+(force*cross).sum(-1)/self.push_c2
        moved=active&((shift!=0).any(-1)|(turn!=0))
        relative=torch.where(moved[:,None],new+shift,new)
        relative_yaw=torch.where(moved,new_yaw+turn,new_yaw)
        world=ee+rotate(yaw,relative)
        world_yaw=(yaw+relative_yaw+torch.pi).remainder(2*torch.pi)-torch.pi
        self.object_pose=torch.where(moved[:,None],torch.cat((world,world_yaw[:,None]),-1),self.object_pose)
        tx,ty,tc,ts,hx,hy=self.push_table
        dx=self.object_pose[:,0]-tx
        dyy=self.object_pose[:,1]-ty
        # Only a push moves the object, so only a pushed object can leave the tabletop.
        dropped=moved&(((dx*tc+dyy*ts).abs()>hx)|((-dx*ts+dyy*tc).abs()>hy))
        return relative,relative_yaw,dropped,deepest

    def push_grasp_missed(self,can_pinch,overflow,outside,closing,new):
        # Closed without a capture: the fingers reached zero opening with nothing caught.
        return can_pinch&~overflow&~outside&closing&~new&(self.opening<=0.)
    # ------------------------------------------------------------------------------------------

