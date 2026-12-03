"""GPU batched geometry and device interval arm certification; exact CPU entry audit.

This is intentionally hybrid, not a claim of an entirely GPU-native simulator.
All robot-indexed geometric state is processed as torch tensors on the selected
device. Candidate construction and exact swept finger audits stay CPU; interval certification is batched on CUDA.
"""
import math
import time
import numpy as np
import torch
from ..experiment_logs import scope
from stable_baselines3.common.vec_env import VecEnv
from single_pickplace.rl.planar_grasp.env import PlanarGraspEnv
from single_pickplace.rl.planar_grasp.reward_shapes import entry_potential
from single_pickplace.rl.planar_grasp.transport_task import goal_state,goal_observation
from ..angle_reward import heading_potential,heading_error


class TensorGeometry:
    def __init__(self, reference, device='cpu', dtype=torch.float64):
        self.device=torch.device(device);self.dtype=dtype;self.c=reference.c
        self.chain=[]
        for j in reference.arm.model.chain:
            a=self.tensor(j['axis']);norm=torch.linalg.vector_norm(a)
            if j['type']!='fixed':a=a/norm
            k=self.tensor([[0.,-float(a[2]),float(a[1])],
                           [float(a[2]),0.,-float(a[0])],[-float(a[1]),float(a[0]),0.]])
            self.chain.append((self.tensor(j['origin']),j['type'],a,k))
        self.axle=self.tensor(reference.drive.axle_offset)
        self.heading=float(reference.drive.heading_offset)
        self.names=list(reference.robot.collision_footprints())
        # The reset pose is not zero: explicitly convert footprints into root axes.
        from single_pickplace.manipulator_environment import rotation
        self.polygons=[self.tensor((p-reference.robot.base_pose[:2])@rotation(reference.robot.base_pose[2]))
                       for p in reference.robot.collision_footprints().values()]
        vertices=max(len(p) for p in self.polygons)
        self.batched_polygons=torch.stack([torch.cat((p,p[-1:].expand(vertices-len(p),-1))) for p in self.polygons])
        self.table=self.tensor(reference.scene.table.polygon())
        self.tables=torch.stack([self.tensor(table.polygon()) for table in reference.tables])
        self.table_centers=self.tensor([table.pose[:2] for table in reference.tables])
        self.table_yaws=self.tensor([table.pose[2] for table in reference.tables])
        self.table_center=self.tensor(self.c.table_pose[:2]);self.table_yaw=self.c.table_pose[2]
        self.table_half=self.tensor(self.c.table_size)/2
        self.object_corners=self.tensor([[-1,-1],[1,-1],[1,1],[-1,1]])*self.tensor(self.c.object_size[:2])/2
        self.angles=torch.arange(36,device=self.device,dtype=dtype)*(2*math.pi/36)

    def tensor(self,a):
        if isinstance(a,(tuple,list)):a=np.asarray(a)
        return torch.as_tensor(a,device=self.device,dtype=self.dtype)

    @staticmethod
    def rotate(v,angle):
        c,s=torch.cos(angle),torch.sin(angle)
        return torch.stack((c*v[...,0]-s*v[...,1],s*v[...,0]+c*v[...,1]),-1)

    def fk(self,q):
        n=q.shape[0];t=torch.eye(4,device=self.device,dtype=self.dtype).expand(n,4,4).clone()
        eye=torch.eye(3,device=self.device,dtype=self.dtype);positions=[];index=0
        for origin,kind,axis,k in self.chain:
            t=t@origin
            if kind!='fixed':
                angle=q[:,index,None,None];index+=1
                rotation=torch.cos(angle)*eye+(1-torch.cos(angle))*(axis[:,None]*axis[None,:])+torch.sin(angle)*k
                moved=t.clone();moved[:,:3,:3]=t[:,:3,:3]@rotation;t=moved
            positions.append(t[:,:3,3])
        tool=t[:,:3,3]+t[:,:3,0]*self.c.tool_offset
        yaw=torch.atan2(t[:,1,0],t[:,0,0])
        return tool,yaw,torch.stack([*positions,tool],1)

    def predict(self,pose,velocity,dt):
        dt=self.tensor(dt);turn=velocity[:,1]*dt
        axle=pose[:,:2]+self.rotate(self.axle,pose[:,2])
        distance=velocity[:,0]*dt*torch.sinc(turn/(2*math.pi))
        heading=pose[:,2]+self.heading+turn/2
        next_yaw=pose[:,2]+turn
        axle=axle+torch.stack((distance*torch.cos(heading),distance*torch.sin(heading)),-1)
        root=axle-self.rotate(self.axle,next_yaw)
        return torch.cat((root,next_yaw[:,None]),-1)

    @staticmethod
    def overlap(a,b,tolerance=1e-12):
        # a,b: (N, vertices,2); batch SAT, with exactly the scalar tolerance.
        b=b.expand(a.shape[0],-1,-1)
        ea=torch.roll(a,-1,1)-a;eb=torch.roll(b,-1,1)-b
        edges=torch.cat((ea,eb),1);axes=torch.stack((-edges[:,:,1],edges[:,:,0]),-1)
        pa=torch.einsum('nvi,nai->nav',a,axes)
        pb=torch.einsum('nvi,nai->nav',b,axes)
        separated=(pa.amax(-1)<pb.amin(-1)-tolerance)|(pb.amax(-1)<pa.amin(-1)-tolerance)
        return ~separated.any(-1)

    def collision(self,pose,velocity,h):
        count=torch.maximum(torch.ones(len(pose),device=self.device,dtype=torch.long),
            torch.maximum(torch.ceil(velocity[:,0].abs()*h/.01).long(),torch.ceil(velocity[:,1].abs()*h/.01).long()))
        # Batch every sweep sample and footprint into one SAT operation.
        # Keep float64, the original sample counts and the exact SAT tolerance.
        bound=max(1,math.ceil(self.c.max_speed*self.c.arm_dt/.01),math.ceil(self.c.max_yaw_rate*self.c.arm_dt/.01))
        samples=torch.arange(bound+1,device=self.device,dtype=self.dtype)
        steps=h[:,None]*samples[None,:]/count[:,None]
        expanded_pose=pose[:,None,:].expand(-1,bound+1,-1).reshape(-1,3)
        expanded_velocity=velocity[:,None,:].expand(-1,bound+1,-1).reshape(-1,2)
        predicted=self.predict(expanded_pose,expanded_velocity,steps.reshape(-1)).reshape(len(pose),bound+1,3)
        # Pad shorter polygons by repeating their final vertex (zero-length edge).
        polygons=self.batched_polygons;vertices=polygons.shape[1]
        world=self.rotate(polygons[None,None,:,:,:],predicted[:,:,None,None,2])+predicted[:,:,None,None,:2]
        table_count=len(self.tables)
        obstacles=self.tables[None,None,None,:,:,:].expand(len(pose),bound+1,len(self.polygons),-1,-1,-1)
        swept=world[:,:,:,None,:,:].expand(-1,-1,-1,table_count,-1,-1)
        overlap=self.overlap(swept.reshape(-1,vertices,2),obstacles.reshape(-1,4,2))
        overlap=overlap.reshape(len(pose),bound+1,len(self.polygons),table_count)
        return (overlap&(samples[None,:,None,None]<=count[:,None,None,None])).any(1).any(-1)

    def lidar(self,pose):
        origin=self.rotate(pose[:,None,:2]-self.table_centers[None,:,:],-self.table_yaws[None,:])
        angle=pose[:,None,2,None]+self.angles[None,None,:]-self.table_yaws[None,:,None]
        direction=torch.stack((torch.cos(angle),torch.sin(angle)),-1)
        parallel=direction.abs()<1e-12
        outside=((origin<-self.table_half)|(origin>self.table_half))[:,:,None,:]&parallel
        denominator=torch.where(parallel,torch.ones_like(direction),direction)
        a=(-self.table_half-origin[:,:,None,:])/denominator
        b=(self.table_half-origin[:,:,None,:])/denominator
        lower=torch.where(parallel,torch.full_like(a,-torch.inf),torch.minimum(a,b))
        upper=torch.where(parallel,torch.full_like(a,torch.inf),torch.maximum(a,b))
        enter=lower.amax(-1).clamp_min(0);leave=upper.amin(-1).clamp_max(5)
        distance=torch.where(outside.any(-1)|(enter>leave),torch.full_like(enter,5),enter.clamp(0,5))
        return distance.amin(1).float()/5

    def object_polygon(self,relative,angle):
        return self.rotate(self.object_corners[None,:,:],angle[:,None])+relative[:,None,:]

    def sensor(self,relative,angle,opening):
        signs=self.tensor([[-1,-1],[1,-1],[1,1],[-1,1]])
        half=torch.stack((torch.full_like(opening,self.c.detector_length),opening),-1)/2
        region=signs[None,:,:]*half[:,None,:]
        return self.overlap(self.object_polygon(relative,angle),region,tolerance=0.)

    def camera(self,ee,yaw,object_xy,object_yaw):
        # Sutherland-Hodgman clipping of N OBBs, with a fixed eight-vertex buffer.
        c=self.c;origin=ee+self.rotate(self.tensor([-c.camera_offset,0.]),yaw)
        angle=yaw+c.camera_yaw
        vertices=self.rotate(self.object_corners[None,:,:],object_yaw[:,None])+object_xy[:,None,:]
        polygon=self.rotate(vertices-origin[:,None,:],-angle[:,None])
        n=len(ee);maximum=8
        buffer=torch.zeros((n,maximum,2),device=self.device,dtype=self.dtype);buffer[:,:4]=polygon
        count=torch.full((n,),4,device=self.device,dtype=torch.long)
        tangent=math.tan(math.radians(c.camera_fov_degrees)/2);limit=c.camera_max_depth*tangent
        indices=torch.arange(maximum,device=self.device)[None,:].expand(n,-1)
        for coordinate,bound,less in ((0,c.camera_near,False),(0,c.camera_max_depth,True),(1,-limit,False),(1,limit,True)):
            previous_index=torch.where(indices==0,(count-1).clamp_min(0)[:,None],indices-1)
            previous=torch.gather(buffer,1,previous_index[:,:,None].expand(-1,-1,2))
            current=buffer
            pc=previous[:,:,coordinate];cc=current[:,:,coordinate]
            pi=pc<=bound if less else pc>=bound;ci=cc<=bound if less else cc>=bound
            active=indices<count[:,None]
            crossing=(pi!=ci)&active
            delta=cc-pc;fraction=(bound-pc)/torch.where(delta.abs()>1e-30,delta,torch.ones_like(delta))
            intersection=previous+(current-previous)*fraction[:,:,None]
            candidates=torch.stack((intersection,current),2).reshape(n,maximum*2,2)
            valid=torch.stack((crossing,ci&active),2).reshape(n,maximum*2)
            destination=(valid.long().cumsum(1)-1).clamp(0,maximum-1)
            new=torch.zeros_like(buffer)
            new.scatter_add_(1,destination[:,:,None].expand(-1,-1,2),torch.where(valid[:,:,None],candidates,torch.zeros_like(candidates)))
            buffer=new;count=valid.sum(1)
        valid=indices<count[:,None]
        uv=-buffer[:,:,1]/(buffer[:,:,0].clamp_min(c.camera_near)*tangent)
        low=torch.where(valid,uv,torch.full_like(uv,torch.inf)).amin(1)
        high=torch.where(valid,uv,torch.full_like(uv,-torch.inf)).amax(1)
        detected=(count>=3)&(high>=-1)&(low<=1)
        centre=self.rotate(object_xy-origin,-angle)
        u=(-centre[:,1]/(centre[:,0].clamp_min(c.camera_near)*tangent)).clamp(-1,1)
        depth=(centre[:,0]/c.camera_max_depth).clamp(0,1)
        return torch.stack((detected.to(self.dtype),torch.where(detected,u,0),torch.where(detected,depth,0)),-1)


class TorchMultiRobotEnv(VecEnv):
    """One process, one batched geometric state, N independent robot trials.

    VecEnv is only the SB3 interface: no DummyVecEnv loop and no subprocess
    environment simulation. Arm certificates use CUDA when requested; narrow finger audits stay CPU. Different robots never collide with each other.
    """
    reasons=('running','success','body_collision','finger_penetration','stopped_grasp','out_of_bounds','timeout','holding_failure','pickup_complete')
    reward_names=('reach','insertion','pickup','transport','success','collision','timeout','failure','finger_penetration','distance','time','heading','failure_tail')
    render_mode=None

    def __init__(self,config,num_robots=16,device='cpu',auto_reset=True,certification_device=None):
        if not isinstance(num_robots,int) or num_robots<1:raise ValueError('positive integer robot count required')
        self.c=config;self.compute_device=torch.device(device);self.auto_reset=auto_reset
        # These objects supply exactly the original reset distribution, certified
        # arm controllers and narrow-phase gripper audit; their .step is NEVER used.
        self.references=[PlanarGraspEnv(config,record=False) for _ in range(num_robots)]
        self.references[0].reset(seed=42)
        self.geometry=TensorGeometry(self.references[0],device)
        self.n=num_robots;self.dtype=self.geometry.dtype
        self.certification_device=torch.device(device if certification_device is None else certification_device)
        self.arm_certifier=None
        if self.certification_device.type=='cuda':
            from ..certificate_cache import get_certifier
            self.arm_certifier=get_certifier(self.references[0].arm,self.certification_device)
        super().__init__(num_robots,self.references[0].observation_space,self.references[0].action_space)
        t=self.geometry.tensor
        self.pose=t(np.zeros((self.n,3)));self.velocity=t(np.zeros((self.n,2)))
        self.wheel_names=('Left_Wheel','Right_Wheel');self.wheel_angles=t(np.zeros((self.n,2)))
        self.time=t(np.zeros(self.n));self.length=t(np.zeros(self.n));self.returns=t(np.zeros(self.n))
        self.previous_action=t(np.zeros((self.n,5)));self.object_xy=t(np.zeros((self.n,2)))
        self.object_yaw=t(np.zeros(self.n));self.opening=t(np.full(self.n,config.opening))
        self.reason=torch.zeros(self.n,device=self.compute_device,dtype=torch.long)
        self.gripper_state=self.reason.clone();self.detected=self.reason.bool();self.normal=self.reason.bool()
        self.penetration=self.reason.bool();self.escaped=self.reason.bool();self.progress=t(np.zeros(self.n));self.episode_steps=self.reason.clone()
        self.parts=torch.zeros((self.n,3),device=self.compute_device,dtype=torch.bool)
        self.grasp_speed=t(np.full(self.n,np.nan));self.grasp_time=t(np.full(self.n,np.nan))
        self.lower=t(self.references[0].arm.lower);self.upper=t(self.references[0].arm.upper)
        self.picked_up=self.reason.bool();self.carrying=self.reason.bool()
        self.delivered=self.reason.bool();self.placed=self.reason.bool()
        self.attached_relative=t(np.zeros((self.n,2)));self.attached_yaw=t(np.zeros(self.n))
        self.placement_elapsed=t(np.zeros(self.n));self.object_speed=t(np.zeros(self.n));self.object_angular_speed=t(np.zeros(self.n))
        self.pickup_only=self.reason.bool();self.episode_limit=t(np.full(self.n,config.duration))
        self.arrived=self.reason.bool();self.min_gap=t(np.full(self.n,np.inf));self.pre_grasp_lateral=t(np.full(self.n,np.nan));self.pre_grasp_heading_error=t(np.full(self.n,np.nan))
        self._actions=None;self.closed=False
        self.profile={'cpu_arm_s':0.,'cpu_finger_s':0.,'gpu_certificate_s':0.,'step_wall_s':0.,'agent_transitions':0,'calls':0,'finger_audits':0}
        self._needs_reset=np.ones(self.n,dtype=bool)
        self.seed(42);self.reset()

    def _read_arms(self):
        arms=[e.arm for e in self.references]
        # One contiguous host-to-device copy instead of nine small transfers.
        packed=np.stack([np.concatenate((a.q,a.qd,a.qdd,a.reference.q,
            a.reference.velocity,a.reference.acceleration,a.target,a.accepted_target,[a.remaining])) for a in arms])
        state=self.geometry.tensor(packed)
        self.q,self.qd,self.qdd,self.u,self.ud,self.ua,self.targets,self.accepted,self.remaining_plan = (
            *state[:,:-1].split([len(arms[0].q),len(arms[0].qd),len(arms[0].qdd),
                len(arms[0].reference.q),len(arms[0].reference.velocity),
                len(arms[0].reference.acceleration),len(arms[0].target),len(arms[0].accepted_target)],dim=1),state[:,-1])

    def _reset_indices(self,indices,seeds=None):
        for offset,index in enumerate(indices):
            env=self.references[index]
            with scope(**getattr(self,'_reset_log_context',{}).get(index,{})):
                _,info=env.reset(seed=None if seeds is None else seeds[offset])
            self.reset_infos[index]={'robot_index':index,**info}
            self.pose[index]=self.geometry.tensor(env.drive.base_pose)
            self.object_xy[index]=self.geometry.tensor(env.object_xy);self.object_yaw[index]=env.object_yaw
        ids=torch.as_tensor(indices,device=self.compute_device,dtype=torch.long)
        for field in (self.time,self.length,self.returns,self.reason,self.gripper_state,self.detected,self.normal,
                      self.penetration,self.escaped,self.progress,self.parts,self.wheel_angles,self.previous_action,self.velocity,self.episode_steps,
                      self.picked_up,self.carrying,self.delivered,self.placed,self.attached_relative,self.attached_yaw,
                      self.placement_elapsed,self.object_speed,self.object_angular_speed,self.arrived):
            field[ids]=0
        self.pre_grasp_lateral[ids]=torch.nan;self.pre_grasp_heading_error[ids]=torch.nan;self.min_gap[ids]=torch.inf
        self.opening[ids]=self.c.opening;self.grasp_speed[ids]=torch.nan;self.grasp_time[ids]=torch.nan
        self._needs_reset[indices]=False;self._read_arms()

    def reset(self):
        if any(self._options):raise ValueError('configuration and seed control initialization')
        self._reset_indices(list(range(self.n)),self._seeds)
        self._reset_seeds();self._reset_options()
        return self.observation().cpu().numpy()

    def state(self):
        tool,local_yaw,points=self.geometry.fk(self.q)
        ee=self.geometry.rotate(tool[:,:2],self.pose[:,2])+self.pose[:,:2]
        yaw=self.pose[:,2]+local_yaw
        attached_xy=ee+self.geometry.rotate(self.attached_relative,yaw)
        attached_yaw=yaw+self.attached_yaw
        self.object_xy=torch.where(self.carrying[:,None],attached_xy,self.object_xy)
        self.object_yaw=torch.where(self.carrying,torch.atan2(torch.sin(attached_yaw),torch.cos(attached_yaw)),self.object_yaw)
        relative=self.geometry.rotate(self.object_xy-ee,-yaw)
        return tool,local_yaw,points,ee,yaw,relative

    def observation(self,state=None):
        c=self.c;g=self.geometry;tool,local_yaw,points,ee,yaw,relative=self.state() if state is None else state
        norm=lambda a:2*(a-self.lower)/(self.upper-self.lower)-1
        body=g.rotate(self.object_xy-self.pose[:,:2],-self.pose[:,2])
        onehot=torch.nn.functional.one_hot(self.gripper_state,4).to(self.dtype)
        column=lambda a:a[:,None]
        values=torch.cat((self.velocity/g.tensor([c.max_speed,c.max_yaw_rate]),norm(self.u),self.ud/c.joint_speed,
            norm(self.targets),self.previous_action,tool[:,:2],body,relative,
            g.tensor(c.object_size[:2])[None,:].expand(self.n,-1)/.1,
            column(torch.sin(local_yaw)),column(torch.cos(local_yaw)),
            column(torch.sin(self.object_yaw-yaw)),column(torch.cos(self.object_yaw-yaw)),onehot,
            column(self.detected.to(self.dtype)),column(self.progress),column(self.opening/c.opening),
            column(points[:,4,2]-c.height),column(self.q[:,2]/(math.pi/2)),column(self.qd[:,2]/c.joint_speed),
            column(self.escaped.to(self.dtype)),
            column(((self.episode_limit-self.time)/c.duration).clamp_min(0)),g.lidar(self.pose).to(self.dtype),
            g.camera(ee,yaw,self.object_xy,self.object_yaw),self.ua/c.joint_acceleration,
            norm(self.accepted),column(self.remaining_plan/c.reference_max_seconds)),-1).float()
        values=torch.cat((values,goal_observation(c,self.pose,self.object_xy,self.carrying,self.placement_elapsed).float()),-1)
        if values.shape!=(self.n,96):raise RuntimeError('batched observation dimension')
        return values

    def step_async(self,actions):
        a=np.asarray(actions)
        if a.shape!=(self.n,5) or not np.isfinite(a).all():raise ValueError('finite (N,5) actions required')
        if self.auto_reset and self._needs_reset.any():raise RuntimeError('reset required for a finished trial')
        self._actions=self.geometry.tensor(a).clamp(-1,1)

    def step_wait(self):
        if self._actions is None:raise RuntimeError('step_async required')
        begin=time.perf_counter();c=self.c;g=self.geometry;a=self._actions;self._actions=None
        live=self.reason==0
        self.previous_action=torch.where(live[:,None],a,self.previous_action);self.episode_steps+=live.long()
        applied,target_cpu,remaining,totals=self._decode_actions(a)
        current_state=self.state()
        for _ in range(math.ceil(c.dt/c.arm_dt)):
            active=(remaining>1e-10)&(self.reason==0)
            active_ids=torch.nonzero(active,as_tuple=False).flatten().cpu().tolist()
            if not active_ids:break
            h=remaining.clamp(0,c.arm_dt);h_cpu=h.cpu().numpy()
            _,_,_,_,old_yaw,old_relative=current_state
            was_picked=self.picked_up.clone();old_object_xy=self.object_xy.clone();old_object_yaw=self.object_yaw.clone()
            old_insertion=torch.where(was_picked,0,entry_potential(c,old_relative,self.object_yaw-old_yaw))
            old_heading=torch.where(was_picked,0,heading_potential(old_relative))
            old_transport=torch.where(was_picked,goal_state(c,self.object_xy,self.object_yaw)[2],0)
            contacts=g.collision(self.pose,applied,h)&active[:,None];hit=contacts.any(-1)
            self._update_arm(active_ids,target_cpu,h_cpu)
            self._update_drive(active,applied,h)
            current_state=self.state()
            _,_,_,_,yaw,relative=current_state
            relative_yaw=self.object_yaw-yaw
            insertion=entry_potential(c,relative,relative_yaw)
            detector=g.sensor(relative,relative_yaw,self.opening)
            self.detected=torch.where(active&~hit,detector,self.detected)
            self._audit_grasp(active,hit,was_picked,relative,old_relative,old_yaw,relative_yaw,h_cpu)
            capture,valid_pickup=self._update_grasp_state(active,was_picked,hit,applied,relative,old_relative,yaw)
            object_speed=torch.linalg.vector_norm(self.object_xy-old_object_xy,dim=-1)/h.clamp_min(1e-30)
            yaw_change=self.object_yaw-old_object_yaw
            angular_speed=torch.atan2(torch.sin(yaw_change),torch.cos(yaw_change)).abs()/h.clamp_min(1e-30)
            self.object_speed=torch.where(active,object_speed,self.object_speed)
            self.object_angular_speed=torch.where(active,angular_speed,self.object_angular_speed)
            self.on_capture(valid_pickup,old_relative)
            transport_gap,transport_potential,delivered,outside=self._update_placement(active,applied,h,object_speed,angular_speed,hit)
            new_reason=self._check_termination(valid_pickup,delivered,outside,capture,hit)
            self.reason=torch.where(active,new_reason,self.reason);self.parts|=contacts
            delivered_now=active&(new_reason==1);self.delivered|=delivered_now
            placed_now=delivered_now&c.release_at_delivery;self.placed|=placed_now
            self.carrying&=~placed_now
            self.gripper_state=torch.where(placed_now,0,self.gripper_state)
            self.normal&=~placed_now;self.progress=torch.where(placed_now,0,self.progress)
            self.opening=torch.where(placed_now,c.opening,self.opening)
            self.object_speed=torch.where(placed_now,0,self.object_speed)
            self.object_angular_speed=torch.where(placed_now,0,self.object_angular_speed)
            rewards=self._compute_rewards(was_picked,valid_pickup,old_relative,relative,old_insertion,insertion,old_heading,old_transport,transport_potential,transport_gap,remaining,h,new_reason,active)
            rewards=torch.where(active[:,None],rewards,0);totals+=rewards;self.returns+=rewards.sum(-1)
            remaining-=h
        observations,reward_cpu,done,infos=self._build_infos(current_state,totals)
        observations=self._reset_finished(done,observations)
        self.profile['step_wall_s']+=time.perf_counter()-begin
        self.profile['agent_transitions']+=int(live.sum().detach().cpu());self.profile['calls']+=1
        return observations,reward_cpu.sum(-1).astype(np.float32),done,infos

    def _update_arm(self,active_ids,target_cpu,h_cpu):
        c=self.c
        arm_started=time.perf_counter()
        if self.arm_certifier is not None:
            # Replan all requesting robots together. Candidate acceptance and
            # interval subdivision occur on CUDA, with one return per batch.
            requests=[]
            for index in active_ids:
                arm=self.references[index].arm;target=target_cpu[index]
                retry=arm.plan is None and np.linalg.norm(target-arm.reference.q)>1e-7
                if arm.last_requested is None or not np.allclose(target,arm.last_requested,rtol=0,atol=1e-9) or retry:
                    requests.append(index)
            certificate_started=time.perf_counter()
            if requests:
                self.arm_certifier.replan_many([self.references[i].arm for i in requests],target_cpu[requests])
                for index in requests:self.references[index].arm.last_requested=target_cpu[index].copy()
            self.profile['gpu_certificate_s']+=time.perf_counter()-certificate_started
            arm_started=time.perf_counter()
            for index in active_ids:self.references[index].arm.advance(float(h_cpu[index]))
        else:
            for index in active_ids:self.references[index].arm.step(target_cpu[index],float(h_cpu[index]))
        self.profile['cpu_arm_s']+=time.perf_counter()-arm_started
        self._read_arms()

    def _audit_grasp(self,active,hit,was_picked,relative,old_relative,old_yaw,relative_yaw,h_cpu):
        c=self.c;g=self.geometry
        # Exact circle bound: every finger/cavity point lies inside radius R.
        # Outside R+object radius, the entire relative swept object is disjoint.
        segment=relative-old_relative
        fraction=(-(old_relative*segment).sum(-1)/segment.square().sum(-1).clamp_min(1e-30)).clamp(0,1)
        nearest=old_relative+fraction[:,None]*segment
        radius=math.hypot(c.finger_length/2+c.finger_thickness,c.opening/2+c.finger_thickness)
        radius+=math.hypot(*c.object_size[:2])/2+1e-8
        near=active&~hit&~was_picked&(nearest.square().sum(-1)<=radius**2)
        near_ids=torch.nonzero(near,as_tuple=False).flatten().cpu().tolist()
        if near_ids:
            finger_started=time.perf_counter()
            rows=torch.stack((old_relative[:,0],old_relative[:,1],self.object_yaw-old_yaw,
                relative[:,0],relative[:,1],relative_yaw),-1)[near_ids].cpu().numpy()
            for index,row in zip(near_ids,rows):
                gripper=self.references[index].gripper
                gripper.prime(row[:2],row[2])
                gripper.update(row[3:5],row[5],float(h_cpu[index]))
                self.gripper_state[index]=gripper.states.index(gripper.state)
                self.normal[index]=gripper.normal_entry;self.penetration[index]=gripper.penetration is not None
                self.escaped[index]=gripper.escaped
                self.opening[index]=gripper.opening;self.progress[index]=gripper.progress
                self.detected[index]=gripper.detected
            self.profile['cpu_finger_s']+=time.perf_counter()-finger_started
            self.profile['finger_audits']+=len(near_ids)

    def _check_termination(self,valid_pickup,delivered,outside,capture,hit):
        c=self.c
        new_reason=torch.zeros_like(self.reason)
        new_reason=torch.where(self.time>=self.episode_limit-1e-9,6,new_reason)
        new_reason=torch.where(valid_pickup&self.pickup_only,8,new_reason)
        new_reason=torch.where(delivered,1,new_reason)
        new_reason=torch.where(outside,5,new_reason)
        new_reason=torch.where(capture&~valid_pickup,4,new_reason)
        lost=self.picked_up&~self.delivered&(~self.carrying|(self.gripper_state!=2)|~self.normal)
        new_reason=torch.where(lost,7,new_reason)
        new_reason=torch.where(self.penetration,3,new_reason)
        new_reason=torch.where(hit,2,new_reason)
        return new_reason

    def _compute_rewards(self,was_picked,valid_pickup,old_relative,relative,old_insertion,insertion,old_heading,old_transport,transport_potential,transport_gap,remaining,h,new_reason,active):
        c=self.c
        insertion=torch.where(self.picked_up,0,insertion)
        transport_potential=torch.where(self.picked_up,transport_potential,0)
        final_substep=(remaining-h<=1e-10)|(new_reason!=0)
        insertion_correction=torch.where(new_reason!=0,-insertion,(c.gamma-1)*insertion)
        transport_correction=torch.where(new_reason!=0,-transport_potential,(c.gamma-1)*transport_potential)
        insertion_reward=c.reward_insertion*(insertion-old_insertion+torch.where(final_substep,insertion_correction,0))
        transport_reward=c.reward_transport*(transport_potential-old_transport+torch.where(final_substep,transport_correction,0))
        heading=torch.where(self.picked_up,0,heading_potential(relative))
        heading_correction=torch.where(new_reason!=0,-heading,(c.gamma-1)*heading)
        heading_reward=c.reward_heading*(heading-old_heading+torch.where(final_substep,heading_correction,0))
        active_distance=torch.where(self.picked_up&~self.pickup_only,transport_gap,torch.linalg.vector_norm(relative,dim=-1))
        rewards=torch.stack((torch.where(was_picked,0,c.reward_reach*(torch.linalg.vector_norm(old_relative,dim=-1)-torch.linalg.vector_norm(relative,dim=-1))),
            insertion_reward,torch.where(valid_pickup,c.reward_pickup,0),transport_reward,
            torch.where(new_reason==1,c.reward_success,0),torch.where(new_reason==2,c.reward_collision,0),
            torch.where(new_reason==6,c.reward_timeout,0),torch.where((new_reason==4)|(new_reason==5)|(new_reason==7),c.reward_failure,0),
            torch.where(new_reason==3,c.reward_penetration,0),
            -c.reward_distance*active_distance.clamp_max(c.distance_cost_cap)*h,-c.reward_time*h,heading_reward,torch.zeros_like(h)),-1)
        rewards=self._augment_rewards(rewards,new_reason,active)
        return rewards

    def _build_infos(self,current_state,totals):
        c=self.c;g=self.geometry
        observations=self.observation(current_state).cpu().numpy()
        transport_gap,supported,_=goal_state(c,self.object_xy,self.object_yaw)
        packed=torch.cat((self.pose,self.velocity,self.time[:,None],self.length[:,None],self.returns[:,None],
            self.grasp_speed[:,None],self.grasp_time[:,None],torch.linalg.vector_norm(current_state[-1],dim=-1)[:,None],self.object_xy,self.object_yaw[:,None],
            self.picked_up[:,None].to(self.dtype),self.delivered[:,None].to(self.dtype),self.placed[:,None].to(self.dtype),
            self.placement_elapsed[:,None],transport_gap[:,None],supported[:,None].to(self.dtype),
            self.object_speed[:,None],self.object_angular_speed[:,None],self.arrived[:,None].to(self.dtype),
            self.min_gap[:,None],self.pre_grasp_lateral[:,None],self.episode_limit[:,None],heading_error(current_state[-1])[:,None],self.pre_grasp_heading_error[:,None],
            self.carrying[:,None].to(self.dtype),self.normal[:,None].to(self.dtype),self.gripper_state[:,None].to(self.dtype)), -1).cpu().numpy()
        reason=self.reason.cpu().numpy();parts=self.parts.cpu().numpy();reward_cpu=totals.cpu().numpy();episode_steps=self.episode_steps.cpu().numpy()
        done=reason!=0;infos=[]
        for index in range(self.n):
            gripper=self.references[index].gripper;r=int(reason[index])
            picked,delivered,placed=map(bool,packed[index,14:17])
            if placed:
                gripper.attached_relative=None;gripper.attached_relative_yaw=None
                gripper.geometric_grasp=False;gripper.closed=False;gripper.state='OPEN';gripper.opening=c.opening
                gripper.normal_entry=False;gripper.progress=0.
            info={'robot_index':index,'reason':self.reasons[r],'success':r==1,'collision':r==2,
                'collision_parts':[name for name,yes in zip(g.names,parts[index]) if yes],
                'gripper':gripper.states[int(packed[index,30])],'normal_entry':bool(packed[index,29]),
                'ever_normal_entry':gripper.entry_state['entry_count']>0,
                'normal_entry_count':gripper.entry_state['entry_count'],'normal_exit_count':gripper.entry_state['exit_count'],
                'post_entry_contact':gripper.entry_state['post_entry_contact'],
                'ever_post_entry_contact':gripper.entry_state.get('ever_post_entry_contact',False),
                'finger_penetration':gripper.penetration,'geometric_grasp':gripper.geometric_grasp,
                'detected':bool((0. if getattr(self,'sensor_observations',False) else observations[index,32])),'closure_complete':gripper.closed,

                'physical_grasp':False,'object_attached':bool(packed[index,28]),
                'pickup_success':picked,'delivered':delivered,'placed':placed,
                'task_phase':'placed' if placed else 'delivered' if delivered else 'transport' if picked else 'pickup',
                'object_pose_world':list(map(float,packed[index,11:14])),
                'destination_table_pose':list(c.destination_table_pose),'transport_distance_m':float(packed[index,18]),
                'destination_supported':bool(packed[index,19]),'placement_elapsed_s':float(packed[index,17]),
                'object_speed_m_s':float(packed[index,20]),'object_angular_speed_rad_s':float(packed[index,21]),
                'camera_detected':bool((0. if getattr(self,'sensor_observations',False) else observations[index,76])),'camera_u':float((0. if getattr(self,'sensor_observations',False) else observations[index,77])),
                'camera_depth':float((0. if getattr(self,'sensor_observations',False) else observations[index,78])),
                'grasp_rule':'instant_front_entry','closure_mode':'instant_symbolic',
                'grasp_speed_m_s':None if np.isnan(packed[index,8]) else float(packed[index,8]),
                'grasp_time_s':None if np.isnan(packed[index,9]) else float(packed[index,9]),
                'duration_s':float(packed[index,5]),'path_length_m':float(packed[index,6]),
                'episode_return':float(packed[index,7]),'ee_distance_m':float(packed[index,10]),
                'reward_components':dict(zip(self.reward_names,map(float,reward_cpu[index]))),
                'reference_diagnostics':dict(self.references[index].arm.audit),
                'terminated':bool(r!=0),'truncated':False,'TimeLimit.truncated':False,
                'arrived':bool(packed[index,22]),'minimum_destination_distance_m':float(packed[index,23]),
                'pre_grasp_lateral_m':None if np.isnan(packed[index,24]) else float(packed[index,24]),
                'episode_deadline_s':float(packed[index,25]),
                'gripper_target_angle_error_rad':None if picked else float(packed[index,26]),
                'pre_contact_heading_error_rad':None if np.isnan(packed[index,27]) else float(packed[index,27]),
                'left_finger_penetration':bool(gripper.penetration and gripper.penetration.get('part')=='left'),
                'right_finger_penetration':bool(gripper.penetration and gripper.penetration.get('part')=='right'),
                'root_penetration':bool(gripper.penetration and gripper.penetration.get('part')=='root')}
            if done[index]:
                info['terminal_observation']=observations[index].copy()
                info['episode']={'r':float(packed[index,7]),'l':int(episode_steps[index])}
            self._augment_info(index,info,bool(done[index]))
            infos.append(info)
        return observations,reward_cpu,done,infos

    def _reset_finished(self,done,observations):
        if done.any():
            indices=np.flatnonzero(done).tolist()
            if self.auto_reset:
                self._reset_indices(indices)
                refreshed=self.observation().cpu().numpy()
                observations[indices]=refreshed[indices]
            else:self._needs_reset[indices]=True
        return observations

    def _update_drive(self,active,applied,h):
        g=self.geometry
        drive=self.references[0].drive
        rates=torch.stack((applied[:,0]-applied[:,1]*drive.track/2,applied[:,0]+applied[:,1]*drive.track/2),-1)
        rates=rates*g.tensor([drive.wheel_signs[k]/drive.wheel_radius for k in self.wheel_names])
        self.wheel_angles+=torch.where(active[:,None],rates*h[:,None],0)
        self.pose=torch.where(active[:,None],g.predict(self.pose,applied,h),self.pose)
        self.velocity=torch.where(active[:,None],applied,self.velocity)
        self.time+=torch.where(active,h,0);self.length+=torch.where(active,applied[:,0].abs()*h,0)

    def _update_grasp_state(self,active,was_picked,hit,applied,relative,old_relative,yaw):
        c=self.c
        capture=active&~was_picked&(self.gripper_state==2)&~hit&~self.penetration
        valid_pickup=capture&(applied[:,0]>=c.minimum_grasp_speed)
        self.attached_relative=torch.where(valid_pickup[:,None],relative,self.attached_relative)
        self.attached_yaw=torch.where(valid_pickup,self.object_yaw-yaw,self.attached_yaw)
        self.picked_up|=valid_pickup;self.carrying|=valid_pickup
        self.grasp_speed=torch.where(capture,applied[:,0],self.grasp_speed)
        self.grasp_time=torch.where(capture,self.time,self.grasp_time)
        self.pre_grasp_lateral=torch.where(capture|(active&self.penetration),old_relative[:,1],self.pre_grasp_lateral)
        self.pre_grasp_heading_error=torch.where(capture|(active&self.penetration),heading_error(old_relative),self.pre_grasp_heading_error)
        return capture,valid_pickup

    def _update_placement(self,active,applied,h,object_speed,angular_speed,hit):
        c=self.c
        transport_gap,supported,transport_potential=goal_state(c,self.object_xy,self.object_yaw)
        self.min_gap=torch.where(active,torch.minimum(self.min_gap,transport_gap),self.min_gap)
        inside=(self.pose[:,0]>c.workspace[0])&(self.pose[:,0]<c.workspace[1])&(self.pose[:,1]>c.workspace[2])&(self.pose[:,1]<c.workspace[3])
        self.arrived|=active&self.carrying&supported&~hit&~self.penetration&inside
        stable=self.carrying&supported&(applied[:,0].abs()<=c.placement_speed)&(applied[:,1].abs()<=c.placement_angular_speed)
        stable&=(object_speed<=c.placement_speed)&(angular_speed<=c.placement_angular_speed)
        self.placement_elapsed=torch.where(active,torch.where(stable,self.placement_elapsed+h,0),self.placement_elapsed)
        delivered=active&self.carrying&(self.placement_elapsed>=c.placement_hold_seconds-1e-9)
        xmin,xmax,ymin,ymax=c.workspace;x,y=self.pose[:,0],self.pose[:,1]
        outside=(x<=xmin)|(x>=xmax)|(y<=ymin)|(y>=ymax)
        return transport_gap,transport_potential,delivered,outside

    def _decode_actions(self,a):
        c=self.c;g=self.geometry
        duration=(self.episode_limit-self.time).clamp(0,c.dt)
        desired=torch.stack((a[:,0]*c.max_speed if c.allow_reverse else (a[:,0]+1)*c.max_speed/2,a[:,1]*c.max_yaw_rate),-1)
        limits=g.tensor([c.acceleration,c.angular_acceleration])*duration[:,None]
        applied=self.velocity+torch.maximum(torch.minimum(desired-self.velocity,limits),-limits)
        targets=self.lower+(a[:,2:]+1)*(self.upper-self.lower)/2
        target_cpu=targets.cpu().numpy()
        remaining=duration.clone();totals=g.tensor(np.zeros((self.n,len(self.reward_names))))
        return applied,target_cpu,remaining,totals

    def _augment_rewards(self,rewards,new_reason,active):
        """Subclass hook before accumulation and terminal observation capture."""
        return rewards

    def _augment_info(self,index,info,done):
        pass

    def get_attr(self,attr_name,indices=None):
        ids=self._get_indices(indices)
        if attr_name=='render_mode':return [None for _ in ids]
        if attr_name=='compute_device':return [str(self.compute_device) for _ in ids]
        return [getattr(self.references[i],attr_name) for i in ids]

    def set_attr(self,attr_name,value,indices=None):
        raise NotImplementedError('Set task parameters through the immutable configuration')

    def env_method(self,method_name,*method_args,indices=None,**method_kwargs):
        if method_name=='get_profile':return [dict(self.profile) for _ in self._get_indices(indices)]
        if method_name=='render':return [None for _ in self._get_indices(indices)]
        raise NotImplementedError('Direct per-robot mutation would desynchronize batched state')

    def env_is_wrapped(self,wrapper_class,indices=None):return [False for _ in self._get_indices(indices)]
    def get_images(self):return [None]*self.n
    def close(self):
        for env in self.references:env.close()
        self.closed=True
