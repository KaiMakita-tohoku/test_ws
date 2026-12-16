"""A full rollout is one driver graph launch, with one reusable child per tick."""
import ctypes
from contextlib import contextmanager


class RepeatedCudaGraph:
    def __init__(self, child_graph, steps):
        self.driver=ctypes.CDLL('libcuda.so.1')
        self.graph=ctypes.c_void_p()
        self.executable=ctypes.c_void_p()
        ptr=ctypes.c_void_p
        size=ctypes.c_size_t
        self._call('cuGraphCreate',[ctypes.POINTER(ptr),ctypes.c_uint],
                   ctypes.byref(self.graph),0)
        try:
            previous=None
            for _ in range(steps):
                node=ptr()
                self._call('cuGraphAddChildGraphNode',
                           [ctypes.POINTER(ptr),ptr,ctypes.POINTER(ptr),size,ptr],
                           ctypes.byref(node),self.graph,
                           ctypes.byref(previous) if previous is not None else None,
                           int(previous is not None),ptr(child_graph))
                previous=node
            self._call('cuGraphInstantiateWithFlags',[ctypes.POINTER(ptr),ptr,ctypes.c_ulonglong],
                       ctypes.byref(self.executable),self.graph,0)
        except BaseException:
            self.close()
            raise

    def _call(self,name,types,*args):
        fn=getattr(self.driver,name)
        fn.argtypes=types
        fn.restype=ctypes.c_int
        result=fn(*args)
        if result:
            raise RuntimeError(f'{name} failed with CUDA driver error {result}')

    def launch(self,stream):
        ptr=ctypes.c_void_p
        self._call('cuGraphLaunch',[ptr,ptr],self.executable,ptr(stream.cuda_stream))

    def close(self):
        ptr=ctypes.c_void_p
        if self.executable:
            self._call('cuGraphExecDestroy',[ptr],self.executable)
            self.executable=ptr()
        if self.graph:
            self._call('cuGraphDestroy',[ptr],self.graph)
            self.graph=ptr()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class RolloutGraph:
    ADAPTER_FIELDS=('stats','arm_counts','arm_errors','histogram','events',
                    'fault_code','fault_step','fault_action','gripper_counts',
                    'minimum_speed','negative_speed_substeps')

    def __init__(self,trainer):
        self.trainer=trainer
        self.adapter=trainer.env
        self.env=self.adapter.env
        device=trainer.device
        steps=trainer.config.steps
        lanes=self.env.num_envs
        self.policy_noise=torch.empty((steps,lanes,*self.env.action_space.shape),device=device)
        self.reset_noise=torch.empty((steps,lanes,32,6),device=device,dtype=torch.float64)
        self.index=torch.zeros(1,device=device,dtype=torch.long)
        self.observation=trainer.obs.clone()
        self.storage={
            'obs':torch.empty((steps,*trainer.obs.shape),device=device),
            'action':torch.empty_like(self.policy_noise),
        }
        for key in ('reward','value','logp','next_value','terminated','truncated'):
            self.storage[key]=torch.empty((steps,lanes),device=device,
                dtype=torch.bool if key in ('terminated','truncated') else torch.float32)
        self.slots=state_slots(self.env)+[(self.adapter,k) for k in self.ADAPTER_FIELDS]
        self.inputs=[getattr(obj,key).clone() for obj,key in self.slots]
        self.diagnostics={name:clone_tree(getattr(self.adapter,name))
                          for name in ('before_fault','after_fault')}
        self.graph=None

    @contextmanager
    def bound_state(self):
        original=[getattr(obj,key) for obj,key in self.slots]
        diagnostics={name:getattr(self.adapter,name) for name in self.diagnostics}
        original_index=self.adapter.index
        for (obj,key),value in zip(self.slots,self.inputs):
            setattr(obj,key,value)
        for name,value in self.diagnostics.items():
            setattr(self.adapter,name,{g:dict(row) for g,row in value.items()})
        self.adapter.index=self.index.reshape(())
        try:
            yield
        finally:
            self.env.rollout_reset_noise=None
            for (obj,key),value in zip(self.slots,original):
                setattr(obj,key,value)
            for name,value in diagnostics.items():
                setattr(self.adapter,name,value)
            self.adapter.index=original_index

    def tick(self):
        trainer=self.trainer
        obs=self.observation
        noise=torch.index_select(self.policy_noise,0,self.index)[0]
        self.env.rollout_reset_noise=torch.index_select(self.reset_noise,0,self.index)[0]
        policy=trainer.policy
        latent_pi,latent_vf=policy.mlp_extractor(policy.extract_features(obs))
        mean=policy.action_net(latent_pi)
        std=policy.log_std.exp()
        action=mean+std*noise
        logp=(-(action-mean).square()/(2*std.square())-policy.log_std
              -math.log(math.sqrt(2*math.pi))).sum(-1)
        value=policy.value_net(latent_vf).flatten()
        future,reward,terminated,truncated,terminal,_=self.adapter.step(action.clamp(-1,1))
        next_value=policy.predict_values(terminal).flatten()
        # adapter.index aliases the device counter but step advances by out-of-place addition.
        for name,val in zip(('obs','action','value','logp','reward','terminated',
                             'truncated','next_value'),
                            (obs,action,value,logp,reward,terminated,truncated,next_value)):
            self.storage[name].index_copy_(0,self.index,val.unsqueeze(0))
        self.observation.copy_(future)
        for (obj,key),dest in zip(self.slots,self.inputs):
            source=getattr(obj,key)
            if source is not dest:
                dest.copy_(source)
                setattr(obj,key,dest)
        for name,groups in self.diagnostics.items():
            source=getattr(self.adapter,name)
            for group,row in groups.items():
                for key,dest in row.items():
                    dest.copy_(source[group][key])
                    source[group][key]=dest
        self.index.add_(1)
        self.adapter.index=self.index.reshape(())

    def seed_buffers(self):
        self.index.zero_()
        self.observation.copy_(self.trainer.obs)
        for (obj,key),dest in zip(self.slots,self.inputs):
            dest.copy_(getattr(obj,key))
        for name,groups in self.diagnostics.items():
            source=getattr(self.adapter,name)
            for group,row in groups.items():
                for key,dest in row.items():
                    dest.copy_(source[group][key])

    def capture(self):
        device=self.env.device
        active=torch.cuda.current_stream(device)
        stream=torch.cuda.Stream(device=device)
        stream.wait_stream(active)
        with torch.cuda.stream(stream):
            self.seed_buffers()
            with self.bound_state():
                self.tick()
        active.wait_stream(stream)
        self.seed_buffers()
        child=torch.cuda.CUDAGraph(keep_graph=True)
        with self.bound_state(),torch.cuda.graph(child,stream=stream):
            self.tick()
        self.child=child
        with torch.cuda.device(device):
            self.graph=RepeatedCudaGraph(child.raw_cuda_graph(),self.trainer.config.steps)

    @torch.no_grad()
    def collect(self, *, policy_noise=None, reset_noise=None, capture=True):
        trainer=self.trainer
        device=self.env.device
        trainer.policy.set_training_mode(False)
        if policy_noise is None:
            self.policy_noise.normal_()
        else:
            self.policy_noise.copy_(policy_noise)
        if reset_noise is None:
            self.reset_noise.uniform_(-1.,1.,generator=self.env.generator)
        else:
            self.reset_noise.copy_(reset_noise)
        if capture and self.graph is None:
            self.capture()
        self.seed_buffers()
        if capture:
            self.graph.launch(torch.cuda.current_stream(device))
        else:
            with self.bound_state():
                for _ in range(trainer.config.steps):
                    self.tick()
        for (obj,key),value in zip(self.slots,self.inputs):
            getattr(obj,key).copy_(value)
        for name,groups in self.diagnostics.items():
            target=getattr(self.adapter,name)
            for group,row in groups.items():
                for key,val in row.items():
                    target[group][key].copy_(val)
        trainer.obs.copy_(self.observation)
        trainer.steps+=trainer.config.steps*self.env.num_envs
        trainer.rollouts+=1
        self.adapter.index=trainer.config.steps
        adv,ret=triton_gae(self.storage,trainer.config.gamma,trainer.config.gae) if capture else gae(
            *(self.storage[k] for k in ('reward','value','next_value','terminated','truncated')),
            trainer.config.gamma,trainer.config.gae)
        return self.storage,adv,ret,[]
