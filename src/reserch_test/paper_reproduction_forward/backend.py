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
            original = [getattr(obj, key) for obj, key in slots]
            self.inputs = [x.clone() for x in original]
            self.action = action.clone()
            rng = env.generator.get_state()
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
                env.generator.set_state(rng)
                graph = torch.cuda.CUDAGraph()
                graph.register_generator_state(env.generator)
                for (obj, key), value in zip(slots, self.inputs):
                    setattr(obj, key, value)
                with torch.cuda.graph(graph, stream=stream):
                    self.outputs = clone_tree(self.step(self.action, record_fault=True))
                    next_state = [getattr(obj, key) for obj, key in slots]
                    for destination, source in zip(self.inputs, next_state):
                        if destination is not source:
                            destination.copy_(source)
                for (obj, key), value in zip(slots, self.inputs):
                    setattr(obj, key, value)
                self.graph = graph
            except Exception:
                for (obj, key), value in zip(slots, original):
                    setattr(obj, key, value)
                env.generator.set_state(rng)
                raise
        self.action.copy_(action)
        self.graph.replay()
        return self.outputs


def enable_backend(env, backend):
    if backend == 'EAGER':
        return
    if env.device.type != 'cuda':
        raise ValueError('Accelerated backends require CUDA')
    if backend in ('COMPILE', 'FUSED'):
        # Compile the expensive, fixed-shape pieces independently. Keep
        # generator sampling and reporting outside the compiled regions.
        def compile_kernel(fn):
            return torch.compile(fn, fullgraph=True, dynamic=False,
                                 options={'triton.cudagraphs': False})
        env.arm.step = compile_kernel(env.arm.step)
        env.sweep.audit = compile_kernel(env.sweep.audit)
        env.drive.substep = compile_kernel(env.drive.substep)
        env.clearance = compile_kernel(env.clearance)
    if backend == 'CUDA_GRAPH':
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
            ended = tl.load(terminated + i, mask, 0)
            timeout = tl.load(truncated + i, mask, 0)
            delta = r + gamma * nv * (~ended).to(tl.float32) - v
            accumulator = delta + (gamma * lam) * (~(ended | timeout)).to(tl.float32) * accumulator
            tl.store(adv + i, accumulator, mask)
            tl.store(ret + i, accumulator + v, mask)


def enable_optimizer(trainer, backend):
    if backend not in ('CUDA_GRAPH','FUSED'):
        return
    optimizer=trainer.policy.optimizer
    for group in optimizer.param_groups:
        group['capturable']=True
        group['fused']=backend=='FUSED'
        for parameter in group['params']:
            state=optimizer.state[parameter]
            if not state:
                state.update(step=parameter.new_zeros((),dtype=torch.float32),
                             exp_avg=torch.zeros_like(parameter),
                             exp_avg_sq=torch.zeros_like(parameter))
            else:
                state['step']=state['step'].to(parameter.device)
    if backend=='CUDA_GRAPH':
        trainer.graph_optimizer={}


def optimizer_minibatch(trainer, batch):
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
    size=len(batch[0])
    if size not in graphs:
        buffers=tuple(x.clone() for x in batch)
        stream=torch.cuda.Stream(device=trainer.device)
        caller=torch.cuda.current_stream(trainer.device)
        stream.wait_stream(caller)
        with torch.cuda.stream(stream):
            update(buffers,step=False)
        caller.wait_stream(stream)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):
            metrics=update(buffers,step=True)
        graphs[size]=(graph,buffers,metrics)
    graph,buffers,metrics=graphs[size]
    for dst,src in zip(buffers,batch):
        dst.copy_(src)
    graph.replay()
    return metrics
