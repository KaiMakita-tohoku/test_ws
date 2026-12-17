"""CUDA Graph execution of the batched A/B environment step.

The captured graph launches the same kernels as eager execution, so on the same
device the transitions are bit-identical. Only Python dispatch, kernel-launch
overhead and per-step host-to-device constant copies are removed.
"""
import torch

_CONSTANTS = {}


def use_graph(device):
    """EXECUTION_BACKEND='GRAPH' (Notebook setting) on a CUDA device."""
    return globals().get('EXECUTION_BACKEND', 'EAGER') == 'GRAPH' and torch.device(device).type == 'cuda'


def const(like, values):
    """Device constant cached per (device, dtype, values); no host copy after first use."""
    key = (like.device, like.dtype, values)
    value = _CONSTANTS.get(key)
    if value is None:
        if like.device.type == 'cuda' and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(f'Constant {values} first requested during CUDA graph capture')
        value = _CONSTANTS[key] = torch.tensor(values, dtype=like.dtype, device=like.device)
    return value


def sweep_scan_table(device):
    """Next (entry, departing, failed) for every state and per-tick input combination.

    Index bits: 1 entry, 2 departing, 4 failed, 8 live-before-failure (active, near,
    no overflow, tick<=count), 16 front, 32 reentry, 64 crossing, 128 inside, 256 touching.
    The body is the original FingerSweep.audit recurrence, evaluated on Python booleans.
    """
    table = []
    for code in range(512):
        entry, departing, failed, base, front, reentry, crossing, inside, touching = (
            bool(code >> bit & 1) for bit in range(9))
        live = base and not failed
        invalid = live and not entry and departing and not front and reentry
        departing_update = live and not entry and departing and not front and not reentry
        working = live and not entry and (not departing or front)
        hit = working and crossing
        failed = failed or invalid or hit
        leaving = live and entry and not inside
        departing = (departing and not (working or (departing_update and not touching))) or leaving
        entry = (entry and not leaving) or (working and front and not hit)
        table.append(int(entry) + 2 * int(departing) + 4 * int(failed))
    return torch.tensor(table, dtype=torch.long, device=device)


def _state_objects(env):
    return (env, env.drive, env.arm, env.sweep)


def _tensor_slots(env):
    return [(obj, name) for obj in _state_objects(env)
            for name, value in vars(obj).items() if isinstance(value, torch.Tensor)]


def _clone_tree(x):
    if isinstance(x, torch.Tensor):
        return x.clone()
    if isinstance(x, dict):
        return {k: _clone_tree(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return type(x)(_clone_tree(v) for v in x)
    return x


class GraphStep:
    """env.step(action, record_fault=...) replayed from one CUDA graph.

    Every tensor attribute of the environment, drive, arm and sweep is bound to a
    static buffer. The graph reads those buffers and writes the next state back
    into them. If code outside the graph replaces an attribute (reset, restore,
    load_checkpoint), the next call copies the new value into the buffer and
    rebinds it. Python-level parameters (reward weights, config, curriculum
    rules) are baked in at capture and checked on every call.
    """

    def __init__(self, env, *, record_fault=False, warmup=3):
        if env.device.type != 'cuda':
            raise RuntimeError('GraphStep requires a CUDA environment')
        self.env, self.record_fault = env, record_fault
        self.weights = dict(env.reward_weights)
        device = env.device
        before = {(id(o), n): getattr(o, n).clone() for o, n in _tensor_slots(env)}
        rng = env.generator.get_state()
        default_rng = torch.cuda.get_rng_state(device)
        self.action = torch.zeros((env.num_envs, *env.action_space.shape), device=device)
        # Warm up on a side stream (cuBLAS handles, constant cache), then undo the steps.
        side = torch.cuda.Stream(device)
        side.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(side):
            for _ in range(warmup):
                env.step(self.action, record_fault=record_fault)
        torch.cuda.current_stream(device).wait_stream(side)
        torch.cuda.synchronize(device)
        self.slots = _tensor_slots(env)
        self.buffers = []
        for obj, name in self.slots:
            saved = before.get((id(obj), name))
            buffer = saved if saved is not None else getattr(obj, name).clone()
            setattr(obj, name, buffer)
            self.buffers.append(buffer)
        env.generator.set_state(rng)
        torch.cuda.set_rng_state(default_rng, device)
        # Generator seeds and offsets are read at replay (PyTorch >= 2.15 tracks them for
        # every generator), so reset(seed=...) and set_state() after capture are honoured.
        self.graph = torch.cuda.CUDAGraph()
        buffer_ids = {id(b) for b in self.buffers}
        with torch.cuda.graph(self.graph):
            outputs = _clone_tree(env.step(self.action, record_fault=record_fault))
            current = [getattr(o, n) for o, n in self.slots]
            # A slot may now hold another slot's buffer; copy it before any buffer is overwritten.
            current = [c.clone() if id(c) in buffer_ids and c is not b else c
                       for c, b in zip(current, self.buffers)]
            for (obj, name), value, buffer in zip(self.slots, current, self.buffers):
                if value is not buffer:
                    if value.shape != buffer.shape or value.dtype != buffer.dtype:
                        raise RuntimeError(f'{type(obj).__name__}.{name} changed shape or dtype inside step')
                    buffer.copy_(value)
                setattr(obj, name, buffer)
        self.outputs = outputs
        self.replays = 0

    def rebind(self):
        """Pull attributes replaced outside the graph back into the static buffers."""
        for (obj, name), buffer in zip(self.slots, self.buffers):
            value = getattr(obj, name)
            if value is not buffer:
                if value.shape != buffer.shape or value.dtype != buffer.dtype:
                    raise RuntimeError(f'{type(obj).__name__}.{name}: incompatible replacement')
                buffer.copy_(value)
                setattr(obj, name, buffer)

    def step(self, action, *, record_fault=None):
        if record_fault is not None and record_fault != self.record_fault:
            raise ValueError('record_fault differs from the captured graph')
        if self.env.reward_weights != self.weights:
            raise RuntimeError('Reward weights changed after CUDA graph capture')
        self.rebind()
        self.action.copy_(action)
        self.graph.replay()
        self.replays += 1
        # Outputs live in graph memory and are overwritten by the next replay.
        return _clone_tree(self.outputs)


class GraphUpdate:
    """One PPO minibatch (forward, backward, gradient clipping, logged statistics) as a CUDA graph.

    Matches LoggedTrainer.update: the same randperm per epoch, the same loss and clip, then
    the unchanged eager Adam step. Gradients are written into static tensors by every replay,
    so zero_grad is not needed; if anything replaces param.grad, it is rebound before replay.
    """

    def __init__(self, trainer, total, loss_fn, warmup=2):
        cfg, policy = trainer.config, trainer.policy
        if total % cfg.batch:
            raise ValueError('GraphUpdate needs rollout size divisible by the minibatch size')
        device = trainer.device
        obs_dim = trainer.env.observation_space.shape[0]
        act_dim = trainer.env.action_space.shape[0]
        self.trainer, self.total = trainer, total
        self.obs = torch.zeros((total, obs_dim), device=device)
        self.actions = torch.zeros((total, act_dim), device=device)
        self.old = torch.zeros(total, device=device)
        self.adv = torch.zeros(total, device=device)
        self.ret = torch.zeros(total, device=device)
        self.idx = torch.arange(cfg.batch, device=device)
        self.sums = self.obs.new_zeros(5)
        self.params = [p for p in policy.parameters() if p.requires_grad]
        validate = torch.distributions.Distribution._validate_args
        torch.distributions.Distribution.set_default_validate_args(False)
        try:
            policy.set_training_mode(True)

            def body():
                p, v, ratio, entropy, log_ratio = loss_fn(
                    policy, self.obs[self.idx], self.actions[self.idx], self.old[self.idx],
                    self.adv[self.idx], self.ret[self.idx], cfg.clip, return_log_ratio=True)
                (p + .5 * v).backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), .5)
                with torch.no_grad():
                    log_ratio64 = log_ratio.double()
                    kl = (torch.expm1(log_ratio64) - log_ratio64).mean()
                    clip = (ratio.sub(1.).abs() > cfg.clip).float().mean()
                    self.sums += torch.stack((p, v, entropy.mean(), kl, clip))

            side = torch.cuda.Stream(device)
            side.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(side):
                for _ in range(warmup):  # parameters are not stepped during warmup
                    policy.optimizer.zero_grad(set_to_none=True)
                    body()
            policy.optimizer.zero_grad(set_to_none=True)
            self.graph = torch.cuda.CUDAGraph()
            # Capture on the warmup stream so autograd's AccumulateGrad nodes share one stream.
            with torch.cuda.graph(self.graph, stream=side):
                body()
            torch.cuda.current_stream(device).wait_stream(side)
        finally:
            torch.distributions.Distribution.set_default_validate_args(validate)
        self.grads = [p.grad for p in self.params]
        if any(g is None for g in self.grads):
            raise RuntimeError('A trainable parameter received no gradient during capture')

    def update(self, storage, advantage, returns):
        cfg, trainer = self.trainer.config, self.trainer
        policy = trainer.policy
        policy.set_training_mode(True)
        obs, actions, old = (storage[k].flatten(0, 1) for k in ('obs', 'action', 'logp'))
        if len(obs) != self.total:
            raise ValueError(f'rollout size {len(obs)} differs from the captured {self.total}')
        self.obs.copy_(obs)
        self.actions.copy_(actions)
        self.old.copy_(old)
        self.adv.copy_(advantage.flatten())
        self.ret.copy_(returns.flatten())
        self.sums.zero_()
        for p, g in zip(self.params, self.grads):
            if p.grad is not g:
                p.grad = g
        optimizer = policy.optimizer
        for _ in range(cfg.epochs):
            for idx in torch.randperm(len(obs), device=obs.device).split(cfg.batch):
                self.idx.copy_(idx)
                self.graph.replay()
                optimizer.step()
        ret = self.ret
        variance = ret.var(unbiased=False)
        ev = torch.where(variance > 0, 1 - (ret - storage['value'].flatten()).var(unbiased=False) / variance, 0.)
        return torch.cat((self.sums / (cfg.epochs * ((len(obs) + cfg.batch - 1) // cfg.batch)), ev[None]))
