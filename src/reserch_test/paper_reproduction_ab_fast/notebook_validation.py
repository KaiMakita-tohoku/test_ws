"""In-Notebook CUDA check that the graph backend reproduces the eager backend bitwise."""
from contextlib import contextmanager


@contextmanager
def execution_backend(name):
    previous = globals().get('EXECUTION_BACKEND', 'EAGER')
    globals()['EXECUTION_BACKEND'] = name
    try:
        yield
    finally:
        globals()['EXECUTION_BACKEND'] = previous


def _tensors_equal(a, b):
    if isinstance(a, torch.Tensor):
        return (a.shape == b.shape and a.dtype == b.dtype
                and torch.equal(a.nan_to_num(1e300), b.nan_to_num(1e300)) and torch.equal(a.isnan(), b.isnan()))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_tensors_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_tensors_equal(x, y) for x, y in zip(a, b))
    return a == b or (a != a and b != b)


def _env_state(env):
    return {g: {n: v for n, v in vars(o).items() if isinstance(v, torch.Tensor)}
            for g, o in (('env', env), ('drive', env.drive), ('arm', env.arm))}


def validate_graph(device, steps=48, rollouts=1):
    """Eager vs CUDA graph: env steps with an external reset, then full PPO rollouts and updates."""
    n, settings = preset_settings(TRAINING_PRESET)
    eager_env, graph_env = (make_batch(n, device, TASK_MODE, SEED) for _ in range(2))
    for env in (eager_env, graph_env):
        env.set_reward_weights(globals().get('REWARD_WEIGHTS'))
    stepper = GraphStep(graph_env, record_fault=True)
    generator = torch.Generator(device=device).manual_seed(7)
    for t in range(steps):
        action = torch.rand((n, *eager_env.action_space.shape), generator=generator, device=device) * 2 - 1
        if t == steps // 2:
            mask = torch.rand(n, generator=generator, device=device) < .5
            for env in (eager_env, graph_env):
                env.reset(mask)
        a = eager_env.step(action, record_fault=True)
        b = stepper.step(action)
        if not (_tensors_equal(a, b) and _tensors_equal(_env_state(eager_env), _env_state(graph_env))):
            raise RuntimeError(f'CUDA graph environment step {t} differs from eager')
    trainers = {}
    rng = None
    for name in ('EAGER', 'GRAPH'):
        with execution_backend(name):
            env = make_batch(n, device, TASK_MODE, SEED)
            env.set_reward_weights(globals().get('REWARD_WEIGHTS'))
            trainers[name] = LoggedTrainer(PPOEnvironment(env), settings, device, SEED)
            rng = rng or (torch.get_rng_state(), torch.cuda.get_rng_state(device))
    timings = []
    for r in range(rollouts):
        results = {}
        for name, trainer in trainers.items():
            with execution_backend(name):
                torch.set_rng_state(rng[0])
                torch.cuda.set_rng_state(rng[1], device)
                sync(device)
                start = perf_counter()
                trainer.env.begin_rollout()
                storage, advantage, returns, _ = trainer.collect()
                metrics = trainer.update(storage, advantage, returns)
                sync(device)
                results[name] = dict(storage=storage, advantage=advantage, returns=returns, metrics=metrics,
                                     stats=trainer.env.stats.clone(), fault=trainer.env.fault_code.clone(),
                                     rng=(torch.get_rng_state(), torch.cuda.get_rng_state(device)),
                                     seconds=perf_counter() - start)
        e, g = results['EAGER'], results['GRAPH']
        for key in ('storage', 'advantage', 'returns', 'metrics', 'stats', 'fault', 'rng'):
            if not _tensors_equal(e[key], g[key]):
                raise RuntimeError(f'CUDA graph rollout {r}: {key} differs from eager')
        if not _tensors_equal(trainers['EAGER'].policy.state_dict(), trainers['GRAPH'].policy.state_dict()):
            raise RuntimeError(f'CUDA graph rollout {r}: parameters differ from eager')
        if not _tensors_equal(trainers['EAGER'].policy.optimizer.state_dict(),
                              trainers['GRAPH'].policy.optimizer.state_dict()):
            raise RuntimeError(f'CUDA graph rollout {r}: optimizer state differs from eager')
        rng = e['rng']
        timings.append(dict(eager_s=round(e['seconds'], 3), graph_s=round(g['seconds'], 3)))
    return dict(lanes=n, env_steps=steps, rollouts=rollouts, bit_identical=True, timings=timings,
                eager_tps=round(n * settings.steps / timings[-1]['eager_s'], 1),
                graph_tps=round(n * settings.steps / timings[-1]['graph_s'], 1))
