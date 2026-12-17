"""CUDA check of whole PPO rollouts: original eager Notebook vs patched GRAPH Notebook.

Usage: python test_training.py NOTEBOOK [rollouts] [preset]
Both trainers start from the same seed; before each rollout the CPU/CUDA RNG state is
set to the same value. Rollout storage, GAE, PPO metrics, parameters, Adam state,
adapter statistics and diagnostics must match bitwise. Timing per rollout is reported.
Short CUDA run (no training run is started).
"""
import json, sys, time
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_graph_step import load


def equal(a, b):
    if isinstance(a, torch.Tensor):
        return a.shape == b.shape and a.dtype == b.dtype and torch.equal(a.nan_to_num(1e300), b.nan_to_num(1e300))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
    return a == b or (a != a and b != b)


def main():
    notebook = sys.argv[1]
    rollouts = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    preset = sys.argv[3] if len(sys.argv) > 3 else 'STANDARD'
    device = 'cuda:0'
    ref, new = load(notebook, device, patched=False), load(notebook, device)
    new['EXECUTION_BACKEND'] = 'GRAPH'

    def make(ns):
        n, settings = ns['preset_settings'](preset)
        return ns['LoggedTrainer'](ns['PPOEnvironment'](ns['make_batch'](n, device, ns['TASK_MODE'], 42)),
                                   settings, device, 42)
    a = make(ref)
    rng = (torch.get_rng_state(), torch.cuda.get_rng_state(device))
    b = make(new)
    assert equal(rng[0], torch.get_rng_state())
    assert equal(a.policy.state_dict(), b.policy.state_dict())
    timings = []
    for r in range(rollouts):
        out = {}
        for name, trainer in (('eager', a), ('graph', b)):
            torch.set_rng_state(rng[0]); torch.cuda.set_rng_state(rng[1], device)
            torch.cuda.synchronize(); t0 = time.perf_counter()
            trainer.env.begin_rollout()
            storage, adv, ret, _ = trainer.collect()
            torch.cuda.synchronize(); t1 = time.perf_counter()
            metrics = trainer.update(storage, adv, ret)
            torch.cuda.synchronize(); t2 = time.perf_counter()
            out[name] = dict(storage=storage, adv=adv, ret=ret, metrics=metrics,
                             stats=trainer.env.stats.clone(), diagnostics=trainer.env.diagnostics(),
                             fault=trainer.env.fault_code.clone(),
                             rng=(torch.get_rng_state(), torch.cuda.get_rng_state(device)),
                             collect_s=t1 - t0, update_s=t2 - t1)
        e, g = out['eager'], out['graph']
        for key in ('storage', 'adv', 'ret', 'metrics', 'stats', 'diagnostics', 'fault', 'rng'):
            if not equal(e[key], g[key]):
                raise AssertionError(f'rollout {r}: {key} differs')
        if not equal(a.policy.state_dict(), b.policy.state_dict()):
            raise AssertionError(f'rollout {r}: parameters differ')
        if not equal(a.policy.optimizer.state_dict(), b.policy.optimizer.state_dict()):
            raise AssertionError(f'rollout {r}: optimizer state differs')
        rng = e['rng']
        timings.append(dict(rollout=r, eager_collect_s=round(e['collect_s'], 2), eager_update_s=round(e['update_s'], 2),
                            graph_collect_s=round(g['collect_s'], 2), graph_update_s=round(g['update_s'], 2),
                            reasons=[int(x) for x in e['stats'][:10].tolist()]))
    n, steps = b.env.num_envs, b.config.steps
    last = timings[-1]
    eager_total = last['eager_collect_s'] + last['eager_update_s']
    graph_total = last['graph_collect_s'] + last['graph_update_s']
    print(json.dumps(dict(notebook=Path(notebook).name, preset=preset, lanes=n, steps=steps, rollouts=rollouts,
                          bit_identical=True, timings=timings,
                          eager_tps=round(n * steps / eager_total, 1), graph_tps=round(n * steps / graph_total, 1),
                          speedup=round(eager_total / graph_total, 2)), indent=1))


if __name__ == '__main__':
    main()
