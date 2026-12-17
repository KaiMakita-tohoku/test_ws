"""CUDA check: eager env.step vs CUDA-graph env.step with identical actions.

Usage: python test_graph_step.py NOTEBOOK [steps] [lanes]
Compares every step output and every state tensor bitwise, then the reset RNG state,
and times both paths. Short CUDA run (no training).
"""
import json, sys, time
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from source_patches import patched_sources


def load(notebook, device, patched=True):
    nb = json.loads(Path(notebook).read_text())
    cells = [''.join(c['source']) for c in nb['cells']]
    if patched:
        cells = patched_sources(cells)
    ns = {}
    exec(compile(cells[1], 'cell1', 'exec'), ns)
    ns['DEVICE'] = device
    for i in range(2, 8):  # cell 7 defines validate_ab
        exec(compile(cells[i], f'cell{i}', 'exec'), ns)
    return ns


def flatten(prefix, x, out):
    if isinstance(x, torch.Tensor):
        out[prefix] = x
    elif isinstance(x, dict):
        for k, v in x.items():
            flatten(f'{prefix}.{k}', v, out)
    elif isinstance(x, (tuple, list)):
        for i, v in enumerate(x):
            flatten(f'{prefix}[{i}]', v, out)
    return out


PATCH_ONLY = {'state.arm.index_tensor'}  # device copy of the original tuple index


def state(env, ns):
    out = _state(env)
    return {k: v for k, v in out.items() if k not in PATCH_ONLY}


def _state(env):
    return flatten('state', {g: {n: getattr(o, n) for n in vars(o) if isinstance(getattr(o, n), torch.Tensor)}
                             for g, o in (('env', env), ('drive', env.drive), ('arm', env.arm))}, {})


def compare(a, b, where, common=False):
    if common:  # attributes first created by step() exist only after a step
        a = {k: v for k, v in a.items() if k in b}; b = {k: v for k, v in b.items() if k in a}
    assert a.keys() == b.keys(), (where, set(a) ^ set(b))
    bad = [k for k in a if not (a[k].shape == b[k].shape and a[k].dtype == b[k].dtype and
                                torch.equal(a[k].nan_to_num(1e300), b[k].nan_to_num(1e300)) and
                                torch.equal(a[k].isnan(), b[k].isnan()))]
    if bad:
        raise AssertionError(f'{where}: mismatch in {bad[:10]}')


def main():
    notebook = sys.argv[1]
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    lanes = int(sys.argv[3]) if len(sys.argv) > 3 else 64
    device = 'cuda:0'
    ref = load(notebook, device, patched=False)   # original source, eager
    ns = load(notebook, device)                    # patched source, CUDA graph
    eager = ref['make_batch'](lanes, device, ref['TASK_MODE'], 42)
    graph_env = ns['make_batch'](lanes, device, ns['TASK_MODE'], 42)
    compare(state(eager, ns), state(graph_env, ns), 'initial')
    t0 = time.perf_counter()
    graph = ns['GraphStep'](graph_env, record_fault=True)
    torch.cuda.synchronize()
    capture_s = time.perf_counter() - t0
    compare(state(eager, ns), state(graph_env, ns), 'after capture', common=True)
    g = torch.Generator(device=device).manual_seed(7)
    events = torch.zeros(10, dtype=torch.long, device=device)
    for t in range(steps):
        # Bias toward closing the gripper and moving so grasp/collision branches occur.
        action = torch.rand((lanes, 6), generator=g, device=device) * 2 - 1
        if t % 50 == 25:  # an eager reset from outside must be picked up by rebind()
            for env in (eager, graph_env):
                env.reset(torch.rand(lanes, generator=torch.Generator(device=device).manual_seed(t), device=device) < .5)
        a = flatten('out', eager.step(action, record_fault=True), {})
        b = flatten('out', graph.step(action), {})
        compare(a, b, f'step {t} outputs')
        compare(state(eager, ns), state(graph_env, ns), f'step {t} state')
        events += torch.bincount(a['out[5].reason'], minlength=10)
    assert torch.equal(eager.generator.get_state(), graph_env.generator.get_state()), 'reset RNG state differs'

    def timed(fn, k=20):
        torch.cuda.synchronize(); s = time.perf_counter()
        for _ in range(k):
            fn()
        torch.cuda.synchronize(); return (time.perf_counter() - s) / k
    action = torch.zeros((lanes, 6), device=device)
    eager_s = timed(lambda: eager.step(action, record_fault=True))
    graph_s = timed(lambda: graph.step(action))
    print(json.dumps(dict(notebook=Path(notebook).name, lanes=lanes, steps=steps, bit_identical=True,
                          reason_counts=events.tolist(), capture_s=round(capture_s, 2),
                          eager_ms=round(eager_s * 1e3, 2), graph_ms=round(graph_s * 1e3, 2),
                          speedup=round(eager_s / graph_s, 2)), indent=1))


if __name__ == '__main__':
    main()
