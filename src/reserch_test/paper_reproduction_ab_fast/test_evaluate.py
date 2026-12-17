"""CUDA check: evaluate() and the Notebook's own validate_ab() with the GRAPH backend.

Usage: python test_evaluate.py NOTEBOOK [episodes]
evaluate(): original eager Notebook vs patched GRAPH Notebook with the same initial policy,
deterministic and stochastic, compared field by field. validate_ab(): the Notebook's CUDA
smoke (rollout, update, checkpoint, resume replay) run with GRAPH.
"""
import json, sys, tempfile, time
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_graph_step import load
from test_training import equal


def main():
    notebook = sys.argv[1]
    episodes = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    device = 'cuda:0'
    ref, new = load(notebook, device, patched=False), load(notebook, device)
    new['EXECUTION_BACKEND'] = 'GRAPH'
    report = {}
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        trainers = {}
        for name, ns in (('eager', ref), ('graph', new)):
            n, settings = ns['preset_settings']('STANDARD')
            trainers[name] = ns['LoggedTrainer'](ns['PPOEnvironment'](ns['make_batch'](n, device, ns['TASK_MODE'], 42)),
                                                 settings, device, 42)
        assert equal(trainers['eager'].policy.state_dict(), trainers['graph'].policy.state_dict())
        for stochastic in (False, True):
            results = {}
            for name, ns in (('eager', ref), ('graph', new)):
                torch.cuda.synchronize(); t0 = time.perf_counter()
                results[name] = ns['evaluate'](ns, trainers[name], folder / f'{name}_{stochastic}.json',
                                               episodes, stochastic, False)
                torch.cuda.synchronize(); results[name + '_s'] = time.perf_counter() - t0
            if not equal(json.loads(json.dumps(results['eager'])), json.loads(json.dumps(results['graph']))):
                raise AssertionError(f'evaluate(stochastic={stochastic}) differs')
            report['stochastic' if stochastic else 'deterministic'] = dict(
                identical=True, outcomes=[r['outcome'] for r in results['eager']['episodes']],
                steps=[r['episode_steps'] for r in results['eager']['episodes']],
                eager_s=round(results['eager_s'], 1), graph_s=round(results['graph_s'], 1))
    t0 = time.perf_counter()
    report['validate_ab_graph'] = new['validate_ab'](device)
    report['validate_ab_s'] = round(time.perf_counter() - t0, 1)
    print(json.dumps(report, indent=1, default=str))


if __name__ == '__main__':
    main()
