"""CPU checks for the push variants: push fixture, base-rule fixtures, base mode unchanged."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'paper_reproduction_forward_fast_v3_4'))
sys.path.insert(0, str(HERE))
from harness import load  # noqa: E402
from build import TARGETS  # noqa: E402

FIXTURES = {'A': ('validate_push', 'validate_auto_v5', 'validate_auto_v4', 'validate_auto_v3', 'validate_auto_v2', 'validate_ab'),
            'C': ('validate_push', 'validate_auto_v4', 'validate_auto_v3', 'validate_auto_v2', 'validate')}
BASE = {'A': 'A_I_AUTO_V5', 'C': 'C_IR_AUTO_FORWARD_V4'}


def main(task):
    with TemporaryDirectory() as folder:
        ns = load(TARGETS[task][1], folder)
        ns['torch'].set_num_threads(8)
        for name in FIXTURES[task]:
            print(task, name, ns[name]('cpu'), flush=True)


def base_unchanged(task, steps=40, lanes=8):
    """The base mode run through the push Notebook matches the source Notebook bit for bit."""
    traces = []
    for name in TARGETS[task]:
        with TemporaryDirectory() as folder:
            ns = load(name, folder, overrides={'STEP_DISTANCE_WEIGHT': .3} if task == 'C' else None)
            torch = ns['torch']
            env = ns['make_batch'](lanes, 'cpu', BASE[task], ns['SEED'])
            assert not getattr(env, 'object_push', False)
            g = torch.Generator().manual_seed(1)
            width = env.action_space.shape[0]
            rows = []
            for _ in range(steps):
                a = torch.rand((lanes, width), generator=g, dtype=torch.float64) * 2 - 1
                obs, r, term, trunc, _, info = env.step(a)
                rows.append(torch.cat((obs.double(), r[:, None].double(), info['opening'][:, None],
                                       info['reason'][:, None].double()), -1))
            traces.append(torch.stack(rows))
    assert torch.equal(traces[0], traces[1]), (traces[0] - traces[1]).abs().max()
    print(task, 'base mode bit-identical to the source Notebook', flush=True)


if __name__ == '__main__':
    for t in sys.argv[1:] or ['C', 'A']:
        main(t)
        base_unchanged(t)
