"""CPU checks for A/B-I-Auto-v5: v5, v4, v3 and v2 fixtures, smoke/checkpoint, v4 mode unchanged."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'paper_reproduction_forward_fast_v3_4'))
from harness import load  # noqa: E402

NAMES = {'A': ('reproduction_A_jung_inequality_auto_v4_fast_gpu.ipynb', 'reproduction_A_jung_inequality_auto_v5_fast_gpu.ipynb'),
         'B': ('reproduction_B_fastgrasp_inequality_auto_v4_fast_gpu.ipynb', 'reproduction_B_fastgrasp_inequality_auto_v5_fast_gpu.ipynb')}


def main(task):
    with TemporaryDirectory() as folder:
        ns = load(NAMES[task][1], folder)
        ns['torch'].set_num_threads(8)
        print(task, ns['validate_auto_v5']('cpu'), flush=True)
        print(task, ns['validate_auto_v4']('cpu'), flush=True)
        print(task, ns['validate_auto_v3']('cpu'), flush=True)
        print(task, ns['validate_auto_v2']('cpu'), flush=True)
        print(task, ns['validate_ab']('cpu'), flush=True)


def v4_unchanged(task, steps=40, lanes=8):
    """The v4 mode run through the v5 Notebook matches the v4 Notebook bit for bit."""
    traces = []
    for name in NAMES[task]:
        with TemporaryDirectory() as folder:
            ns = load(name, folder)
            torch = ns['torch']
            env = ns['make_batch'](lanes, 'cpu', f'{task}_I_AUTO_V4', ns['SEED'])
            g = torch.Generator().manual_seed(1)
            rows = []
            for _ in range(steps):
                a = torch.rand((lanes, 5), generator=g, dtype=torch.float64) * 2 - 1
                obs, r, term, trunc, _, info = env.step(a)
                rows.append(torch.cat((obs.double(), r[:, None].double(), info['opening'][:, None],
                                       info['reason'][:, None].double()), -1))
            traces.append(torch.stack(rows))
    assert torch.equal(traces[0], traces[1]), (traces[0] - traces[1]).abs().max()
    print(task, 'v4 mode bit-identical to the v4 Notebook', flush=True)


if __name__ == '__main__':
    for t in sys.argv[1:] or ['A', 'B']:
        main(t)
        v4_unchanged(t)
