"""CPU checks for A/B-I-Auto-v3: v2 and v3 fixtures, smoke/checkpoint, v2 mode unchanged."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'paper_reproduction_forward_fast_v3_4'))
from harness import load  # noqa: E402

NAMES = {'A': ('reproduction_A_jung_inequality_auto_v2_fast_gpu.ipynb', 'reproduction_A_jung_inequality_auto_v3_fast_gpu.ipynb'),
         'B': ('reproduction_B_fastgrasp_inequality_auto_v2_fast_gpu.ipynb', 'reproduction_B_fastgrasp_inequality_auto_v3_fast_gpu.ipynb')}


def main(task):
    with TemporaryDirectory() as folder:
        ns = load(NAMES[task][1], folder)
        ns['torch'].set_num_threads(8)
        print(task, ns['validate_auto_v3']('cpu'), flush=True)
        print(task, ns['validate_auto_v2']('cpu'), flush=True)
        print(task, ns['validate_ab']('cpu'), flush=True)


def v2_unchanged(task, steps=40, lanes=8):
    """The v2 mode run through the v3 Notebook matches the v2 Notebook bit for bit."""
    traces = []
    for name in NAMES[task]:
        with TemporaryDirectory() as folder:
            ns = load(name, folder)
            torch = ns['torch']
            env = ns['make_batch'](lanes, 'cpu', f'{task}_I_AUTO_V2', ns['SEED'])
            g = torch.Generator().manual_seed(1)
            rows = []
            for _ in range(steps):
                a = torch.rand((lanes, 5), generator=g, dtype=torch.float64) * 2 - 1
                obs, r, term, trunc, _, info = env.step(a)
                rows.append(torch.cat((obs.double(), r[:, None].double(), info['opening'][:, None],
                                       info['reason'][:, None].double()), -1))
            traces.append(torch.stack(rows))
    assert torch.equal(traces[0], traces[1]), (traces[0] - traces[1]).abs().max()
    print(task, 'v2 mode bit-identical to the v2 Notebook', flush=True)


if __name__ == '__main__':
    for t in sys.argv[1:] or ['A', 'B']:
        main(t)
        v2_unchanged(t)
