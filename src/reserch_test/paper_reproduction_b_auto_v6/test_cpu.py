"""CPU checks for B-I-Auto-v6: v6, v5, v4, v3 and v2 fixtures, smoke/checkpoint, v5 mode unchanged."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'paper_reproduction_forward_fast_v3_4'))
from harness import load  # noqa: E402

V5 = 'reproduction_B_fastgrasp_inequality_auto_v5_fast_gpu.ipynb'
V6 = 'reproduction_B_fastgrasp_inequality_auto_v6_fast_gpu.ipynb'


def main():
    with TemporaryDirectory() as folder:
        ns = load(V6, folder)
        ns['torch'].set_num_threads(8)
        for name in ('validate_auto_v6', 'validate_auto_v5', 'validate_auto_v4', 'validate_auto_v3',
                     'validate_auto_v2', 'validate_ab'):
            print(name, ns[name]('cpu'), flush=True)


def v5_unchanged(steps=40, lanes=8):
    """The v5 mode run through the v6 Notebook matches the v5 Notebook bit for bit."""
    traces = []
    for name in (V5, V6):
        with TemporaryDirectory() as folder:
            ns = load(name, folder)
            torch = ns['torch']
            env = ns['make_batch'](lanes, 'cpu', 'B_I_AUTO_V5', ns['SEED'])
            g = torch.Generator().manual_seed(1)
            rows = []
            for _ in range(steps):
                a = torch.rand((lanes, 5), generator=g, dtype=torch.float64) * 2 - 1
                obs, r, term, trunc, _, info = env.step(a)
                rows.append(torch.cat((obs.double(), r[:, None].double(), info['opening'][:, None],
                                       info['reason'][:, None].double()), -1))
            traces.append(torch.stack(rows))
    assert torch.equal(traces[0], traces[1]), (traces[0] - traces[1]).abs().max()
    print('v5 mode bit-identical to the v5 Notebook', flush=True)


if __name__ == '__main__':
    main()
    v5_unchanged()
