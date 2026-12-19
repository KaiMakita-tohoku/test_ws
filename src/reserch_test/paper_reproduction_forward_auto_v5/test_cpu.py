"""CPU checks for C-IR-Auto-Forward-v5: v5, v4, v3 and v2 fixtures, task fixtures, v4 mode unchanged."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'paper_reproduction_forward_fast_v3_4'))
from harness import load  # noqa: E402

V5 = 'reproduction_C_inequality_retreat_auto_forward_v5_gpu.ipynb'
V4 = 'reproduction_C_inequality_retreat_auto_forward_v4_gpu.ipynb'


def main():
    with TemporaryDirectory() as folder:
        ns = load(V5, folder)
        ns['torch'].set_num_threads(8)
        for name in ('validate_auto_v5', 'validate_auto_v4', 'validate_auto_v3', 'validate_auto_v2'):
            print(name, ns[name]('cpu'), flush=True)
        print('task', ns['validate']('cpu'), flush=True)


def v4_unchanged(steps=40, lanes=8):
    """The v4 mode run through the v5 Notebook matches the v4 Notebook bit for bit (weight 0.03)."""
    traces = []
    for name in (V4, V5):
        with TemporaryDirectory() as folder:
            ns = load(name, folder, overrides={'STEP_DISTANCE_WEIGHT': .03})
            torch = ns['torch']
            env = ns['make_batch'](lanes, 'cpu', 'C_IR_AUTO_FORWARD_V4', ns['SEED'])
            g = torch.Generator().manual_seed(1)
            rows = []
            for _ in range(steps):
                a = torch.rand((lanes, 4), generator=g, dtype=torch.float64) * 2 - 1
                obs, r, term, trunc, _, info = env.step(a)
                rows.append(torch.cat((obs.double(), r[:, None].double(), info['opening'][:, None],
                                       info['reason'][:, None].double()), -1))
            traces.append(torch.stack(rows))
    assert torch.equal(traces[0], traces[1]), (traces[0] - traces[1]).abs().max()
    print('v4 mode bit-identical to the v4 Notebook', flush=True)


if __name__ == '__main__':
    main()
    v4_unchanged()
