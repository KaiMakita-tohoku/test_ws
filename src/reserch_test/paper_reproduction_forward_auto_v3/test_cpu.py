"""CPU checks for C-IR-Auto-Forward-v3: v3 and v2 fixtures, v1 fixtures and smoke, statistics, v2 unchanged."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'paper_reproduction_forward_fast_v3_4'))
from harness import load  # noqa: E402

V3 = 'reproduction_C_inequality_retreat_auto_forward_v3_gpu.ipynb'
V2 = 'reproduction_C_inequality_retreat_auto_forward_v2_gpu.ipynb'


def main():
    with TemporaryDirectory() as folder:
        ns = load(V3, folder)
        ns['torch'].set_num_threads(8)
        print('auto_v3', ns['validate_auto_v3']('cpu'), flush=True)
        print('auto_v2', ns['validate_auto_v2']('cpu'), flush=True)
        print('task', ns['validate']('cpu'), flush=True)
        stats = ns['validate_statistics']('cpu', steps=4, rollouts=3, log_dir=Path(folder))
        print('statistics', {k: stats[k] for k in ('lanes', 'steps') if k in stats}, flush=True)


def v2_unchanged(steps=40, lanes=8):
    """The v2 mode run through the v3 Notebook matches the v2 Notebook bit for bit."""
    traces = []
    for name in (V2, V3):
        with TemporaryDirectory() as folder:
            ns = load(name, folder)
            torch = ns['torch']
            env = ns['make_batch'](lanes, 'cpu', 'C_IR_AUTO_FORWARD_V2', ns['SEED'])
            g = torch.Generator().manual_seed(1)
            rows = []
            for _ in range(steps):
                a = torch.rand((lanes, 4), generator=g, dtype=torch.float64) * 2 - 1
                obs, r, term, trunc, _, info = env.step(a)
                rows.append(torch.cat((obs.double(), r[:, None].double(), info['opening'][:, None],
                                       info['reason'][:, None].double(),
                                       info['automatic_closure_count'][:, None].double()), -1))
            traces.append(torch.stack(rows))
    assert torch.equal(traces[0], traces[1]), (traces[0] - traces[1]).abs().max()
    print('v2 mode bit-identical to the v2 Notebook', flush=True)


if __name__ == '__main__':
    main()
    v2_unchanged()
