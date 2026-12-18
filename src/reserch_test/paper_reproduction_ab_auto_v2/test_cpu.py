"""CPU checks for A/B-I-Auto-v2: v2 fixtures, smoke/checkpoint, and v1/plain paths unchanged."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'paper_reproduction_forward_fast_v3_4'))
from harness import load  # noqa: E402


def main(tasks):
    for task in tasks:
        name = {'A': 'reproduction_A_jung_inequality_auto_v2_fast_gpu.ipynb',
                'B': 'reproduction_B_fastgrasp_inequality_auto_v2_fast_gpu.ipynb'}[task]
        with TemporaryDirectory() as folder:
            ns = load(name, folder)
            ns['torch'].set_num_threads(8)
            print(task, ns['validate_auto_v2']('cpu'), flush=True)
            print(task, ns['validate_ab']('cpu'), flush=True)
            v1 = ns['make_batch'](2, 'cpu', f'{task}_I_AUTO', ns['SEED'])
            plain = ns['make_batch'](2, 'cpu', f'{task}_I', ns['SEED'])
            assert v1.automatic_gripper and not v1.auto_v2 and not plain.automatic_gripper and not plain.auto_v2
            print(task, 'v1/plain flags ok', flush=True)



def v1_unchanged(task, steps=40, lanes=8):
    """The v1 mode run through the v2 Notebook matches the v1 Notebook bit for bit."""
    names = {'A': ('reproduction_A_jung_inequality_auto_fast_gpu.ipynb', 'reproduction_A_jung_inequality_auto_v2_fast_gpu.ipynb'),
             'B': ('reproduction_B_fastgrasp_inequality_auto_fast_gpu.ipynb', 'reproduction_B_fastgrasp_inequality_auto_v2_fast_gpu.ipynb')}[task]
    traces = []
    for name in names:
        with TemporaryDirectory() as folder:
            ns = load(name, folder)
            torch = ns['torch']
            env = ns['make_batch'](lanes, 'cpu', f'{task}_I_AUTO', ns['SEED'])
            g = torch.Generator().manual_seed(1)
            rows = []
            for _ in range(steps):
                a = torch.rand((lanes, 5), generator=g, dtype=torch.float64) * 2 - 1
                obs, r, term, trunc, _, info = env.step(a)
                rows.append(torch.cat((obs.double(), r[:, None].double(), info['opening'][:, None], info['reason'][:, None].double()), -1))
            traces.append(torch.stack(rows))
    assert torch.equal(traces[0], traces[1]), (traces[0] - traces[1]).abs().max()
    print(task, 'v1 mode bit-identical across Notebooks', flush=True)


if __name__ == '__main__':
    main(sys.argv[1:] or ["A", "B"])
    for t in sys.argv[1:] or ["A", "B"]:
        v1_unchanged(t)
