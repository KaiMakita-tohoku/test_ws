"""CPU checks for A grasp-and-drive-away: drive-away fixture, v2-v5 (and push) fixtures, legacy mode unchanged."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'paper_reproduction_forward_fast_v3_4'))
sys.path.insert(0, str(HERE))
from harness import load  # noqa: E402
from build import TARGETS  # noqa: E402

LEGACY = {'base': 'A_I_AUTO_V5', 'push': 'A_I_AUTO_V5_PUSH'}


def main(key):
    names = ['validate_runaway', 'validate_auto_v5', 'validate_auto_v4', 'validate_auto_v3', 'validate_auto_v2', 'validate_ab']
    if key == 'push':
        names.insert(1, 'validate_push')
    with TemporaryDirectory() as folder:
        ns = load(TARGETS[key][1], folder)
        ns['torch'].set_num_threads(8)
        for name in names:
            print(key, name, ns[name]('cpu'), flush=True)


def legacy_unchanged(key, steps=40, lanes=8):
    """The legacy mode run through the drive-away Notebook matches the source Notebook bit for bit."""
    traces = []
    for name in TARGETS[key][:2]:
        with TemporaryDirectory() as folder:
            ns = load(name, folder)
            torch = ns['torch']
            env = ns['make_batch'](lanes, 'cpu', LEGACY[key], ns['SEED'])
            g = torch.Generator().manual_seed(1)
            rows = []
            for _ in range(steps):
                a = torch.rand((lanes, 5), generator=g, dtype=torch.float64) * 2 - 1
                obs, r, term, trunc, _, info = env.step(a)
                rows.append(torch.cat((obs.double(), r[:, None].double(), info['opening'][:, None],
                                       info['reason'][:, None].double()), -1))
            traces.append(torch.stack(rows))
    assert torch.equal(traces[0], traces[1]), (traces[0] - traces[1]).abs().max()
    print(key, 'legacy mode bit-identical to the source Notebook', flush=True)


if __name__ == '__main__':
    for k in sys.argv[1:] or ['base', 'push']:
        main(k)
        legacy_unchanged(k)
