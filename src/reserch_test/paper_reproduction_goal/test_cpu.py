"""CPU checks for the goal-region Notebooks: fixtures, and the source modes unchanged."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'paper_reproduction_forward_fast_v3_4'))
sys.path.insert(0, str(HERE))
from harness import load  # noqa: E402
from build import TARGETS  # noqa: E402

NAMES = {'AFLTC': ['validate_clear', 'validate_tanh', 'validate_layout', 'validate_forward', 'validate_goal',
                   'validate_runaway', 'validate_push', 'validate_auto_v5', 'validate_auto_v4', 'validate_auto_v3',
                   'validate_auto_v2', 'validate_ab'],
         'AFLT': ['validate_tanh', 'validate_layout', 'validate_forward', 'validate_goal', 'validate_runaway',
                  'validate_push', 'validate_auto_v5', 'validate_auto_v4', 'validate_auto_v3', 'validate_auto_v2', 'validate_ab'],
         'AFL': ['validate_layout', 'validate_forward', 'validate_goal', 'validate_runaway', 'validate_push',
                 'validate_auto_v5', 'validate_auto_v4', 'validate_auto_v3', 'validate_auto_v2', 'validate_ab'],
         'AFS': ['validate_nostop', 'validate_forward', 'validate_goal', 'validate_runaway', 'validate_push',
                 'validate_auto_v5', 'validate_auto_v4', 'validate_auto_v3', 'validate_auto_v2', 'validate_ab'],
         'AF': ['validate_forward', 'validate_goal', 'validate_runaway', 'validate_push', 'validate_auto_v5',
                'validate_auto_v4', 'validate_auto_v3', 'validate_auto_v2', 'validate_ab'],
         'A': ['validate_goal', 'validate_runaway', 'validate_push', 'validate_auto_v5', 'validate_auto_v4',
               'validate_auto_v3', 'validate_auto_v2', 'validate_ab'],
         'B': ['validate_goal', 'validate_runaway2', 'validate_runaway', 'validate_auto_v6', 'validate_auto_v5',
               'validate_auto_v4', 'validate_auto_v3', 'validate_auto_v2', 'validate_ab'],
         'C': ['validate_goal', 'validate_runaway', 'validate', 'validate_forward', 'validate_auto_v2', 'validate_auto_v3',
               'validate_auto_v4', 'validate_auto_v5']}
# Modes of the source Notebook, run in both Notebooks.
SOURCE_MODES = {'AFLTC': ['A_I_AUTO_V5_RUNAWAY_PUSH', 'A_I_AUTO_V5'], 'AFLT': ['A_I_AUTO_V5_RUNAWAY_PUSH', 'A_I_AUTO_V5'], 'AFL': ['A_I_AUTO_V5_RUNAWAY_PUSH', 'A_I_AUTO_V5'], 'AFS': ['A_I_AUTO_V5_RUNAWAY_PUSH', 'A_I_AUTO_V5'], 'AF': ['A_I_AUTO_V5_RUNAWAY_PUSH', 'A_I_AUTO_V5'], 'A': ['A_I_AUTO_V5_RUNAWAY_PUSH', 'A_I_AUTO_V5'], 'B': ['B_I_AUTO_V6_RUNAWAY2', 'B_I_AUTO_V6'],
                'C': ['C_IR_AUTO_FORWARD_V5_RUNAWAY', 'C_IR_AUTO_FORWARD_V5']}


def main(task):
    with TemporaryDirectory() as folder:
        ns = load(TARGETS[task][1], folder)
        ns['torch'].set_num_threads(8)
        for name in NAMES[task]:
            print(task, name, str(ns[name]('cpu'))[:220], flush=True)


def trace(name, mode, steps=40, lanes=8):
    with TemporaryDirectory() as folder:
        ns = load(name, folder)
        torch = ns['torch']
        env = ns['make_batch'](lanes, 'cpu', mode, ns['SEED'])
        g = torch.Generator().manual_seed(1)
        rows = []
        for _ in range(steps):
            a = torch.rand((lanes, *env.action_space.shape), generator=g, dtype=torch.float64) * 2 - 1
            obs, r, term, trunc, _, info = env.step(a)
            rows.append(torch.cat((obs.double(), r[:, None].double(), info['reason'][:, None].double()), -1))
        return torch.stack(rows)


def source_modes_unchanged(task):
    """The source Notebook's modes run through the new Notebook match the source bit for bit."""
    import torch
    for mode in SOURCE_MODES[task]:
        a, b = (trace(name, mode) for name in TARGETS[task])
        assert torch.equal(a, b), (mode, (a - b).abs().max())
        print(task, mode, 'bit-identical to the source Notebook', flush=True)
    if task in ('AF', 'AFS', 'AFL', 'AFLT', 'AFLTC'):
        # The goal mode (reverse allowed) is unchanged from the goal Notebook of A.
        a, b = (trace(name, 'A_I_AUTO_V5_RUNAWAY_PUSH_GOAL') for name in (TARGETS['A'][1], TARGETS[task][1]))
        assert torch.equal(a, b), (a - b).abs().max()
        print(task, 'A_I_AUTO_V5_RUNAWAY_PUSH_GOAL bit-identical to the goal Notebook', flush=True)
    if task in ('AFS', 'AFL', 'AFLT', 'AFLTC'):
        # The forward-only mode is unchanged from the forward-only Notebook.
        a, b = (trace(name, 'A_I_AUTO_V5_RUNAWAY_PUSH_GOAL_FORWARD') for name in (TARGETS['AF'][1], TARGETS[task][1]))
        assert torch.equal(a, b), (a - b).abs().max()
        print(task, 'A_I_AUTO_V5_RUNAWAY_PUSH_GOAL_FORWARD bit-identical to the forward-only Notebook', flush=True)
    if task in ('AFLT', 'AFLTC'):
        # The layout mode (linear command) is unchanged from the layout Notebook.
        a, b = (trace(name, 'A_I_AUTO_V5_RUNAWAY_PUSH_GOAL_FORWARD_LAYOUT') for name in (TARGETS['AFL'][1], TARGETS[task][1]))
        assert torch.equal(a, b), (a - b).abs().max()
        print(task, 'A_I_AUTO_V5_RUNAWAY_PUSH_GOAL_FORWARD_LAYOUT bit-identical to the layout Notebook', flush=True)
    if task == 'AFLTC':
        # The tanh mode is unchanged from the tanh Notebook.
        a, b = (trace(name, 'A_I_AUTO_V5_RUNAWAY_PUSH_GOAL_FORWARD_LAYOUT_TANH') for name in (TARGETS['AFLT'][1], TARGETS[task][1]))
        assert torch.equal(a, b), (a - b).abs().max()
        print(task, 'A_I_AUTO_V5_RUNAWAY_PUSH_GOAL_FORWARD_LAYOUT_TANH bit-identical to the tanh Notebook', flush=True)


if __name__ == '__main__':
    for t in sys.argv[1:] or ['A', 'B', 'C']:
        main(t)
        source_modes_unchanged(t)
