"""CPU checks: gripper fixtures, smoke/checkpoint, and that the non-auto path is unchanged."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'paper_reproduction_forward_fast_v3_4'))
from harness import load  # noqa: E402


def main(tasks):
    for task in tasks:
        name = {'A': 'reproduction_A_jung_inequality_auto_fast_gpu.ipynb',
                'B': 'reproduction_B_fastgrasp_inequality_auto_fast_gpu.ipynb'}[task]
        with TemporaryDirectory() as folder:
            ns = load(name, folder)
            ns['torch'].set_num_threads(4)
            print(task, ns['validate_auto_gripper']('cpu'), flush=True)
            print(task, ns['validate_ab']('cpu'), flush=True)
            # The manual-gripper path of the same code (TASK_MODE without _AUTO) keeps 6 actions.
            plain = ns['make_batch'](2, 'cpu', f'{task}_I', ns['SEED'])
            assert plain.action_space.shape == (6,) and not plain.automatic_gripper
            print(task, 'plain path', plain.observation_space.shape, flush=True)


if __name__ == '__main__':
    main(sys.argv[1:] or ['A', 'B'])
