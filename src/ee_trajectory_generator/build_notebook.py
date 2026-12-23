"""Build ee_trajectory_generator.ipynb: a single self-contained notebook (Colab or local GPU).
The package sources are embedded and written next to the notebook at run time, so nothing else is needed."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FILES = ['ee_traj/__init__.py', 'ee_traj/config.py', 'ee_traj/geometry.py', 'ee_traj/trajectory.py', 'ee_traj/env.py',
         'ee_traj/ppo.py', 'ee_traj/baselines.py', 'ee_traj/evaluate.py', 'ee_traj/render.py', 'train.py',
         'compare.py', 'make_videos.py', 'profile_components.py', 'tests/test_core.py']


def cell(kind, text):
    c = dict(cell_type=kind, metadata={}, source=text.splitlines(keepends=True))
    if kind == 'code':
        c.update(execution_count=None, outputs=[])
    return c


def main():
    sources = {f: (ROOT / f).read_text() for f in FILES}
    cells = [
        cell('markdown', '# EE trajectory generator (receding horizon, PPO)\n\n'
             'Self-contained: the first code cell writes the package (embedded below) into `./ee_trajectory_generator_src` '
             'and imports it. Needs PyTorch, NumPy, Matplotlib and imageio with imageio-ffmpeg (videos only). '
             'See README.md of the source folder for the method; this notebook runs the same code.'),
        cell('code', 'import json, os, sys, subprocess\nfrom pathlib import Path\n'
             f'SOURCES = json.loads({json.dumps(json.dumps(sources))})\n'
             "SRC = Path('ee_trajectory_generator_src')\n"
             'for name, text in SOURCES.items():\n'
             '    p = SRC / name\n    p.parent.mkdir(parents=True, exist_ok=True)\n    p.write_text(text)\n'
             'sys.path.insert(0, str(SRC.resolve()))\n'
             "import torch\nprint('torch', torch.__version__, 'cuda', torch.cuda.is_available())"),
        cell('markdown', '## 1. Unit tests (collision, limits, receding horizon, angles, baselines)'),
        cell('code', "subprocess.run([sys.executable, str(SRC / 'tests/test_core.py')], check=True)"),
        cell('markdown', '## 2. Component timing (GPU only)'),
        cell('code', "if torch.cuda.is_available():\n"
             "    subprocess.run([sys.executable, str(SRC / 'profile_components.py'), '4096'], check=True)"),
        cell('markdown', '## 3. Training: one policy, stages 1 -> 2 -> 3 (edit the settings here)'),
        cell('code', "from ee_traj.config import Config\nimport train as T\n"
             "MODE = 'C'          # 'A' velocity, 'B' waypoints, 'C' Bezier\n"
             "AUX = False         # auxiliary penalty on the whole predicted trajectory\n"
             "cfg = Config(action_mode=MODE, aux_prediction=AUX,\n"
             "             stages=((1, 2_000_000), (2, 3_000_000), (3, 10_000_000)), eval_every=2_500_000)\n"
             "RUN = Path('runs') / f\"curriculum_{MODE}{'_aux' if AUX else ''}\"\n"
             "ppo = T.train(cfg, RUN)"),
        cell('markdown', '## 4. Comparison with the baselines (add more runs to the list)'),
        cell('code', "subprocess.run([sys.executable, str(SRC / 'compare.py'), '--runs', str(RUN), '--out', 'results/comparison'],\n"
             "               check=True)\nprint(Path('results/comparison/comparison.md').read_text())"),
        cell('markdown', '## 5. Videos (success, collision, timeout, out of bounds, oscillation)'),
        cell('code', "subprocess.run([sys.executable, str(SRC / 'make_videos.py'), '--run', str(RUN), '--out', str(RUN / 'videos')],\n"
             "               check=True)\nfrom IPython.display import Video, display\n"
             "for v in sorted((RUN / 'videos').glob('*.mp4'))[:3]:\n    display(Video(str(v), embed=True, width=480))"),
    ]
    nb = dict(cells=cells, metadata=dict(kernelspec=dict(name='python3', display_name='Python 3', language='python')),
              nbformat=4, nbformat_minor=5)
    (ROOT / 'ee_trajectory_generator.ipynb').write_text(json.dumps(nb, indent=1, ensure_ascii=False))
    print('written', ROOT / 'ee_trajectory_generator.ipynb')


if __name__ == '__main__':
    main()
