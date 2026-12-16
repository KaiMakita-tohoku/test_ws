from pathlib import Path
import ast
import json
import zlib
import base64
import hashlib
import re

ROOT = Path(__file__).resolve().parent
RECEIPT = ROOT / 'configs'
SOURCES = ('tensor_physics.py', 'environment.py', 'learning.py', 'checks.py', 'workflow.py')
MODELS = ('geometry.json', 'arm_model.json', 'arm_torch.py', 'arm_validation.json', 'kinematics.md', 'arm_gpu.md')
NAMES = {'A': 'jung', 'B': 'fastgrasp', 'C': 'mobile_ppo'}


def extract(node):
    return ast.literal_eval(node)


def build():
    for mode, name in NAMES.items():
        path = ROOT.parent / f'reproduction_{mode}_{name}_batch.ipynb'
        original = json.loads(path.read_text())
        _, settings, _, archive, adapter, factory, grouped, _ = (
            ''.join(cell['source']) for cell in original['cells'])
        archive_obj = json.loads(extract(ast.parse(archive).body[1].value.args[0]))
        config = {n.targets[0].id.lower(): extract(n.value) for n in ast.parse(settings).body}
        cfg = dict(steps=config['n_steps'], batch=config['batch'], epochs=config['epochs'],
                   lr=config['lr'], clip=config['clip'], gamma=config['gamma'],
                   network=config['network'], mode=mode)
        (RECEIPT / f'{name}.json').write_text(json.dumps(dict(ppo=cfg, envs=config['n_envs'],
            seed=config['seed'], total_steps=config['total_steps'], evaluation_episodes=config['eval_episodes'],
            original_notebook_sha256=hashlib.sha256(path.read_bytes()).hexdigest()), indent=2)+'\n')
        adapter = adapter.replace("old_phase=self.phase;", "converted = a[5:] if self.mode=='C' and getattr(self,'preconverted',False) else None\n        a = a[:self.action_space.shape[0]]\n        old_phase=self.phase;")
        adapter = adapter.replace("if self.mode=='C':\n            # Relative", "if converted is not None:\n            cmd = converted\n        elif self.mode=='C':\n            # Relative")
        adapter = adapter.replace("self.history=np.zeros(6)", "self.history=np.zeros(6)\n        self.speed_sum=self.stop_time=self.fallback_steps=0.")
        adapter = adapter.replace("held=e.gripper.geometric_grasp\n", """held=e.gripper.geometric_grasp
        self.speed_sum += abs(e.drive.speed)
        self.stop_time += c.dt if abs(e.drive.speed) < .02 else 0.
        self.fallback_steps += float(e.arm.audit['continuing_safe_plan'])
""")
        adapter = adapter.replace('return self.obs(),reward,terminated,truncated,info',
            "info.update(mean_speed=self.speed_sum/self.steps, stopped_seconds=self.stop_time, c2_fallback_fraction=self.fallback_steps/self.steps, episode_time=e.drive.time)\n        return self.obs(),reward,terminated,truncated,info")
        # Reuse the original grouped process protocol with the same diagnostics as serial.
        worker_literal, grouped = grouped.split('\n\nimport os', 1)
        worker = extract(ast.parse(worker_literal).body[0].value)
        prev = ''.join(original['cells'][4]['source']).strip()
        if prev not in worker:
            raise ValueError('Embedded worker adapter differs from notebook adapter')
        worker = worker.replace(prev, adapter.strip(), 1)
        grouped = "WORKER_SOURCE = "+repr(worker)+"\n\nimport os"+grouped.split('if RUN_BATCH_BENCHMARK:')[0]
        payload = {f: (ROOT / f).read_text() for f in SOURCES}
        payload.update({f'robot_model/{f}': (ROOT/'robot_model'/f).read_text() for f in MODELS})
        payload.update({'runtime.json': json.dumps(archive_obj), 'adapter.py': adapter,
                        'grouped.py': grouped, 'config.json': json.dumps(cfg)})
        packed = base64.b64encode(zlib.compress(json.dumps(payload).encode(), 9)).decode()
        setup = f"""import base64, json, sys, tempfile, zlib
from pathlib import Path
bundle = tempfile.TemporaryDirectory(prefix='paper_reproduction_')
root = Path(bundle.name)
for name, source in json.loads(zlib.decompress(base64.b64decode({packed!r}))).items():
    target = root / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(source, encoding='utf-8')
sys.path.insert(0, str(root))
ARCHIVE = json.loads((root/'runtime.json').read_text())
_loader = {{}}
exec(ARCHIVE['loader'], _loader)
_loader['NotebookBundleLoader'](ARCHIVE['sources'], ARCHIVE['packages']).install()
exec((root/'adapter.py').read_text())
{factory.split('# CPU smoke test')[0]}
exec((root/'grouped.py').read_text())
from workflow import run
"""
        flags = f"""MODE = {mode!r}
DEVICE = 'cuda:0'
ENV_BACKEND = 'hybrid'
PHYSICS_DTYPE = 'float64'
NUM_ENVS = {config['n_envs']}
SEED = {config['seed']}
TOTAL_STEPS = {config['total_steps']}
EVAL_EPISODES = {config['eval_episodes']}
CPU_WORKERS = {config['cpu_workers']}
RUN_REGRESSION_TESTS = True
RUN_CPU_SMOKE_TEST = False
RUN_CUDA_SMOKE_TEST = False
RUN_BENCHMARK = False
RUN_TRAINING = False
APPROVE_GPU_TRAINING = False
RUN_EVALUATION = False
RUN_VIDEO_EXPORT = False
RUN_EXPORT = True
"""
        cells = [('markdown', f'# {mode} — {name}\n\nHybrid implementation. Reference CPU simulator, Torch PPO and Torch DLS for C. CUDA verification requires a CUDA device. Run each notebook in a fresh kernel.'),
                 ('code', flags), ('code', setup), ('code', 'run(globals())\n')]
        nb = dict(nbformat=4, nbformat_minor=5, metadata=original['metadata'], cells=[
            dict(cell_type=kind, id=f'cell-{i}', metadata={}, source=source.splitlines(keepends=True),
                 **(dict(execution_count=None, outputs=[]) if kind == 'code' else {}))
            for i,(kind,source) in enumerate(cells)])
        (ROOT/'notebooks'/f'reproduction_{mode}_{name}_gpu.ipynb').write_text(json.dumps(nb,ensure_ascii=False)+'\n')


if __name__ == '__main__':
    build()
