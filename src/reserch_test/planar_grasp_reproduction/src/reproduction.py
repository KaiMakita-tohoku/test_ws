"""Packaging orchestration only; the frozen simulator and PPO are unchanged."""
from pathlib import Path
import csv
import hashlib
import importlib.abc
import json
import sys
import uuid
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'configs/success_config.json'
MODEL = ROOT / 'models/best_model.zip'

class BlockOriginalProject(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'reserch_test' or fullname.startswith('reserch_test.'):
            raise ImportError('Original project imports are forbidden in the reproduction package')

if not any(isinstance(x, BlockOriginalProject) for x in sys.meta_path):
    sys.meta_path.insert(0, BlockOriginalProject())

def json_read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def json_write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')

def new_session():
    from datetime import datetime
    path = ROOT / 'outputs' / (datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:8])
    path.mkdir(parents=True, exist_ok=False)
    return path

def invoke(main, arguments):
    previous = sys.argv[:]
    try:
        sys.argv = ['reproduction', *map(str, arguments)]
        return main()
    finally:
        sys.argv = previous

def run_evaluation(output, episodes=20, seed=1000, model=MODEL):
    from planar_snapshot.rl.planar_grasp.evaluate import main
    invoke(main, ['--config', CONFIG, '--model', model, '--episodes', episodes, '--seed', seed, '--output', output])
    return json_read(Path(output) / 'summary.json')

def run_fresh_training(output, timesteps=200000):
    from planar_snapshot.rl.planar_grasp.train import main
    invoke(main, ['--config', CONFIG, '--output', output, '--timesteps', timesteps, '--selection-seed', 2000, '--device', 'cpu'])

def summarize_csv(directory):
    with (Path(directory) / 'episodes.csv').open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    successes = [row for row in rows if row['success'] == 'True']
    speeds = [float(row['grasp_speed_m_s']) for row in successes]
    return dict(episodes=len(rows), success_rate=len(successes)/len(rows),
        mean_grasp_speed_m_s=float(np.mean(speeds)) if speeds else None,
        minimum_grasp_speed_m_s=min(speeds) if speeds else None,
        mean_grasp_time_s=float(np.mean([float(row['grasp_time_s']) for row in successes])) if successes else None)

def compare_evaluation(directory, baseline='comparison20'):
    directory = Path(directory)
    reference = ROOT / 'results' / baseline
    actual = json_read(directory / 'summary.json')
    expected = json_read(reference / 'summary.json')
    comparisons = {}
    for key, value in expected.items():
        if isinstance(value, (bool, int, float)) or key in ('termination_counts', 'episode_seeds', 'observation_names'):
            other = actual.get(key)
            comparisons[key] = bool(np.isclose(other, value, rtol=0, atol=1e-12)) if isinstance(value, (int, float)) else other == value
    numeric_columns = ['grasp_speed_m_s','duration_s','grasp_time_s','ee_distance_m','path_length_m','episode_return']
    with (reference/'episodes.csv').open(newline='') as f: old = list(csv.DictReader(f))
    with (directory/'episodes.csv').open(newline='') as f: new = list(csv.DictReader(f))
    per_episode = len(old) == len(new) and all(
        a['reason'] == b['reason'] and a['success'] == b['success'] and
        all(np.isclose(float(a[k]), float(b[k]), rtol=0, atol=1e-12) for k in numeric_columns)
        for a,b in zip(old,new))
    report = {'baseline':baseline,'summary_checks':comparisons,'per_episode_numeric_and_reason_match':bool(per_episode),
        'all_match':bool(all(comparisons.values()) and per_episode), 'absolute_tolerance':1e-12,
        'excluded':'policy path, plot/video metadata, planning wall-clock timing; simulation outputs compared'}
    json_write(directory/'comparison.json',report)
    return report

def local_runtime_paths():
    from planar_snapshot.rl.whole_body.config import URDF
    paths = {name:str(Path(module.__file__).resolve()) for name,module in sys.modules.items()
        if name.startswith('planar_snapshot') and getattr(module,'__file__',None)}
    assert all(Path(path).is_relative_to(ROOT) for path in paths.values())
    assert Path(URDF).resolve().is_relative_to(ROOT) and Path(URDF).is_file()
    return {'modules':paths,'urdf':str(URDF),'original_imports_blocked':True}

def verify_manifest():
    manifest = json_read(ROOT/'manifest.json')
    errors = []
    for item in manifest['files']:
        file = ROOT/item['path']
        if not file.is_file() or file.stat().st_size != item['bytes'] or hashlib.sha256(file.read_bytes()).hexdigest() != item['sha256']:
            errors.append(item['path'])
    if errors: raise AssertionError('Manifest mismatch: '+repr(errors))
    return {'verified_files':len(manifest['files']),'sha256_match':True}

def video_from_trace(evaluation_dir, destination):
    from planar_snapshot.rl.planar_grasp.config import load
    from planar_snapshot.rl.planar_grasp.env import PlanarGraspEnv
    from planar_snapshot.rl.planar_grasp.view import movie
    env = PlanarGraspEnv(load(CONFIG),record=True)
    try:
        env.reset(seed=1000)
        env.trace = json_read(Path(evaluation_dir)/'episode_000_trace.json')
        return movie(env, destination)
    finally:
        env.close()
