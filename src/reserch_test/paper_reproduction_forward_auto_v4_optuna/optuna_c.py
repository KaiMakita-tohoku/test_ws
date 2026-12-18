"""Optuna search of STEP_DISTANCE_WEIGHT for C-IR-Auto-Forward-v4 (user instruction 2026-12-19).

Runs the v4 Notebook's own code (cells 1-8 executed as files, Notebook unchanged): the CUDA
validation and training-layout smoke of cell 8 once per process, then per trial run_training with
a short budget and the deterministic evaluation (100 episodes, seeds 31000+i). Only
STEP_DISTANCE_WEIGHT changes between trials; task, seed 42, preset, backend and PPO are fixed.
Reward scale changes with the weight, so the objective uses task outcomes, never the return:
    success + 0.1*grasp + 0.01*closure (any IR closure start) + 0.01*closeness,
closeness = mean(clip(1 - final gripper-object distance / 1 m, 0, 1)). The unsafe-end rate is
recorded per trial. SQLite storage; rerunning continues the study (its settings must match).

    cd src/reserch_test
    ../../.venv/bin/python paper_reproduction_forward_auto_v4_optuna/optuna_c.py --trials 12 --trial-timesteps 1000000
"""
import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE.parent / 'reproduction_C_inequality_retreat_auto_forward_v4_gpu.ipynb'
ROOT = HERE.parent / 'paper_reproduction_inequality_runs' / 'optuna'
UNSAFE = ('body_collision', 'finger_penetration', 'out_of_bounds')
SCORE = dict(success=1., grasp=.1, closure=.01, closeness=.01)


def load_notebook(work, smoke):
    """Execute Notebook cells 1-8 (code cells 0-7; cell 8 is the validation, skipped for smoke)."""
    nb = json.loads(NOTEBOOK.read_text())
    cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
    ns = {'__name__': '__main__'}
    work.mkdir(parents=True, exist_ok=True)
    for i, code in enumerate(cells[:7 if smoke else 8]):
        if i == 0:
            # Training is driven here; cell 8 runs validation and the layout smoke only.
            code += ('\nRUN_TRAINING = True\nRUN_EVALUATION = False\nEXPORT_RESULTS = False\n'
                     + ('RUN_CUDA_VALIDATION = False\n' if smoke else ''))
        path = work / f'cell{i}.py'
        path.write_text(code)
        exec(compile(code, str(path), 'exec'), ns)
    if smoke:
        # Smoke runs only check this script's plumbing; they never count as validated training.
        ns.update(CUDA_VALIDATED=True, STANDARD_STATISTICS_PASSED=True, TRAINING_SMOKE_PASSED=True,
                  SELECTED_BACKEND=ns.get('BACKEND', 'FULL_GRAPH'))
    for flag in ('CUDA_VALIDATED', 'STANDARD_STATISTICS_PASSED', 'TRAINING_SMOKE_PASSED'):
        if not ns.get(flag):
            raise RuntimeError(f'{flag} is not set after cell 8')
    return ns


def score(result):
    episodes = result['episodes']
    n = len(episodes)
    distance = [math.dist(e['ee'], e['object_pose'][:2]) for e in episodes]
    rates = dict(success=sum(bool(e.get('retreat_success')) for e in episodes) / n,
                 grasp=sum(bool(e['grasped']) for e in episodes) / n,
                 closure=sum(e['automatic_closure_starts'] > 0 for e in episodes) / n,
                 closeness=sum(min(1., max(0., 1 - d)) for d in distance) / n,
                 unsafe=sum(e['outcome'] in UNSAFE for e in episodes) / n,
                 median_final_distance=sorted(distance)[n // 2])
    return sum(SCORE[k] * rates[k] for k in SCORE), rates


def main():
    import optuna
    parser = argparse.ArgumentParser()
    parser.add_argument('--study', default='C_IR_AUTO_FORWARD_V4_step_distance_weight_v1')
    parser.add_argument('--trials', type=int, default=12)
    parser.add_argument('--trial-timesteps', type=int, default=1_000_000)
    parser.add_argument('--eval-episodes', type=int, default=100)
    parser.add_argument('--low', type=float, default=.01)
    parser.add_argument('--high', type=float, default=1.)
    parser.add_argument('--smoke', action='store_true', help='skip the CUDA validation; plumbing check only')
    args = parser.parse_args()
    if not 0 < args.low <= .03 <= args.high <= 1:
        raise ValueError('the range must lie in (0, 1] and contain the v4 default 0.03')
    root = ROOT / args.study
    root.mkdir(parents=True, exist_ok=True)
    ns = load_notebook(root / 'cells', args.smoke)
    fixed = dict(notebook=NOTEBOOK.name, task=ns['TASK_MODE'], seed=ns['SEED'], preset=ns['TRAINING_PRESET'],
                 backend=ns['SELECTED_BACKEND'], ir_beam_from_tip=ns['IR_BEAM_FROM_TIP'],
                 trial_timesteps=args.trial_timesteps, eval_episodes=args.eval_episodes,
                 space=dict(STEP_DISTANCE_WEIGHT=[args.low, args.high, 'log']), score=SCORE, smoke=args.smoke)
    config = root / 'study_config.json'
    if config.exists() and json.loads(config.read_text()) != fixed:
        raise ValueError(f'{config} differs from these settings; use a new --study name')
    config.write_text(json.dumps(fixed, indent=2))
    storage = f'sqlite:///{(root / "study.db").resolve()}'
    try:
        previous = len(optuna.load_study(study_name=args.study, storage=storage).trials)
    except KeyError:
        previous = 0
    # A resumed process with the same sampler seed would repeat the first proposals.
    study = optuna.create_study(study_name=args.study, storage=storage, direction='maximize', load_if_exists=True,
                                sampler=optuna.samplers.TPESampler(seed=ns['SEED'] + previous))
    live = (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.RUNNING, optuna.trial.TrialState.WAITING)
    if not any(t.params.get('STEP_DISTANCE_WEIGHT') == .03 for t in study.get_trials(deepcopy=False, states=live)):
        study.enqueue_trial(dict(STEP_DISTANCE_WEIGHT=.03))  # v4 default first

    def objective(trial):
        weight = trial.suggest_float('STEP_DISTANCE_WEIGHT', args.low, args.high, log=True)
        out = root / f'trial_{trial.number:04d}'
        out.mkdir(exist_ok=False)
        ns['STEP_DISTANCE_WEIGHT'] = weight
        ns['TOTAL_TIMESTEPS'] = args.trial_timesteps
        ns['RESUME_TRAINING'] = False
        # Validation ran at the Notebook default (0.03); the weight enters only the reward, linearly.
        probe = ns['make_batch'](1, ns['DEVICE'], ns['TASK_MODE'], ns['SEED'])
        if probe.step_distance_weight != weight:
            raise RuntimeError('the trial weight did not reach the environment')
        del probe
        trainer = None
        start = time.time()
        try:
            trainer = ns['run_training'](ns, out)
            ns['evaluate'](ns, trainer, out / 'evaluation_det.json', args.eval_episodes, False, False)
        finally:
            del trainer
            gc.collect()
            ns['torch'].cuda.empty_cache()
        value, rates = score(json.loads((out / 'evaluation_det.json').read_text()))
        for k, v in rates.items():
            trial.set_user_attr(k, v)
        trial.set_user_attr('output', str(out))
        trial.set_user_attr('seconds', round(time.time() - start, 1))
        (out / 'trial.json').write_text(json.dumps(dict(weight=weight, score=value, **rates), indent=2))
        print(f'trial {trial.number}: weight {weight:.4f} score {value:.4f} {rates}', flush=True)
        return value

    done = sum(t.state.is_finished() for t in study.trials)
    remaining = max(0, args.trials - done)
    print(f'Study {args.study}: {done} finished, running {remaining} '
          f'(up to {remaining * args.trial_timesteps:,} transitions)', flush=True)
    study.optimize(objective, n_trials=remaining, gc_after_trial=True)
    study.trials_dataframe().to_csv(root / 'trials.csv', index=False)
    complete = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    best = max(complete, key=lambda t: t.value) if complete else None
    summary = dict(study=args.study, config=fixed, finished=len(study.trials), complete=len(complete),
                   best=None if best is None else dict(number=best.number, value=best.value,
                                                       params=best.params, attrs=best.user_attrs))
    (root / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    sys.exit(main())
