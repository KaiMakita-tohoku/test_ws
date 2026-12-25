"""Evaluate trained policies and the non-learned baselines under shared conditions.
Usage: python compare.py --runs runs/curriculum_A runs/curriculum_B ... --out results/comparison
Every method uses the same evaluation seeds (disjoint from training), limits and episode settings."""
import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ee_traj.baselines import BASELINES  # noqa: E402
from ee_traj.config import Config  # noqa: E402
from ee_traj.env import EETrajectoryEnv  # noqa: E402
from ee_traj.evaluate import evaluate, policy_actor  # noqa: E402
from ee_traj.ppo import ActorCritic  # noqa: E402

CONDITIONS = {
    'stage1': dict(stage=1),
    'stage2': dict(stage=2),
    'stage3': dict(stage=3),
    'stage3_unseen_sizes': dict(stage=3, obstacle_size=(0.40, 0.60)),
    'stage3_unseen_shapes': dict(stage=3, obstacle_shapes=('ellipse', 'L')),
    'stage3_obs_noise': dict(stage=3, obs_noise=0.02),
    'stage3_tracking_error': dict(stage=3, track_pos_noise=0.01, track_yaw_noise=0.02),
}
KEYS = ('success_rate', 'collision_rate', 'timeout_rate', 'out_of_bounds_rate', 'base_collision_rate',
        'out_of_reach_rate', 'pos_error', 'yaw_error',
        'time_to_goal_success', 'path', 'speed_mean', 'speed_max', 'omega_mean', 'omega_max', 'acc_max',
        'alpha_max', 'jerk_mean', 'min_clearance', 'replan_jump_mean', 'pred_collision_rate',
        'reference_violation_rate', 'reference_deviation', 'base_collision', 'reach_out_rate', 'base_stuck_rate')


def load_policy(run, device):
    cfg = Config.load(Path(run) / 'config.json')
    env = EETrajectoryEnv(replace(cfg, num_envs=2), device)
    model = ActorCritic(env.obs_dim, env.act_dim, cfg.hidden, cfg.init_log_std).to(device)
    model.load_state_dict(torch.load(Path(run) / 'model.pt', map_location=device)['model'])
    model.eval()
    return cfg, model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', nargs='*', default=[])
    p.add_argument('--out', required=True)
    p.add_argument('--episodes', type=int, default=1024)
    p.add_argument('--seed', type=int, default=50_000)
    p.add_argument('--sensor', default='ee', help="baselines' sensor when no run is given ('ee' or 'base')")
    a = p.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    methods = {}
    for run in a.runs:
        cfg, model = load_policy(run, device)
        name = cfg.action_mode + ('+aux' if cfg.aux_prediction else '') + f'_s{cfg.seed}'
        methods[name] = (replace(cfg, aux_prediction=False), policy_actor(model), str(run))
    sensors = {cfg.sensor for cfg, _, _ in methods.values()} or {a.sensor}
    assert len(sensors) == 1, f'runs with different sensors {sensors}: compare them separately'
    base = Config(action_mode='A', sensor=sensors.pop())        # baselines see what the policies see
    for name, fn in BASELINES.items():
        methods[f'baseline_{name}'] = (base, (lambda f: lambda env, obs: f(env))(fn), 'non-learned')
    results = {}
    for name, (cfg, act, src) in methods.items():
        results[name] = dict(source=src)
        for cond, override in CONDITIONS.items():
            ev = evaluate(cfg, act, device, a.episodes, a.seed, **override)
            results[name][cond] = {k: ev['summary'][k] for k in KEYS}
            s = ev['summary']
            print(f"{name:20s} {cond:24s} success {s['success_rate']:.3f} collision {s['collision_rate']:.3f} "
                  f"timeout {s['timeout_rate']:.3f}", flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'comparison.json').write_text(json.dumps(dict(episodes=a.episodes, seed=a.seed, conditions=CONDITIONS,
                                                         results=results), indent=1, default=str))
    lines = ['# Comparison', '', f'{a.episodes} episodes per cell, evaluation seed {a.seed} (training seeds differ), '
             f'obstacle sensor {base.sensor!r}.', '',
             '## Success / collision / timeout', '',
             '| method | ' + ' | '.join(CONDITIONS) + ' |', '|---' * (len(CONDITIONS) + 1) + '|']
    for name, r in results.items():
        lines.append(f'| {name} | ' + ' | '.join(
            f"{r[c]['success_rate']:.3f} / {r[c]['collision_rate']:.3f} / {r[c]['timeout_rate']:.3f}"
            for c in CONDITIONS) + ' |')
    q = KEYS[4:]
    lines += ['', '## Trajectory quality (stage3)', '', '| method | ' + ' | '.join(q) + ' |', '|---' * (len(q) + 1) + '|']
    for name, r in results.items():
        lines.append(f'| {name} | ' + ' | '.join(f"{r['stage3'][k]:.3f}" for k in q) + ' |')
    # mean and standard deviation over seeds (methods named <method>_s<seed>)
    groups = {}
    for name in results:
        groups.setdefault(name.rsplit('_s', 1)[0] if '_s' in name and name.rsplit('_s', 1)[1].isdigit() else name,
                          []).append(name)
    if any(len(v) > 1 for v in groups.values()):
        lines += ['', '## Over seeds: success / collision (mean ± sd)', '',
                  '| method | seeds | ' + ' | '.join(CONDITIONS) + ' |', '|---' * (len(CONDITIONS) + 2) + '|']
        for g, names in groups.items():
            cells = []
            for c in CONDITIONS:
                sr = torch.tensor([results[n][c]['success_rate'] for n in names])
                cr = torch.tensor([results[n][c]['collision_rate'] for n in names])
                sd = lambda x: float(x.std()) if len(x) > 1 else 0.0
                cells.append(f'{float(sr.mean()):.3f}±{sd(sr):.3f} / {float(cr.mean()):.3f}±{sd(cr):.3f}')
            lines.append(f'| {g} | {len(names)} | ' + ' | '.join(cells) + ' |')
    (out / 'comparison.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
