"""Read-only PPO Gaussian/clip diagnostics and small paired terminal rollouts."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .configs import load_config
from .oscillation_diagnostics import save_csv
from .policy_tools import load_ppo, policy_experiment
from .state_observation import OBSERVATION_NAMES_44
from .task_d_core import create_task_core, observation_names
from ..manipulator_environment import Scene

MODELS = {
    'detour': 'runs/task1_d_run/best/best_model.zip',
    'alignment': 'runs/task1_d_alignment_run/best/best_model.zip',
    'terminal_only': 'runs/task1_d_terminal_only_run/best/best_model.zip',
}
TERMINAL_CONFIG = (Path(__file__).resolve().parents[3] / 'rl' / 'experiments')/'task1_d_terminal_only.json'


def target_and_applied(action, velocity, config, dt=None):
    """Counterfactual one-step calculation, checked against unchanged core.step."""
    clipped = np.clip(np.asarray(action, dtype=float), -1., 1.)
    target = clipped * [config.max_speed, config.max_yaw_rate]
    if config.forward_only:
        target[0] = (clipped[0]+1.)*config.max_speed/2.
    delta = np.array([config.max_acceleration, config.max_yaw_acceleration])*(config.dt if dt is None else dt)
    applied = np.asarray(velocity)+np.clip(target-velocity, -delta, delta)
    return clipped, target, applied


def gaussian_parameters(policy, observation):
    import torch
    if policy.policy.squash_output:
        raise ValueError('Squashed policies are not supported by Gaussian clipping diagnostics')
    tensor, _ = policy.policy.obs_to_tensor(np.asarray(observation, dtype=np.float32))
    with torch.no_grad():
        distribution = policy.policy.get_distribution(tensor).distribution
        if not isinstance(distribution, torch.distributions.Normal):
            raise ValueError('Expected SB3 diagonal Gaussian policy')
        mean = distribution.mean.cpu().numpy()[0].copy()
        std = distribution.stddev.cpu().numpy()[0].copy()
    return mean, std


def observation_set(trace_path, config):
    with Path(trace_path).open(encoding='utf-8') as f:
        trace = list(csv.DictReader(f))
    observations = np.array([[float(row[f'environment_observation_{i:02d}'])
                             for i in range(44)] for row in trace], dtype=np.float32)
    distances = np.linalg.norm(observations[:, :2], axis=1)
    errors = np.abs(np.arctan2(observations[:, 2], observations[:, 3]))
    def choose(mask, score):
        indices = np.flatnonzero(mask)
        if not len(indices):
            raise ValueError('Saved trace lacks a required diagnostic category')
        return int(indices[np.argmin(score[indices])])
    selection = {
        'detour_mid': choose((distances > 1.) & (observations[:, 4] > .05), abs(distances-1.8)),
        'approach': choose((distances > .3) & (distances < 1.), abs(distances-.6)),
        'near_position_residual': choose((distances >= .1) & (distances < .5), abs(distances-.15)),
        'near_large_yaw': choose((distances < .5) & (errors > .5), -np.arange(len(trace))),
    }
    records = [{'category': name, 'source': str(trace_path), 'trace_index': index,
                't_start_s': float(trace[index]['t_start_s']),
                'observation': observations[index].tolist()} for name, index in selection.items()]
    c, _, data = load_config(config)
    core = create_task_core(c, Scene.from_dict(data['scene']))
    for seed in (1000, 1001, 1002):
        obs, _ = core.reset(seed=seed)
        records.append({'category': 'terminal_initial', 'source': str(config), 'seed': seed,
                        'observation': obs.tolist()})
    return records


def offline(policy, records, config, rng, samples):
    rows = []
    for index, record in enumerate(records):
        obs = np.array(record['observation'], dtype=np.float32)
        mean, std = gaussian_parameters(policy, obs)
        deterministic, _ = policy.predict(obs, deterministic=True)
        draws = rng.normal(mean, std, size=(samples, 2))
        for sample_index, raw in enumerate(np.vstack([mean, draws])):
            clipped, target, applied = target_and_applied(raw, obs[4:6], config)
            row = {'observation_id': index, 'category': record['category'],
                   'mode': 'deterministic' if sample_index == 0 else 'stochastic',
                   'sample_index': sample_index-1}
            for j, axis in enumerate(('v', 'omega')):
                row.update({f'mean_{axis}': float(mean[j]), f'std_{axis}': float(std[j]),
                    f'raw_{axis}': float(raw[j]), f'clipped_{axis}': float(clipped[j]),
                    f'deterministic_{axis}': float(deterministic[j]),
                    f'target_{axis}': float(target[j]), f'applied_{axis}': float(applied[j]),
                    f'clipped_flag_{axis}': bool(abs(raw[j]) > 1.)})
            rows.append(row)
    return rows


def rollouts(policy, config, scene, seeds):
    import torch
    episode_rows, step_rows = [], []
    for seed in seeds:
        for deterministic in (True, False):
            torch.manual_seed(seed)
            core = create_task_core(config, scene)
            obs, _ = core.reset(seed=seed)
            initial = core.robot.base_pose.copy()
            forward = moving = steps = 0
            while True:
                mean, std = gaussian_parameters(policy, obs)
                tensor, _ = policy.policy.obs_to_tensor(obs)
                with torch.no_grad():
                    distribution = policy.policy.get_distribution(tensor)
                    raw = distribution.get_actions(deterministic=deterministic).cpu().numpy()[0]
                clipped = np.clip(raw, -1., 1.)
                obs, _, done, truncated, info = core.step(clipped)
                steps += 1
                forward += int(clipped[0] > -1.+1e-6)
                moving += int(info['actual_velocity'][0] > 1e-6)
                row = {'seed': seed, 'deterministic': deterministic, 't_s': float(core.drive.time)}
                for j, axis in enumerate(('v', 'omega')):
                    row.update({f'mean_{axis}': float(mean[j]), f'std_{axis}': float(std[j]),
                        f'raw_{axis}': float(raw[j]), f'clipped_{axis}': float(clipped[j]),
                        f'target_{axis}': float(info['target_velocity'][j]),
                        f'actual_{axis}': float(info['actual_velocity'][j])})
                step_rows.append(row)
                if done or truncated:
                    break
            episode_rows.append({'seed': seed, 'deterministic': deterministic,
                'initial_x': float(initial[0]), 'initial_y': float(initial[1]), 'initial_yaw': float(initial[2]),
                'forward_action_fraction': forward/steps, 'positive_actual_speed_fraction': moving/steps,
                'success': bool(info['is_success']), 'collision': bool(info['collision']),
                'timeout': bool(info['timeout']), 'final_position_error_m': info['position_error_m'],
                'final_yaw_error_rad': info['yaw_error_rad'], 'duration_s': float(core.drive.time)})
    return episode_rows, step_rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--trace', default='runs/task1_d_oscillation_diagnosis/A_trace.csv')
    parser.add_argument('--samples', type=int, default=128)
    parser.add_argument('--seeds', type=int, nargs='+', default=[1000, 1001, 1002])
    args = parser.parse_args(argv)
    if args.samples < 1 or not args.seeds:
        parser.error('positive samples and at least one seed required')
    import torch
    torch.set_num_threads(1)
    from ..manipulator_environment import Scene
    config, _, data = load_config(TERMINAL_CONFIG)
    scene = Scene.from_dict(data['scene'])
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=False)
    records = observation_set(args.trace, TERMINAL_CONFIG)
    (out/'observations.json').write_text(json.dumps({'names': OBSERVATION_NAMES_44,
        'scaling': 'raw SI, no VecNormalize', 'records': records}, indent=2), encoding='utf-8')
    all_rows, all_episodes, all_steps, summary = [], [], [], {}
    for name, path in MODELS.items():
        before_hash = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        original_config, _, _, _ = policy_experiment(path)
        if tuple(observation_names(original_config)) != tuple(OBSERVATION_NAMES_44):
            raise ValueError(f'{name}: incompatible observation schema')
        if (original_config.max_speed, original_config.max_yaw_rate, original_config.forward_only) != (.6, 1.2, True):
            raise ValueError(f'{name}: incompatible action scaling')
        policy = load_ppo(path, 'cpu', 44)
        offline_rows = offline(policy, records, config, np.random.default_rng(42), args.samples)
        episodes, steps = rollouts(policy, config, scene, args.seeds)
        all_rows.extend({'model': name, **r} for r in offline_rows)
        all_episodes.extend({'model': name, **r} for r in episodes)
        all_steps.extend({'model': name, **r} for r in steps)
        deterministic = [r for r in offline_rows if r['mode'] == 'deterministic']
        stochastic = [r for r in offline_rows if r['mode'] == 'stochastic']
        statistics = {}
        for axis in ('v', 'omega'):
            means = [r['mean_'+axis] for r in deterministic]
            statistics[axis] = {'mean_raw_mean': float(np.mean(means)),
                'minimum_raw_mean': float(min(means)), 'maximum_raw_mean': float(max(means)),
                'distribution_std_mean': float(np.mean([r['std_'+axis] for r in deterministic])),
                'raw_mean_outside_fraction': float(np.mean(np.abs(means)>1)),
                'raw_mean_le_minus_one_fraction': float(np.mean(np.array(means)<=-1)),
                'sample_clip_fraction': float(np.mean([r['clipped_flag_'+axis] for r in stochastic]))}
        statistics['per_observation_forward_probability'] = [
            .5*math.erfc((-1.-r['mean_v'])/(r['std_v']*np.sqrt(2.))) for r in deterministic]
        statistics['rollouts'] = {}
        for mode in (True, False):
            subset = [r for r in episodes if r['deterministic'] == mode]
            statistics['rollouts']['deterministic' if mode else 'stochastic'] = {
                key: float(np.mean([r[key] for r in subset])) for key in (
                    'forward_action_fraction', 'positive_actual_speed_fraction', 'success',
                    'final_position_error_m', 'final_yaw_error_rad')}
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != before_hash:
            raise RuntimeError('source model changed')
        summary[name] = {'path': path, 'sha256': before_hash, **statistics}
    save_csv(out/'distribution_comparison.csv', all_rows)
    save_csv(out/'rollout_episodes.csv', all_episodes)
    save_csv(out/'rollout_steps.csv', all_steps)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    for model, offset in zip(MODELS, (-.12, 0., .12)):
        subset = [r for r in all_rows if r['model'] == model and r['mode'] == 'deterministic']
        for ax, axis in zip(axes, ('v', 'omega')):
            ax.errorbar(np.arange(len(records))+offset, [r['mean_'+axis] for r in subset],
                        yerr=[r['std_'+axis] for r in subset], marker='o', capsize=3, label=model)
    for ax, axis in zip(axes, ('v', 'omega')):
        ax.axhline(-1, color='gray', linestyle='--'); ax.axhline(1, color='gray', linestyle='--')
        ax.set_ylabel('raw mean +/- distribution std: '+axis); ax.legend(); ax.grid()
    axes[-1].set_xticks(range(len(records)), [r['category']+str(i) for i, r in enumerate(records)], rotation=25)
    fig.tight_layout(); fig.savefig(out/'distributions.png', dpi=150); plt.close(fig)
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    for ax, model in zip(axes, MODELS):
        for mode in (True, False):
            subset = [r for r in all_steps if r['model'] == model and r['seed'] == args.seeds[0] and r['deterministic'] == mode]
            label = 'deterministic' if mode else 'stochastic'
            ax.plot([r['t_s'] for r in subset], [r['target_v'] for r in subset], '--', label=label+' target v')
            ax.plot([r['t_s'] for r in subset], [r['actual_v'] for r in subset], label=label+' actual v')
        ax.set_ylabel(model+' [m/s]'); ax.legend(); ax.grid()
    axes[-1].set_xlabel('time [s]'); fig.tight_layout(); fig.savefig(out/'velocities.png', dpi=150); plt.close(fig)
    payload = {'observations': len(records), 'samples_per_observation': args.samples,
        'rollout_seeds': args.seeds, 'normalization': 'Existing raw SI 44D inputs; external VecNormalize unsupported.',
        'offline_velocity_note': 'applied columns are counterfactual one-step limits from observation velocities, not integrated rollouts.',
        'summary': summary}
    (out/'summary.json').write_text(json.dumps(payload, indent=2), encoding='utf-8')
    print(json.dumps(payload, indent=2))


if __name__ == '__main__':
    main()
