"""A/B/C diagnostic interventions; no model, reward or training changes."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .policy_tools import load_ppo, policy_experiment
from .task_d_core import create_task_core, observation_names


class AngularFilter:
    def __init__(self, alpha=.2):
        if not np.isfinite(alpha) or not 0 < alpha <= 1:
            raise ValueError('alpha must be in (0, 1]')
        self.alpha = alpha
        self.reset()

    def reset(self):
        self.value = 0.

    def update(self, command):
        self.value = self.alpha * command + (1-self.alpha) * self.value
        return self.value


def policy_input(observation, condition, previous_indices):
    result = observation.copy()
    if condition == 'B':
        result[list(previous_indices)] = 0.
    return result


def sign_flip(a, b):
    return bool(a*b < 0 and min(abs(a), abs(b)) > 1e-6)


def record(policy, core, condition, seed=1000, alpha=.2):
    observation, _ = core.reset(seed=seed)
    indices = (6, 7) if core.config.observation_mode == 'lidar44' else (10, 11)
    filt = AngularFilter(alpha)  # Independent zero state for every rollout.
    rows, observations = [], []
    initial_pose = core.robot.base_pose.copy()
    previous_command = previous_actual = 0.
    while True:
        environment_observation = observation.copy()
        fed = policy_input(observation, condition, indices)
        observations.append(fed.copy())
        action, _ = policy.predict(fed, deterministic=True)
        action = np.clip(np.asarray(action, dtype=np.float32), -1., 1.)
        c = core.config
        raw = float(action[1])*c.max_yaw_rate
        filtered = filt.update(raw) if condition == 'C' else raw
        executed = action.copy()
        executed[1] = filtered/c.max_yaw_rate
        before = core.robot.base_pose.copy()
        start_time = core.drive.time
        before_actual = core.drive.yaw_rate
        _, reward, terminated, truncated, info = core.step(executed)
        # The sensor reports the policy's previous RAW action. Only the actuator
        # command is filtered; never feed the filtered action back as raw action.
        core.previous_action = action.copy()
        observation = core.observation()
        pose = core.robot.base_pose
        _, error = core.goal_errors()
        actual = float(core.drive.yaw_rate)
        row = dict(t_start_s=float(start_time), t_s=float(core.drive.time),
            x_m=float(pose[0]), y_m=float(pose[1]), yaw_rad=float(pose[2]),
            yaw_before_rad=float(before[2]), position_error_m=info['position_error_m'],
            yaw_error_rad=float(error), action_v=float(action[0]), action_omega=float(action[1]),
            previous_action_v_observed=float(fed[indices[0]]),
            previous_action_omega_observed=float(fed[indices[1]]),
            omega_cmd_rad_s=raw, omega_filtered_rad_s=float(filtered),
            omega_before_rad_s=float(before_actual), omega_actual_rad_s=actual,
            v_target_m_s=float(info['target_velocity'][0]), v_actual_m_s=float(core.drive.speed),
            command_sign_flip=sign_flip(previous_command, raw) if rows else False,
            command_delta_rad_s=raw-previous_command,
            actual_delta_rad_s=actual-previous_actual,
            reward=float(reward), success=bool(info['is_success']),
            collision=bool(info['collision']), timeout=bool(info['timeout']))
        row.update({f'observation_{i:02d}': float(v) for i, v in enumerate(fed)})
        row.update({f'environment_observation_{i:02d}': float(v)
                    for i, v in enumerate(environment_observation)})
        row.update({f'reward_{k}': float(v) for k, v in info['reward_components'].items()})
        rows.append(row)
        previous_command, previous_actual = raw, actual
        if terminated or truncated:
            break
    return rows, np.array(observations), initial_pose


def summarize(rows, goal_yaw):
    tail = [r for r in rows if r['t_start_s'] >= rows[-1]['t_s']-5.-1e-8]
    get = lambda key: np.array([r[key] for r in tail])
    first, last = tail[0], rows[-1]
    flips = sum(sign_flip(a, b) for a, b in zip(get('omega_cmd_rad_s')[:-1], get('omega_cmd_rad_s')[1:]))
    result = {'terminal_window_s': last['t_s']-first['t_start_s'],
        'terminal_command_sign_flips': flips,
        'terminal_command_sign_flip_rate': flips/max(1, len(tail)-1),
        'terminal_command_sign_flips_per_s': flips/(last['t_s']-first['t_start_s']),
        'terminal_yaw_change_rad': last['yaw_rad']-first['yaw_before_rad'],
        'terminal_abs_yaw_error_reduction_rad': abs(np.arctan2(np.sin(goal_yaw-first['yaw_before_rad']),
            np.cos(goal_yaw-first['yaw_before_rad'])))-abs(last['yaw_error_rad']),
        'final_position_error_m': last['position_error_m'],
        'final_abs_yaw_error_rad': abs(last['yaw_error_rad']),
        'minimum_position_error_m': min(r['position_error_m'] for r in rows),
        'success': last['success'], 'collision': last['collision'], 'timeout': last['timeout'],
        'duration_s': last['t_s'],
        'path_length_m': sum(abs(r['v_actual_m_s'])*(r['t_s']-r['t_start_s']) for r in rows)}
    for key in ('omega_cmd_rad_s', 'omega_filtered_rad_s', 'omega_actual_rad_s', 'v_actual_m_s'):
        result['terminal_mean_'+key] = float(get(key).mean())
        result['terminal_std_'+key] = float(get(key).std())
    return result


def save_csv(path, rows):
    with Path(path).open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def sensitivity(policy, observations, rows, max_yaw_rate, previous_index):
    # Prefer a terminal pair with alternating commands and similar period-2 states.
    candidates = [i for i in range(1, len(rows)-1)
        if rows[i]['t_s'] >= rows[-1]['t_s']-5 and rows[i]['command_sign_flip']
        and rows[i+1]['command_sign_flip']]
    if not candidates:
        return [], None
    index = candidates[-1]
    pair = observations[index:index+2].copy()
    output = []
    for j, obs in enumerate(pair):
        for previous in np.linspace(-1., 1., 201):
            modified = obs.copy(); modified[previous_index] = previous
            action, _ = policy.predict(modified, deterministic=True)
            output.append({'pair_index': j, 'previous_action_omega': float(previous),
                           'output_action_omega': float(action[1]),
                           'omega_cmd_rad_s': float(action[1])*max_yaw_rate})
    return output, {'row_indices': [index, index+1], 'observations': pair.tolist(),
                    'rows': rows[index:index+2]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--seed', type=int, default=1000)
    parser.add_argument('--alpha', type=float, default=.2)
    args = parser.parse_args(argv)
    AngularFilter(args.alpha)
    config, _, scene, _ = policy_experiment(args.model)
    policy = load_ppo(args.model, 'cpu', len(observation_names(config)))
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=False)
    import torch
    torch.set_num_threads(1)
    results, traces, inputs, starts = {}, {}, {}, []
    for condition in 'ABC':
        core = create_task_core(config, scene)
        rows, observations, initial = record(policy, core, condition, args.seed, args.alpha)
        starts.append(initial)
        traces[condition], inputs[condition] = rows, observations
        results[condition] = summarize(rows, scene.goal.pose[2])
        save_csv(out/(condition+'_trace.csv'), rows)
    for pose in starts[1:]:
        np.testing.assert_array_equal(pose, starts[0])
    save_csv(out/'comparison.csv', [{'condition': k, **v} for k, v in results.items()])
    sweep, pair = sensitivity(policy, inputs['A'], traces['A'], config.max_yaw_rate,
                              7 if config.observation_mode == 'lidar44' else 11)
    if sweep:
        save_csv(out/'sensitivity.csv', sweep)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(4, 1, figsize=(12, 12), sharex=True)
    for condition, rows in traces.items():
        t = [r['t_start_s'] for r in rows]
        axes[0].plot(t, [r['omega_cmd_rad_s'] for r in rows], label=condition+' raw')
        axes[1].plot(t, [r['omega_actual_rad_s'] for r in rows], label=condition+' actual')
        if condition == 'C':
            axes[0].plot(t, [r['omega_filtered_rad_s'] for r in rows], '--', label='C filtered')
        axes[2].plot([r['t_s'] for r in rows], np.rad2deg([r['yaw_error_rad'] for r in rows]), label=condition)
        axes[3].plot(t, [r['previous_action_omega_observed'] for r in rows], label=condition)
    for ax, label in zip(axes, ('target omega [rad/s]', 'actual omega [rad/s]', 'signed Yaw error [deg]', 'observed previous angular action')):
        ax.set_ylabel(label); ax.grid(); ax.legend()
    axes[-1].set_xlabel('time [s]')
    fig.tight_layout(); fig.savefig(out/'timeseries.png', dpi=150)
    axes[-1].set_xlim(max(0., traces['A'][-1]['t_s']-5), traces['A'][-1]['t_s'])
    fig.savefig(out/'terminal_5s.png', dpi=150); plt.close(fig)
    if sweep:
        fig, ax = plt.subplots()
        for j in (0, 1):
            subset = [r for r in sweep if r['pair_index'] == j]
            ax.plot([r['previous_action_omega'] for r in subset],
                    [r['output_action_omega'] for r in subset], label=f'frozen state {j}')
        ax.plot([-1, 1], [-1, 1], 'k:', label='output = previous action')
        ax.set(xlabel='previous angular action', ylabel='output angular action')
        ax.legend(); ax.grid(); fig.tight_layout(); fig.savefig(out/'sensitivity.png', dpi=150); plt.close(fig)
    payload = {'model': args.model, 'seed': args.seed, 'alpha': args.alpha,
        'episodes_per_condition': 1, 'initial_pose': starts[0].tolist(),
        'notes': ['B is an artificial observation ablation, not normal policy evaluation.',
                  'C filters raw target omega before existing acceleration limit; raw action remains in next observation.',
                  'Trace observations/actions are at t_start; pose/errors/rewards are at t_s.',
                  'C introduces unobserved filter memory for this existing policy; this is a diagnostic intervention only.'],
        'results': results, 'period_two_pair': pair}
    (out/'summary.json').write_text(json.dumps(payload, indent=2), encoding='utf-8')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
