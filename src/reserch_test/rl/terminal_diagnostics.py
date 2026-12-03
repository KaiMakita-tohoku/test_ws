"""One-policy-episode terminal diagnosis. No reward changes or PPO learning."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from ..manipulator_environment import motion_collisions, rotation, wrap_angle
from ..mobile_manipulator_2d import DifferentialDrive2D, MobileManipulator2D
from .policy_tools import load_ppo, policy_experiment
from .task_d_core import observation_names


def record_policy_episode(policy, env, seed=1000):
    observation, _ = env.reset(seed=seed)
    core = env.core
    rows = []
    while True:
        before = core.robot.base_pose.copy()
        old_distance, old_error = core.goal_errors()
        observed_error = float(np.arctan2(observation[2], observation[3]))
        old_time = float(core.drive.time)
        before_velocity = np.array([core.drive.speed, core.drive.yaw_rate])
        action, _ = policy.predict(observation, deterministic=True)
        observation, reward, terminated, truncated, info = env.step(action)
        _, error = core.goal_errors()
        after = core.robot.base_pose
        row = {'t_start_s': old_time, 't_s': float(core.drive.time),
               'x_m': float(after[0]), 'y_m': float(after[1]), 'yaw_rad': float(after[2]),
               'position_error_before_m': old_distance, 'position_error_m': info['position_error_m'],
               'yaw_error_before_rad': old_error, 'yaw_error_rad': error,
               'yaw_error_deg': float(np.rad2deg(error)), 'observed_yaw_error_rad': observed_error,
               'yaw_observation_residual_rad': float(abs(wrap_angle(observed_error - old_error))),
               'action_v': float(action[0]), 'action_omega': float(action[1]),
               'v_before_m_s': float(before_velocity[0]), 'omega_before_rad_s': float(before_velocity[1]),
               'v_target_m_s': float(info['target_velocity'][0]),
               'omega_target_rad_s': float(info['target_velocity'][1]),
               'v_applied_m_s': float(info['actual_velocity'][0]),
               'omega_applied_rad_s': float(info['actual_velocity'][1]),
               'yaw_rate_kinematic_residual': float(abs(wrap_angle(after[2] - before[2])
                                                        / (core.drive.time - old_time) - info['actual_velocity'][1])),
               'target_turn_reduces_yaw_error': bool(old_error * info['target_velocity'][1] > 0),
               'actual_turn_reduces_yaw_error': bool(old_error * info['actual_velocity'][1] > 0),
               'reward': float(reward), 'position_progress': info['reward_components']['position_progress'],
               'orientation_progress': info['reward_components']['orientation_progress'],
               'near_goal_orientation_progress': info['reward_components'].get('near_goal_orientation', 0.),
               'position_condition': bool(info['position_error_m'] < core.config.position_tolerance),
               'yaw_condition': bool(abs(error) < core.config.yaw_tolerance),
               'success': bool(info['is_success']), 'collision': bool(info['collision']),
               'timeout': bool(info['timeout'])}
        rows.append(row)
        if terminated or truncated:
            break
    return rows, core.trajectory()


def rotation_probe(scene, pose, goal_yaw):
    """Independent zero-v test at the measured near-goal pose, not a policy override."""
    robot = MobileManipulator2D()
    drive = DifferentialDrive2D(robot)
    drive.reset(pose)
    before = drive.base_pose.copy()
    axle_before = before[:2] + rotation(before[2]) @ drive.axle_offset
    error = float(wrap_angle(goal_yaw - before[2]))
    omega = float(np.copysign(.2, error))
    contacts = motion_collisions(robot, drive, scene, 0., omega, .1)
    after, _ = drive.step(0., omega, .1)
    axle_after = after[:2] + rotation(after[2]) @ drive.axle_offset
    return {'zero_v_rotation_available': True, 'applied_omega_rad_s': omega,
            'yaw_error_before_rad': error, 'yaw_error_after_rad': float(wrap_angle(goal_yaw - after[2])),
            'axle_drift_m': float(np.linalg.norm(axle_after - axle_before)),
            'collision_during_probe': contacts['collision'],
            'note': 'A zero-v command is legal; the offset base_link may move around the axle.'}


def summarize(rows, trajectory, config, scene, near_radius=.5):
    near = [row for row in rows if row['position_error_m'] < near_radius]
    turning = [row for row in near if abs(row['yaw_error_before_rad']) >= config.yaw_tolerance]
    closest = min(rows, key=lambda row: row['position_error_m'])
    position_times = [row['t_s'] for row in rows if row['position_condition']]
    simultaneous = [row['t_s'] for row in rows if row['position_condition'] and row['yaw_condition']]
    old_orientation_residual = [abs(row['orientation_progress'] - config.rewards.orientation_progress * (
        np.cos(row['yaw_error_rad']) - np.cos(row['yaw_error_before_rad']))) for row in rows]
    stats = lambda key: ({'min': min(r[key] for r in near), 'mean': float(np.mean([r[key] for r in near])),
                         'max': max(r[key] for r in near)} if near else None)
    final = rows[-1]
    return {'schema': 'terminal-policy-diagnosis-v1', 'near_radius_m': near_radius,
            'episode': trajectory.metadata.get('episode', {}),
            'closest_time_s': closest['t_s'], 'minimum_position_error_m': closest['position_error_m'],
            'yaw_error_at_closest_deg': closest['yaw_error_deg'],
            'first_position_condition_time_s': min(position_times) if position_times else None,
            'simultaneous_condition_times_s': simultaneous,
            'final_position_error_m': final['position_error_m'], 'final_yaw_error_deg': final['yaw_error_deg'],
            'near_goal_samples': len(near),
            'near_v_applied_m_s': stats('v_applied_m_s'), 'near_v_target_m_s': stats('v_target_m_s'),
            'near_omega_applied_rad_s': stats('omega_applied_rad_s'),
            'near_correct_target_turn_fraction': float(np.mean([r['target_turn_reduces_yaw_error'] for r in turning])) if turning else None,
            'near_correct_actual_turn_fraction': float(np.mean([r['actual_turn_reduces_yaw_error'] for r in turning])) if turning else None,
            'max_observation_yaw_residual_rad': max(r['yaw_observation_residual_rad'] for r in rows),
            'max_yaw_rate_kinematic_residual': max(r['yaw_rate_kinematic_residual'] for r in rows),
            'max_global_orientation_reward_residual': max(old_orientation_residual),
            'global_orientation_reward_sum': float(sum(r['orientation_progress'] for r in rows)),
            'near_goal_orientation_reward_sum': float(sum(r['near_goal_orientation_progress'] for r in rows)),
            'success_predicate_matches': all(r['success'] == (r['position_condition'] and r['yaw_condition']
                                                           and not r['collision']) for r in rows),
            'zero_velocity_rotation_probe': rotation_probe(scene,
                [closest['x_m'], closest['y_m'], closest['yaw_rad']], scene.goal.pose[2])}


def save_diagnosis(rows, summary, trajectory, directory):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / 'terminal_trace.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (directory / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False), encoding='utf-8')
    trajectory.save(directory / 'diagnosed_policy.csv')
    t = [r['t_s'] for r in rows]
    figure, axes = plt.subplots(6, 1, figsize=(10, 14), sharex=True)
    axes[0].plot(t, [r['position_error_m'] for r in rows], label='Goal position error [m]')
    axes[0].axhline(trajectory.metadata['environment']['position_tolerance'], color='grey', ls='--')
    axes[1].plot(t, [r['yaw_error_deg'] for r in rows], label='Signed goal yaw error [deg]')
    tolerance = np.rad2deg(trajectory.metadata['environment']['yaw_tolerance'])
    for limit in (-tolerance, tolerance):
        axes[1].axhline(limit, color='grey', ls='--')
    for key, label in (('action_v', 'Normalized speed action'), ('action_omega', 'Normalized yaw action')):
        axes[2].plot(t, [r[key] for r in rows], label=label)
    for key, label in (('v_target_m_s', 'Target v'), ('v_applied_m_s', 'Applied v [m/s]')):
        axes[3].plot(t, [r[key] for r in rows], label=label)
    for key, label in (('omega_target_rad_s', 'Target omega'), ('omega_applied_rad_s', 'Applied omega [rad/s]')):
        axes[4].plot(t, [r[key] for r in rows], label=label)
    for key in ('orientation_progress', 'near_goal_orientation_progress'):
        axes[5].plot(t, [r[key] for r in rows], label=key)
    for axis in axes:
        axis.grid(alpha=.2)
        axis.legend(fontsize=8)
    axes[-1].set_xlabel('Time [s]')
    figure.tight_layout()
    figure.savefig(directory / 'terminal_trace.png', dpi=130)
    plt.close(figure)


def save_terminal_trace(trajectory, csv_path=None, plot_path=None):
    """Save state-aligned diagnostics already captured by the environment.

    At state t_i (i>0), action/target/applied velocity describe the interval
    ending at t_i. The trajectory CSV itself keeps its outgoing-control schema.
    """
    data = trajectory.metadata.get('terminal_diagnostics')
    if not data:
        raise ValueError('terminal diagnostics are absent; export/evaluate with the updated environment')
    if csv_path:
        path = Path(csv_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(data.keys())
            writer.writerows(zip(*data.values()))
    if plot_path:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        t = np.asarray(data['t'])
        figure, axes = plt.subplots(6, 1, figsize=(10, 14), sharex=True)
        axes[0].plot(t, data['position_error_m'], label='Goal position error [m]')
        axes[0].axhline(trajectory.metadata['environment']['position_tolerance'], color='grey', ls='--')
        axes[1].plot(t, np.rad2deg(data['yaw_error_rad']), label='Signed goal yaw error [deg]')
        tolerance = np.rad2deg(trajectory.metadata['environment']['yaw_tolerance'])
        for limit in (-tolerance, tolerance):
            axes[1].axhline(limit, color='grey', ls='--')
        for key in ('action_v', 'action_omega'):
            axes[2].plot(t, data[key], label=key)
        for key in ('v_target_m_s', 'v_applied_m_s'):
            axes[3].plot(t, data[key], label=key)
        for key in ('omega_target_rad_s', 'omega_applied_rad_s'):
            axes[4].plot(t, data[key], label=key)
        for key in ('orientation_progress', 'near_goal_orientation_progress'):
            axes[5].plot(t, data[key], label=key)
        for axis in axes:
            axis.grid(alpha=.2)
            axis.legend(fontsize=8)
        axes[-1].set_xlabel('Time [s]')
        figure.tight_layout()
        path = Path(plot_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=130)
        plt.close(figure)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--config')
    parser.add_argument('--scene')
    parser.add_argument('--seed', type=int, default=1000)
    parser.add_argument('--output', required=True)
    parser.add_argument('--near-radius', type=float, default=.5)
    args = parser.parse_args(argv)
    if not np.isfinite(args.near_radius) or args.near_radius <= 0:
        parser.error('--near-radius must be positive and finite')
    config, _, scene, _ = policy_experiment(args.model, args.config, args.scene)
    policy = load_ppo(args.model, 'cpu', len(observation_names(config)))
    from .base_trajectory_env import BaseTrajectoryEnv
    env = BaseTrajectoryEnv(config, scene)
    try:
        rows, trajectory = record_policy_episode(policy, env, args.seed)
        summary = summarize(rows, trajectory, config, env.core.scene, args.near_radius)
        save_diagnosis(rows, summary, trajectory, args.output)
        print(json.dumps(summary, indent=2))
    finally:
        env.close()


if __name__ == '__main__':
    main()
