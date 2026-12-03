"""Evaluate trained PPO deterministically, optionally paired with a rule CSV."""
import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path

from ..trajectory_tools import Trajectory
from .policy_tools import (
    aggregate_metrics, evaluate_reference, load_ppo, policy_experiment, rollout_policy,
)
from .task_d_core import observation_names


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--config')
    parser.add_argument('--scene')
    parser.add_argument('--episodes', type=int, default=20)
    parser.add_argument('--seed', type=int, default=1000)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--output', required=True, help='JSON report')
    parser.add_argument('--episodes-csv')
    parser.add_argument('--baseline-csv', help='Pair policies with this reference start and fixed goal')
    parser.add_argument('--plot', help='Save a Matplotlib figure of trajectories and table')
    parser.add_argument('--show-plot', action='store_true', help='Also display the trajectory figure')
    parser.add_argument('--plot-max-episodes', type=int, default=10)
    parser.add_argument('--lidar-time', type=float, help='Time of first rollout scan shown on --plot (default: final)')
    parser.add_argument('--distance-field-plot', help='Optional goal distance field/reference figure')
    parser.add_argument('--diagnostics-plot', help='Optional path-distance/velocity/direction time series figure')
    parser.add_argument('--terminal-plot', help='First episode goal errors/actions/target and applied velocities')
    parser.add_argument('--terminal-csv-dir', help='Write state-aligned terminal trace CSV per episode')
    parser.add_argument('--heading-interval', type=float, default=1., help='Vehicle yaw arrows every N seconds')
    args = parser.parse_args(argv)
    if args.episodes < 1:
        parser.error('--episodes must be positive')
    if args.plot_max_episodes < 1:
        parser.error('--plot-max-episodes must be positive')
    import math
    if not math.isfinite(args.heading_interval) or args.heading_interval <= 0:
        parser.error('--heading-interval must be positive and finite')
    config, _, scene, config_path = policy_experiment(args.model, args.config, args.scene)
    if config.observation_mode.startswith('joint_camera_'):
        parser.error('Use python -m reserch_test.rl.whole_body.joint_tools evaluate for joint-camera stage metrics and plots')
    if config.observation_mode=='whole_body_v1':
        from .whole_body.tools import evaluate_adapter
        evaluate_adapter(args,load_ppo(args.model,args.device,len(observation_names(config))),config,scene)
        return
    if config.observation_mode=='passage44_v1':
        from .passage_tools import evaluate_adapter
        evaluate_adapter(args,load_ppo(args.model,args.device,len(observation_names(config))),config,scene)
        return
    baseline = Trajectory.load(args.baseline_csv) if args.baseline_csv else None
    options = None
    if baseline is not None:
        if 'scene' in baseline.metadata and baseline.metadata['scene'] != scene.to_dict():
            # Compare via canonical JSON since tuple/list differences are not scene differences.
            if json.dumps(baseline.metadata['scene'], sort_keys=True) != json.dumps(scene.to_dict(), sort_keys=True):
                parser.error('Baseline and policy scenes differ; supply the same --scene/config')
        options = {'start_pose': baseline.samples[0, 1:4], 'goal_pose': scene.goal.pose}
    policy = load_ppo(args.model, args.device, len(observation_names(config)))
    from .base_trajectory_env import BaseTrajectoryEnv
    env = BaseTrajectoryEnv(config, scene)
    episodes = []
    plotted_trajectories = []
    time_series = []
    terminal_series = []
    first_trajectory = None
    try:
        for index in range(args.episodes):
            metrics, trajectory = rollout_policy(policy, env, args.seed + index, options)
            episodes.append(metrics)
            if first_trajectory is None:
                first_trajectory = trajectory
            if 'diagnostics' in trajectory.metadata:
                time_series.append({'seed': args.seed + index, **trajectory.metadata['diagnostics']})
            if 'terminal_diagnostics' in trajectory.metadata:
                terminal_series.append({'seed': args.seed + index, **trajectory.metadata['terminal_diagnostics']})
            if args.terminal_csv_dir:
                from .terminal_diagnostics import save_terminal_trace
                save_terminal_trace(trajectory, Path(args.terminal_csv_dir) / f'episode_{index:03d}.csv')
            if (args.plot or args.show_plot) and len(plotted_trajectories) < args.plot_max_episodes:
                plotted_trajectories.append(trajectory)
    finally:
        env.close()
    report = {'schema': 'phase1-policy-evaluation-v1', 'model': str(args.model),
              'config': str(config_path), 'environment': asdict(config), 'scene': scene.to_dict(),
              'deterministic_policy': True, 'summary': aggregate_metrics(episodes),
              'episodes': episodes, 'paired_reference_start': bool(baseline is not None)}
    if time_series:
        report['time_series'] = time_series
        report['observation_mode'] = config.observation_mode
    if terminal_series:
        report['terminal_time_series'] = terminal_series
    if baseline is not None:
        report['rule_reference'] = evaluate_reference(baseline, scene, config)
        report['rule_reference']['source_csv'] = args.baseline_csv
        report['comparison_note'] = ('Same start/goal and Task 1 horizon. Rule reference is replayed '
                                     'kinematically; acceleration compliance is reported, not enforced.')
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    if args.episodes_csv:
        csv_path = Path(args.episodes_csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(episodes[0]))
            writer.writeheader()
            writer.writerows(episodes)
    if args.plot or args.show_plot:
        from .plotting import plot_trajectories
        plot_trajectories(scene, plotted_trajectories, baseline=baseline,
                          output=args.plot, show=args.show_plot, lidar_time=args.lidar_time,
                          heading_interval=args.heading_interval)
    if args.distance_field_plot:
        from .distance_field import build_distance_field, plot_distance_field
        from ..manipulator_environment import Scene
        actual_scene = Scene.from_dict(first_trajectory.metadata['scene'])
        start = first_trajectory.samples[0, 1:4]
        plot_distance_field(build_distance_field(config, actual_scene, start), start,
                             output=args.distance_field_plot)
    if args.diagnostics_plot:
        from .plotting import plot_diagnostics
        plot_diagnostics(first_trajectory, args.diagnostics_plot)
    if args.terminal_plot:
        from .terminal_diagnostics import save_terminal_trace
        save_terminal_trace(first_trajectory, plot_path=args.terminal_plot)
    print(json.dumps(report['summary'], indent=2))


if __name__ == '__main__':
    main()
