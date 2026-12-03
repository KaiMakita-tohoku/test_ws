"""CLI for headless planning/evaluation and optional Matplotlib visualization."""
import argparse
import json
from pathlib import Path

import numpy as np

from manipulator_environment import Reachability, Scene
from trajectory_tools import Trajectory, evaluate_trajectory, generate_passage


def scene_for(args, trajectory=None):
    if args.scene:
        return Scene.load(args.scene)
    if trajectory is not None and 'scene' in trajectory.metadata:
        return Scene.from_dict(trajectory.metadata['scene'])
    return Scene()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    scene = sub.add_parser('scene', help='Write an editable default scene JSON')
    scene.add_argument('output')
    generate = sub.add_parser('generate', help='Generate a collision-checked rule-based passage')
    generate.add_argument('--scene')
    generate.add_argument('--side', choices=('left', 'right', 'both'), default='both')
    generate.add_argument('--approach', choices=('left', 'right', 'both'), default='left',
                          help='Entry from table -X (left) or +X (right) end')
    generate.add_argument('--output', required=True, help='CSV path; both adds _left/_right')
    generate.add_argument('--dt', type=float, default=.1)
    generate.add_argument('--speed', type=float, default=.25)
    generate.add_argument('--passage-speed', type=float, default=.12)
    generate.add_argument('--turn-rate', type=float, default=.5)
    generate.add_argument('--clearance', type=float, default=.08)
    generate.add_argument('--initial-pose', type=float, nargs=3)
    evaluate = sub.add_parser('evaluate', help='Evaluate one reference; no visualization imports')
    evaluate.add_argument('trajectory')
    evaluate.add_argument('--scene')
    evaluate.add_argument('--output', required=True)
    evaluate.add_argument('--dt', type=float, default=.5, help='Reachability sampling interval [s]')
    evaluate.add_argument('--height-world', type=float)
    evaluate.add_argument('--yaw-world', type=float)
    evaluate.add_argument('--ik-iterations', type=int, default=120)
    workspace = sub.add_parser('workspace', help='Sample a fixed mount-height/yaw reachability grid')
    workspace.add_argument('--height', type=float, default=.4, help='Mount-relative height [m]')
    workspace.add_argument('--yaw', type=float, default=0., help='Mount-relative yaw [rad]')
    workspace.add_argument('--extent', type=float, nargs=4, default=(-1., 1., -1., 1.),
                           metavar=('XMIN', 'XMAX', 'YMIN', 'YMAX'))
    workspace.add_argument('--resolution', type=float, default=.15)
    workspace.add_argument('--ik-iterations', type=int, default=120)
    workspace.add_argument('--output', required=True, help='.npz grid output')
    workspace.add_argument('--plot', help='Optional .png/.pdf figure')
    replay = sub.add_parser('replay', help='Replay a CSV with original robot artists and controls')
    replay.add_argument('trajectory')
    replay.add_argument('--scene')
    replay.add_argument('--dt', type=float, default=.1)
    replay.add_argument('--height-world', type=float)
    replay.add_argument('--yaw-world', type=float)
    replay.add_argument('--workspace', help='Optional mount-conditioned .npz workspace overlay')
    replay.add_argument('--hide-lidar', action='store_true', help='Hide LiDAR obstacle observation points')
    replay.add_argument('--output', help='Optional animation .html/.gif/.mp4')
    replay.add_argument('--no-display', action='store_true')
    args = parser.parse_args(argv)

    if args.command == 'scene':
        Scene().save(args.output)
        print(f'Scene: {args.output}')
    elif args.command == 'generate':
        world = scene_for(args)
        sides = ('left', 'right') if args.side == 'both' else (args.side,)
        approaches = ('left', 'right') if args.approach == 'both' else (args.approach,)
        for approach in approaches:
            for side in sides:
                trajectory = generate_passage(world, side, args.initial_pose, args.speed,
                                              args.passage_speed, args.turn_rate, args.clearance,
                                              args.dt, approach)
                path = Path(args.output)
                suffix = ('_' + side if args.side == 'both' else '')
                suffix += ('_from_' + approach if args.approach == 'both' else '')
                path = path.with_name(path.stem + suffix + path.suffix)
                trajectory.save(path)
                print(f'{side}, from {approach}: {path} '
                      f'({len(trajectory.samples)} samples, {trajectory.duration:.2f} s)')
    elif args.command == 'evaluate':
        trajectory = Trajectory.load(args.trajectory)
        report = evaluate_trajectory(trajectory, scene_for(args, trajectory), args.dt,
                                     args.height_world, args.yaw_world, args.ik_iterations)
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
        print(json.dumps({k: v for k, v in report.items() if k != 'series'}, indent=2))
    elif args.command == 'workspace':
        xmin, xmax, ymin, ymax = args.extent
        if not np.isfinite([*args.extent, args.resolution]).all() or args.resolution <= 0 or min(
                xmax - xmin, ymax - ymin) <= 0:
            parser.error('workspace extent/resolution must be finite, increasing and positive')
        xs = np.linspace(xmin, xmax, int(np.ceil((xmax - xmin) / args.resolution)) + 1)
        ys = np.linspace(ymin, ymax, int(np.ceil((ymax - ymin) / args.resolution)) + 1)
        grid = Reachability(max_iterations=args.ik_iterations).grid(xs, ys, args.height, args.yaw)
        path = Path(args.output)
        if path.suffix != '.npz':
            parser.error('workspace output must end with .npz')
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **grid, schema='mount-workspace-v1')
        print(f'Workspace: {path}; status counts {dict(zip(*np.unique(grid["status"], return_counts=True)))}')
        if args.plot:
            import matplotlib
            matplotlib.use('Agg')
            from trajectory_view import plot_workspace
            figure = plot_workspace(grid)
            plot_path = Path(args.plot)
            plot_path.parent.mkdir(parents=True, exist_ok=True)
            figure.savefig(plot_path, bbox_inches='tight')
    elif args.command == 'replay':
        if args.no_display and not args.output:
            parser.error('replay --no-display requires --output')
        import matplotlib
        if args.no_display:
            matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from mobile_manipulator_2d import save_animation
        from trajectory_view import replay_animation
        trajectory = Trajectory.load(args.trajectory)
        grid = None
        if args.workspace:
            with np.load(args.workspace, allow_pickle=False) as data:
                if str(data['schema']) != 'mount-workspace-v1':
                    raise ValueError('unsupported workspace schema')
                grid = {k: data[k].copy() for k in ('xs', 'ys', 'height', 'yaw', 'status')}
        animation = replay_animation(trajectory, scene_for(args, trajectory), args.dt,
                                     close_figure=args.no_display,
                                     with_controls=not bool(args.output),
                                     hand_height_world=args.height_world,
                                     hand_yaw_world=args.yaw_world, workspace=grid,
                                     show_lidar=not args.hide_lidar)
        if args.output:
            save_animation(animation, args.output, fps=max(1, round(1 / args.dt)))
        if not args.no_display:
            plt.show()


if __name__ == '__main__':
    main()
