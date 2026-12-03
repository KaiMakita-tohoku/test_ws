"""Bounded geometric feasibility check before fixed-obstacle PPO experiments."""
import argparse
import json
from pathlib import Path

import numpy as np

from ..manipulator_environment import Scene, polygons_overlap, rotation, table_collisions, wrap_angle
from ..trajectory_tools import PlanningError, check_trajectory_collisions, generate_passage
from .configs import load_config
from .task_core import Task1Core


class PreflightError(ValueError):
    pass


def line_collisions(robot, scene, start, goal, translation_resolution=.02, rotation_resolution=.03):
    """Geometric straight interpolation of base_link poses; not a control rollout."""
    start, goal = np.asarray(start), np.asarray(goal)
    yaw_change = wrap_angle(goal[2] - start[2])
    count = max(1, int(np.ceil(np.linalg.norm(goal[:2] - start[:2]) / translation_resolution)),
                int(np.ceil(abs(yaw_change) / rotation_resolution)))
    local = {name: (polygon - robot.base_pose[:2]) @ rotation(robot.base_pose[2])
             for name, polygon in robot.collision_footprints().items()}
    obstacle = scene.table.polygon()
    parts = set()
    for fraction in np.linspace(0., 1., count + 1):
        xy = start[:2] + fraction * (goal[:2] - start[:2])
        yaw = start[2] + fraction * yaw_change
        parts.update(name for name, polygon in local.items()
                     if polygons_overlap(polygon @ rotation(yaw).T + xy, obstacle))
    return {'collision': bool(parts), 'parts': sorted(parts), 'samples': count + 1,
            'method': 'sampled_geometric_straight_pose_interpolation'}


def run_preflight(config, scene, side='right', require_straight_collision=True):
    """Certify a nominal geometric detour; never run PPO or change rewards.

    The existing rule planner enforces differential-drive kinematics and full
    chassis/tyre collision geometry. Its instantaneous speed switches do not
    certify acceleration-limited feasibility within the RL time horizon.
    """
    if side not in ('left', 'right'):
        raise ValueError('preflight side must be left or right')
    core = Task1Core(config, scene)
    endpoints = {}
    for name, pose in (('start', config.start_pose), ('goal', scene.goal.pose)):
        core.robot.set_state(pose, core.fixed_joints)
        endpoints[name] = table_collisions(core.robot, scene)
    if any(endpoints.values()):
        raise PreflightError(f'Start/goal intersects table: {endpoints}')
    core.robot.set_state(config.start_pose, core.fixed_joints)
    straight = line_collisions(core.robot, scene, config.start_pose, scene.goal.pose,
                               config.collision_translation_resolution,
                               config.collision_rotation_resolution)
    if require_straight_collision and not straight['collision']:
        raise PreflightError('The straight path is clear; this is not an obstacle-avoidance experiment')
    try:
        reference = generate_passage(scene, side, initial_pose=config.start_pose,
                                     speed=config.max_speed, passage_speed=config.max_speed,
                                     turn_rate=config.max_yaw_rate, dt=max(config.dt, .2))
    except PlanningError as exc:
        raise PreflightError(f'No collision-free rule reference found for side={side}: {exc}') from exc
    reference.validate_kinematics()
    contacts = check_trajectory_collisions(reference, scene,
                                           config.collision_translation_resolution,
                                           config.collision_rotation_resolution)
    final = reference.samples[-1, 1:4]
    position_error = float(np.linalg.norm(final[:2] - scene.goal.pose[:2]))
    yaw_error = float(abs(wrap_angle(final[2] - scene.goal.pose[2])))
    if contacts['collision'] or position_error > 1e-6 or yaw_error > 1e-6:
        raise PreflightError('Rule reference failed geometry or endpoint verification')
    reference.metadata['source'] = ('task1_d_geometric_preflight' if config.progress_mode == 'path_distance'
                                    else 'task1_a_geometric_preflight')
    reference.metadata['arm_mode'] = 'fixed'
    reference.metadata['fixed_joint_values'] = dict(core.fixed_joints)
    report = {'schema': 'task1-preflight-v1', 'passed': True, 'start_collision_parts': endpoints['start'],
              'goal_collision_parts': endpoints['goal'], 'straight_path': straight,
              'detour': contacts, 'detour_side': side,
              'reference_duration_s': reference.duration, 'rl_horizon_s': config.max_episode_seconds,
              'final_position_error_m': position_error, 'final_yaw_error_rad': yaw_error,
              'scope': 'nominal fixed start/goal; geometric and differential-drive feasibility',
              'acceleration_limited_horizon_feasibility_proven': False,
              'scene': scene.to_dict(), 'start_pose': list(config.start_pose)}
    if config.progress_mode == 'path_distance':
        from .distance_field import build_distance_field
        field = build_distance_field(config, scene, config.start_pose)
        if not field.defined(config.start_pose) or not field.defined(scene.goal.pose):
            raise PreflightError('Conservative distance field disconnects or occupies start/goal')
        grid_path = field.reference_path(config.start_pose)
        report['distance_field'] = {**field.describe(), 'start_distance_m': field.distance(config.start_pose),
                                    'reference_points': len(grid_path)}
    return report, reference


def save_preflight(directory, report, reference):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'preflight.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    reference.save(directory / 'preflight_reference.csv')


def configured_preflight(config, scene, data):
    options = data.get('preflight', {})
    if not options.get('enabled', False):
        return None
    return run_preflight(config, scene, options.get('side', 'right'),
                         options.get('require_straight_collision', True))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--scene')
    parser.add_argument('--output', required=True)
    parser.add_argument('--plot', help='Optional saved figure with the reference and table')
    args = parser.parse_args(argv)
    config, _, data = load_config(args.config)
    scene = Scene.load(args.scene) if args.scene else Scene.from_dict(data['scene']) if 'scene' in data else Scene()
    options = data.get('preflight', {})
    report, reference = run_preflight(config, scene, options.get('side', 'right'),
                                      options.get('require_straight_collision', True))
    save_preflight(args.output, report, reference)
    if args.plot:
        from .plotting import plot_trajectories
        plot_trajectories(scene, [], baseline=reference, output=args.plot)
    print(json.dumps({k: v for k, v in report.items() if k != 'scene'}, indent=2))


if __name__ == '__main__':
    main()
