"""Timed differential-drive references, conservative rule planning and evaluation.

CSV schema: t,x,y,yaw,v,omega; SI units; x/y/yaw refer to base_link. Each
row's v/omega is held on [t_i,t_{i+1}); final controls are zero. v is measured
at the wheel-axle midpoint, not the offset base_link origin. Yaw is unwrapped.
"""
from dataclasses import dataclass, field
import json
from pathlib import Path

import numpy as np

if __package__:
    from .mobile_manipulator_2d import HOME_SLIDE, DifferentialDrive2D, MobileManipulator2D
    from .manipulator_environment import Reachability, ReachStatus, motion_collisions, rotation, wrap_angle
else:
    from mobile_manipulator_2d import HOME_SLIDE, DifferentialDrive2D, MobileManipulator2D
    from manipulator_environment import Reachability, ReachStatus, motion_collisions, rotation, wrap_angle


COLUMNS = ('t', 'x', 'y', 'yaw', 'v', 'omega')
SCHEMA = 'base-trajectory-v1'


@dataclass
class Trajectory:
    samples: np.ndarray
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        self.samples = np.array(self.samples, dtype=float, copy=True)
        a = self.samples
        if a.ndim != 2 or a.shape[1] != 6 or len(a) < 2 or not np.isfinite(a).all():
            raise ValueError('trajectory needs at least two finite (t,x,y,yaw,v,omega) rows')
        if a[0, 0] != 0 or np.any(np.diff(a[:, 0]) <= 0):
            raise ValueError('trajectory timestamps must start at zero and strictly increase')
        if np.any(a[-1, 4:] != 0):
            raise ValueError('terminal controls must be zero')
        self.metadata = dict(self.metadata)

    @property
    def duration(self):
        return float(self.samples[-1, 0])

    def save(self, path):
        metadata = {**self.metadata, 'schema': SCHEMA, 'units': 'm,s,rad',
                    'pose_frame': 'base_link', 'velocity_frame': 'axle_midpoint',
                    'control_hold': 'outgoing_zero_order_hold', 'yaw': 'unwrapped'}
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('w', encoding='utf-8', newline='') as stream:
            stream.write('# ' + json.dumps(metadata, ensure_ascii=False) + '\n')
            stream.write(','.join(COLUMNS) + '\n')
            np.savetxt(stream, self.samples, delimiter=',', fmt='%.17g')

    @classmethod
    def load(cls, path):
        with Path(path).open(encoding='utf-8') as stream:
            first = stream.readline()
            if not first.startswith('# '):
                raise ValueError('missing trajectory schema metadata')
            metadata = json.loads(first[2:])
            expected = {'schema': SCHEMA, 'units': 'm,s,rad', 'pose_frame': 'base_link',
                        'velocity_frame': 'axle_midpoint',
                        'control_hold': 'outgoing_zero_order_hold', 'yaw': 'unwrapped'}
            if any(metadata.get(k) != v for k, v in expected.items()):
                raise ValueError('unsupported trajectory schema, units or frame convention')
            if tuple(stream.readline().strip().split(',')) != COLUMNS:
                raise ValueError('unexpected trajectory columns')
            return cls(np.loadtxt(stream, delimiter=',', ndmin=2), metadata)

    def sample(self, time):
        """Exact held-command sampling, not linear XY interpolation through turns."""
        if not np.isfinite(time) or not 0 <= time <= self.duration:
            raise ValueError('sample time is outside trajectory')
        index = min(np.searchsorted(self.samples[:, 0], time, side='right') - 1,
                    len(self.samples) - 1)
        row = self.samples[index].copy()
        if time > row[0]:
            drive = DifferentialDrive2D(MobileManipulator2D())
            drive.reset(row[1:4])
            row[1:4] = drive.predict(*row[4:], time - row[0])[0]
        row[0] = time
        return row

    def validate_kinematics(self, tolerance=1e-6):
        """Reject references whose outgoing commands do not reproduce their poses."""
        drive = DifferentialDrive2D(MobileManipulator2D())
        maximum = 0.
        for first, second in zip(self.samples[:-1], self.samples[1:]):
            drive.reset(first[1:4])
            predicted = drive.predict(*first[4:], second[0] - first[0])[0]
            maximum = max(maximum, float(np.max(np.abs(predicted - second[1:4]))))
        if maximum > tolerance:
            raise ValueError(f'trajectory violates drive kinematics (max pose error {maximum:g})')
        return maximum

    def times(self, dt):
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError('sampling dt must be positive and finite')
        return np.r_[np.arange(0, self.duration, dt), self.duration]


def generate_commands(initial_pose, commands, dt=.1, metadata=None):
    """Integrate (duration, v, omega) segments, including an exact final endpoint."""
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError('dt must be positive and finite')
    drive = DifferentialDrive2D(MobileManipulator2D())
    drive.reset(initial_pose)
    rows = []
    for duration, speed, omega in commands:
        if not np.isfinite([duration, speed, omega]).all() or duration <= 0:
            raise ValueError('command durations must be positive and all values finite')
        steps = max(1, int(np.ceil(duration / dt)))
        for h in np.diff(np.linspace(0., duration, steps + 1)):
            rows.append([drive.time, *drive.base_pose, speed, omega])
            drive.step(speed, omega, float(h))
    if not rows:
        raise ValueError('at least one nonzero-duration command is required')
    rows.append([drive.time, *drive.base_pose, 0., 0.])
    return Trajectory(rows, metadata or {})


def check_trajectory_collisions(trajectory, scene, max_translation=.02, max_rotation=.03):
    robot = MobileManipulator2D()
    drive = DifferentialDrive2D(robot)
    parts, first_time, samples = set(), None, 0
    for first, second in zip(trajectory.samples[:-1], trajectory.samples[1:]):
        drive.reset(first[1:4])
        hit = motion_collisions(robot, drive, scene, *first[4:], second[0] - first[0],
                                max_translation, max_rotation)
        samples += hit['samples']
        if hit['collision']:
            parts.update(hit['parts'])
            if first_time is None:
                first_time = float(first[0] + hit['first_hit_offset_s'])
    return {'collision': bool(parts), 'parts': sorted(parts), 'first_collision_time_s': first_time,
            'collision_samples': samples, 'max_translation_m': max_translation,
            'max_rotation_rad': max_rotation, 'method': 'sampled_SAT_touching_is_collision'}


class PlanningError(ValueError):
    pass


def generate_passage(scene, side='right', initial_pose=None, speed=.25, passage_speed=.12,
                     turn_rate=.5, clearance=.08, dt=.1, approach='left'):
    """Axis-aligned table-frame detour; turns about the axle, then drives straight.

    Looking along table local +X, left is local +Y and right is -Y. approach
    selects entry from the table's -X ('left') or +X ('right') end. Both routes
    pass the object's table-local X at a slower speed. They end at scene.goal.
    A near-object passage need not be IK-feasible: evaluation reports that
    separately. Unsuitable start/goal/scene layouts raise PlanningError.
    """
    if side not in ('left', 'right'):
        raise ValueError('side must be left or right')
    if approach not in ('left', 'right'):
        raise ValueError('approach must be left or right')
    if not np.isfinite([speed, passage_speed, turn_rate, clearance, dt]).all() or min(
            speed, passage_speed, turn_rate, clearance, dt) <= 0:
        raise ValueError('planner speeds, clearance and dt must be positive and finite')
    robot = MobileManipulator2D()
    drive = DifferentialDrive2D(robot)
    local_vertices = np.vstack(list(robot.collision_footprints().values()))
    axle_points = local_vertices - drive.axle_offset
    turning_radius = float(np.linalg.norm(axle_points, axis=1).max())
    # Heading aligned with the table, so tyre/chassis lateral extent defines the lane.
    aligned_vertices = axle_points @ rotation(-drive.heading_offset).T
    width_margin = float(np.abs(aligned_vertices[:, 1]).max())
    half_length, half_width = np.asarray(scene.table.size) / 2
    object_x = scene.table.to_local(scene.object.pose[:2])[0]
    goal_axle = np.asarray(scene.goal.pose[:2]) + rotation(scene.goal.pose[2]) @ drive.axle_offset
    goal_local = scene.table.to_local(goal_axle)
    far_left = min(-half_length - turning_radius - clearance, object_x - clearance)
    far_right = max(half_length + turning_radius + clearance, object_x + clearance)
    bottom = -half_width - turning_radius - 2 * clearance
    if initial_pose is None:
        axle_start = scene.table.to_world([far_left if approach == 'left' else far_right, bottom])
        yaw = scene.table.pose[2] - drive.heading_offset + (0 if approach == 'left' else np.pi)
        root = axle_start - rotation(yaw) @ drive.axle_offset
        initial_pose = (*root, yaw)
    drive.reset(initial_pose)
    start_axle = drive.base_pose[:2] + rotation(drive.base_pose[2]) @ drive.axle_offset
    start_local = scene.table.to_local(start_axle)
    far_left = min(far_left, start_local[0])
    far_right = max(far_right, goal_local[0])
    entry_x, exit_x = (far_left, far_right) if approach == 'left' else (far_right, far_left)
    lane_y = (1 if side == 'left' else -1) * (half_width + width_margin + clearance)
    waypoints = [([entry_x, start_local[1]], speed), ([entry_x, lane_y], speed),
                 ([object_x, lane_y], passage_speed), ([exit_x, lane_y], passage_speed),
                 ([exit_x, goal_local[1]], speed), (goal_local, speed)]
    commands = []

    def turn_to(heading):
        angle = float(wrap_angle(heading - drive.base_pose[2] - drive.heading_offset))
        if abs(angle) > 1e-10:
            omega = np.copysign(turn_rate, angle)
            duration = abs(angle) / turn_rate
            commands.append((duration, 0., omega))
            drive.step(0., omega, duration)

    for local_point, velocity in waypoints:
        target = scene.table.to_world(local_point)
        current = drive.base_pose[:2] + rotation(drive.base_pose[2]) @ drive.axle_offset
        delta = target - current
        distance = float(np.linalg.norm(delta))
        if distance < 1e-10:
            continue
        turn_to(np.arctan2(delta[1], delta[0]))
        commands.append((distance / velocity, velocity, 0.))
        drive.step(velocity, 0., distance / velocity)
    turn_to(scene.goal.pose[2] + drive.heading_offset)
    metadata = {'source': 'rule_based_passage', 'side': side, 'approach': approach,
                'clearance_m': clearance,
                'scene': scene.to_dict()}
    trajectory = generate_commands(initial_pose, commands, dt, metadata)
    contacts = check_trajectory_collisions(trajectory, scene)
    if contacts['collision']:
        raise PlanningError(f'Route intersects table: {contacts}; change start/goal or clearance')
    if np.linalg.norm(trajectory.samples[-1, 1:3] - scene.goal.pose[:2]) > 1e-6:
        raise PlanningError('Rule planner did not reach the requested goal')
    return trajectory


def evaluate_trajectory(trajectory, scene, dt=.5, hand_height_world=None,
                        hand_yaw_world=None, max_iterations=120):
    """Interval-sampled reachability; unknown IK time is reported separately.

    Distances use axle midpoint and arm mount to the object centre in XY.
    Dwell/speeds use left-held status on each evaluation interval (estimates,
    not exact boundary crossing times). Collision checking uses finer motion
    subdivision independent of the reachability evaluation interval.
    """
    trajectory.validate_kinematics()
    robot = MobileManipulator2D()
    drive = DifferentialDrive2D(robot)
    reach = Reachability(robot, max_iterations=max_iterations)
    times = trajectory.times(dt)
    rows = [trajectory.sample(float(t)) for t in times]
    duration_by_status = {status.value: 0. for status in ReachStatus}
    distances, mount_distances, relative_xy, statuses, speeds = [], [], [], [], []
    for i, row in enumerate(rows):
        robot.set_state(row[1:4], {'Left_Slide_Unit': HOME_SLIDE, 'Right_Slide_Unit': HOME_SLIDE})
        axle = row[1:3] + rotation(row[3]) @ drive.axle_offset
        delta = np.asarray(scene.object.pose[:2]) - axle
        distances.append(float(np.linalg.norm(delta)))
        mount_distances.append(float(np.linalg.norm(scene.object.pose[:2] - robot.point('Arm_Base_Link')[:2])))
        relative_xy.append(((np.asarray(scene.object.pose[:2]) - row[1:3]) @ rotation(row[3])).tolist())
        result, _, _ = reach.object_query(scene, robot, hand_height_world, hand_yaw_world)
        statuses.append(result.status.value)
        speeds.append(float(abs(row[4])))
        if i < len(rows) - 1:
            duration_by_status[result.status.value] += float(times[i + 1] - times[i])
    closest = int(np.argmin(distances))
    inside_time = duration_by_status[ReachStatus.REACHABLE.value]
    intervals = np.diff(times)
    inside_speed_integral = sum(abs(rows[i][4]) * h for i, h in enumerate(intervals)
                                if statuses[i] == ReachStatus.REACHABLE.value)
    report = {
        'schema': 'trajectory-evaluation-v1', 'duration_s': trajectory.duration,
        **check_trajectory_collisions(trajectory, scene),
        'min_axle_object_distance_m': min(distances),
        'min_mount_object_distance_m': min(mount_distances),
        'closest_passage_time_s': float(times[closest]),
        'closest_passage_speed_m_s': speeds[closest],
        'reachable_dwell_s': inside_time,
        'ik_unknown_dwell_s': duration_by_status[ReachStatus.IK_FAILED.value],
        'outside_bound_dwell_s': duration_by_status[ReachStatus.OUTSIDE_BOUND.value],
        'mean_reachable_speed_m_s': inside_speed_integral / inside_time if inside_time else None,
        'goal_position_error_m': float(np.linalg.norm(rows[-1][1:3] - scene.goal.pose[:2])),
        'goal_yaw_error_rad': float(abs(wrap_angle(rows[-1][3] - scene.goal.pose[2]))),
        'evaluation_dt_s': dt,
        'evaluation_samples': len(rows),
        'ik_iterations_per_seed': reach.max_iterations,
        'ik_tolerance_m_rad': reach.tolerance,
        'scene': scene.to_dict(),
        'hand_height_world_m': scene.object.z if hand_height_world is None else hand_height_world,
        'hand_yaw_world_rad': scene.object.pose[2] if hand_yaw_world is None else hand_yaw_world,
        'reachability_definition': 'FK-verified IK success; failures remain unknown',
        'series': {'t': times.tolist(), 'axle_object_distance_m': distances,
                   'object_in_base_xy_m': relative_xy, 'reach_status': statuses,
                   'speed_m_s': speeds},
    }
    return report
