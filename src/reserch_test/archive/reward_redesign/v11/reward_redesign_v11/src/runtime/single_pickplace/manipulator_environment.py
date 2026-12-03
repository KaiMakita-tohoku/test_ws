"""Headless scene, convex collision geometry and FK/IK reachability queries.

This is a planar kinematic model, not grasp/contact/tipping physics. Table tops
are conservative solid XY obstacles regardless of height (table legs are absent).
"""
from dataclasses import asdict, dataclass, field
from enum import Enum
import json
from pathlib import Path

import numpy as np

if __package__:
    from .mobile_manipulator_2d import (
        HOME_SLIDE, IKConvergenceError, MobileManipulator2D, MobileManipulatorSimulation,
    )
else:
    from mobile_manipulator_2d import (
        HOME_SLIDE, IKConvergenceError, MobileManipulator2D, MobileManipulatorSimulation,
    )


def rotation(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]])


def wrap_angle(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


@dataclass(frozen=True)
class Box2D:
    """Centre pose (world x, y, yaw), full dimensions along local x/y [SI]."""
    pose: tuple
    size: tuple

    def __post_init__(self):
        if len(self.pose) != 3 or not np.isfinite(self.pose).all():
            raise ValueError('box pose must be finite (x, y, yaw)')
        if len(self.size) != 2 or not np.isfinite(self.size).all() or min(self.size) <= 0:
            raise ValueError('box dimensions must be positive and finite')
        object.__setattr__(self, 'pose', tuple(float(x) for x in self.pose))
        object.__setattr__(self, 'size', tuple(float(x) for x in self.size))

    def polygon(self):
        half = np.asarray(self.size) / 2
        corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * half
        return corners @ rotation(self.pose[2]).T + self.pose[:2]

    def to_local(self, points):
        return (np.asarray(points) - self.pose[:2]) @ rotation(self.pose[2])

    def to_world(self, points):
        return np.asarray(points) @ rotation(self.pose[2]).T + self.pose[:2]


@dataclass(frozen=True)
class Table(Box2D):
    height: float = .75

    def __post_init__(self):
        super().__post_init__()
        if not np.isfinite(self.height) or self.height <= 0:
            raise ValueError('table height must be positive and finite')


@dataclass(frozen=True)
class GraspObject(Box2D):
    z: float = .78  # Desired Gripper_Base_Link reference height in world [m].

    def __post_init__(self):
        super().__post_init__()
        if not np.isfinite(self.z):
            raise ValueError('object grasp height must be finite')


@dataclass(frozen=True)
class Scene:
    table: Table = field(default_factory=lambda: Table((.4, .95, 0.), (2., .6)))
    object: GraspObject = field(default_factory=lambda: GraspObject((.2, .78, 0.), (.06, .06)))
    goal: Box2D = field(default_factory=lambda: Box2D((1.7, -.4, 0.), (.2, .2)))
    table_enabled: bool = True
    additional_tables: tuple = ()

    def __post_init__(self):
        if not isinstance(self.table_enabled, bool):
            raise ValueError('table_enabled must be boolean')

    def to_dict(self):
        data = asdict(self)
        if self.table_enabled:
            data.pop('table_enabled')  # Preserve historical scene serialization.
        return {'schema': 'manipulator-scene-v1', 'units': 'm,s,rad', **data}

    @classmethod
    def from_dict(cls, data):
        if data.get('schema') != 'manipulator-scene-v1' or data.get('units') != 'm,s,rad':
            raise ValueError('unsupported scene schema/units')
        return cls(Table(**data['table']), GraspObject(**data['object']), Box2D(**data['goal']),
                   data.get('table_enabled', True),tuple(Table(**entry) for entry in data.get('additional_tables',())))

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding='utf-8')

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding='utf-8')))


def polygons_overlap(first, second):
    """SAT on convex polygons. Touching counts as collision; no inflation applied."""
    first, second = np.asarray(first), np.asarray(second)
    for polygon in (first, second):
        edges = np.roll(polygon, -1, axis=0) - polygon
        for edge in edges:
            axis = np.array([-edge[1], edge[0]])
            p, q = first @ axis, second @ axis
            if p.max() < q.min() - 1e-12 or q.max() < p.min() - 1e-12:
                return False
    return True


def table_collisions(robot, scene):
    """Names of chassis/tyres touching the table polygon at the current pose."""
    if not scene.table_enabled:
        return []
    tables=(scene.table,*scene.additional_tables)
    return [name for name, polygon in robot.collision_footprints().items()
            if any(polygons_overlap(polygon, table.polygon()) for table in tables)]


def motion_collisions(robot, drive, scene, speed, yaw_rate, dt,
                      max_translation=.02, max_rotation=.03):
    """Sample held-input motion including both endpoints without changing state.

    This is resolution-limited collision checking, not continuous collision
    detection. Rotation subdivisions also bound tyre/chassis corner travel.
    """
    if not np.isfinite([max_translation, max_rotation]).all() or min(max_translation, max_rotation) <= 0:
        raise ValueError('collision sampling resolutions must be positive and finite')
    drive.predict(speed, yaw_rate, dt)  # Validate before dividing the interval.
    if not scene.table_enabled:
        return {'collision': False, 'parts': [], 'first_hit_offset_s': None, 'samples': 0}
    count = max(1, int(np.ceil(abs(speed) * dt / max_translation)),
                int(np.ceil(abs(yaw_rate) * dt / max_rotation)))
    local_polygons = {name: (polygon - robot.base_pose[:2]) @ rotation(robot.base_pose[2])
                      for name, polygon in robot.collision_footprints().items()}
    tables=[table.polygon() for table in (scene.table,*scene.additional_tables)]
    contacts = set()
    first_hit = None
    for elapsed in np.linspace(0, dt, count + 1):
        pose = drive.state()[0] if elapsed == 0 else drive.predict(speed, yaw_rate, elapsed)[0]
        names = [name for name, polygon in local_polygons.items()
                 if any(polygons_overlap(polygon @ rotation(pose[2]).T + pose[:2], table) for table in tables)]
        if names:
            contacts.update(names)
            if first_hit is None:
                first_hit = float(elapsed)
    return {'collision': bool(contacts), 'parts': sorted(contacts),
            'first_hit_offset_s': first_hit, 'samples': count + 1}


class ReachStatus(str, Enum):
    REACHABLE = 'reachable'
    OUTSIDE_BOUND = 'outside_bound'
    IK_FAILED = 'ik_failed'  # Unknown, never interpreted as proof of unreachability.


@dataclass
class ReachResult:
    status: ReachStatus
    angles: object = None
    position_error_m: object = None
    yaw_error_rad: object = None
    message: str = ''


class Reachability:
    """Position/yaw feasibility with 5-axis IK and independent FK verification.

    Only the triangle-inequality outer radius proves OUTSIDE_BOUND. All other
    failed searches are IK_FAILED. Roll/pitch and arm collisions are not tested.
    """
    def __init__(self, robot=None, tolerance=1e-4, max_iterations=120):
        if not np.isfinite(tolerance) or tolerance <= 0 or max_iterations < 1:
            raise ValueError('positive tolerance/iteration budget required')
        self.robot = robot if robot is not None else MobileManipulator2D()
        self.tolerance = tolerance
        self.max_iterations = int(max_iterations)
        self.outer_radius = sum(np.linalg.norm(j['xyz']) for j in self.robot._arm_chain)

    def query(self, x, y, height, yaw):
        """All coordinates in Arm_Base_Link; no robot state is changed."""
        target = np.asarray([x, y, height, wrap_angle(yaw)], dtype=float)
        if not np.isfinite(target).all():
            raise ValueError('reachability target must be finite')
        if np.linalg.norm(target[:3]) > self.outer_radius + self.tolerance:
            return ReachResult(ReachStatus.OUTSIDE_BOUND, message='Outside proven FK outer sphere')
        try:
            angles = self.robot._solve_hand_ik(target, self.tolerance,
                                               max_iterations=self.max_iterations)
        except (IKConvergenceError, np.linalg.LinAlgError) as exc:
            return ReachResult(ReachStatus.IK_FAILED, message=str(exc))
        actual = self.robot._arm_pose(angles)
        position_error = float(np.linalg.norm(target[:3] - actual[:3]))
        yaw_error = float(abs(wrap_angle(target[3] - actual[3])))
        status = (ReachStatus.REACHABLE if max(position_error, yaw_error) <= self.tolerance
                  else ReachStatus.IK_FAILED)
        return ReachResult(status, angles.copy(), position_error, yaw_error)

    def object_query(self, scene, robot, hand_height_world=None, hand_yaw_world=None):
        """Convert a world grasp pose into the current mount frame before solving."""
        height = scene.object.z if hand_height_world is None else hand_height_world
        yaw = scene.object.pose[2] if hand_yaw_world is None else hand_yaw_world
        mount = robot.transforms['Arm_Base_Link']
        local = mount[:3, :3].T @ (np.r_[scene.object.pose[:2], height] - mount[:3, 3])
        mount_yaw = np.arctan2(mount[1, 0], mount[0, 0])
        local_yaw = wrap_angle(yaw - mount_yaw)
        return self.query(*local, local_yaw), local, local_yaw

    def grid(self, xs, ys, height=.4, yaw=0.):
        """Classify a mount-relative XY grid at fixed mount height/yaw.

        Codes: 1=FK-verified feasible; 0=outside proven radius; -1=IK failure/unknown.
        No convex hull fills gaps or turns unknown samples into unreachable cells.
        """
        xs, ys = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
        if xs.ndim != 1 or ys.ndim != 1 or not np.isfinite(np.r_[xs, ys]).all():
            raise ValueError('finite one-dimensional grid axes required')
        codes = {ReachStatus.REACHABLE: 1, ReachStatus.OUTSIDE_BOUND: 0, ReachStatus.IK_FAILED: -1}
        status = np.array([[codes[self.query(x, y, height, yaw).status] for x in xs]
                           for y in ys], dtype=np.int8)
        return {'xs': xs, 'ys': ys, 'height': float(height), 'yaw': float(yaw), 'status': status}


class BaseTrajectoryEnvironment:
    """Headless integration + scene collision information, with no Gym or rewards.

    step() reports swept-sampled table contacts and commits the kinematic step.
    It does not simulate a collision response. Set reject_collision=True to reject
    the entire step before changing state (not to stop at the first contact).
    """
    def __init__(self, scene=None, hand_height=.4):
        self.scene = Scene() if scene is None else scene
        self.sim = MobileManipulatorSimulation(hand_height)

    def reset(self, base_pose=(-1.4, -.35, 0.), hand_target=(.4, .1, .3)):
        observation = self.sim.reset(base_pose, hand_target)
        return observation, {'collision_parts': table_collisions(self.sim.robot, self.scene)}

    def step(self, drive_velocity, hand_target=None, dt=.04, reject_collision=False):
        action = np.asarray(drive_velocity, dtype=float)
        if action.shape != (2,) or not np.isfinite(action).all():
            raise ValueError('drive_velocity must be finite (v, omega)')
        report = motion_collisions(self.sim.robot, self.sim.drive, self.scene, *action, dt)
        if reject_collision and report['collision']:
            return self.sim.observation(), {**report, 'accepted': False}
        if hand_target is None:
            pose, wheels = self.sim.drive.predict(*action, dt)
            self.sim.robot.set_state(pose, {**self.sim.robot.joint_values, **wheels})
            self.sim.drive.step(*action, dt)
            observation = self.sim.observation()
        else:
            observation = self.sim.step(action, hand_target, dt)
        return observation, {**report, 'accepted': True}
