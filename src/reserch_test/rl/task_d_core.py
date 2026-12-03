"""Task D: 44D sensor observation, forward-only drive and geometric path progress."""
import numpy as np

from .distance_field import build_distance_field
from .lidar_observation import PlanarLidar
from .state_observation import OBSERVATION_NAMES_44, PlanarState, assemble_observation
from .task_core import OBSERVATION_NAMES, Task1Core


class LidarPathTaskCore(Task1Core):
    observation_names = OBSERVATION_NAMES_44

    def __init__(self, config, scene=None):
        super().__init__(config, scene)
        self.lidar = PlanarLidar()
        self.distance_field = None
        self._field_key = None
        self._scan_key = None

    def _on_reset(self):
        c = self.config
        # Include all bound-defining coordinates; fixed resets reuse the exact map.
        key = (self.scene.table.pose, self.scene.table.size, self.scene.goal.pose,
               tuple(self.robot.base_pose), c.distance_grid_resolution,
               c.distance_safety_margin, c.distance_grid_padding)
        if key != self._field_key:
            self.distance_field = self.build_distance_provider()
            self._field_key = key
        if not self.distance_field.defined(self.robot.base_pose) or not self.distance_field.defined(self.scene.goal.pose):
            self._needs_reset = True
            raise ValueError('start/goal disconnected or occupied in conservative body/tyre distance field')
        self._scan_key = None
        self.diagnostics = {name: [] for name in ('t', 'path_distance_m', 'distance_field_valid',
            'speed_m_s', 'yaw_rate_rad_s', 'field_direction_world', 'lidar_ranges_m')}

    def build_distance_provider(self):
        """Replaceable with a pose-aware provider later; reward/observation stay separate."""
        if not self.scene.table_enabled:
            return FreeSpaceDistance(self.scene.goal.pose)
        return build_distance_field(self.config, self.scene, self.robot.base_pose)

    def approach_target(self):
        """Optional future ingress-target hook; disabled in the alignment experiment."""
        return None

    def sensor_scan(self):
        key = (self.drive.time, *self.robot.base_pose, *self.scene.table.pose, *self.scene.table.size)
        if key != self._scan_key:
            self._scan = self.lidar.scan(self.robot.base_pose,
                (self.scene.table,) if self.scene.table_enabled else (), self.drive.time)
            self._scan_key = key
        return self._scan

    def observation(self):
        state = PlanarState(tuple(self.robot.base_pose), self.drive.speed, self.drive.yaw_rate,
                            tuple(self.previous_action), self.drive.time)
        return assemble_observation(state, self.scene.goal.pose, self.sensor_scan(), self.drive.time)

    def position_potential(self, pose):
        return -self.distance_field.distance(pose)

    def _info(self, *args):
        info = super()._info(*args)
        distance = self.distance_field.distance(self.robot.base_pose)
        valid = self.distance_field.defined(self.robot.base_pose)
        direction = self.distance_field.direction(self.robot.base_pose)
        scan = self.sensor_scan()
        info.update(path_distance_m=distance, distance_field_valid=valid,
                    field_direction_world=direction.copy(), lidar_ranges_m=scan.ranges.copy(),
                    observation_mode='lidar44')
        if not self.diagnostics['t'] or self.diagnostics['t'][-1] != self.drive.time:
            for name, value in (
                    ('t', float(self.drive.time)), ('path_distance_m', distance),
                    ('distance_field_valid', valid), ('speed_m_s', float(self.drive.speed)),
                    ('yaw_rate_rad_s', float(self.drive.yaw_rate)),
                    ('field_direction_world', direction.tolist()), ('lidar_ranges_m', scan.ranges.tolist())):
                self.diagnostics[name].append(value)
        return info

    def episode_metrics(self):
        commands = np.asarray(self.terminal_history['omega_target_rad_s'][1:])
        actual = np.asarray(self.terminal_history['omega_applied_rad_s'][1:])
        return {**super().episode_metrics(),
                'final_path_distance_m': self.distance_field.distance(self.robot.base_pose),
                'angular_command_sign_flip_rate': float(np.mean(commands[:-1]*commands[1:] < -1e-12)) if len(commands)>1 else 0.,
                'actual_yaw_rate_std_rad_s': float(np.std(actual)) if len(actual) else 0.}

    def trajectory(self):
        trajectory = super().trajectory()
        trajectory.metadata.update(source='task1_d_rollout', observation_mode='lidar44', distance_field=self.distance_field.describe(),
                                    diagnostics={k: list(v) for k, v in self.diagnostics.items()})
        return trajectory


class FreeSpaceDistance:
    """Exact obstacle-free path distance, same provider API as the grid."""
    def __init__(self, goal):
        self.goal = np.asarray(goal[:2])

    def distance(self, pose):
        return float(np.linalg.norm(self.goal-np.asarray(pose[:2])))

    def defined(self, pose):
        return bool(np.isfinite(pose).all())

    def direction(self, pose):
        delta = self.goal-np.asarray(pose[:2])
        return delta/max(np.linalg.norm(delta), 1e-12)

    def reference_path(self, pose):
        return np.array([pose[:2], self.goal])

    def describe(self):
        return {'provider': 'exact_free_space', 'obstacles': False}


def observation_names(config):
    if config.observation_mode.startswith('joint_camera_'):
        from .whole_body.joint_core import COMMON_NAMES,STAGE2_NAMES
        return COMMON_NAMES if config.stage==1 else STAGE2_NAMES
    if config.observation_mode=='whole_body_v1':
        from .whole_body.core import OBSERVATION_NAMES as WHOLE_BODY_NAMES
        return WHOLE_BODY_NAMES
    if config.observation_mode=='passage44_v1':
        from .passage_core import OBSERVATION_NAMES as PASSAGE_NAMES
        return PASSAGE_NAMES
    return OBSERVATION_NAMES_44 if config.observation_mode == 'lidar44' else OBSERVATION_NAMES


def create_task_core(config=None, scene=None):
    if config is not None and config.observation_mode.startswith('joint_camera_'):
        from .whole_body.joint_core import JointPositionCore
        return JointPositionCore(config,scene)
    if config is not None and config.observation_mode=='whole_body_v1':
        from .whole_body.core import WholeBodyCore
        return WholeBodyCore(config,scene)
    if config is not None and config.observation_mode=='passage44_v1':
        from .passage_core import PassageCore
        return PassageCore(config,scene)
    if config is not None and config.observation_mode == 'lidar44':
        return LidarPathTaskCore(config, scene)
    return Task1Core(config, scene)
