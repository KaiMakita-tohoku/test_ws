"""Dependency-light Task 1 dynamics shared by Gymnasium and short unit tests."""
from dataclasses import asdict, replace

import numpy as np

from ..mobile_manipulator_2d import ARM_JOINTS, HOME_SLIDE, DifferentialDrive2D, MobileManipulator2D
from ..manipulator_environment import Scene, motion_collisions, rotation, table_collisions, wrap_angle
from ..trajectory_tools import Trajectory
from .configs import EnvConfig
from .terminal_rewards import alignment_terms


OBSERVATION_NAMES = (
    'goal_x_body', 'goal_y_body', 'sin_goal_yaw_error', 'cos_goal_yaw_error',
    'object_x_body', 'object_y_body', 'table_x_body', 'table_y_body',
    'speed', 'yaw_rate', 'previous_speed_action', 'previous_yaw_action',
)


class Task1Core:
    """Fixed-geometry navigation, held limited velocities, no arm IK or rendering.

    Controls are signed: -1 maps to -max_speed (reverse), +1 to forward.
    Acceleration is a discrete slew limiter, then that applied velocity is held
    over the interval. This is not a continuously accelerated rigid-body model.
    """
    observation_names = OBSERVATION_NAMES
    def __init__(self, config=None, scene=None):
        self.config = EnvConfig() if config is None else config
        self.base_scene = Scene() if scene is None else scene
        self.scene = self.base_scene
        self.robot = MobileManipulator2D()
        self.drive = DifferentialDrive2D(self.robot)
        self.fixed_joints = {**dict.fromkeys(ARM_JOINTS, 0.), 'Shoulder_Bend': .65,
                             'Elbow_Bend': -1.1, 'Gripper_Robate': 0.,
                             'Left_Slide_Unit': HOME_SLIDE, 'Right_Slide_Unit': HOME_SLIDE}
        self._needs_reset = True

    @staticmethod
    def _pose(value):
        pose = np.asarray(value, dtype=float)
        if pose.shape != (3,) or not np.isfinite(pose).all() or np.max(np.abs(pose)) > 1e6:
            raise ValueError('pose must be a finite (x,y,yaw) vector within +/-1e6')
        return pose.copy()

    def reset(self, seed=None, options=None, rng=None):
        self._needs_reset = True
        rng = np.random.default_rng(seed) if rng is None else rng
        options = {} if options is None else dict(options)
        if set(options) - {'start_pose', 'goal_pose'}:
            raise ValueError('reset options support only start_pose and goal_pose')
        c = self.config
        for body in (self.base_scene.table, self.base_scene.object, self.base_scene.goal):
            self._pose(body.pose)
        for _ in range(c.reset_attempts):
            start = np.asarray(c.start_pose, dtype=float).copy()
            start[:2] += rng.uniform(-np.asarray(c.start_position_jitter), c.start_position_jitter)
            start[2] += rng.uniform(-c.start_yaw_jitter, c.start_yaw_jitter)
            goal = np.asarray(self.base_scene.goal.pose).copy()
            goal[:2] += rng.uniform(-np.asarray(c.goal_position_jitter), c.goal_position_jitter)
            goal[2] += rng.uniform(-c.goal_yaw_jitter, c.goal_yaw_jitter)
            start = self._pose(options.get('start_pose', start))
            goal = self._pose(options.get('goal_pose', goal))
            if c.terminal_only:
                if self.base_scene.table_enabled:
                    raise ValueError('terminal-only scene must disable table')
                if 'start_pose' not in options:
                    radius = rng.uniform(*c.terminal_start_distance)
                    bearing = rng.uniform(-np.pi, np.pi)
                    start = np.r_[goal[:2]+radius*np.array([np.cos(bearing), np.sin(bearing)]),
                                  goal[2]+rng.uniform(-np.pi, np.pi)]
                    if c.terminal_start_mode == 'goal_facing':
                        deviation=np.deg2rad(c.terminal_yaw_deviation_deg)
                        start[2] = bearing+np.pi+rng.uniform(-deviation, deviation)
                        if 'goal_pose' not in options:
                            goal[2] = start[2] if c.terminal_goal_yaw_mode=='initial' else bearing+np.pi
                if (np.linalg.norm(start[:2]-goal[:2]) < c.position_tolerance
                        and abs(wrap_angle(goal[2]-start[2])) < c.yaw_tolerance):
                    if 'start_pose' in options:
                        raise ValueError('terminal reset start already satisfies success')
                    continue
            scene = replace(self.base_scene, goal=replace(self.base_scene.goal, pose=tuple(goal)))
            self.robot.set_state(start, self.fixed_joints)
            if table_collisions(self.robot, scene):
                continue
            self.robot.set_state(goal, self.fixed_joints)
            if table_collisions(self.robot, scene):
                continue
            break
        else:
            raise ValueError('Could not sample collision-free start/goal; change reset bounds/scene')
        self.scene = scene
        self.drive.reset(start)
        self.robot.set_state(start, {**self.fixed_joints, **self.drive.wheel_angles})
        self.previous_action = np.zeros(2, dtype=np.float32)
        self.target_velocity = np.zeros(2)
        self.steps = 0
        self.path_length = 0.
        self.episode_return = 0.
        self.seed = int(seed) if seed is not None else None
        self._rows = []
        self.pose_history = [start.copy()]
        self.terminal_history = {name: [] for name in (
            't', 'position_error_m', 'yaw_error_rad', 'position_condition', 'yaw_condition',
            'joint_condition', 'collision', 'action_v', 'action_omega', 'v_target_m_s',
            'omega_target_rad_s', 'v_applied_m_s', 'omega_applied_rad_s', 'position_progress',
            'orientation_progress', 'near_goal_orientation_progress', 'alignment_gate',
            'alignment_cost', 'navigation_potential')}
        self._needs_reset = False
        self._on_reset()
        info = self._info(False, False, False, self._zero_rewards(), [])
        self.last_info = info
        return self.observation(), info

    def _on_reset(self):
        """Optional task-specific preprocessing; legacy behavior is unchanged."""

    def goal_errors(self):
        position = float(np.linalg.norm(self.scene.goal.pose[:2] - self.robot.base_pose[:2]))
        yaw = float(wrap_angle(self.scene.goal.pose[2] - self.robot.base_pose[2]))
        return position, yaw

    def position_potential(self, pose):
        """Reward hook: unchanged negative Euclidean goal distance.

        A future experiment may override this with obstacle-aware path distance
        or a waypoint potential. No such shaping is active here, and success
        checks remain based on the true final goal in goal_errors().
        """
        return -float(np.linalg.norm(np.asarray(pose[:2]) - self.scene.goal.pose[:2]))

    def navigation_potential(self, pose):
        """Combined path + global yaw + near-goal alignment potential."""
        r = self.config.rewards
        error = wrap_angle(self.scene.goal.pose[2] - pose[2])
        _, cost = alignment_terms(pose, self.scene.goal.pose, r.alignment_radius)
        return float(r.position_progress * self.position_potential(pose)
                     + r.orientation_progress * np.cos(error) - r.near_goal_orientation_weight * cost)

    def observation(self):
        pose = self.robot.base_pose
        relative = lambda point: (np.asarray(point[:2]) - pose[:2]) @ rotation(pose[2])
        goal, obj, table = [relative(body.pose) for body in (
            self.scene.goal, self.scene.object, self.scene.table)]
        yaw_error = wrap_angle(self.scene.goal.pose[2] - pose[2])
        observation = np.array([*goal, np.sin(yaw_error), np.cos(yaw_error), *obj, *table,
                                self.drive.speed, self.drive.yaw_rate, *self.previous_action],
                               dtype=np.float32)
        if not np.isfinite(observation).all():
            raise ValueError('nonfinite observation')
        return observation

    @staticmethod
    def _zero_rewards():
        return dict.fromkeys(('position_progress', 'orientation_progress', 'near_goal_orientation',
                             'time', 'success', 'collision'), 0.)

    def step(self, action):
        if self._needs_reset:
            raise RuntimeError('reset() is required before step() or after episode end')
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (2,) or not np.isfinite(action).all():
            raise ValueError('action must contain two finite values')
        clipped = np.clip(action, -1., 1.)
        c = self.config
        dt = min(c.dt, c.max_episode_seconds - self.drive.time)
        target = clipped.astype(float) * [c.max_speed, c.max_yaw_rate]
        if c.forward_only:
            target[0] = (float(clipped[0]) + 1.) * c.max_speed / 2
        old_velocity = np.array([self.drive.speed, self.drive.yaw_rate])
        dv = np.array([c.max_acceleration, c.max_yaw_acceleration]) * dt
        applied = old_velocity + np.clip(target - old_velocity, -dv, dv)
        _, old_yaw = self.goal_errors()
        old_potential = self.position_potential(self.robot.base_pose)
        _, old_alignment_cost = alignment_terms(self.robot.base_pose, self.scene.goal.pose,
                                                 c.rewards.alignment_radius)
        before = self.drive.base_pose.copy()
        before_time = self.drive.time
        collision = motion_collisions(self.robot, self.drive, self.scene, *applied, dt,
                                      c.collision_translation_resolution, c.collision_rotation_resolution)
        pose, wheels = self.drive.step(*applied, dt)
        self.robot.set_state(pose, {**self.fixed_joints, **wheels})
        self.steps += 1
        self.previous_action = clipped.copy()
        self.target_velocity = target.copy()
        self.path_length += float(abs(applied[0]) * dt)  # Axle-centre arc length.
        self._rows.append([before_time, *before, *applied])
        self.pose_history.append(pose.copy())
        distance, yaw = self.goal_errors()
        hit = bool(collision['collision'])
        success = bool(not hit and distance < c.position_tolerance
                       and (c.position_only_success or abs(yaw) < c.yaw_tolerance))
        terminated = hit or success
        truncated = bool(not terminated and self.drive.time >= c.max_episode_seconds - 1e-10)
        r = c.rewards
        _, alignment_cost = alignment_terms(pose, self.scene.goal.pose, r.alignment_radius)
        components = {
            'position_progress': float(r.position_progress * (self.position_potential(pose) - old_potential)),
            'orientation_progress': float(r.orientation_progress * (np.cos(yaw) - np.cos(old_yaw))),
            'near_goal_orientation': float(r.near_goal_orientation_weight * (old_alignment_cost - alignment_cost)),
            'time': float(-r.time_penalty_per_second * dt),
            'success': float(r.success_bonus if success else 0.),
            'collision': float(r.collision_penalty if hit else 0.),
        }
        reward = float(sum(components.values()))
        self.episode_return += reward
        info = self._info(success, hit, truncated, components, collision['parts'])
        info.update(action_clipped=bool(np.any(clipped != action)), collision_check=collision)
        self._needs_reset = terminated or truncated
        self.last_info = info
        return self.observation(), reward, bool(terminated), truncated, info

    def _info(self, success, collision, timeout, rewards, parts):
        distance, yaw = self.goal_errors()
        reason = 'collision' if collision else 'success' if success else 'timeout' if timeout else 'running'
        gate, cost = alignment_terms(self.robot.base_pose, self.scene.goal.pose,
                                     self.config.rewards.alignment_radius)
        position_ok = bool(distance < self.config.position_tolerance)
        yaw_ok = bool(abs(yaw) < self.config.yaw_tolerance)
        terminal_state = {
            't': float(self.drive.time), 'position_error_m': distance, 'yaw_error_rad': yaw,
            'position_condition': position_ok, 'yaw_condition': yaw_ok,
            'joint_condition': position_ok and yaw_ok, 'collision': bool(collision),
            'action_v': float(self.previous_action[0]), 'action_omega': float(self.previous_action[1]),
            'v_target_m_s': float(self.target_velocity[0]), 'omega_target_rad_s': float(self.target_velocity[1]),
            'v_applied_m_s': float(self.drive.speed), 'omega_applied_rad_s': float(self.drive.yaw_rate),
            'position_progress': rewards['position_progress'], 'orientation_progress': rewards['orientation_progress'],
            'near_goal_orientation_progress': rewards.get('near_goal_orientation', 0.),
            'alignment_gate': gate, 'alignment_cost': cost,
            'navigation_potential': self.navigation_potential(self.robot.base_pose)}
        for key, value in terminal_state.items():
            self.terminal_history[key].append(value)
        return {'is_success': success, 'collision': collision, 'timeout': timeout,
                'termination_reason': reason, 'time_s': float(self.drive.time), 'steps': self.steps,
                'position_error_m': distance, 'yaw_error_rad': abs(yaw),
                'actual_velocity': np.array([self.drive.speed, self.drive.yaw_rate]),
                'target_velocity': self.target_velocity.copy(),
                'previous_action': self.previous_action.copy(), 'base_pose': self.robot.base_pose.copy(),
                'goal_pose': np.asarray(self.scene.goal.pose).copy(), 'path_length_m': self.path_length,
                'reward_components': dict(rewards), 'episode_return': self.episode_return,
                'collision_parts': list(parts), 'seed': self.seed,
                'alignment_gate': gate, 'alignment_cost': cost,
                'navigation_potential': terminal_state['navigation_potential']}

    def episode_metrics(self):
        i = self.last_info
        h = self.terminal_history
        times = np.asarray(h['t'])
        joint = np.asarray(h['joint_condition'], dtype=bool)
        safe = joint & ~np.asarray(h['collision'], dtype=bool)
        near = np.asarray(h['position_error_m']) < self.config.terminal_metrics_radius
        yaw = np.abs(h['yaw_error_rad'])
        speeds = np.asarray(h['v_applied_m_s'])
        rates = np.asarray(h['omega_applied_rad_s'])
        mean = lambda values: float(np.mean(values[near])) if near.any() else None
        return {'seed': self.seed, 'success': i['is_success'], 'collision': i['collision'],
                'timeout': i['timeout'], 'outcome': i['termination_reason'],
                'duration_s': i['time_s'], 'path_length_m': i['path_length_m'],
                'final_position_error_m': i['position_error_m'], 'final_yaw_error_rad': i['yaw_error_rad'],
                'arrival_speed_m_s': float(self.drive.speed) if i['is_success'] else None,
                'arrival_yaw_rate_rad_s': float(self.drive.yaw_rate) if i['is_success'] else None,
                'return': self.episode_return,
                'minimum_position_error_m': float(min(h['position_error_m'])),
                'minimum_yaw_error_rad': float(yaw.min()),
                'minimum_near_goal_yaw_error_rad': float(yaw[near].min()) if near.any() else None,
                'first_joint_condition_time_s': float(times[joint][0]) if joint.any() else None,
                'first_safe_joint_condition_time_s': float(times[safe][0]) if safe.any() else None,
                'joint_condition_sample_count': int(joint.sum()),
                'joint_condition_duration_estimate_s': float(np.sum(np.diff(times) * joint[:-1])),
                'near_goal_radius_m': self.config.terminal_metrics_radius,
                'near_goal_mean_speed_m_s': mean(speeds),
                'near_goal_mean_abs_speed_m_s': mean(np.abs(speeds)),
                'near_goal_mean_yaw_rate_rad_s': mean(rates)}

    def trajectory(self):
        if not self._rows:
            raise ValueError('trajectory export requires at least one step')
        rows = [*self._rows, [self.drive.time, *self.drive.base_pose, 0., 0.]]
        metadata = {'source': 'phase1_task1_rollout', 'scene': self.scene.to_dict(),
                    'environment': asdict(self.config), 'episode': self.episode_metrics(),
                    'arm_mode': 'fixed', 'fixed_joint_values': dict(self.fixed_joints)}
        metadata['terminal_diagnostics'] = {key: list(values) for key, values in self.terminal_history.items()}
        return Trajectory(rows, metadata)
