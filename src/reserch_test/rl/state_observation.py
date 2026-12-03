"""Sensor-independent state/goal features and the strict 44-dimensional policy input."""
from dataclasses import dataclass

import numpy as np

from .lidar_observation import LidarScan, RAY_COUNT


STATE_NAMES = ('goal_x_body', 'goal_y_body', 'sin_goal_yaw_error', 'cos_goal_yaw_error',
               'speed', 'yaw_rate', 'previous_speed_action', 'previous_yaw_action')
OBSERVATION_NAMES_44 = (*STATE_NAMES, *(f'lidar_{i:02d}' for i in range(RAY_COUNT)))


class ObservationUnavailable(ValueError):
    """Do not call the policy. Request physical target (v,omega)=(0,0) instead.

    This is NOT normalized action (0,0): forward-only action zero means half speed.
    A future robot controller must handle actual deceleration/braking separately.
    """
    safe_target_velocity = (0., 0.)


@dataclass(frozen=True)
class PlanarState:
    pose: tuple
    speed: float
    yaw_rate: float
    previous_action: tuple
    stamp: float
    frame_id: str = 'map'  # Goal pose is expressed in this same world/map frame.

    def __post_init__(self):
        if len(self.pose) != 3 or len(self.previous_action) != 2 or not np.isfinite(
                [*self.pose, self.speed, self.yaw_rate, *self.previous_action, self.stamp]).all():
            raise ValueError('finite pose, velocities, previous action and timestamp required')
        if np.any(np.abs(self.previous_action) > np.ones(2)):
            raise ValueError('previous actions must be normalized to [-1,1]')


def state_features(state, goal_pose, goal_frame='map'):
    """Eight features; no object, table, map dimensions or ground-truth obstacles."""
    goal = np.asarray(goal_pose, dtype=float)
    if not state.frame_id or state.frame_id != goal_frame:
        raise ObservationUnavailable('goal and state world frames differ')
    if goal.shape != (3,) or not np.isfinite(goal).all():
        raise ValueError('goal must be finite (x,y,yaw) in the state world frame')
    yaw = state.pose[2]
    delta = goal[:2] - state.pose[:2]
    relative = [np.cos(yaw) * delta[0] + np.sin(yaw) * delta[1],
                -np.sin(yaw) * delta[0] + np.cos(yaw) * delta[1]]
    error = goal[2] - yaw
    return np.array([*relative, np.sin(error), np.cos(error), state.speed, state.yaw_rate,
                     *state.previous_action], dtype=np.float32)


def assemble_observation(state, goal_pose, scan: LidarScan, now,
                         max_age=.2, max_sync_skew=.05, future_tolerance=.02, goal_frame='map'):
    """Same contract for simulation or a future state-estimator/local-map adapter.

    Healthy no-return sectors may be 5 m. Missing/stale/untransformed/unobserved
    input must carry non-ok health and cannot masquerade as empty free space.
    """
    if not np.isfinite([now, max_age, max_sync_skew, future_tolerance]).all() or min(
            max_age, max_sync_skew, future_tolerance) < 0:
        raise ValueError('invalid observation timing limits')
    if scan is None or not scan.valid:
        raise ObservationUnavailable('missing or unhealthy base_link obstacle scan')
    ages = now - np.array([state.stamp, scan.stamp])
    if np.any(ages > max_age) or np.any(ages < -future_tolerance):
        raise ObservationUnavailable('stale or future-dated state/scan')
    if abs(state.stamp - scan.stamp) > max_sync_skew:
        raise ObservationUnavailable('state and obstacle map are not time-aligned')
    observation = np.r_[state_features(state, goal_pose, goal_frame), scan.ranges].astype(np.float32)
    if observation.shape != (44,) or not np.isfinite(observation).all():
        raise ObservationUnavailable('invalid policy observation')
    return observation
