"""Smooth goal-alignment potential and an optional future approach-target hook."""
import numpy as np

from ..manipulator_environment import wrap_angle


def alignment_terms(pose, goal_pose, radius):
    """g(d)=exp(-(d/radius)^2), C=g(d)*(1-cos(yaw error)); 0 <= C <= 2."""
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError('alignment radius must be positive and finite')
    pose, goal = np.asarray(pose, dtype=float), np.asarray(goal_pose, dtype=float)
    if pose.shape != (3,) or goal.shape != (3,) or not np.isfinite(np.r_[pose, goal]).all():
        raise ValueError('finite vehicle and goal poses required')
    error = float(wrap_angle(goal[2] - pose[2]))
    distance = float(np.linalg.norm(goal[:2] - pose[:2]))
    gate = float(np.exp(-(distance / radius) ** 2))
    cost = float(gate * (1 - np.cos(error)))
    return gate, cost


def goal_approach_pose(goal_pose, offset=0.):
    """Goal behind its heading; offset=0 disables it (returns None).

    Not used by the initial alignment experiment. A future distance-provider
    subclass can use this pose while preserving the actual final success target.
    """
    goal = np.asarray(goal_pose, dtype=float)
    if goal.shape != (3,) or not np.isfinite(np.r_[goal, offset]).all() or offset < 0:
        raise ValueError('finite goal and nonnegative approach offset required')
    if offset == 0:
        return None
    return np.array([goal[0] - offset * np.cos(goal[2]),
                     goal[1] - offset * np.sin(goal[2]), goal[2]])
