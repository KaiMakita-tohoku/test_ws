"""Phase 1 PPO tools. Importing configuration/core does not require Torch or plotting."""

__all__ = ['BaseTrajectoryEnv']


def __getattr__(name):
    if name == 'BaseTrajectoryEnv':
        from .base_trajectory_env import BaseTrajectoryEnv
        return BaseTrajectoryEnv
    raise AttributeError(name)
