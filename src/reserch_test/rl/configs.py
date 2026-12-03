"""Validated JSON configuration. Run with -m reserch_test.rl.configs --output PATH."""
from dataclasses import asdict, dataclass, field
import argparse
import json
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class RewardConfig:
    position_progress: float = 5.0
    orientation_progress: float = 1.0
    time_penalty_per_second: float = .1
    success_bonus: float = 20.0
    collision_penalty: float = -20.0
    near_goal_orientation_weight: float = 0.0
    alignment_radius: float = .6

    def __post_init__(self):
        if not np.isfinite(list(asdict(self).values())).all():
            raise ValueError('reward coefficients must be finite')
        if self.near_goal_orientation_weight < 0 or self.alignment_radius <= 0:
            raise ValueError('near-goal weight must be nonnegative and radius positive')


@dataclass(frozen=True)
class EnvConfig:
    task: str = 'task1'
    dt: float = .1
    max_episode_seconds: float = 15.0
    max_speed: float = .6
    max_yaw_rate: float = 1.2
    max_acceleration: float = .8
    max_yaw_acceleration: float = 2.0
    position_tolerance: float = .10
    yaw_tolerance: float = float(np.deg2rad(10))
    start_pose: tuple = (-1.4, -.35, 0.)
    start_position_jitter: tuple = (0., 0.)
    start_yaw_jitter: float = 0.
    goal_position_jitter: tuple = (0., 0.)
    goal_yaw_jitter: float = 0.
    reset_attempts: int = 100
    collision_translation_resolution: float = .02
    collision_rotation_resolution: float = .03
    observation_mode: str = 'legacy12'
    progress_mode: str = 'euclidean'
    forward_only: bool = False
    distance_grid_resolution: float = .1
    distance_safety_margin: float = .05
    distance_grid_padding: float = 2.0
    terminal_metrics_radius: float = .5
    terminal_only: bool = False
    terminal_start_distance: tuple = (.05, .5)
    terminal_start_mode: str = 'full_yaw'
    terminal_yaw_deviation_deg: float = 5.
    terminal_goal_yaw_mode: str = 'initial'
    position_only_success: bool = False
    rewards: RewardConfig = field(default_factory=RewardConfig)

    def __post_init__(self):
        bounds = np.asarray(self.terminal_start_distance, dtype=float)
        if not isinstance(self.terminal_only, bool):
            raise ValueError('terminal_only must be boolean')
        if not np.isfinite(self.terminal_yaw_deviation_deg) or not 0<=self.terminal_yaw_deviation_deg<=180:
            raise ValueError('invalid terminal Yaw deviation')
        if self.terminal_goal_yaw_mode not in ('initial','bearing'):
            raise ValueError('invalid terminal goal Yaw mode')
        if self.terminal_start_mode not in ('full_yaw', 'goal_facing') or not isinstance(self.position_only_success, bool):
            raise ValueError('invalid terminal start/success mode')
        if (self.terminal_start_mode != 'full_yaw' or self.position_only_success) and not self.terminal_only:
            raise ValueError('position experiment modes require terminal_only')
        if bounds.shape != (2,) or not np.isfinite(bounds).all() or not 0 < bounds[0] <= bounds[1]:
            raise ValueError('invalid terminal start distance bounds')
        object.__setattr__(self, 'terminal_start_distance', tuple(bounds))
        if self.terminal_only and self.observation_mode != 'lidar44':
            raise ValueError('terminal-only task requires lidar44')
        if self.task != 'task1':
            raise ValueError('Only Task 1 is implemented')
        if (self.observation_mode, self.progress_mode) not in (
                ('legacy12', 'euclidean'), ('lidar44', 'path_distance')):
            raise ValueError('Use legacy12/euclidean compatibility mode or Task D lidar44/path_distance')
        if not isinstance(self.forward_only, bool) or (self.observation_mode == 'lidar44' and not self.forward_only):
            raise ValueError('Task D requires forward_only=true')
        if not np.isfinite([self.distance_grid_resolution, self.distance_safety_margin,
                            self.distance_grid_padding]).all() or min(
                self.distance_grid_resolution, self.distance_grid_padding) <= 0 or self.distance_safety_margin < 0:
            raise ValueError('invalid distance grid resolution/margin/padding')
        positive = (self.dt, self.max_episode_seconds, self.max_speed, self.max_yaw_rate,
                    self.max_acceleration, self.max_yaw_acceleration, self.position_tolerance,
                    self.yaw_tolerance, self.collision_translation_resolution,
                    self.collision_rotation_resolution, self.terminal_metrics_radius)
        if not np.isfinite(positive).all() or min(positive) <= 0:
            raise ValueError('time, limits, tolerances and resolutions must be positive and finite')
        for name, size in (('start_pose', 3), ('start_position_jitter', 2), ('goal_position_jitter', 2)):
            value = np.asarray(getattr(self, name), dtype=float)
            if value.shape != (size,) or not np.isfinite(value).all():
                raise ValueError(f'{name} must be a finite {size}-vector')
            if name != 'start_pose' and np.any(value < 0):
                raise ValueError('jitter magnitudes must be nonnegative')
            object.__setattr__(self, name, tuple(value))
        if not np.isfinite([self.start_yaw_jitter, self.goal_yaw_jitter]).all() or min(
                self.start_yaw_jitter, self.goal_yaw_jitter) < 0:
            raise ValueError('yaw jitter must be finite and nonnegative')
        if not isinstance(self.reset_attempts, int) or self.reset_attempts < 1:
            raise ValueError('reset_attempts must be a positive integer')


@dataclass(frozen=True)
class PPOConfig:
    seed: int = 42
    device: str = 'auto'
    learning_rate: float = 3e-4
    n_steps: int = 1024
    batch_size: int = 64
    n_epochs: int = 10
    gamma: float = .99
    gae_lambda: float = .95
    ent_coef: float = 0.
    clip_range: float = .2
    net_arch: tuple = (64, 64)
    checkpoint_freq: int = 10000
    eval_freq: int = 10000
    eval_episodes: int = 5
    torch_threads: int = 1
    actor_mean_mode: str = 'linear'
    action_audit_interval: int = 1

    def __post_init__(self):
        if self.actor_mean_mode not in ('linear','tanh') or not isinstance(self.action_audit_interval,int) or self.action_audit_interval<1:raise ValueError('actor mean/audit settings')
        for name in ('n_steps', 'batch_size', 'n_epochs', 'checkpoint_freq', 'eval_freq',
                     'eval_episodes', 'torch_threads'):
            if not isinstance(getattr(self, name), int) or getattr(self, name) < 1:
                raise ValueError(f'{name} must be a positive integer')
        if self.n_steps < 2 or self.batch_size < 2 or self.n_steps % self.batch_size:
            raise ValueError('batch_size must divide n_steps; both must be >= 2')
        if not np.isfinite([self.learning_rate, self.gamma, self.gae_lambda, self.ent_coef,
                            self.clip_range]).all() or self.learning_rate <= 0 or self.clip_range <= 0:
            raise ValueError('invalid PPO coefficients')
        if not 0 <= self.gamma <= 1 or not 0 <= self.gae_lambda <= 1 or self.ent_coef < 0:
            raise ValueError('invalid PPO discount/entropy coefficients')
        if not self.net_arch or any(not isinstance(n, int) or n < 1 for n in self.net_arch):
            raise ValueError('net_arch must contain positive layer widths')
        object.__setattr__(self, 'net_arch', tuple(self.net_arch))


SCHEMA = 'base-trajectory-rl-phase1-v1'
DEFAULT_TRAINING_CONFIG = Path(__file__).with_name('experiments') / 'task1_d.json'


def load_config(path=None):
    if path is None:
        data={}
    else:
        current=Path(path);seen=set()
        while True:
            resolved=current.resolve()
            if resolved in seen:raise ValueError('configuration redirect cycle')
            seen.add(resolved)
            data=json.loads(current.read_text(encoding='utf-8'))
            if 'archived_config' not in data:break
            current=current.parent/data['archived_config']
    if data.get('schema', SCHEMA) != SCHEMA:
        raise ValueError('unsupported RL configuration schema')
    # Optional single source of object dimensions. Legacy configurations retain
    # their exact behaviour; the derived scene is returned to every consumer.
    if 'object_geometry' in data:
        from .whole_body.object_geometry import resolve_object_geometry
        data = resolve_object_geometry(data)
    values = dict(data.get('environment', {}))
    if values.get('task') in ('joint_stage1','joint_stage2'):
        from .whole_body.joint_config import JointControlConfig,JointRewards
        from .whole_body.camera import CameraConfig
        from .whole_body.config import Rewards
        values['camera']=CameraConfig(**values.pop('camera',{}))
        values['joint_rewards']=JointRewards(**values.pop('joint_rewards',{}))
        values['rewards']=Rewards(**values.pop('rewards',{}))
        return JointControlConfig(**values),PPOConfig(**data.get('ppo',{})),data
    if values.get('task') in ('b1','b2'):
        from .whole_body.config import WholeBodyConfig,Rewards
        values['rewards']=Rewards(**values.pop('rewards',{}))
        return WholeBodyConfig(**values),PPOConfig(**data.get('ppo',{})),data
    if values.get('task') in ('t1','t2'):
        from .passage_config import PassageConfig,PassageRewards
        values['rewards']=PassageRewards(**values.pop('rewards',{}))
        return PassageConfig(**values),PPOConfig(**data.get('ppo',{})),data
    values['rewards'] = RewardConfig(**values.pop('rewards', {}))
    return EnvConfig(**values), PPOConfig(**data.get('ppo', {})), data


def save_config(path, environment, ppo, **metadata):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {**metadata, 'schema': SCHEMA, 'environment': asdict(environment), 'ppo': asdict(ppo)}
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')


def policy_config_path(model_path, explicit=None):
    if explicit:
        return Path(explicit)
    model_path = Path(model_path)
    for parent in (model_path.parent, model_path.parent.parent):
        candidate = parent / 'experiment.json'
        if candidate.is_file():
            return candidate
    raise ValueError('No experiment.json found alongside model; supply --config explicitly')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--legacy', action='store_true', help='Generate the old 12D straight-task config')
    args = parser.parse_args()
    if args.legacy:
        save_config(args.output, EnvConfig(), PPOConfig())
    else:
        environment, ppo, data = load_config(DEFAULT_TRAINING_CONFIG)
        save_config(args.output, environment, ppo,
                    **{k: v for k, v in data.items() if k not in ('schema', 'environment', 'ppo')})


if __name__ == '__main__':
    main()
