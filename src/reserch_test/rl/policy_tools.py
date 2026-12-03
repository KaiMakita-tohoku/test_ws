"""Shared rollout metrics and reference comparison; no Torch/Gym import at module load."""
import numpy as np

from ..manipulator_environment import Scene, motion_collisions, wrap_angle
from ..mobile_manipulator_2d import DifferentialDrive2D, MobileManipulator2D
from .configs import load_config, policy_config_path
from .task_d_core import observation_names


def policy_experiment(model, config_path=None, scene_path=None):
    config_path = policy_config_path(model, config_path)
    env_config, ppo_config, data = load_config(config_path)
    if env_config.observation_mode in ('passage44_v1','whole_body_v1') or env_config.observation_mode.startswith('joint_camera_'):
        original,_,_=load_config(policy_config_path(model))
        if tuple(observation_names(original))!=tuple(observation_names(env_config)):
            raise ValueError('Observation schemas differ: legacy 12/44D, passage44_v1 and whole_body_v1 policies are incompatible')
    if 'observation_names' in data and tuple(data['observation_names']) != tuple(observation_names(env_config)):
        raise ValueError('Model configuration observation schema mismatch: navigation and whole-body policies are incompatible')
    scene = (Scene.load(scene_path) if scene_path else Scene.from_dict(data['scene'])
             if 'scene' in data else Scene())
    return env_config, ppo_config, scene, config_path


def rollout_policy(policy, env, seed, options=None, deterministic=True):
    observation, _ = env.reset(seed=seed, options=options)
    while True:
        action, _ = policy.predict(observation, deterministic=deterministic)
        observation, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            break
    core = getattr(env, 'core', env)
    return core.episode_metrics(), core.trajectory()


def aggregate_metrics(episodes):
    if not episodes:
        raise ValueError('at least one episode is required')
    successful = [e for e in episodes if e['success']]
    mean = lambda values: float(np.mean(values)) if values else None
    result = {
        'episodes': len(episodes),
        'success_rate': mean([float(e['success']) for e in episodes]),
        'collision_rate': mean([float(e['collision']) for e in episodes]),
        'timeout_rate': mean([float(e['timeout']) for e in episodes]),
        'mean_success_duration_s': mean([e['duration_s'] for e in successful]),
        'mean_path_length_m': mean([e['path_length_m'] for e in episodes]),
        'mean_final_position_error_m': mean([e['final_position_error_m'] for e in episodes]),
        'mean_final_yaw_error_rad': mean([e['final_yaw_error_rad'] for e in episodes]),
        'mean_arrival_speed_m_s': mean([e['arrival_speed_m_s'] for e in successful]),
        'mean_arrival_abs_speed_m_s': mean([abs(e['arrival_speed_m_s']) for e in successful]),
        'mean_arrival_yaw_rate_rad_s': mean([e['arrival_yaw_rate_rad_s'] for e in successful]),
    }
    if all('final_path_distance_m' in e for e in episodes):
        result['mean_final_path_distance_m'] = mean([e['final_path_distance_m'] for e in episodes])
    for key in ('minimum_position_error_m', 'minimum_yaw_error_rad', 'minimum_near_goal_yaw_error_rad',
                'first_safe_joint_condition_time_s', 'joint_condition_duration_estimate_s',
                'near_goal_mean_abs_speed_m_s', 'near_goal_mean_yaw_rate_rad_s',
                'angular_command_sign_flip_rate', 'actual_yaw_rate_std_rad_s'):
        if any(key in e for e in episodes):
            result['mean_' + key] = mean([e[key] for e in episodes if e.get(key) is not None])
    if all('joint_condition_sample_count' in e for e in episodes):
        result['episodes_with_joint_condition'] = sum(e['joint_condition_sample_count'] > 0 for e in episodes)
    return result


def evaluate_reference(trajectory, scene, config):
    """Score a kinematic rule reference with Task 1 geometry/thresholds/horizon.

    The reference is not acceleration-limited retrospectively; report that
    compliance separately. Comparisons must use the same start and goal.
    """
    trajectory.validate_kinematics()
    robot = MobileManipulator2D()
    drive = DifferentialDrive2D(robot)
    horizon = min(trajectory.duration, config.max_episode_seconds)
    times = np.unique(np.r_[0., np.arange(config.dt, horizon, config.dt),
                            trajectory.samples[trajectory.samples[:, 0] < horizon, 0], horizon])
    distance = path_length = yaw_error = 0.
    success = collision = False
    elapsed = 0.
    velocity = np.zeros(2)
    for start, end in zip(times[:-1], times[1:]):
        row = trajectory.sample(float(start))
        dt = end - start
        drive.reset(row[1:4])
        velocity = row[4:]
        contacts = motion_collisions(robot, drive, scene, *velocity, dt,
                                     config.collision_translation_resolution,
                                     config.collision_rotation_resolution)
        pose = drive.predict(*velocity, dt)[0]
        distance = float(np.linalg.norm(pose[:2] - scene.goal.pose[:2]))
        yaw_error = float(abs(wrap_angle(pose[2] - scene.goal.pose[2])))
        path_length += float(abs(velocity[0]) * dt)
        elapsed = float(end)
        collision = contacts['collision']
        success = bool(not collision and distance < config.position_tolerance and yaw_error < config.yaw_tolerance)
        if collision or success:
            break
    timeout = bool(not collision and not success and elapsed >= config.max_episode_seconds - 1e-9)
    # Check input changes on original control intervals, not on artificial scoring
    # subdivisions, and exclude the terminal zero marker (which is not a brake).
    original = trajectory.samples
    used = original[:-1, 0] < elapsed - 1e-10
    commands = original[:-1, 4:][used]
    spans = np.minimum(np.diff(original[:, 0])[used], config.dt)
    changes = np.diff(np.vstack([np.zeros(2), commands]), axis=0)
    acceleration_ok = bool(np.all(np.abs(changes) <= spans[:, None] * np.array(
        [config.max_acceleration, config.max_yaw_acceleration]) + 1e-9))
    limits_ok = bool(np.all(np.abs(commands) <= [config.max_speed, config.max_yaw_rate]))
    return {'seed': None, 'success': success, 'collision': collision, 'timeout': timeout,
            'outcome': 'collision' if collision else 'success' if success else 'timeout' if timeout
                       else 'incomplete_reference',
            'duration_s': elapsed, 'path_length_m': path_length,
            'final_position_error_m': distance, 'final_yaw_error_rad': yaw_error,
            'arrival_speed_m_s': float(velocity[0]) if success else None,
            'arrival_yaw_rate_rad_s': float(velocity[1]) if success else None,
            'velocity_limits_compliant': limits_ok,
            'acceleration_limits_compliant': acceleration_ok}


def validate_policy_observation(policy, expected_dimension):
    if policy.observation_space.shape != (expected_dimension,):
        raise ValueError(f'Policy observation {policy.observation_space.shape} != ({expected_dimension},). '
                         '12D/44D navigation and whole-body models are incompatible; use their original config or retrain.')


def load_ppo(path, device='auto', expected_dimension=None, **load_kwargs):
    try:
        from stable_baselines3 import PPO
    except ImportError as exc:
        raise RuntimeError('Install dependencies: python -m pip install -r reserch_test/rl/requirements.txt') from exc
    policy = PPO.load(path, device=device, **load_kwargs)
    if expected_dimension is not None:
        validate_policy_observation(policy, expected_dimension)
    return policy
