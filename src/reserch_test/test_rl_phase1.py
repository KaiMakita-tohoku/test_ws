"""Short Phase 1 tests. No PPO learning or multi-episode policy evaluation."""
from dataclasses import replace
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from reserch_test.mobile_manipulator_2d import ARM_JOINTS, MobileManipulator2D
from reserch_test.manipulator_environment import Box2D, Scene, Table, rotation
from reserch_test.trajectory_tools import Trajectory, generate_commands
from reserch_test.rl.configs import EnvConfig, PPOConfig, RewardConfig, load_config, save_config
from reserch_test.rl.task_core import OBSERVATION_NAMES, Task1Core
from reserch_test.rl.policy_tools import aggregate_metrics, evaluate_reference, rollout_policy


GYM_AVAILABLE = importlib.util.find_spec('gymnasium') is not None
SB3_AVAILABLE = (GYM_AVAILABLE and importlib.util.find_spec('stable_baselines3') is not None
                 and importlib.util.find_spec('torch') is not None)


class CoreTests(unittest.TestCase):
    def test_observation_coordinates_dtype_and_previous_action(self):
        core = Task1Core(replace(EnvConfig(), start_pose=(-1., -1., np.pi / 2)))
        obs, _ = core.reset(seed=1)
        self.assertEqual(len(OBSERVATION_NAMES), 12)
        self.assertEqual(obs.shape, (12,))
        self.assertEqual(obs.dtype, np.float32)
        self.assertTrue(np.isfinite(obs).all())
        goal = (np.asarray(core.scene.goal.pose[:2]) - [-1, -1]) @ rotation(np.pi / 2)
        np.testing.assert_allclose(obs[:2], goal, atol=1e-6)
        np.testing.assert_allclose(obs[2:4], [-1, 0], atol=1e-6)
        obs, *_ = core.step([.3, -.2])
        np.testing.assert_allclose(obs[-2:], [.3, -.2])

    def test_slew_limits_and_clipped_actions(self):
        core = Task1Core()
        core.reset(seed=1)
        old = np.zeros(2)
        for action in ([1, 1], [1, 1], [-1, -1], [8, -3]):
            observation, _, _, _, info = core.step(action)
            velocity = info['actual_velocity']
            self.assertTrue(np.all(np.abs(velocity - old) <= np.array([.08, .2]) + 1e-12))
            self.assertLessEqual(abs(velocity[0]), .6)
            self.assertLessEqual(abs(velocity[1]), 1.2)
            self.assertTrue(np.all(np.abs(observation[-2:]) <= 1))
            old = velocity
        self.assertTrue(info['action_clipped'])
        with self.assertRaises(ValueError):
            core.step([np.nan, 0])
        with self.assertRaises(ValueError):
            core.step([0, 0, 0])

    def test_existing_coordinate_and_wheel_sign_conventions(self):
        core = Task1Core()
        core.reset(seed=0)
        start = core.robot.base_pose.copy()
        core.step([1, 0])
        self.assertGreater(core.robot.base_pose[0], start[0])
        self.assertGreater(core.drive.wheel_angles['Right_Wheel'], 0)
        self.assertLess(core.drive.wheel_angles['Left_Wheel'], 0)
        core.reset(seed=0)
        def axle():
            p = core.robot.base_pose
            return p[:2] + rotation(p[2]) @ core.drive.axle_offset
        before = axle()
        core.step([0, 1])
        np.testing.assert_allclose(axle(), before, atol=1e-12)
        self.assertGreater(core.robot.base_pose[2], 0)

    def test_success_thresholds_and_bonus(self):
        scene = replace(Scene(), goal=Box2D((.05, 0., .05), (.2, .2)))
        core = Task1Core(replace(EnvConfig(), start_pose=(0., 0., 0.), max_episode_seconds=.1), scene)
        core.reset(seed=2)
        _, reward, terminated, truncated, info = core.step([0, 0])
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertTrue(info['is_success'])
        self.assertAlmostEqual(reward, 20 - .01)
        self.assertEqual(core.episode_metrics()['arrival_speed_m_s'], 0.)
        with self.assertRaises(RuntimeError):
            core.step([0, 0])
        for goal in ((.100001, 0., 0.), (0., 0., np.deg2rad(10.0001))):
            core.reset(seed=2, options={'goal_pose': goal})
            self.assertFalse(core.step([0, 0])[-1]['is_success'])

    def test_collision_terminates(self):
        scene = replace(Scene(), table=Table((.012, 0., 0.), (.01, .1)),
                        goal=Box2D((-.08, 0., 0.), (.2, .2)))
        core = Task1Core(replace(EnvConfig(), start_pose=(0., 0., 0.)), scene)
        core.reset(seed=3)
        _, _, terminated, truncated, info = core.step([1, 0])
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertTrue(info['collision'])
        self.assertFalse(info['is_success'])
        self.assertLess(info['position_error_m'], .1)  # Collision takes priority over goal tolerance.
        self.assertEqual(info['reward_components']['collision'], -20.)
        self.assertIn('Chasis_Link', info['collision_parts'])
        self.assertLess(core.trajectory().validate_kinematics(), 1e-12)

    def test_timeout_and_final_partial_step(self):
        self.assertEqual(EnvConfig().max_episode_seconds, 15.)
        core = Task1Core(replace(EnvConfig(), max_episode_seconds=.15))
        core.reset(seed=0)
        self.assertEqual(core.step([0, 0])[2:4], (False, False))
        _, _, terminated, truncated, info = core.step([0, 0])
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertTrue(info['timeout'])
        self.assertAlmostEqual(info['time_s'], .15)

    def test_progress_reward_formula(self):
        rewards = replace(RewardConfig(), position_progress=7., orientation_progress=2.)
        core = Task1Core(replace(EnvConfig(), rewards=rewards))
        core.reset(seed=0)
        old_distance, old_yaw = core.goal_errors()
        _, reward, _, _, info = core.step([1, .2])
        distance, yaw = core.goal_errors()
        parts = info['reward_components']
        self.assertAlmostEqual(parts['position_progress'], 7 * (old_distance - distance))
        self.assertAlmostEqual(parts['orientation_progress'], 2 * (np.cos(yaw) - np.cos(old_yaw)))
        self.assertAlmostEqual(parts['time'], -.01)
        self.assertAlmostEqual(reward, sum(parts.values()))

    def test_seed_reproducibility_and_fixed_unlearned_joints(self):
        config = replace(EnvConfig(), start_position_jitter=(.03, .03),
                         goal_position_jitter=(.03, .03), start_yaw_jitter=.1)
        core = Task1Core(config)
        with patch.object(MobileManipulator2D, '_solve_hand_ik', side_effect=AssertionError('IK not allowed')):
            first, _ = core.reset(seed=42)
            joints = {name: core.robot.joint_values[name] for name in ARM_JOINTS}
            transition = core.step([.5, -.2])
            again, _ = core.reset(seed=42)
            repeated = core.step([.5, -.2])
        np.testing.assert_array_equal(first, again)
        np.testing.assert_array_equal(transition[0], repeated[0])
        self.assertEqual(transition[1:4], repeated[1:4])
        self.assertEqual(joints, {name: core.robot.joint_values[name] for name in ARM_JOINTS})
        different, _ = core.reset(seed=43)
        self.assertFalse(np.array_equal(first, different))

    def test_csv_outgoing_inputs_and_arrival_speed_metadata(self):
        core = Task1Core()
        core.reset(seed=4)
        initial = core.robot.base_pose.copy()
        core.step([1, .5])
        core.step([-.5, -.5])
        trajectory = core.trajectory()
        np.testing.assert_allclose(trajectory.samples[0, 1:4], initial)
        np.testing.assert_allclose(trajectory.samples[0, 4:], [.08, .2])
        np.testing.assert_allclose(trajectory.samples[-1, 4:], 0)
        self.assertLess(trajectory.validate_kinematics(), 1e-12)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'policy.csv'
            trajectory.save(path)
            loaded = Trajectory.load(path)
            self.assertLess(loaded.validate_kinematics(), 1e-12)
            self.assertEqual(loaded.metadata['arm_mode'], 'fixed')
            np.testing.assert_allclose(loaded.samples, trajectory.samples)

    def test_nonzero_arrival_speed_is_not_lost_to_terminal_marker(self):
        scene = replace(Scene(), goal=Box2D((.06, 0., 0.), (.2, .2)))
        core = Task1Core(replace(EnvConfig(), start_pose=(0., 0., 0.)), scene)
        core.reset(seed=1)
        self.assertTrue(core.step([1, 0])[-1]['is_success'])
        trajectory = core.trajectory()
        self.assertAlmostEqual(trajectory.metadata['episode']['arrival_speed_m_s'], .08)
        np.testing.assert_array_equal(trajectory.samples[-1, 4:], [0, 0])

    def test_rollout_aggregation_and_reference_comparison(self):
        class StopPolicy:
            def predict(self, observation, deterministic=True):
                return np.zeros(2), None
        config = replace(EnvConfig(), max_episode_seconds=.2)
        core = Task1Core(config)
        metrics, trajectory = rollout_policy(StopPolicy(), core, seed=5)
        summary = aggregate_metrics([metrics])
        self.assertEqual(summary['timeout_rate'], 1.)
        self.assertIsNone(summary['mean_success_duration_s'])
        self.assertEqual(summary['mean_path_length_m'], 0.)
        baseline = evaluate_reference(trajectory, core.scene, config)
        self.assertTrue(baseline['timeout'])
        self.assertAlmostEqual(baseline['final_position_error_m'], metrics['final_position_error_m'])
        core.reset(seed=5)
        core.step([1, 0])
        core.step([1, 0])
        moving_reference = evaluate_reference(core.trajectory(), core.scene, config)
        self.assertTrue(moving_reference['acceleration_limits_compliant'])

    def test_config_roundtrip_and_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'experiment.json'
            save_config(path, EnvConfig(), PPOConfig(), scene=Scene().to_dict())
            env, ppo, _ = load_config(path)
            self.assertEqual(env, EnvConfig())
            self.assertEqual(ppo, PPOConfig())
        with self.assertRaises(ValueError):
            EnvConfig(task='task2')
        with self.assertRaises(ValueError):
            EnvConfig(max_acceleration=-1)

    def test_core_import_and_step_are_headless(self):
        code = ('import sys; from reserch_test.rl.task_core import Task1Core; '
                'c=Task1Core(); c.reset(seed=1); c.step([0,0]); '
                'assert "matplotlib" not in sys.modules; assert "torch" not in sys.modules')
        result = subprocess.run([sys.executable, '-c', code], cwd=Path(__file__).resolve().parents[1],
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_existing_demo_and_fixed_arm_replay_compatibility(self):
        import matplotlib
        matplotlib.use('Agg')
        # Existing view imports standalone modules; discovery adds this directory.
        from mobile_manipulator_2d import main
        old = main(close_figure=True)
        old._func(0)
        old._fig.canvas.draw()
        old._draw_was_started = True
        from trajectory_view import TrajectoryView
        core = Task1Core()
        core.reset(seed=0)
        core.step([1, 0])
        view = TrajectoryView(core.trajectory(), core.scene, with_controls=False)
        with patch.object(view.reach, 'object_query', side_effect=AssertionError('no Phase 1 IK')):
            view.update(1)
        self.assertEqual(view.reach_status, 'fixed (Phase 1)')
        self.assertAlmostEqual(view.robot.joint_values['Shoulder_Bend'], .65)
        import matplotlib.pyplot as plt
        plt.close(view.fig)


@unittest.skipUnless(GYM_AVAILABLE, 'Gymnasium is not installed')
class GymTests(unittest.TestCase):
    def test_gym_api_spaces_and_observation(self):
        from reserch_test.rl.base_trajectory_env import BaseTrajectoryEnv
        env = BaseTrajectoryEnv(replace(EnvConfig(), max_episode_seconds=.1))
        obs, info = env.reset(seed=2)
        self.assertTrue(env.observation_space.contains(obs))
        self.assertEqual(env.action_space.shape, (2,))
        self.assertEqual(env.action_space.dtype, np.float32)
        self.assertTrue(env.action_space.contains(np.array([-1, 1], dtype=np.float32)))
        self.assertFalse(env.action_space.contains(np.array([2, 0], dtype=np.float32)))
        transition = env.step(np.zeros(2, dtype=np.float32))
        self.assertEqual(len(transition), 5)
        self.assertTrue(env.observation_space.contains(transition[0]))
        self.assertIsInstance(transition[1], float)
        self.assertTrue(transition[3])
        self.assertIsNone(env.render())
        env.close()

    def test_rgb_render(self):
        import matplotlib
        matplotlib.use('Agg')
        from reserch_test.rl.base_trajectory_env import BaseTrajectoryEnv
        env = BaseTrajectoryEnv(render_mode='rgb_array')
        env.reset(seed=1)
        image = env.render()
        self.assertEqual(image.ndim, 3)
        self.assertEqual(image.shape[-1], 3)
        self.assertEqual(image.dtype, np.uint8)
        env.close()


@unittest.skipUnless(SB3_AVAILABLE, 'Stable-Baselines3/Gymnasium/Torch are not installed')
class SB3Tests(unittest.TestCase):
    def test_check_env(self):
        from stable_baselines3.common.env_checker import check_env
        from reserch_test.rl.base_trajectory_env import BaseTrajectoryEnv
        env = BaseTrajectoryEnv()
        try:
            check_env(env, warn=True)
        finally:
            env.close()


if __name__ == '__main__':
    unittest.main()
