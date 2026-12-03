"""Short terminal-alignment tests. No PPO training; warm-start load/predict only."""
import contextlib
from dataclasses import replace
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from reserch_test.manipulator_environment import Box2D, Scene, motion_collisions, wrap_angle
from reserch_test.trajectory_tools import Trajectory
from reserch_test.rl.configs import DEFAULT_TRAINING_CONFIG, load_config, save_config
from reserch_test.rl.task_d_core import create_task_core
from reserch_test.rl.terminal_rewards import alignment_terms, goal_approach_pose
from reserch_test.rl.terminal_diagnostics import save_terminal_trace


PRESET = Path(__file__).parent / 'rl/experiments/task1_d_alignment.json'
CONFIG, PPO_CONFIG, DATA = load_config(PRESET)
SCENE = Scene.from_dict(DATA['scene'])


class TerminalAlignmentTests(unittest.TestCase):
    def make_core(self, config=CONFIG, scene=SCENE):
        core = create_task_core(config, scene)
        core.reset(seed=1)
        return core

    def near_core(self, yaw=.5, config=CONFIG):
        scene = replace(SCENE, goal=Box2D((-1.4, 0., 0.), (.2, .2)))
        return self.make_core(replace(config, start_pose=(-1.4, 0., yaw)), scene)

    def test_new_condition_keeps_existing_config(self):
        old, old_ppo, old_data = load_config(DEFAULT_TRAINING_CONFIG)
        self.assertEqual(old.rewards.near_goal_orientation_weight, 0.)
        self.assertEqual(old.max_episode_seconds, 15.)
        self.assertEqual(CONFIG.max_episode_seconds, 20.)
        self.assertEqual(PPO_CONFIG, old_ppo)
        self.assertEqual(SCENE, Scene.from_dict(old_data['scene']))
        self.assertEqual(CONFIG.rewards.position_progress, old.rewards.position_progress)

    def test_yaw_sign_wrap_and_observation(self):
        core = self.near_core(yaw=np.pi / 2)
        _, error = core.goal_errors()
        self.assertAlmostEqual(error, -np.pi / 2)
        obs = core.observation()
        self.assertAlmostEqual(np.arctan2(obs[2], obs[3]), error, places=6)
        self.assertAlmostEqual(wrap_angle(-np.pi + .02 - (np.pi - .02)), .04)
        before = abs(error)
        core.step([-1, -1])
        self.assertLess(abs(core.goal_errors()[1]), before)

    def test_gate_cost_bounds_continuity_and_finiteness(self):
        for distance in (0., 1e-8, .3, .6, 10.):
            for yaw in np.linspace(-np.pi, np.pi, 9):
                gate, cost = alignment_terms((distance, 0., yaw), (0., 0., 0.), .6)
                self.assertTrue(np.isfinite([gate, cost]).all())
                self.assertTrue(0 <= gate <= 1)
                self.assertTrue(0 <= cost <= 2)
        self.assertEqual(alignment_terms((0, 0, 0), (0, 0, 0), .6)[1], 0.)
        a = alignment_terms((.6 - 1e-8, 0, np.pi - 1e-8), (0, 0, 0), .6)[1]
        b = alignment_terms((.6 + 1e-8, 0, -np.pi + 1e-8), (0, 0, 0), .6)[1]
        self.assertLess(abs(a - b), 1e-6)

    def test_rotation_reward_sign_and_combined_potential_difference(self):
        good = self.near_core()
        phi = good.navigation_potential(good.robot.base_pose)
        _, reward, _, _, info = good.step([-1, -1])
        parts = info['reward_components']
        self.assertGreater(parts['orientation_progress'], 0.)
        self.assertGreater(parts['near_goal_orientation'], 0.)
        progress = sum(parts[k] for k in ('position_progress', 'orientation_progress', 'near_goal_orientation'))
        self.assertAlmostEqual(progress, good.navigation_potential(good.robot.base_pose) - phi)
        self.assertAlmostEqual(reward, sum(parts.values()))
        bad = self.near_core()
        bad_parts = bad.step([-1, 1])[-1]['reward_components']
        self.assertLess(bad_parts['near_goal_orientation'], 0.)

    def test_potential_has_no_closed_loop_bonus(self):
        core = self.make_core()
        poses = [(1.7, 0., .6), (1.74, .04, .2), (1.75, -.02, -.1), (1.7, 0., .6)]
        values = [core.navigation_potential(p) for p in poses]
        self.assertAlmostEqual(sum(b - a for a, b in zip(values[:-1], values[1:])), 0.)

    def test_in_place_rotation_success_and_continuous_collision_check(self):
        core = self.near_core()
        self.assertFalse(core.last_info['is_success'])
        with patch('reserch_test.rl.task_core.motion_collisions', wraps=motion_collisions) as check:
            for _ in range(30):
                observation, _, terminated, truncated, info = core.step([-1, -1])
                self.assertAlmostEqual(info['actual_velocity'][0], 0.)
                self.assertTrue(np.isfinite(observation).all())
                if terminated or truncated:
                    break
            self.assertEqual(check.call_count, core.steps)
        self.assertTrue(info['is_success'])
        self.assertLess(info['position_error_m'], .1)
        self.assertLess(info['yaw_error_rad'], CONFIG.yaw_tolerance)
        self.assertGreater(core.episode_metrics()['joint_condition_sample_count'], 0)

    def test_collision_terminates_during_alignment(self):
        core = self.near_core()
        contact = {'collision': True, 'parts': ['Left_Wheel_Tire_Link'],
                   'first_hit_offset_s': 0., 'samples': 2}
        with patch('reserch_test.rl.task_core.motion_collisions', return_value=contact):
            _, _, terminated, truncated, info = core.step([-1, -1])
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertFalse(info['is_success'])
        self.assertEqual(info['reward_components']['collision'], -20.)

    def test_misaligned_stop_is_allowed_until_timeout(self):
        core = self.near_core(config=replace(CONFIG, max_episode_seconds=.15))
        self.assertEqual(core.step([-1, 0])[2:4], (False, False))
        self.assertEqual(core.step([-1, 0])[2:4], (False, True))
        self.assertAlmostEqual(core.drive.time, .15)

    def test_joint_metrics_csv_trace_and_heading_plot(self):
        from reserch_test.rl.plotting import plot_trajectories
        core = self.near_core()
        for _ in range(30):
            if core.step([-1, -1])[2]:
                break
        metrics = core.episode_metrics()
        self.assertLess(metrics['minimum_position_error_m'], .1)
        self.assertIsNotNone(metrics['first_safe_joint_condition_time_s'])
        self.assertAlmostEqual(metrics['near_goal_mean_speed_m_s'], 0.)
        trajectory = core.trajectory()
        self.assertLess(trajectory.validate_kinematics(), 1e-12)
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            trajectory.save(directory / 'trace.csv')
            loaded = Trajectory.load(directory / 'trace.csv')
            self.assertEqual(len(loaded.metadata['terminal_diagnostics']['t']), len(loaded.samples))
            save_terminal_trace(loaded, directory / 'terminal.csv', directory / 'terminal.png')
            figure = plot_trajectories(core.scene, [loaded], output=directory / 'headings.png')
            self.assertIn('Vehicle yaw every 1s', figure.axes[0].get_legend_handles_labels()[1])
            self.assertGreater((directory / 'terminal.csv').stat().st_size, 0)
            self.assertGreater((directory / 'terminal.png').stat().st_size, 0)

    def test_approach_target_is_optional_and_inactive(self):
        core = self.make_core()
        self.assertIsNone(core.approach_target())
        self.assertIsNone(goal_approach_pose((1, 2, 0), 0))
        np.testing.assert_allclose(goal_approach_pose((1, 2, np.pi / 2), .5), [1, 1.5, np.pi / 2])

    def test_warm_start_preserves_policy_before_learning(self):
        import torch
        from stable_baselines3 import PPO
        from reserch_test.rl.base_trajectory_env import BaseTrajectoryEnv
        from reserch_test.rl.train_ppo import build_ppo_model
        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        old_config, _, old_data = load_config(DEFAULT_TRAINING_CONFIG)
        source_env = BaseTrajectoryEnv(old_config, Scene.from_dict(old_data['scene']))
        target_env = BaseTrajectoryEnv(CONFIG, SCENE)
        try:
            settings = replace(PPO_CONFIG, device='cpu', n_steps=8, batch_size=4, n_epochs=1, net_arch=(8, 8))
            model = PPO('MlpPolicy', source_env, device='cpu', n_steps=8, batch_size=4,
                        policy_kwargs={'net_arch': [8, 8]}, seed=1)
            obs, _ = source_env.reset(seed=1)
            expected, _ = model.predict(obs, deterministic=True)
            with tempfile.TemporaryDirectory() as directory:
                directory = Path(directory)
                path = directory / 'original.zip'
                model.save(path)
                before = path.read_bytes()
                with contextlib.redirect_stdout(io.StringIO()):
                    warm = build_ppo_model(target_env, settings, directory / 'new_run', str(path))
                actual, _ = warm.predict(obs, deterministic=True)
                np.testing.assert_allclose(actual, expected, atol=1e-7)
                self.assertEqual(path.read_bytes(), before)
        finally:
            source_env.close()
            target_env.close()
            torch.set_num_threads(old_threads)


if __name__ == '__main__':
    unittest.main()
