"""Short fixed-obstacle experiment checks; no PPO training or policy batch evaluation."""
from dataclasses import replace
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from reserch_test.manipulator_environment import Scene
from reserch_test.rl.configs import EnvConfig, PPOConfig, RewardConfig, load_config
from reserch_test.rl.preflight import (
    PreflightError, configured_preflight, run_preflight, save_preflight,
)
from reserch_test.rl.task_core import Task1Core
from reserch_test.trajectory_tools import Trajectory


PRESET = Path(__file__).parent / 'rl/experiments/task1_a.json'


class Task1ATests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config, cls.ppo, cls.data = load_config(PRESET)
        cls.scene = Scene.from_dict(cls.data['scene'])
        cls.report, cls.reference = configured_preflight(cls.config, cls.scene, cls.data)

    def test_preset_and_unchanged_reward_ppo_defaults(self):
        self.assertEqual(self.config.start_pose, (-1.4, 0., 0.))
        self.assertEqual(self.scene.goal.pose, (1.7, 0., 0.))
        self.assertEqual(self.scene.table.pose, (.15, 0., 0.))
        self.assertEqual(self.scene.table.size, (1., .6))
        self.assertEqual(self.config.rewards, RewardConfig())
        self.assertEqual(self.ppo, PPOConfig())
        self.assertEqual(self.config.max_episode_seconds, 15.)
        self.assertEqual(self.config.start_position_jitter, (0., 0.))

    def test_endpoints_clear_straight_blocked_and_detour_exists(self):
        self.assertEqual(self.report['start_collision_parts'], [])
        self.assertEqual(self.report['goal_collision_parts'], [])
        self.assertTrue(self.report['straight_path']['collision'])
        self.assertEqual(set(self.report['straight_path']['parts']),
                         {'Chasis_Link', 'Left_Wheel_Tire_Link', 'Right_Wheel_Tire_Link'})
        self.assertFalse(self.report['detour']['collision'])
        self.assertLess(self.reference.validate_kinematics(), 1e-10)
        np.testing.assert_allclose(self.reference.samples[0, 1:4], self.config.start_pose)
        np.testing.assert_allclose(self.reference.samples[-1, 1:4], self.scene.goal.pose, atol=1e-10)
        self.assertLess(self.reference.samples[:, 2].min(), -.6)
        self.assertFalse(self.report['acceleration_limited_horizon_feasibility_proven'])

    def test_preflight_csv_and_report_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            save_preflight(directory, self.report, self.reference)
            self.assertTrue((Path(directory) / 'preflight.json').is_file())
            trajectory = Trajectory.load(Path(directory) / 'preflight_reference.csv')
            self.assertEqual(trajectory.metadata['arm_mode'], 'fixed')
            self.assertLess(trajectory.validate_kinematics(), 1e-10)

    def test_colliding_start_rejected_and_straight_task_unchanged(self):
        with self.assertRaises(PreflightError):
            run_preflight(replace(self.config, start_pose=(.15, 0., 0.)), self.scene)
        self.assertIsNone(configured_preflight(EnvConfig(), Scene(), {}))
        core = Task1Core()
        core.reset(seed=1)
        self.assertEqual(core.config.start_pose, (-1.4, -.35, 0.))
        self.assertEqual(core.scene, Scene())

    def test_training_guard_runs_before_dependency_import_or_learning(self):
        from reserch_test.rl.train_ppo import main
        with tempfile.TemporaryDirectory() as directory:
            with patch('reserch_test.rl.train_ppo.configured_preflight',
                       side_effect=PreflightError('blocked endpoint')) as guard:
                with contextlib.redirect_stderr(io.StringIO()) as errors:
                    with self.assertRaises(SystemExit) as raised:
                        main(['--config', str(PRESET), '--output', directory, '--total-timesteps', '1'])
            self.assertEqual(raised.exception.code, 2)
            guard.assert_called_once()
            self.assertIn('Preflight failed before learning', errors.getvalue())
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_euclidean_reward_and_inactive_future_hook(self):
        core = Task1Core(self.config, self.scene)
        core.reset(seed=0)
        old_distance, old_yaw = core.goal_errors()
        _, reward, _, _, info = core.step([1, 0])
        distance, yaw = core.goal_errors()
        self.assertAlmostEqual(info['reward_components']['position_progress'], 5 * (old_distance - distance))
        self.assertAlmostEqual(info['reward_components']['orientation_progress'], np.cos(yaw) - np.cos(old_yaw))
        self.assertAlmostEqual(reward, sum(info['reward_components'].values()))
        class FuturePotential(Task1Core):
            def position_potential(self, pose):
                return 2 * super().position_potential(pose)
        future = FuturePotential(self.config, self.scene)
        future.reset(seed=0)
        future_info = future.step([1, 0])[-1]
        self.assertAlmostEqual(future_info['reward_components']['position_progress'],
                               2 * info['reward_components']['position_progress'])

    def test_static_plot_contains_table_and_trajectory(self):
        from reserch_test.rl.plotting import plot_trajectories
        core = Task1Core(self.config, self.scene)
        core.reset(seed=0)
        core.step([1, 0])
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'paths.png'
            figure = plot_trajectories(self.scene, [core.trajectory()], baseline=self.reference, output=output)
            self.assertGreater(output.stat().st_size, 0)
            labels = figure.axes[0].get_legend_handles_labels()[1]
            self.assertIn('Table', labels)
            self.assertIn('Geometric reference', labels)
            self.assertIn('Episode 1: running', labels)


if __name__ == '__main__':
    unittest.main()
