"""Bounded tests and untrained PPO construction only; never run PPO.learn()."""
from dataclasses import replace
import contextlib
import io
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np

from reserch_test.manipulator_environment import Box2D, Scene, Table, table_collisions
from reserch_test.mobile_manipulator_2d import MobileManipulator2D, HOME_SLIDE
from reserch_test.rl.configs import DEFAULT_TRAINING_CONFIG, PPOConfig, load_config, save_config
from reserch_test.rl.distance_field import GridDistanceField, build_distance_field, plot_distance_field
from reserch_test.rl.lidar_observation import LidarScan, PlanarLidar, RAY_ANGLES
from reserch_test.rl.pointcloud_projection import PointCloudFrame, PointCloudProjector
from reserch_test.rl.state_observation import PlanarState, ObservationUnavailable, assemble_observation, state_features
from reserch_test.rl.task_d_core import create_task_core
from reserch_test.rl.policy_tools import validate_policy_observation
from reserch_test.trajectory_tools import Trajectory


CONFIG, PPO_CONFIG, DATA = load_config(DEFAULT_TRAINING_CONFIG)
SCENE = Scene.from_dict(DATA['scene'])


class SensorTests(unittest.TestCase):
    def test_ray_intersection_and_canonical_order(self):
        obstacles = [Box2D((2., 0., 0.), (1., 1.)), Box2D((0., 3., 0.), (1., 1.))]
        scan = PlanarLidar().scan((0., 0., 0.), obstacles, 0.)
        self.assertAlmostEqual(scan.ranges[0], 1.5)
        self.assertAlmostEqual(scan.ranges[9], 2.5)
        self.assertEqual(scan.ranges[18], 5.)
        self.assertEqual(scan.ranges[27], 5.)
        np.testing.assert_allclose(RAY_ANGLES[[0, 9, 18, 27]], [0, np.pi / 2, np.pi, 3 * np.pi / 2])
        inside = PlanarLidar().scan((2, 0, .3), obstacles, 0)
        np.testing.assert_array_equal(inside.ranges, np.zeros(36))

    def test_rotated_body_and_obstacle_frames(self):
        scan = PlanarLidar().scan((0., 0., np.pi / 2), [Box2D((0., 2., np.pi / 2), (1., 2.))], 1.)
        self.assertAlmostEqual(scan.ranges[0], 1.5)
        state = PlanarState((1., 2., np.pi / 2), .2, -.1, (.4, -.2), 1.)
        features = state_features(state, (1., 3., np.pi / 2))
        np.testing.assert_allclose(features[:4], [1, 0, 0, 1], atol=1e-6)
        self.assertEqual(assemble_observation(state, (1, 3, 0), scan, 1.).shape, (44,))

    def test_missing_stale_tf_and_coverage_fail_safe(self):
        mask = Box2D((0, 0, 0), (.4, .4)).polygon()
        projector = PointCloudProjector([mask])
        frame = PointCloudFrame(np.array([[1., 0., .5]]), 1., 'lidar')
        identity = lambda source, target, stamp: np.eye(4)
        self.assertFalse(projector.project(None, 1., identity).scan.valid)
        self.assertFalse(projector.project(frame, 2., identity).scan.valid)
        failed_tf = Mock(side_effect=RuntimeError('no timestamped TF'))
        self.assertEqual(projector.project(frame, 1., failed_tf).scan.health, 'transform_failed')
        self.assertEqual(projector.project(frame, 1., identity).scan.health, 'insufficient_coverage')
        self.assertFalse(projector.project(frame, 1., identity, np.full(36, np.nan)).scan.valid)
        empty = PointCloudFrame(np.empty((0, 3)), 1., 'lidar')
        self.assertEqual(projector.project(empty, 1., identity, np.ones(36)).scan.health, 'empty_cloud')
        state = PlanarState((0, 0, 0), 0, 0, (0, 0), 1.)
        with self.assertRaises(ObservationUnavailable) as error:
            assemble_observation(state, (2, 0, 0), projector.project(frame, 1., identity).scan, 1.)
        self.assertEqual(error.exception.safe_target_velocity, (0, 0))
        with self.assertRaises(ObservationUnavailable):
            assemble_observation(state, (2, 0, 0), LidarScan(np.ones(36), .5), 1.)
        with self.assertRaises(ObservationUnavailable):
            assemble_observation(state, (2, 0, 0), LidarScan(np.ones(36), .9), 1.)
        with self.assertRaises(ObservationUnavailable):
            state_features(replace(state, frame_id='odom'), (2, 0, 0))

    def test_timestamped_transform_floor_self_mask_and_map_raycast(self):
        projector = PointCloudProjector([Box2D((0, 0, 0), (.4, .4)).polygon()])
        points = np.array([[0., 0., .5], [-1., 0., .5], [2., 0., 0.]])
        frame = PointCloudFrame(points, 1., 'lidar')
        transform = np.eye(4)
        transform[0, 3] = 1.
        callback = Mock(return_value=transform)
        result = projector.project(frame, 1.01, callback, np.ones(36, dtype=bool))
        callback.assert_called_once_with('lidar', 'base_link', 1.)
        self.assertTrue(result.scan.valid)
        np.testing.assert_allclose(result.filtered_points, [[1, 0, .5]])
        self.assertAlmostEqual(result.scan.ranges[0], 1., delta=.05)
        self.assertEqual(result.scan.ranges[18], 5.)
        rotated = np.eye(4)
        rotated[:2, :2] = [[0, -1], [1, 0]]
        result = projector.project(PointCloudFrame(np.array([[0., -1., .5]]), 1., 'lidar'),
                                   1., lambda *args: rotated, np.ones(36, dtype=bool))
        np.testing.assert_allclose(result.filtered_points, [[1., 0., .5]])


class DistanceFieldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.field = build_distance_field(CONFIG, SCENE, CONFIG.start_pose)

    def test_geometry_inflation_and_goal_distance(self):
        robot = MobileManipulator2D()
        robot.set_state((0, 0, 0), {'Left_Slide_Unit': HOME_SLIDE, 'Right_Slide_Unit': HOME_SLIDE})
        vertices = np.vstack(list(robot.collision_footprints().values()))
        self.assertGreaterEqual(self.field.robot_radius + 1e-12, np.linalg.norm(vertices, axis=1).max())
        self.assertAlmostEqual(self.field.distance(SCENE.goal.pose), 0.)
        self.assertGreater(self.field.distance(CONFIG.start_pose), 3.1)

    def test_route_avoids_occupied_cells_and_actual_robot_collision(self):
        path = self.field.reference_path(CONFIG.start_pose)
        self.assertGreater(np.abs(path[:, 1]).max(), .9)
        for start, end in zip(path[:-1], path[1:]):
            for point in np.linspace(start, end, 5):
                self.assertFalse(self.field.occupied[self.field.cell(point)])
        robot = MobileManipulator2D()
        for point in path[::max(1, len(path) // 8)]:
            for yaw in (0., np.pi / 2):
                robot.set_state((*point, yaw), {'Left_Slide_Unit': HOME_SLIDE, 'Right_Slide_Unit': HOME_SLIDE})
                self.assertFalse(table_collisions(robot, SCENE))

    def test_finite_consistent_invalid_values_and_descent(self):
        invalid = [SCENE.table.pose, (1000, 1000, 0)]
        distances = [self.field.distance(point) for point in invalid]
        self.assertTrue(np.isfinite(distances).all())
        self.assertEqual(distances[0], distances[1])
        for point in invalid:
            self.assertFalse(self.field.defined(point))
        start = np.asarray(CONFIG.start_pose)
        moved = start.copy()
        moved[:2] += .01 * self.field.direction(start)
        self.assertLess(self.field.distance(moved), self.field.distance(start))

    def test_diagonal_corner_cutting_forbidden(self):
        field = GridDistanceField(Table((10, 10, 0), (1, 1)), (1.5, 1.5), (0, 2, 0, 2), .1, 1., 0.)
        field.occupied[0, 1] = field.occupied[1, 0] = True
        field.values.fill(np.inf)
        field.parents.fill(-1)
        field._dijkstra()
        self.assertFalse(field.defined((.5, .5)))
        self.assertTrue(np.isfinite(field.distance((.5, .5))))


class TaskDTests(unittest.TestCase):
    def make_core(self, config=CONFIG, scene=SCENE):
        core = create_task_core(config, scene)
        core.reset(seed=1)
        return core

    def test_default_preset_dimensions_ranges_and_no_object_truth(self):
        self.assertEqual(PPO_CONFIG, PPOConfig())
        core = self.make_core()
        observation = core.observation()
        self.assertEqual(observation.shape, (44,))
        self.assertEqual(observation.dtype, np.float32)
        self.assertTrue(np.isfinite(observation).all())
        self.assertTrue(np.all((observation[8:] >= 0) & (observation[8:] <= 5)))
        np.testing.assert_array_equal(observation[6:8], [0, 0])
        altered = replace(SCENE, object=replace(SCENE.object, pose=(100., 100., 0.)))
        np.testing.assert_array_equal(self.make_core(scene=altered).observation(), observation)

    def test_forward_only_acceleration_and_progress_formula(self):
        core = self.make_core()
        old = core.distance_field.distance(core.robot.base_pose)
        _, _, _, _, info = core.step([1, 1])
        new = core.distance_field.distance(core.robot.base_pose)
        self.assertAlmostEqual(info['reward_components']['position_progress'], 5 * (old - new))
        np.testing.assert_allclose(info['actual_velocity'], [.08, .2])
        for _ in range(3):
            info = core.step([-1, 0])[-1]
            self.assertGreaterEqual(info['actual_velocity'][0], 0.)
        self.assertAlmostEqual(info['actual_velocity'][0], 0.)

    def test_goal_and_timeout_keep_original_terminal_semantics(self):
        scene = replace(SCENE, goal=Box2D((-1.35, 0., 0.), (.2, .2)))
        core = self.make_core(scene=scene)
        _, reward, terminated, truncated, info = core.step([-1, 0])
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertTrue(info['is_success'])
        self.assertAlmostEqual(reward, 19.99)
        core = self.make_core(config=replace(CONFIG, max_episode_seconds=.1))
        self.assertEqual(core.step([-1, 0])[2:4], (False, True))

    def test_collision_and_undefined_reward_are_finite(self):
        core = self.make_core(config=replace(CONFIG, max_episode_seconds=4.))
        for _ in range(30):  # At most 3 s of a deterministic straight command, no learner.
            observation, reward, terminated, truncated, info = core.step([1, 0])
            self.assertTrue(np.isfinite(observation).all())
            self.assertTrue(np.isfinite(reward))
            if terminated or truncated:
                break
        self.assertTrue(info['collision'])
        self.assertEqual(info['reward_components']['collision'], -20.)

    def test_fixed_reset_reuses_field_and_csv_diagnostics(self):
        core = self.make_core()
        field = core.distance_field
        core.reset(seed=2)
        self.assertIs(field, core.distance_field)
        for action in ([0, .2], [-1, 0]):
            core.step(action)
        trajectory = core.trajectory()
        self.assertLess(trajectory.validate_kinematics(), 1e-12)
        data = trajectory.metadata['diagnostics']
        self.assertEqual(len(data['t']), len(trajectory.samples))
        self.assertEqual(len(data['lidar_ranges_m'][0]), 36)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'task_d.csv'
            trajectory.save(path)
            loaded = Trajectory.load(path)
            self.assertEqual(loaded.metadata['observation_mode'], 'lidar44')
            self.assertEqual(loaded.metadata['diagnostics']['t'], data['t'])

    def test_sensor_and_distance_diagnostic_plot_smoke(self):
        from reserch_test.rl.plotting import plot_diagnostics, plot_trajectories
        core = self.make_core()
        core.step([0, .2])
        core.step([-1, 0])
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            plot_trajectories(SCENE, [core.trajectory()], output=directory / 'rays.png')
            plot_diagnostics(core.trajectory(), directory / 'series.png')
            plot_distance_field(core.distance_field, CONFIG.start_pose, directory / 'field.png')
            self.assertTrue(all((directory / name).stat().st_size > 0 for name in ('rays.png', 'series.png', 'field.png')))

    def test_observation_model_compatibility_guard(self):
        policy = SimpleNamespace(observation_space=SimpleNamespace(shape=(12,)))
        with self.assertRaisesRegex(ValueError, 'incompatible'):
            validate_policy_observation(policy, 44)
        validate_policy_observation(policy, 12)

    def test_gym_checker_and_untrained_ppo_save_predict(self):
        import torch
        from stable_baselines3 import PPO
        from stable_baselines3.common.env_checker import check_env
        from reserch_test.rl.base_trajectory_env import BaseTrajectoryEnv
        env = BaseTrajectoryEnv(CONFIG, SCENE)
        old_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            check_env(env, warn=True)
            observation, _ = env.reset(seed=1)
            self.assertTrue(env.observation_space.contains(observation))
            model = PPO('MlpPolicy', env, n_steps=8, batch_size=4, n_epochs=1, device='cpu',
                        policy_kwargs={'net_arch': [8, 8]}, seed=1, verbose=0)
            action, _ = model.predict(observation, deterministic=True)
            self.assertTrue(env.action_space.contains(action))
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / 'untrained.zip'
                model.save(path)
                restored = PPO.load(path, device='cpu')
                validate_policy_observation(restored, 44)
                with self.assertRaises(ValueError):
                    validate_policy_observation(restored, 12)
                # Actual evaluation CLI plumbing, limited to one 0.2-second rollout.
                import json
                from reserch_test.rl.evaluate_policy import main as evaluate
                directory = Path(directory)
                save_config(directory / 'experiment.json', replace(CONFIG, max_episode_seconds=.2),
                             replace(PPO_CONFIG, n_steps=8, batch_size=4, n_epochs=1, net_arch=(8, 8)),
                             scene=SCENE.to_dict())
                with contextlib.redirect_stdout(io.StringIO()):
                    evaluate(['--model', str(path), '--episodes', '1', '--output', str(directory / 'evaluation.json'),
                              '--plot', str(directory / 'paths.png'),
                              '--distance-field-plot', str(directory / 'distance.png'),
                              '--diagnostics-plot', str(directory / 'diagnostics.png'),
                              '--terminal-plot', str(directory / 'terminal.png'),
                              '--terminal-csv-dir', str(directory / 'terminal_csv')])
                report = json.loads((directory / 'evaluation.json').read_text(encoding='utf-8'))
                self.assertEqual(len(report['time_series'][0]['t']), 3)
                self.assertEqual(report['summary']['episodes'], 1)
                self.assertEqual(len(report['terminal_time_series'][0]['t']), 3)
                self.assertTrue((directory / 'terminal_csv/episode_000.csv').is_file())
        finally:
            env.close()
            torch.set_num_threads(old_threads)


if __name__ == '__main__':
    unittest.main()
