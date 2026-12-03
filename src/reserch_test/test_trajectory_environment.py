"""Small deterministic tests; no long rollout, workspace sweep or training."""
from dataclasses import replace
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from mobile_manipulator_2d import (
    HOME_SLIDE, IK_SEEDS, DifferentialDrive2D, IKConvergenceError, MobileManipulator2D,
)
from manipulator_environment import (
    BaseTrajectoryEnvironment, Box2D, GraspObject, Reachability, ReachResult,
    ReachStatus, Scene, Table, motion_collisions, polygons_overlap, table_collisions,
)
from trajectory_tools import (
    Trajectory, evaluate_trajectory, generate_commands, generate_passage,
)


class EnvironmentTests(unittest.TestCase):
    def test_scene_geometry_and_roundtrip(self):
        box = Box2D((1., 2., np.pi / 2), (2., 1.))
        np.testing.assert_allclose(np.ptp(box.polygon(), axis=0), [1., 2.])
        np.testing.assert_allclose(box.to_local(box.to_world([[.2, .3]])), [[.2, .3]])
        scene = replace(Scene(), table=Table(box.pose, box.size, .8))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'scene.json'
            scene.save(path)
            self.assertEqual(scene, Scene.load(path))

    def test_sat_and_tyre_only_collision(self):
        first = Box2D((0., 0., .3), (1., .5))
        self.assertTrue(polygons_overlap(first.polygon(), first.polygon()))
        self.assertFalse(polygons_overlap(first.polygon(), Box2D((3., 0., 0.), (1., 1.)).polygon()))
        self.assertTrue(polygons_overlap(Box2D((0, 0, 0), (1, 1)).polygon(),
                                         Box2D((1, 0, 0), (1, 1)).polygon()))
        robot = MobileManipulator2D()
        robot.set_state((0, 0, 0), {'Left_Slide_Unit': HOME_SLIDE, 'Right_Slide_Unit': HOME_SLIDE})
        scene = replace(Scene(), table=Table((.04, .324, 0.), (.01, .004)))
        self.assertEqual(table_collisions(robot, scene), ['Left_Wheel_Tire_Link'])

    def test_swept_sampling_and_reject_step(self):
        robot = MobileManipulator2D()
        drive = DifferentialDrive2D(robot)
        drive.reset((-1., 0., 0.))
        scene = replace(Scene(), table=Table((0., 0., 0.), (.01, .1)))
        before = robot.base_pose.copy()
        result = motion_collisions(robot, drive, scene, 2., 0., 1.)
        self.assertTrue(result['collision'])
        self.assertGreater(result['first_hit_offset_s'], 0.)
        np.testing.assert_array_equal(robot.base_pose, before)
        env = BaseTrajectoryEnvironment(scene)
        observation, _ = env.reset((-1., 0., 0.))
        after, info = env.step((2., 0.), dt=1., reject_collision=True)
        self.assertFalse(info['accepted'])
        np.testing.assert_array_equal(observation['base_pose'], after['base_pose'])

    def test_reachability_fk_bound_and_unknown_are_distinct(self):
        reach = Reachability()
        target = reach.robot._arm_pose(np.array(IK_SEEDS[0]))
        self.assertEqual(reach.query(*target).status, ReachStatus.REACHABLE)
        self.assertEqual(reach.query(5, 0, .4, 0).status, ReachStatus.OUTSIDE_BOUND)
        with patch.object(reach.robot, '_solve_hand_ik', side_effect=IKConvergenceError('budget')):
            self.assertEqual(reach.query(*target).status, ReachStatus.IK_FAILED)
        grid = reach.grid([target[0], 5.], [target[1]], target[2], target[3])
        np.testing.assert_array_equal(grid['status'], [[1, 0]])

    def test_commands_csv_and_exact_sampling(self):
        trajectory = generate_commands((0., 0., .4), [(.2, .3, .5), (.1, -.2, -.3)], dt=.1)
        self.assertLess(trajectory.validate_kinematics(), 1e-12)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'reference.csv'
            trajectory.save(path)
            loaded = Trajectory.load(path)
            np.testing.assert_allclose(loaded.samples, trajectory.samples)
        drive = DifferentialDrive2D(MobileManipulator2D())
        drive.reset((0., 0., .4))
        expected = drive.step(.3, .5, .05)[0]
        np.testing.assert_allclose(trajectory.sample(.05)[1:4], expected)
        invalid = trajectory.samples.copy()
        invalid[1, 1] += .1
        with self.assertRaises(ValueError):
            Trajectory(invalid).validate_kinematics()

    def test_both_rule_routes_on_rotated_table(self):
        table = Table((1., 1., .7), (.8, .4))
        goal_xy = table.to_world((1.5, -1.5))
        object_xy = table.to_world((0., 0.))
        scene = Scene(table, GraspObject((*object_xy, .7), (.05, .05)),
                      Box2D((*goal_xy, .7), (.2, .2)))
        for side, sign, approach in (('left', 1, 'left'), ('right', -1, 'right')):
            trajectory = generate_passage(scene, side, speed=1., passage_speed=.8,
                                          turn_rate=1.5, dt=2., approach=approach)
            self.assertLess(trajectory.validate_kinematics(), 1e-10)
            np.testing.assert_allclose(trajectory.samples[-1, 1:3], scene.goal.pose[:2], atol=1e-10)
            self.assertAlmostEqual(np.sin(trajectory.samples[-1, 3] - scene.goal.pose[2]), 0.)
            local = table.to_local(trajectory.samples[:, 1:3])
            crossing = np.argmin(np.abs(local[:, 0]))
            self.assertGreater(sign * local[crossing, 1], table.size[1] / 2)

    def test_evaluation_keeps_unknown_duration_separate(self):
        trajectory = generate_commands((0., 0., 0.), [(.4, 0., 0.)], dt=.2)
        unknown = ReachResult(ReachStatus.IK_FAILED, message='limited budget')
        with patch.object(Reachability, 'object_query', return_value=(unknown, np.zeros(3), 0.)):
            report = evaluate_trajectory(trajectory, Scene(), dt=.2)
        self.assertEqual(report['reachable_dwell_s'], 0.)
        self.assertAlmostEqual(report['ik_unknown_dwell_s'], .4)
        self.assertEqual(report['outside_bound_dwell_s'], 0.)
        self.assertFalse(report['collision'])
        self.assertEqual(report['closest_passage_speed_m_s'], 0.)

    def test_world_grasp_transform_and_verified_dwell(self):
        pose = (.2, -.1, .4)
        robot = MobileManipulator2D()
        robot.set_state(pose, {'Left_Slide_Unit': HOME_SLIDE, 'Right_Slide_Unit': HOME_SLIDE})
        target = robot._arm_pose(np.array(IK_SEEDS[0]))
        mount = robot.transforms['Arm_Base_Link']
        world = mount[:3, :3] @ target[:3] + mount[:3, 3]
        mount_yaw = np.arctan2(mount[1, 0], mount[0, 0])
        scene = replace(Scene(), object=GraspObject((*world[:2], mount_yaw + target[3]),
                                                    (.05, .05), z=world[2]))
        result, local, local_yaw = Reachability().object_query(scene, robot)
        self.assertEqual(result.status, ReachStatus.REACHABLE)
        np.testing.assert_allclose(local, target[:3], atol=1e-12)
        self.assertAlmostEqual(np.sin(local_yaw - target[3]), 0.)
        trajectory = generate_commands(pose, [(.4, 0., 0.)], dt=.2)
        report = evaluate_trajectory(trajectory, scene, dt=.2)
        self.assertAlmostEqual(report['reachable_dwell_s'], .4)
        self.assertEqual(report['ik_unknown_dwell_s'], 0.)

    def test_headless_import_does_not_import_matplotlib(self):
        code = ('import sys; import manipulator_environment, trajectory_tools; '
                'assert "matplotlib" not in sys.modules')
        result = subprocess.run([sys.executable, '-c', code], cwd=Path(__file__).parent,
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()
