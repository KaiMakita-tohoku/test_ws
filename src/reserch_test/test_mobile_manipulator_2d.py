"""Run: python -m unittest discover -s reserch_test -p 'test_*.py'."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import matplotlib
matplotlib.use('Agg')
import numpy as np

from mobile_manipulator_2d import (MobileManipulator2D, DifferentialDrive2D,
                                   demo_hand_target, demo_state, main,
                                   MobileManipulatorSimulation,
                                   WHEEL_RADIUS, WHEEL_WIDTH, WHEEL_AXIAL_OFFSET)


class HandTargetTests(unittest.TestCase):
    def setUp(self):
        self.robot = MobileManipulator2D()

    def test_single_file_in_empty_directory(self):
        source = Path(__file__).with_name('mobile_manipulator_2d.py')
        with tempfile.TemporaryDirectory() as directory:
            shutil.copyfile(source, Path(directory) / source.name)
            result = subprocess.run([
                sys.executable, '-c',
                "import matplotlib; matplotlib.use('Agg'); "
                "import mobile_manipulator_2d as m; "
                "a=m.main(close_figure=True, hand_target=(.4,.1,.3)); "
                "[a._func(i) for i in (0,110,219)]; "
                "a._fig.savefig('frame.png'); a._draw_was_started=True; "
                "from pathlib import Path; assert Path('frame.png').stat().st_size > 0"
            ], cwd=directory, capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_playback_seek_reverse_and_replay(self):
        animation = main(close_figure=True, with_controls=True)
        controls = animation._fig._controls
        # Initialize the canvas as the GUI would before operating the buttons.
        animation._fig.canvas.draw()
        controls.pause()
        for direction, expected in ((1, [100, 101, 102]), (-1, [100, 99, 98])):
            controls.slider.set_val(100)
            controls.start(direction)
            self.assertEqual([next(animation.frame_seq) for _ in range(3)], expected)
        controls.replay()
        self.assertEqual(next(animation.frame_seq), 0)
        controls.update(219)
        self.assertEqual(controls.slider.val, 219)
        animation.pause()

    def assert_target(self, target):
        actual = self.robot.hand_pose()
        np.testing.assert_allclose(actual[:2], target[:2], atol=1e-5)
        yaw_error = np.arctan2(np.sin(actual[2] - target[2]),
                               np.cos(actual[2] - target[2]))
        self.assertLess(abs(yaw_error), 1e-5)
        self.assertAlmostEqual(self.robot.hand_position()[2], .4, delta=1e-5)

    def test_entire_trajectory(self):
        for frame in range(220):
            t = frame * .04
            base, joints = demo_state(t)
            target = demo_hand_target(t)
            self.robot.set_hand_target(base, target, joints)
            self.assert_target(target)
            v = self.robot.joint_values
            self.assertAlmostEqual(v['Elbow_Bend'],
                                   (v['Elbow_Motor_1'] + v['Elbow_Motor_2']) / 2)

    def test_relative_frame_and_angle_wrap(self):
        target = np.array([.4, .1, .3])
        for base in ((0, 0, 0), (1.2, -.7, 1.3)):
            self.robot.set_hand_target(base, target)
            self.assert_target(target)
            wrapped = target + [0, 0, 2 * np.pi]
            self.robot.set_hand_target(base, wrapped)
            self.assert_target(wrapped)

    def test_failed_target_preserves_state(self):
        self.robot.set_hand_target((0, 0, 0), [.4, .1, .3])
        before = {name: value.copy() for name, value in self.robot.transforms.items()}
        for target in ([10, 10, 0], [float('nan'), 0, 0], [0, 0]):
            with self.assertRaises(ValueError):
                self.robot.set_hand_target((1, 2, 3), target)
            for name, value in before.items():
                np.testing.assert_array_equal(value, self.robot.transforms[name])

    @staticmethod
    def axle_position(drive, pose):
        c, sn = np.cos(pose[2]), np.sin(pose[2])
        return pose[:2] + np.array([[c, -sn], [sn, c]]) @ drive.axle_offset

    def test_differential_drive_no_slip_and_wheel_speed(self):
        drive = DifferentialDrive2D(self.robot)
        dt = 1e-4
        for speed, omega in ((.35, 0), (.2, .1), (-.3, -.2), (0, 1.), (.1, 1e-12)):
            before, wheels = drive.state()
            after, next_wheels = drive.step(speed, omega, dt)
            displacement = self.axle_position(drive, after) - self.axle_position(drive, before)
            heading = (before[2] + after[2]) / 2 + drive.heading_offset
            forward = np.array([np.cos(heading), np.sin(heading)])
            lateral = np.array([-np.sin(heading), np.cos(heading)])
            self.assertAlmostEqual(float(displacement @ lateral), 0., delta=1e-12)
            self.assertAlmostEqual(float(displacement @ forward) / dt, speed, delta=1e-9)
            actual = {k: (next_wheels[k] - wheels[k]) / dt * drive.wheel_radius
                      / drive.wheel_signs[k] for k in wheels}
            self.assertAlmostEqual((actual['Left_Wheel'] + actual['Right_Wheel']) / 2, speed)
            self.assertAlmostEqual((actual['Right_Wheel'] - actual['Left_Wheel']) / drive.track, omega)

    def test_exact_arc_and_step_subdivision(self):
        drive = DifferentialDrive2D(self.robot)
        start, _ = drive.reset((.2, -.4, .3))
        origin = self.axle_position(drive, start)
        heading = start[2] + drive.heading_offset
        # v=omega=1 produces a unit-radius quarter circle.
        end, wheels = drive.step(1., 1., np.pi / 2)
        forward = np.array([np.cos(heading), np.sin(heading)])
        left = np.array([-np.sin(heading), np.cos(heading)])
        np.testing.assert_allclose(self.axle_position(drive, end), origin + forward + left,
                                   atol=1e-12)
        drive.reset(start)
        for _ in range(100):
            split, split_wheels = drive.step(1., 1., np.pi / 200)
        np.testing.assert_allclose(split, end, atol=1e-12)
        for key in wheels:
            self.assertAlmostEqual(wheels[key], split_wheels[key], places=10)

    def test_live_simulation_changing_inputs_and_hand_positions(self):
        sim = MobileManipulatorSimulation()
        sim.reset((0., 0., 0.), (.4, .1, .3))
        elapsed = 0.
        for velocity, target, dt in (
                ((.3, .2), (.42, .08, .2), .02),
                ((-.2, -.3), (.38, -.1, -.2), .07),
                ((0., 0.), (.4, .1, .3), .03)):
            obs = sim.step(velocity, target, dt)
            elapsed += dt
            self.assertAlmostEqual(obs['time'], elapsed)
            np.testing.assert_allclose(obs['base_pose'], sim.drive.base_pose)
            np.testing.assert_allclose(obs['hand_pose'], target, atol=1e-5)
            np.testing.assert_allclose(obs['base_pose'], sim.robot.base_pose)
        # Stationary input keeps the base in place despite further time passing.
        before = obs['base_pose'].copy()
        obs['base_pose'][:] = 999
        later = sim.step((0., 0.), (.4, .1, .3), .2)
        np.testing.assert_allclose(later['base_pose'], before, atol=1e-14)
        for key in ('Left_Wheel', 'Right_Wheel'):
            self.assertAlmostEqual(later['joint_values'][key], sim.drive.wheel_angles[key])

    def test_rejected_step_and_reset_are_atomic(self):
        sim = MobileManipulatorSimulation()
        sim.step((.3, .1), (.4, .1, .3), .02)
        before = sim.observation()
        drive_before = sim.drive.state()
        for velocity, target, dt in (
                ((.2, .1), (10., 10., 0.), .02),
                ((float('nan'), 0.), (.4, .1, .3), .02),
                ((.2, .1), (.4, .1, .3), 0.),
                ((.2, .1), (.4, .1, .3), -.1)):
            with self.assertRaises(ValueError):
                sim.step(velocity, target, dt)
            after = sim.observation()
            self.assertEqual(before['time'], after['time'])
            np.testing.assert_array_equal(before['base_pose'], after['base_pose'])
            np.testing.assert_array_equal(before['hand_pose'], after['hand_pose'])
            self.assertEqual(before['joint_values'], after['joint_values'])
            np.testing.assert_array_equal(drive_before[0], sim.drive.state()[0])
            self.assertEqual(drive_before[1], sim.drive.state()[1])
        with self.assertRaises(ValueError):
            sim.reset((1, 2, 3), (10, 10, 0))
        np.testing.assert_array_equal(sim.observation()['base_pose'], before['base_pose'])
        reset = sim.reset()
        self.assertEqual(reset['time'], 0.)
        self.assertTrue(all(value == 0 for value in sim.drive.wheel_angles.values()))

    def test_tyre_dimensions_centres_and_rolling_invariance(self):
        joints = {'Left_Slide_Unit': .1433428, 'Right_Slide_Unit': .1433428}
        self.robot.set_state((0, 0, 0), joints)
        reference = self.robot.wheel_footprints()
        for side in ('Left', 'Right'):
            polygon = reference[side + '_Wheel_Tire_Link']
            self.assertAlmostEqual(np.linalg.norm(polygon[1] - polygon[0]), 2 * WHEEL_RADIUS)
            self.assertAlmostEqual(np.linalg.norm(polygon[2] - polygon[1]), WHEEL_WIDTH)
            centre_offset = polygon.mean(0) - self.robot.point(side + '_Wheel_Link')[:2]
            self.assertAlmostEqual(np.linalg.norm(centre_offset), WHEEL_AXIAL_OFFSET)
            self.assertGreater(centre_offset[1] if side == 'Left' else -centre_offset[1], 0)
        joints.update(Left_Wheel=13.7, Right_Wheel=-8.2)
        self.robot.set_state((0, 0, 0), joints)
        for name, polygon in self.robot.wheel_footprints().items():
            np.testing.assert_allclose(polygon, reference[name], atol=1e-12)

    def test_collision_footprints_follow_base_and_are_independent(self):
        joints = {'Left_Slide_Unit': .1, 'Right_Slide_Unit': .2}
        self.robot.set_state((0, 0, 0), joints)
        reference = self.robot.collision_footprints()
        yaw = .7
        rotation = np.array([[np.cos(yaw), -np.sin(yaw)],
                             [np.sin(yaw), np.cos(yaw)]])
        self.robot.set_state((1.2, -.6, yaw), joints)
        polygons = self.robot.collision_footprints()
        self.assertEqual(set(polygons), {'Chasis_Link', 'Left_Wheel_Tire_Link',
                                        'Right_Wheel_Tire_Link'})
        for name, polygon in polygons.items():
            np.testing.assert_allclose(polygon, reference[name] @ rotation.T + [1.2, -.6],
                                       atol=1e-12)
        polygons['Left_Wheel_Tire_Link'][:] = 999
        self.assertFalse(np.any(self.robot.collision_footprints()['Left_Wheel_Tire_Link'] == 999))



if __name__ == '__main__':
    unittest.main()
