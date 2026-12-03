"""Bounded geometry checks; no training or policy evaluation."""
import unittest
import numpy as np
from reserch_test.trajectory_tools import Trajectory
from reserch_test.manipulator_environment import table_collisions
from reserch_test.rl.geometry_diagnostics import GeometryProbe, polygon_distance


class GeometryTests(unittest.TestCase):
    def setUp(self):
        from pathlib import Path
        from reserch_test.rl.configs import load_config
        from reserch_test.rl.task_d_core import create_task_core
        from reserch_test.manipulator_environment import Scene
        config, _, data = load_config(Path(__file__).parent/'rl/experiments/task1_d_alignment.json')
        core = create_task_core(config, Scene.from_dict(data['scene']))
        core.reset(seed=1000)
        core.step([-1., 0.])
        self.trajectory = core.trajectory()
        self.probe = GeometryProbe(self.trajectory)

    def test_distance(self):
        a = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
        self.assertAlmostEqual(polygon_distance(a, a+[2., 0.]), 1.)
        self.assertAlmostEqual(polygon_distance(a, a+[2., 2.]), np.sqrt(2.))
        self.assertEqual(polygon_distance(a, a+[1., 0.]), 0.)
        self.assertEqual(polygon_distance(a, a), 0.)

    def test_consistent_with_existing_geometry(self):
        for yaw in np.linspace(-np.pi, np.pi, 17):
            pose = np.array([1., 0., yaw])
            self.probe.robot.set_state(pose, self.probe.joints)
            for key, polygon in self.probe.robot.collision_footprints().items():
                np.testing.assert_allclose(polygon, self.probe.polygons(pose)[key], atol=1e-12)
            self.assertEqual(self.probe.measure(pose)['collision'],
                             bool(table_collisions(self.probe.robot, self.probe.scene)))

    def test_axle_rotation(self):
        pose = self.trajectory.samples[-1, 1:4]
        rows = self.probe.sweep(pose, 0., 'cw', 'axle', 2.)
        from reserch_test.manipulator_environment import rotation
        centres = [np.array([r['x'], r['y']])+rotation(r['yaw_rad'])@self.probe.drive.axle_offset
                   for r in rows]
        np.testing.assert_allclose(np.array(centres), np.tile(centres[0], (len(rows), 1)), atol=1e-12)
        self.assertLessEqual(max(abs(np.diff([r['yaw_rad'] for r in rows]))), np.deg2rad(2.)+1e-12)


if __name__ == '__main__':
    unittest.main()
