"""Run with system Python after sourcing ROS 2."""
import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace
import unittest

spec = importlib.util.spec_from_file_location(
    'gui', Path(__file__).resolve().parents[1] / 'scripts/joint_control_gui.py')
gui = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gui)


class ElbowDifferential(unittest.TestCase):
    def test_same_direction_bends(self):
        self.assertEqual(gui.elbow_differential(0.8, 0.8), (0.8, 0.0))

    def test_opposite_direction_twists(self):
        self.assertEqual(gui.elbow_differential(0.8, -0.8), (0.0, 0.8))

    def test_mixed_inputs_and_inverse(self):
        for m1, m2 in ((0, 0), (0.9, 0), (-0.3, 1.2), (-math.pi, math.pi)):
            bend, twist = gui.elbow_differential(m1, m2)
            self.assertAlmostEqual(bend + twist, m1)
            self.assertAlmostEqual(bend - twist, m2)

    def test_controls_update_real_joints_and_reset(self):
        node = SimpleNamespace(elbow_bend_limits=(-math.pi / 2, math.pi / 2), positions={'Elbow_Bend': 0.0, 'Elbow_Twist': 0.0,
                                          'Elbow_Motor_1': 0.0, 'Elbow_Motor_2': 0.0})
        gui.JointControl.set_control(node, 'Elbow_Motor_1', 1.0)
        gui.JointControl.update_elbow(node)
        self.assertEqual(node.positions, {'Elbow_Bend': 0.5, 'Elbow_Twist': 0.5,
                                          'Elbow_Motor_1': 1.0, 'Elbow_Motor_2': 0.0})
        for name in gui.ELBOW_MOTORS:
            gui.JointControl.set_control(node, name, 0.0)
        gui.JointControl.update_elbow(node)
        self.assertTrue(all(v == 0.0 for v in node.positions.values()))

    def test_real_urdf_controls_have_one_slider_per_motor(self):
        description = (Path(__file__).resolve().parents[1] / 'urdf/zentai3.urdf').read_text()
        controls = gui.control_joints(gui.movable_joints(description))
        names = [j[0] for j in controls]
        self.assertEqual(len(names), len(set(names)))
        for motor in gui.ELBOW_MOTORS:
            self.assertEqual(names.count(motor), 1)
        for dependent in gui.ELBOW_JOINTS + gui.FINGER_JOINTS + gui.PASSIVE:
            self.assertNotIn(dependent, names)


if __name__ == '__main__':
    unittest.main()
