"""Run with system Python after sourcing ROS 2."""
import importlib.util
import math
from pathlib import Path
import unittest
from types import SimpleNamespace

spec = importlib.util.spec_from_file_location(
    'joint_control_gui', Path(__file__).resolve().parents[1] / 'scripts/joint_control_gui.py')
gui = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gui)


class SliderCrank(unittest.TestCase):
    def test_rod_length_and_offset(self):
        maximum = gui.crank_upper_angle(0.0475)
        previous = -1.0
        for i in range(101):
            theta = maximum * i / 100
            angle = math.radians(107) - theta
            x = gui.crank_position(theta)
            rod_length_squared = ((x - 0.0375 * math.cos(angle)) ** 2
                                  + (0.020 - 0.0375 * math.sin(angle)) ** 2)
            self.assertAlmostEqual(rod_length_squared, 0.030 ** 2, places=14)
            displacement = gui.finger_displacement(theta)
            self.assertGreaterEqual(displacement, previous)
            self.assertLessEqual(displacement, 0.0475 + 1e-12)
            previous = displacement
        self.assertEqual(gui.finger_displacement(0), 0)
        self.assertAlmostEqual(gui.finger_displacement(maximum), 0.0475)

    def test_linked_fingers_and_reset(self):
        maximum = gui.crank_upper_angle(0.0475)
        node = SimpleNamespace(crank_phase=gui.CRANK_PHASE, crank_max=maximum, positions={gui.ROTATE_JOINT: 0.5})
        gui.JointControl.update_fingers(node)
        self.assertAlmostEqual(node.positions['Finger_1'], gui.finger_displacement(0.5))
        self.assertEqual(node.positions['Finger_1'], node.positions['Finger_2'])
        for theta, expected in ((10, 0.0475), (-1, 0), (0, 0)):
            node.positions[gui.ROTATE_JOINT] = theta
            gui.JointControl.update_fingers(node)
            self.assertAlmostEqual(node.positions['Finger_1'], expected)
            self.assertAlmostEqual(node.positions['Finger_2'], expected)

    def test_impossible_geometry(self):
        with self.assertRaises(ValueError):
            gui.crank_position(math.radians(197))


if __name__ == '__main__':
    unittest.main()
