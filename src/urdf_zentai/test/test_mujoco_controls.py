"""Check the GUI's control path using real MuJoCo physics, without a display."""
import importlib.util
import math
from pathlib import Path
import unittest

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('view_mujoco', ROOT / 'scripts/view_mujoco.py')
view = importlib.util.module_from_spec(spec)
spec.loader.exec_module(view)


class Controls(unittest.TestCase):
    def setUp(self):
        self.model = mujoco.MjModel.from_xml_path(str(ROOT / 'mujoco/zentai3.xml'))
        self.data = mujoco.MjData(self.model)
        self.controls = view.JointControls(self.model, self.data)

    def test_units_and_independent_sliders(self):
        sliders = list(self.controls.sliders())
        self.assertEqual(len(sliders), 10)
        names = [s[1] for s in sliders]
        self.assertEqual(len(set(names)), 10)
        for name in ('Finger_1', 'Finger_2', 'Elbow_Bend', 'Elbow_Twist'):
            self.assertNotIn(name, names)
        for aid, name, unit, factor, lower, upper in sliders:
            self.controls.set_target(aid, upper + 100, factor)
            self.assertAlmostEqual(self.controls.targets[aid], self.model.actuator_ctrlrange[aid, 1])
            self.controls.set_target(aid, lower - 100, factor)
            self.assertAlmostEqual(self.controls.targets[aid], self.model.actuator_ctrlrange[aid, 0])
            if name == 'Elbow_Motor_1':
                self.controls.set_target(aid, 90, factor)
                self.assertAlmostEqual(self.controls.targets[aid], math.pi / 2)
            if name == 'Right_Slide_Unit':
                self.assertEqual(unit, 'm')
                self.controls.set_target(aid, .18, factor)
                self.assertAlmostEqual(self.controls.targets[aid], .18)

    def test_slider_commands_drive_differential_and_fingers_then_reset(self):
        sliders = {name: (aid, factor) for aid, name, _, factor, _, _ in self.controls.sliders()}
        for name, degrees in [('Elbow_Motor_1', 20), ('Elbow_Motor_2', -10), ('Gripper_Robate', 35)]:
            aid, factor = sliders[name]
            self.controls.set_target(aid, degrees, factor)
        self.controls.advance(6000)
        self.assertGreater(self.controls.joint_value('Elbow_Bend'), .03)
        self.assertGreater(self.controls.joint_value('Elbow_Twist'), .2)
        self.assertGreater(self.controls.joint_value('Finger_1'), .02)
        self.assertAlmostEqual(self.controls.joint_value('Finger_1'),
                               self.controls.joint_value('Finger_2'), delta=1e-6)
        self.assertFalse(self.data.warning.number.any())
        self.controls.reset()
        np.testing.assert_allclose(self.data.qpos, self.model.key_qpos[0], atol=1e-12)
        np.testing.assert_array_equal(self.data.qvel, 0)
        np.testing.assert_allclose(self.controls.targets, self.model.key_ctrl[0])
        np.testing.assert_allclose(self.data.ctrl, self.model.key_ctrl[0])

    def test_fixed_home_matches_urdf_zero_reference(self):
        for name in ('Right_Slide_Unit', 'Left_Slide_Unit'):
            self.assertEqual(self.controls.joint_value(name), 0.0)
            np.testing.assert_allclose(self.model.joint(name).range, [0.0, .252])
        np.testing.assert_allclose(self.model.body('base_link').pos, [0, 0, 0])
        np.testing.assert_allclose(self.model.geom('floor').pos, [0, 0, -.25])
        for side in ('Right', 'Left'):
            wheel = self.model.body(side + '_Wheel_Link').id
            # CAD zero pose: tire axle height is 234.698 mm, not 100 mm.
            self.assertAlmostEqual(self.data.xpos[wheel, 2], .2346982, delta=2e-6)

    def test_fixed_base_slides_extend_fully_and_retract(self):
        names = ('Right_Slide_Unit', 'Left_Slide_Unit')
        for target in (.12, .252, 0.):
            for name in names:
                self.controls.set_target(self.model.actuator(name).id, target, 1.)
            self.controls.advance(6000)
            for name in names:
                self.assertAlmostEqual(self.controls.joint_value(name), target, delta=.003)
            self.assertFalse(self.data.warning.number.any())
            self.assertEqual(self.data.ncon, 0)

    def test_floating_slides_raise_chassis_while_touching_floor(self):
        model = mujoco.MjModel.from_xml_path(str(ROOT / 'mujoco/zentai3_floating.xml'))
        data = mujoco.MjData(model)
        controls = view.JointControls(model, data)
        for name in ('Right_Slide_Unit', 'Left_Slide_Unit'):
            controls.set_target(model.actuator(name).id, .2, 1.)
        controls.advance(6000)
        for name in ('Right_Slide_Unit', 'Left_Slide_Unit'):
            self.assertAlmostEqual(controls.joint_value(name), .2, delta=.003)
        self.assertGreater(data.xpos[model.body('base_link').id, 2], .025)
        self.assertGreater(data.ncon, 0)
        self.assertFalse(data.warning.number.any())


if __name__ == '__main__':
    unittest.main()
