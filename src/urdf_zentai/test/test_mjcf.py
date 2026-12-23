"""Validate standalone MJCF geometry, exact coupling and forward simulation."""
from pathlib import Path
import math
import unittest
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]


def transform(origin):
    t = np.eye(4)
    if origin is not None:
        t[:3, 3] = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
        t[:3, :3] = Rotation.from_euler('xyz', np.fromstring(origin.get('rpy', '0 0 0'), sep=' ')).as_matrix()
    return t


def displacement(theta):
    def x(theta):
        a = math.radians(85.19447596472962) - theta
        return .0375 * math.cos(a) + math.sqrt(.03**2 - (.02 - .0375 * math.sin(a))**2)
    return x(theta) - x(0)


class MJCF(unittest.TestCase):
    def test_bearing_pair_excluded_without_disabling_floor_contact(self):
        for filename in ('zentai3.xml', 'zentai3_floating.xml'):
            model = mujoco.MjModel.from_xml_path(str(ROOT / 'mujoco' / filename))
            data = mujoco.MjData(model)
            mujoco.mj_resetDataKeyframe(model, data, 0)
            mujoco.mj_forward(model, data)
            bodies = {model.body('Elbow_Twist_Link').id,
                      model.body('Shoulder_Bearings_Link').id}
            for c in data.contact:
                self.assertNotEqual({int(model.geom_bodyid[g]) for g in c.geom}, bodies)
            for name in ('Elbow_Twist_Link_collision', 'Shoulder_Bearings_Link_collision'):
                geom = model.geom(name)
                floor = model.geom('floor')
                self.assertTrue((int(geom.contype[0]) & int(floor.conaffinity[0])) or
                                (int(floor.contype[0]) & int(geom.conaffinity[0])))
                # Move this geometry's body into the floor to verify actual
                # floor contact, using only an in-memory test model.
                body = int(geom.bodyid[0])
                shift = data.geom_xpos[geom.id, 2] - data.geom_xpos[floor.id, 2]
                model.body_pos[body, 2] -= shift
                mujoco.mj_forward(model, data)
                self.assertTrue(any(set(c.geom) == {geom.id, floor.id}
                                    for c in data.contact))
                model.body_pos[body, 2] += shift
                mujoco.mj_forward(model, data)

    def setUp(self):
        self.model = mujoco.MjModel.from_xml_path(str(ROOT / 'mujoco/zentai3.xml'))
        self.data = mujoco.MjData(self.model)

    def test_exact_coupling_over_full_stroke(self):
        m, d = self.model, self.data
        maximum = m.joint('Gripper_Robate').range[1]
        for theta in np.linspace(0, maximum, 101):
            for name, value in [('Elbow_Motor_1', .6), ('Elbow_Motor_2', -.2),
                                ('Elbow_Bend', .2), ('Elbow_Twist', .4),
                                ('Gripper_Robate', theta), ('Finger_1', displacement(theta)),
                                ('Finger_2', displacement(theta))]:
                d.qpos[m.joint(name).qposadr[0]] = value
            mujoco.mj_forward(m, d)
            np.testing.assert_allclose(d.ten_length[:2], [0, 0], atol=1e-12)
            np.testing.assert_allclose(d.ten_length[2:], [.03, .03], atol=1e-12)
            np.testing.assert_allclose(d.efc_pos[:4], np.zeros(4), atol=1e-12)
        self.assertAlmostEqual(displacement(maximum), .034388342813454)
        self.assertEqual(m.nu, 10)
        self.assertEqual(m.neq, 4)

    def test_all_body_and_mesh_placements_match_urdf(self):
        m, d = self.model, self.data
        robot = ET.parse(ROOT / 'urdf/zentai3.urdf').getroot()
        world = {'base_link': np.eye(4)}
        joints = robot.findall('joint')
        while joints:
            progress = False
            for joint in joints[:]:
                parent = joint.find('parent').get('link')
                if parent not in world: continue
                name = joint.get('name')
                frame = transform(joint.find('origin'))
                motion = np.eye(4)
                if joint.get('type') != 'fixed':
                    value = .04
                    d.qpos[m.joint(name).qposadr[0]] = value
                    axis = np.fromstring(joint.find('axis').get('xyz'), sep=' ')
                    axis /= np.linalg.norm(axis)
                    if joint.get('type') == 'prismatic': motion[:3, 3] = axis * value
                    else: motion[:3, :3] = Rotation.from_rotvec(axis * value).as_matrix()
                world[joint.find('child').get('link')] = world[parent] @ frame @ motion
                joints.remove(joint); progress = True
            self.assertTrue(progress)
        mujoco.mj_forward(m, d)
        for link in robot.findall('link'):
            name = link.get('name'); bid = m.body(name).id
            np.testing.assert_allclose(d.xpos[bid], world[name][:3, 3], atol=1e-10)
            np.testing.assert_allclose(d.xmat[bid].reshape(3, 3), world[name][:3, :3], atol=1e-10)
            for kind in ('visual', 'collision'):
                geometry = link.find(kind)
                if geometry is None:
                    continue
                if name == 'Shoulder_Bend_Link' and kind == 'collision':
                    # Collision hulls are split; the visual geometry below
                    # checks the original mesh placement.
                    for part in ('lower', 'fork_left', 'fork_right'):
                        self.assertGreaterEqual(m.geom(name + '_collision_' + part).id, 0)
                    continue
                path = ROOT / geometry.find('geometry/mesh').get('filename').removeprefix('package://zentai3/')
                raw = path.read_bytes(); n = int.from_bytes(raw[80:84], 'little')
                vertices = np.ndarray(n, dtype=np.dtype([('normal', '<f4', 3),
                    ('v', '<f4', (3, 3)), ('attr', '<u2')]), buffer=raw, offset=84)['v'].reshape(-1, 3)
                expected_frame = world[name] @ transform(geometry.find('origin'))
                expected = vertices @ expected_frame[:3, :3].T + expected_frame[:3, 3]
                gid = m.geom(name + '_' + kind).id; mid = m.geom_dataid[gid]
                compiled = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
                actual = compiled @ d.geom_xmat[gid].reshape(3, 3).T + d.geom_xpos[gid]
                np.testing.assert_allclose([actual.min(0), actual.max(0)],
                                           [expected.min(0), expected.max(0)], atol=2e-6)

    def test_slide_channels_do_not_create_convex_hull_contacts(self):
        m, d = self.model, self.data
        for stroke in (0, .05, .1, .1433428, .252):
            for name in ('Left_Slide_Unit', 'Right_Slide_Unit'):
                d.qpos[m.joint(name).qposadr[0]] = stroke
            mujoco.mj_forward(m, d)
            self.assertEqual(d.ncon, 0)

    def test_dynamic_coupling_and_floating_model(self):
        m, d = self.model, self.data
        mujoco.mj_resetDataKeyframe(m, d, 0)
        for _ in range(6000):
            for name, target in [('Elbow_Motor_1', .3), ('Elbow_Motor_2', -.1), ('Gripper_Robate', .6)]:
                d.ctrl[m.actuator(name).id] = target * min(d.time, 1.)
            mujoco.mj_step(m, d)
        mujoco.mj_forward(m, d)
        self.assertTrue(np.isfinite(d.qpos).all())
        self.assertFalse(d.warning.number.any())
        np.testing.assert_allclose(d.efc_pos[:2], [0, 0], atol=5e-6)
        np.testing.assert_allclose(d.ten_length[2:], [.03, .03], atol=1e-7)
        theta = d.qpos[m.joint('Gripper_Robate').qposadr[0]]
        for name in ('Finger_1', 'Finger_2'):
            self.assertAlmostEqual(d.qpos[m.joint(name).qposadr[0]], displacement(theta), delta=1e-6)
        floating = mujoco.MjModel.from_xml_path(str(ROOT / 'mujoco/zentai3_floating.xml'))
        state = mujoco.MjData(floating)
        mujoco.mj_resetDataKeyframe(floating, state, 0)
        for _ in range(4000): mujoco.mj_step(floating, state)
        self.assertTrue(np.isfinite(state.qpos).all())
        self.assertFalse(state.warning.number.any())
        self.assertEqual(floating.nq, m.nq + 7)

    def test_caster_support_has_frictionless_contact_but_drive_wheels_keep_grip(self):
        model = mujoco.MjModel.from_xml_path(str(ROOT / 'mujoco/zentai3_floating.xml'))
        data = mujoco.MjData(model)
        floor = model.geom('floor').id
        self.assertGreater(model.geom_friction[model.geom('Chasis_Link_collision').id, 0], 0)
        for name in ('Caster_Roll', 'Caster_Left', 'Caster_Right'):
            joint_id = model.joint(name).id
            dof = model.jnt_dofadr[joint_id]
            self.assertEqual(model.dof_damping[dof], 0)
            self.assertEqual(model.dof_frictionloss[dof], 0)
            self.assertEqual(model.dof_armature[dof], 0)
            self.assertNotIn(joint_id, model.actuator_trnid[:, 0])
        data.qpos[2] = -.01
        mujoco.mj_forward(model, data)
        for name in ('Caster_Left_Link_collision', 'Caster_Right_Link_collision'):
            caster = model.geom(name).id
            np.testing.assert_array_equal(model.geom_friction[caster], [0, 0, 0])
            contacts = [c for c in data.contact if set(c.geom) == {caster, floor}]
            self.assertTrue(contacts)
            self.assertTrue(all(c.dim == 1 for c in contacts))
        # At normal wheel support height, drive wheel contacts remain frictional.
        mujoco.mj_resetDataKeyframe(model, data, 0)
        data.qpos[2] = -.01
        mujoco.mj_forward(model, data)
        # The updated CAD separates the tread from the wheel hub. Only the
        # tire reaches the floor; checking the hub gave a false regression.
        for name in ('Right_Wheel_Tire_Link_collision', 'Left_Wheel_Tire_Link_collision'):
            wheel = model.geom(name).id
            self.assertGreater(model.geom_friction[wheel, 0], 0)
            floor = model.geom('floor').id
            contacts = [c for c in data.contact if set(c.geom) == {wheel, floor}]
            self.assertTrue(contacts)
            self.assertTrue(all(c.dim == 3 and c.friction[0] > 0 for c in contacts))


if __name__ == '__main__':
    unittest.main()
