"""Check assembly-space STL placement and joint motion (numpy/scipy)."""
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]


def origin(element):
    matrix = np.eye(4)
    if element is not None:
        matrix[:3, :3] = Rotation.from_euler(
            'xyz', [float(v) for v in element.get('rpy', '0 0 0').split()]
        ).as_matrix()
        matrix[:3, 3] = [float(v) for v in element.get('xyz', '0 0 0').split()]
    return matrix


class MeshFrames(unittest.TestCase):
    def test_assembly_pose_and_slide_motion(self):
        robot = ET.parse(ROOT / 'urdf/zentai3.urdf').getroot()
        world = {'base_link': np.eye(4)}
        joints = robot.findall('joint')
        while joints:
            progress = False
            for joint in joints[:]:
                parent = joint.find('parent').get('link')
                if parent not in world:
                    continue
                world[joint.find('child').get('link')] = (
                    world[parent] @ origin(joint.find('origin')))
                joints.remove(joint)
                progress = True
            self.assertTrue(progress, 'Joint tree is disconnected')
        links = {link.get('name'): link for link in robot.findall('link')}
        self.assertEqual(set(world), set(links))
        names = [joint.get('name') for joint in robot.findall('joint')]
        self.assertEqual(len(names), len(set(names)))
        children = [joint.find('child').get('link') for joint in robot.findall('joint')]
        self.assertCountEqual(children, set(links) - {'base_link'})
        for link in links.values():
            for tag in ('visual', 'collision'):
                geometry = link.find(tag)
                uri = geometry.find('geometry/mesh').get('filename')
                self.assertTrue(uri.startswith('package://zentai3/meshes/'))
                self.assertTrue((ROOT / uri.removeprefix('package://zentai3/')).is_file())

        # Independent CAD datums for each export frame, in base_link coordinates.
        expected = {
            'base_link': ([-.2204, .0763, 1.018], np.eye(3)),
            'Arm_Base_Link': ([-.2204, .0763, 1.018], np.eye(3)),
            'Elbow_Bend_Bearings_Link': ([.0986, .0004, 1.214], np.eye(3)),
            'Wrist_Twist_Bearing_Link': ([.1986, .0004, 1.214], np.eye(3)),
            'Finger_1_Link': ([.1000, 0, 0], np.eye(3)),
            'Right_Wheel_Tire_Link': ([0, 0, 0], np.eye(3)),
            'Left_Wheel_Tire_Link': ([0, 0, 0], np.eye(3)),
        }
        # The gripper faces away from the rear caster at shoulder joint zero.
        self.assertGreater(world['Gripper_Base_Link'][0, 3], world['Shoulder_Revolve_Link'][0, 3])
        self.assertLess(world['Caster_Roll_Link'][0, 3], world['Shoulder_Revolve_Link'][0, 3])
        for name, (translation, rotation) in expected.items():
            placement = world[name] @ origin(links[name].find('visual/origin'))
            np.testing.assert_allclose(placement[:3, 3], translation, atol=1e-12)
            np.testing.assert_allclose(placement[:3, :3], rotation, atol=1e-12)
        for name in ('Camera_Link', 'Elbow_Motor_1_Link', 'Elbow_Motor_2_Link'):
            np.testing.assert_allclose(origin(links[name].find('visual/origin')), np.eye(4), atol=1e-12)

        for name in ('Right_Slide_Unit', 'Left_Slide_Unit'):
            joint = robot.find(f"joint[@name='{name}']")
            child = joint.find('child').get('link')
            local_axis = np.array([float(v) for v in joint.find('axis').get('xyz').split()])
            motion = np.eye(4)
            motion[:3, 3] = 0.1 * local_axis
            link = robot.find(f"link[@name='{child}']")
            placement = world[child] @ motion @ origin(link.find('visual/origin'))
            np.testing.assert_allclose(placement[:3, :3], np.eye(3), atol=1e-12)
            np.testing.assert_allclose(placement[:3, 3],
                                       world[child][:3, :3] @ (local_axis * 0.1), atol=1e-12)

    def test_split_parts_follow_the_correct_joint(self):
        robot = ET.parse(ROOT / 'urdf/zentai3.urdf').getroot()
        mounts = {
            'Left_Slide_Unit_Steel_Parts': 'Left_Slide_Unit_Link',
            'Elbow_Motor_2_Before_Belt': 'Shoulder_Bend_Link',
            'Caster_Left': 'Caster_Roll_Link',
            'Caster_Right': 'Caster_Roll_Link',
            'Camera': 'Gripper_Base_Link',
            'IR_Break_Sensor_1': 'Finger_1_Link',
            'IR_Break_Sensor_2': 'Finger_2_Link',
        }
        for name, parent in mounts.items():
            joint = robot.find(f"joint[@name='{name}']")
            self.assertEqual(joint.find('parent').get('link'), parent)
            self.assertEqual(joint.find('child').get('link'), name + '_Link')

        steel = robot.find("joint[@name='Left_Slide_Unit_Steel_Parts']/origin")
        np.testing.assert_allclose(origin(steel), np.eye(4), atol=1e-12)

    def test_finger_geometry_starts_at_its_slider(self):
        robot = ET.parse(ROOT / 'urdf/zentai3.urdf').getroot()
        for finger in ('Finger_1', 'Finger_2'):
            link = robot.find(f"link[@name='{finger}_Link']")
            com = origin(link.find('inertial/origin'))[:3, 3]
            self.assertAlmostEqual(com[0], .0164, delta=.0001)

    def test_wheels_rotate_about_their_geometric_axles(self):
        robot = ET.parse(ROOT / 'urdf/zentai3.urdf').getroot()
        for side in ('Right', 'Left'):
            joint = robot.find(f"joint[@name='{side}_Wheel']")
            geometry = robot.find(f"link[@name='{side}_Wheel_Tire_Link']/visual")
            raw = (ROOT / geometry.find('geometry/mesh').get('filename').removeprefix('package://zentai3/')).read_bytes()
            count = int.from_bytes(raw[80:84], 'little')
            vertices = np.unique(np.ndarray(count, dtype=np.dtype([
                ('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')]),
                buffer=raw, offset=84)['v'].reshape(-1, 3), axis=0)
            frame = origin(geometry.find('origin'))
            vertices = vertices @ frame[:3, :3].T + frame[:3, 3]
            axis = np.fromstring(joint.find('axis').get('xyz'), sep=' ')
            axis /= np.linalg.norm(axis)
            u = np.cross(axis, [0, 0, 1]); u /= np.linalg.norm(u)
            plane = np.stack([u, np.cross(axis, u)], axis=1)
            points = vertices @ plane
            approximate = (points.min(0) + points.max(0)) / 2
            outer = np.linalg.norm(points - approximate, axis=1) > .09999
            self.assertGreater(outer.sum(), 20)
            a = np.column_stack([2 * points[outer], np.ones(outer.sum())])
            fit = np.linalg.lstsq(a, (points[outer] ** 2).sum(1), rcond=None)[0]
            # A 100 mm radius tire must be concentric with the revolute joint.
            self.assertLess(np.linalg.norm(fit[:2]), 5e-6)
            self.assertAlmostEqual(np.sqrt(fit[2] + fit[:2] @ fit[:2]), .1, delta=5e-6)

    def test_reference_meshes_return_to_assembly_height(self):
        # Independent CAD landmarks, checked from actual binary STL vertices.
        robot = ET.parse(ROOT / 'urdf/zentai3.urdf').getroot()
        for name, z_min, z_max in (('base_link', 0.346, 0.3664),
                                    ('Chasis_Link', 0.102, 0.520),
                                    ('Finger_1_Link', 1.114, 1.174),
                                    ('Finger_2_Link', 1.114, 1.174)):
            link = robot.find(f"link[@name='{name}']")
            path = ROOT / link.find('visual/geometry/mesh').get('filename').removeprefix('package://zentai3/')
            raw = path.read_bytes()
            count = int.from_bytes(raw[80:84], 'little')
            self.assertEqual(len(raw), 84 + count * 50)
            vertices = np.ndarray(count, dtype=np.dtype([
                ('normal', '<f4', 3), ('vertices', '<f4', (3, 3)), ('attr', '<u2')]),
                buffer=raw, offset=84)['vertices'].reshape(-1, 3)
            self.assertTrue(np.isfinite(vertices).all())
            shift_z = 0 if name.startswith('Finger_') else 1.018
            np.testing.assert_allclose([vertices[:, 2].min() + shift_z,
                                        vertices[:, 2].max() + shift_z],
                                       [z_min, z_max], atol=2e-6)

    def test_fingers_open_in_opposite_directions(self):
        robot = ET.parse(ROOT / 'urdf/zentai3.urdf').getroot()
        for name, sign in (('Finger_1', 1), ('Finger_2', -1)):
            joint = robot.find(f"joint[@name='{name}']")
            axis = np.array([float(v) for v in joint.find('axis').get('xyz').split()])
            direction = origin(joint.find('origin'))[:3, :3] @ axis
            np.testing.assert_allclose(direction, [0, sign, 0], atol=1e-5)


if __name__ == '__main__':
    unittest.main()
