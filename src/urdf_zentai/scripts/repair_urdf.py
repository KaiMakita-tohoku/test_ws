#!/usr/bin/env python3
"""Repair the zentai3 CAD export without shifting the slide assembly pose."""
import argparse
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

MARKER = 'zentai3 mesh-frame repair'
CAD_20261223 = 'zentai3_20261223'
CAD_20261223_2 = 'zentai3_20261223_2'
CAD_EXPORTS = (CAD_20261223, CAD_20261223_2)
SECOND_EXPORT_WORLD_MESHES = {
    f'{side}_{part}_Link'
    for side in ('Left', 'Right')
    for part in ('Slide_Unit', 'Slide_Unit_Steel_Parts', 'Wheel', 'Wheel_Tire', 'Wheel_Motor', 'Brake')
}
LOCAL_MESHES = {'Elbow_Motor_1_Link', 'Elbow_Motor_2_Link'}
CASTER_JOINTS = ('Caster', 'Caster_Roll', 'Caster_Left', 'Caster_Right')
# Independent export frames, checked against the CAD joint frames and STL landmarks.
ELBOW_MESHES = {'Elbow_Bend_Link', 'Elbow_Bend_Bearings_Link',
                'Elbow_Bend_SUS304Parts_Link', 'Elbow_Twist_Link', 'Elbow_Twist_Bearings_Link'}
WRIST_MESHES = {'Wrist_Twist_Link', 'Lower_Arm_Frame_Link', 'Wrist_Twist_Bearing_Link',
                'Gripper_Base_Link', 'Wrist_Twist_Motor_Link'}
GRIPPER_MESHES = {'Gripper_Rotate_Link', 'Gripper_Motor_Link', 'Gripper_Rail_Link',
                 'Finger_1_Link', 'Finger_2_Link', 'Finger_1_Linear_Guide_Block_Link',
                 'Finger_2_Linear_Guide_Block_Link', 'IR_Break_Sensor_1_Link',
                 'IR_Break_Sensor_2_Link'}


def transform(origin):
    matrix = np.eye(4)
    if origin is not None:
        matrix[:3, :3] = Rotation.from_euler('xyz', np.fromstring(origin.get('rpy', '0 0 0'), sep=' ')).as_matrix()
        matrix[:3, 3] = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
    return matrix


def numbers(values):
    return ' '.join(f'{v:.15g}' for v in values)


def frames(robot):
    result = {'base_link': np.eye(4)}
    pending = list(robot.findall('joint'))
    while pending:
        progress = False
        for joint in pending[:]:
            parent = joint.find('parent').get('link')
            if parent not in result: continue
            result[joint.find('child').get('link')] = result[parent] @ transform(joint.find('origin'))
            pending.remove(joint); progress = True
        if not progress: raise ValueError('URDF joint tree is disconnected')
    return result


def mesh_vertices(path):
    raw = path.read_bytes(); count = int.from_bytes(raw[80:84], 'little')
    if len(raw) != 84 + count * 50: raise ValueError(f'Invalid binary STL: {path}')
    points = np.ndarray(count, dtype=np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)),
                         ('a', '<u2')]), buffer=raw, offset=84)['v'].reshape(-1, 3)
    if not np.isfinite(points).all(): raise ValueError(f'Nonfinite mesh: {path}')
    return np.unique(points, axis=0)


def repair(path, offset):
    text = path.read_text()
    if MARKER in text:
        print('Already repaired; no changes')
        return
    export = ET.fromstring(text).get('name')
    updated_export = export in CAD_EXPORTS
    if updated_export:
        text = text.replace(export, 'zentai3')
        # The source repeats the first pre-belt joint name for both sides.
        text, count = re.subn(
            r'(name=")Elbow_Motor_1_Before_Belt("(?:(?!</joint>).)*?link="Elbow_Motor_2_Before_Belt_Link")',
            r'\1Elbow_Motor_2_Before_Belt\2', text, flags=re.S)
        if count != 1:
            raise ValueError('Expected one duplicate elbow pre-belt joint')
    robot = ET.fromstring(text)
    original_frames = frames(robot)
    if updated_export:
        steel = robot.find("joint[@name='Left_Slide_Unit_Steel_Parts']")
        # Move the fixed link to the left slide, carrying its CAD inertia into
        # the corrected left-side axes.
        right_to_left = np.linalg.inv(original_frames['Left_Slide_Unit_Link']) @ original_frames[
            'Left_Slide_Unit_Steel_Parts_Link']
        inertial = robot.find("link[@name='Left_Slide_Unit_Steel_Parts_Link']/inertial/origin")
        corrected = right_to_left @ transform(inertial)
        inertial.set('xyz', numbers(corrected[:3, 3]))
        inertial.set('rpy', numbers(Rotation.from_matrix(corrected[:3, :3]).as_euler('xyz')))
        steel.find('parent').set('link', 'Left_Slide_Unit_Link')
        steel.find('origin').attrib.update(xyz='0 0 0', rpy='0 0 0')
    # Some bearing links are exported without their STL files. Keep their
    # physical properties and TF frames, but do not publish broken geometry.
    for link in robot.findall('link'):
        for tag in ('visual', 'collision'):
            geometry = link.find(tag)
            if geometry is None: continue
            mesh = geometry.find('geometry/mesh')
            if mesh is None: continue
            file = path.parent.parent / mesh.get('filename').removeprefix('package://zentai3/')
            if not file.is_file():
                print('Missing STL; keeping link without', tag + ':', link.get('name'))
                link.remove(geometry)
                pattern = r'(<link\s+name="' + re.escape(link.get('name')) + r'">)(.*?)(</link>)'
                text = re.sub(pattern, lambda m: m[1] + re.sub(
                    r'\s*<' + tag + r'>.*?</' + tag + r'>', '', m[2], flags=re.S) + m[3], text, flags=re.S)
    world = frames(robot)
    assembly = np.eye(4); assembly[:3, 3] = -np.asarray(offset)
    local_meshes = LOCAL_MESHES | ({'Camera_Link'} if updated_export else set())
    exports = {}
    if updated_export:
        second_export = export == CAD_20261223_2
        arm_y = .0004 if second_export else 0
        gripper_offset = (-.5408, .0008, 0) if second_export else (-.3204, -.0759, 1.018)
        for names, translation in (
            (ELBOW_MESHES, (-.5394, arm_y, 1.214)),
            (WRIST_MESHES, (-.6394, arm_y, 1.214)),
            ({'Elbow_Twist_AlminumParts_Link'}, (-.6364, arm_y, 1.214)),
            (GRIPPER_MESHES, gripper_offset),
        ):
            placement = np.diag([-1., -1., 1., 1.])
            placement[:3, 3] = translation
            exports.update(dict.fromkeys(names, placement))
        if second_export:
            exports.update(dict.fromkeys(SECOND_EXPORT_WORLD_MESHES, np.eye(4)))
    for link in robot.findall('link'):
        if link.get('name') in local_meshes: continue
        for tag in ('visual', 'collision'):
            origin = link.find(tag + '/origin')
            if origin is not None and not np.allclose(transform(origin), np.eye(4), atol=1e-12):
                raise ValueError('Expected a fresh CAD export with zero mesh origins')
    for side in ('Right', 'Left'):
        name = side + '_Wheel'
        joint = robot.find(f"joint[@name='{name}']")
        link = robot.find(f"link[@name='{name}_Link']")
        # The new export separates the 100 mm tire from the wheel hub.
        tire = robot.find(f"link[@name='{name}_Tire_Link']")
        mesh = (tire if tire is not None else link).find('visual/geometry/mesh')
        file = path.parent.parent / mesh.get('filename').removeprefix('package://zentai3/')
        wheel_export = exports.get((tire if tire is not None else link).get('name'), assembly)
        points = mesh_vertices(file) @ wheel_export[:3, :3].T + wheel_export[:3, 3]
        frame = world[name + '_Link']
        axis = frame[:3, :3] @ np.fromstring(joint.find('axis').get('xyz'), sep=' ')
        axis /= np.linalg.norm(axis)
        u = np.cross(axis, [0, 0, 1]); u /= np.linalg.norm(u)
        plane = np.stack([u, np.cross(axis, u)], axis=1)
        projected = (points - frame[:3, 3]) @ plane
        center = (projected.min(0) + projected.max(0)) / 2
        outer = np.linalg.norm(projected - center, axis=1) > .09999
        if outer.sum() < 20: raise ValueError(f'Cannot identify 100 mm tire: {name}')
        design = np.column_stack([2 * projected[outer], np.ones(outer.sum())])
        fit = np.linalg.lstsq(design, (projected[outer] ** 2).sum(1), rcond=None)[0]
        radius = np.sqrt(fit[2] + fit[:2] @ fit[:2])
        if abs(radius - .1) > 5e-6: raise ValueError(f'Unexpected tire radius: {name}')
        correction = plane @ fit[:2]
        parent = joint.find('parent').get('link')
        origin = joint.find('origin')
        origin.set('xyz', numbers(np.fromstring(origin.get('xyz'), sep=' ') + world[parent][:3, :3].T @ correction))
        com = link.find('inertial/origin')
        com.set('xyz', numbers(np.fromstring(com.get('xyz'), sep=' ') - frame[:3, :3].T @ correction))
        if tire is not None:
            com = tire.find('inertial/origin')
            tire_frame = world[name + '_Tire_Link']
            com.set('xyz', numbers(np.fromstring(com.get('xyz'), sep=' ') - tire_frame[:3, :3].T @ correction))
        print(name, 'axle correction (m):', numbers(correction))
    robot.find("joint[@name='Finger_2']/axis").set('xyz', '0 -1 0')
    if updated_export:
        for joint in robot.findall('joint'):
            if joint.get('type') != 'continuous':
                continue
            limits = joint.find('limit')
            if limits is None or 'lower' not in limits.attrib:
                continue
            if float(limits.get('upper')) - float(limits.get('lower')) < 2 * np.pi:
                joint.set('type', 'revolute')
            else:
                del limits.attrib['lower']
                del limits.attrib['upper']
    world = frames(robot)
    if updated_export:
        # Resolve the STL origins in the original CAD pose, then rotate
        # the whole shoulder subtree to the front at the URDF joint zero.
        robot.find("joint[@name='Shoulder_Revolve']/origin").set('rpy', '0 0 0')
    for link in robot.findall('link'):
        name = link.get('name')
        if name not in local_meshes:
            local = np.linalg.inv(world[name]) @ exports.get(name, assembly)
            for tag in ('visual', 'collision'):
                origin = link.find(tag + '/origin')
                if origin is not None:
                    origin.set('xyz', numbers(local[:3, 3]))
                    origin.set('rpy', numbers(Rotation.from_matrix(local[:3, :3]).as_euler('xyz')))
        pattern = r'(<link\s+name="' + re.escape(name) + r'">)(.*?)(</link>)'
        def update_link(match):
            body = match[2]
            for tag in ('inertial', 'visual', 'collision'):
                origin = link.find(tag + '/origin')
                if origin is None: continue
                replacement = f'xyz="{origin.get("xyz")}"\n        rpy="{origin.get("rpy")}"'
                body = re.sub(r'(<'+tag+r'>\s*<origin\s+)xyz="[^"]*"\s+rpy="[^"]*"',
                              lambda m: m[1] + replacement, body)
            return match[1] + body + match[3]
        text = re.sub(pattern, update_link, text, flags=re.S)
    for joint in robot.findall('joint'):
        name = joint.get('name')
        pattern = r'(<joint\s+name="' + re.escape(name) + r'".*?)(</joint>)'
        def update_joint(match):
            body = match[1]
            origin = joint.find('origin')
            body = re.sub(r'(<origin\s+xyz=")[^"]*(")', lambda m: m[1] + origin.get('xyz') + m[2], body)
            body = re.sub(r'(<origin\s+xyz="[^"]*"\s+rpy=")[^"]*(")',
                          lambda m: m[1] + origin.get('rpy') + m[2], body)
            axis = joint.find('axis')
            body = re.sub(r'(<axis\s+xyz=")[^"]*(")', lambda m: m[1] + axis.get('xyz') + m[2], body)
            body = re.sub(r'(type=")[^"]*(")', lambda m: m[1] + joint.get('type') + m[2], body, count=1)
            body = re.sub(r'(<parent\s+link=")[^"]*(")',
                          lambda m: m[1] + joint.find('parent').get('link') + m[2], body)
            limit = joint.find('limit')
            if joint.get('type') == 'continuous' and limit is not None and 'lower' not in limit.attrib:
                body = re.sub(r'(<limit\b[^>]*?)\s+lower="[^"]*"\s+upper="[^"]*"', r'\1', body)
            if name in CASTER_JOINTS:
                body = re.sub(r'\s*<dynamics\b[^>]*/>', '', body)
                body += '  <dynamics damping="0" friction="0" />\n  '
            return body + match[2]
        text = re.sub(pattern, update_joint, text, flags=re.S)
    if updated_export:
        # CAD zero is already 13.11 mm into the original 47.5 mm finger stroke.
        for name in ('Finger_1', 'Finger_2'):
            finger = robot.find(f"joint[@name='{name}']")
            y = float(finger.find('origin').get('xyz').split()[1])
            upper = float(finger.find('limit').get('upper'))
            remaining = upper - (abs(y) - .000025)
            pattern = rf'(<joint\s+name="{name}"(?:(?!</joint>).)*?upper=")[^"]*(")'
            text = re.sub(pattern, lambda m: m[1] + numbers([remaining]) + m[2], text, flags=re.S)
    text = text.replace('<robot', '<!-- ' + MARKER + (' 2026-12-23 export 2' if export == CAD_20261223_2 else
                         ' 2026-12-23' if updated_export else ' v2') +
                        ': assembly offset '+numbers(offset)+
                        '; wheel pivots fit to tire axles; slide geometry preserved. -->\n<robot', 1)
    path.write_bytes(text.replace('\n', '\r\n').encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--urdf', type=Path, default=Path(__file__).resolve().parents[1] / 'urdf/zentai3.urdf')
    parser.add_argument('--mesh-offset', nargs=3, type=float, default=None)
    args = parser.parse_args()
    offset = args.mesh_offset
    if offset is None:
        export = ET.parse(args.urdf).getroot().get('name')
        offset = {
            CAD_20261223: [.2204, -.0759, -1.018],
            CAD_20261223_2: [.2204, -.0763, -1.018],
        }.get(export, [.22046447, -.07572108, -1.018])
    repair(args.urdf, offset)


if __name__ == '__main__':
    main()
