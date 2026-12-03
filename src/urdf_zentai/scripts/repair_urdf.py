#!/usr/bin/env python3
"""Repair the zentai3 CAD export without shifting the slide assembly pose."""
import argparse
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

MARKER = 'zentai3 mesh-frame repair v2'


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
    robot = ET.fromstring(text)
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
    local_motors = {'Elbow_Motor_1_Link', 'Elbow_Motor_2_Link'}
    # All current non-motor meshes use the same shifted assembly frame.
    for link in robot.findall('link'):
        if link.get('name') in local_motors: continue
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
        points = mesh_vertices(file) + assembly[:3, 3]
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
    caster = robot.find("joint[@name='Caster']")
    if caster is not None:
        dynamics = caster.find('dynamics')
        if dynamics is None: dynamics = ET.SubElement(caster, 'dynamics')
        dynamics.set('damping', '0'); dynamics.set('friction', '0')
    world = frames(robot)
    for link in robot.findall('link'):
        name = link.get('name')
        if name not in local_motors:
            local = np.linalg.inv(world[name]) @ assembly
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
            axis = joint.find('axis')
            body = re.sub(r'(<axis\s+xyz=")[^"]*(")', lambda m: m[1] + axis.get('xyz') + m[2], body)
            if name == 'Caster':
                body = re.sub(r'\s*<dynamics\b[^>]*/>', '', body)
                body += '  <dynamics damping="0" friction="0" />\n  '
            return body + match[2]
        text = re.sub(pattern, update_joint, text, flags=re.S)
    text = text.replace('<robot', '<!-- ' + MARKER + ': assembly offset '+numbers(offset)+
                        '; wheel pivots fit to tire axles; slide geometry preserved. -->\n<robot', 1)
    path.write_bytes(text.replace('\n', '\r\n').encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--urdf', type=Path, default=Path(__file__).resolve().parents[1] / 'urdf/zentai3.urdf')
    parser.add_argument('--mesh-offset', nargs=3, type=float, default=[.22046447, -.07572108, -1.018])
    args = parser.parse_args()
    repair(args.urdf, args.mesh_offset)


if __name__ == '__main__':
    main()
