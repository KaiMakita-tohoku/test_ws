#!/usr/bin/env python3
"""Integrate uniform-density STL solids; update only named URDF inertial blocks."""
import argparse
import csv
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import ConvexHull


def csv_settings(path, prefer_mass=False):
    settings = {'links': {}, 'materials': {}, 'inputs': {}, 'skipped': []}
    seen = set()
    with path.open(encoding='utf-8-sig', newline='') as stream:
        for raw in csv.DictReader(stream):
            row = {key.strip(): value.strip() for key, value in raw.items()}
            name = row['link_name']
            if not name or name in seen: raise ValueError(f'Empty or duplicate link: {name}')
            seen.add(name)
            mass = float(row['mass_kg']) if row['mass_kg'] else None
            density = float(row['density_kg_m3']) if row['density_kg_m3'] else None
            if any(not np.isfinite(v) or v <= 0 for v in (mass, density) if v is not None):
                raise ValueError(f'Expected positive finite mass/density: {name}')
            if mass is not None and density is not None and not prefer_mass:
                raise ValueError(f'Both mass and density specified: {name}')
            if mass is None and density is None:
                settings['skipped'].append(name)
                continue
            settings['links'][name] = name
            settings['materials'][name] = {'density_kg_m3': density if mass is None else 1.0}
            settings['inputs'][name] = {'material': row['material'], 'mass_kg': mass,
                                       'density_kg_m3': density}
    return settings


def read_stl(path):
    raw = path.read_bytes()
    count = int.from_bytes(raw[80:84], 'little')
    if len(raw) != 84+50*count:
        raise ValueError(f'Expected binary STL: {path}')
    dtype = np.dtype([('normal','<f4',3),('vertices','<f4',(3,3)),('attribute','<u2')])
    triangles = np.frombuffer(raw, dtype=dtype, offset=84)['vertices'].astype(np.float64)
    if not np.isfinite(triangles).all(): raise ValueError(f'Nonfinite mesh: {path}')
    return triangles


def mass_properties(triangles, density):
    """Exact signed-tetrahedron integration for an oriented triangle surface.

    Reference shifting reduces cancellation for assembly-coordinate STL exports.
    Return the centroidal inertia in the same coordinate axes as the input.
    """
    triangles = np.asarray(triangles, dtype=np.float64)
    if not np.isfinite(triangles).all() or not np.isfinite(density) or density <= 0:
        raise ValueError('Mesh coordinates and positive density must be finite')
    reference = triangles.mean(axis=(0,1))
    t = triangles-reference
    volumes = np.einsum('ij,ij->i',t[:,0],np.cross(t[:,1],t[:,2]))/6
    if volumes.sum() < 0: volumes = -volumes
    volume = volumes.sum()
    if volume <= 1e-12: raise ValueError('Mesh has no positive enclosed volume')
    sums = t.sum(axis=1)
    center = (volumes[:,None]*sums).sum(axis=0)/(4*volume)
    second = (np.einsum('n,nij,nik->jk',volumes,t,t)+np.einsum('n,ni,nj->ij',volumes,sums,sums))/20
    central = second-volume*np.outer(center,center)
    inertia = density*(np.trace(central)*np.eye(3)-central)
    inertia = (inertia+inertia.T)/2
    eigenvalues = np.linalg.eigvalsh(inertia)
    if eigenvalues[0] <= 0 or eigenvalues[-1] > eigenvalues[:2].sum()*(1+1e-8):
        raise ValueError('Invalid solid inertia; inspect mesh winding/topology')
    area_residual = np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]).sum(axis=0)/2
    scale = max(float(np.ptp(triangles,axis=(0,1)).max()),1e-9)
    relative_translation_error = np.linalg.norm(area_residual)*scale/(3*volume)
    if relative_translation_error > 1e-4:
        raise ValueError('Mesh surface is open or inconsistently oriented; cannot trust volume')
    return float(volume*density),center+reference,inertia,{'volume_m3':float(volume),
        'volume_translation_error_bound_relative':float(relative_translation_error)}


def topology_check(triangles, tolerance=1e-6):
    # CAD STL float32 vertices can differ by sub-micrometer rounding.
    points = np.round(triangles.reshape(-1,3)/tolerance).astype(np.int64)
    _,indices = np.unique(points,axis=0,return_inverse=True)
    faces = indices.reshape(-1,3)
    # Ignore triangles that collapse at the tolerance, without altering integration.
    keep=(faces[:,0]!=faces[:,1]) & (faces[:,1]!=faces[:,2]) & (faces[:,0]!=faces[:,2])
    faces=faces[keep]
    edges=np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]])
    _,counts=np.unique(np.sort(edges,axis=1),axis=0,return_counts=True)
    return {'weld_tolerance_m':tolerance,'boundary_edges':int((counts==1).sum()),
            'nonmanifold_edges':int((counts>2).sum()),'collapsed_triangles':int((~keep).sum())}


def update(urdf, settings, write=False):
    text=urdf.read_bytes().decode('utf-8'); root=ET.fromstring(text)
    newline='\r\n' if '\r\n' in text else '\n'
    report=[]
    for name,material in settings['links'].items():
        link=root.find(f"link[@name='{name}']")
        if link is None: raise ValueError(f'Missing link: {name}')
        mesh=link.find('visual/geometry/mesh')
        triangles=read_stl(urdf.parent.parent/'meshes'/Path(mesh.get('filename')).name)
        triangles*=np.fromstring(mesh.get('scale','1 1 1'),sep=' ')
        topology=topology_check(triangles)
        approximation = None
        if name in settings.get('convex_hull_links', ()):
            points = np.unique(triangles.reshape(-1, 3), axis=0)
            hull = ConvexHull(points)
            faces = hull.simplices.copy()
            normals = np.cross(points[faces[:,1]]-points[faces[:,0]],
                               points[faces[:,2]]-points[faces[:,0]])
            reverse = np.einsum('ij,ij->i', normals, hull.equations[:,:3]) < 0
            faces[reverse] = faces[reverse][:, [0,2,1]]
            triangles = points[faces]
            approximation = 'uniform solid convex hull with specified mass'
            if settings.get('inputs', {}).get(name, {}).get('mass_kg') is None:
                raise ValueError(f'Convex hull approximation requires specified mass: {name}')
        elif topology['boundary_edges']:
            raise ValueError(f'Open STL at 1 um tolerance: {name}')
        origin=link.find('visual/origin')
        rotation=Rotation.from_euler('xyz',np.fromstring(origin.get('rpy','0 0 0'),sep=' ')).as_matrix()
        triangles=triangles@rotation.T+np.fromstring(origin.get('xyz','0 0 0'),sep=' ')
        density=settings['materials'][material]['density_kg_m3']
        mass,center,inertia,checks=mass_properties(triangles,density)
        inputs = settings.get('inputs', {}).get(name, {})
        if inputs.get('mass_kg') is not None:
            factor = inputs['mass_kg'] / mass
            inertia *= factor
            density *= factor
            mass = inputs['mass_kg']
        inertial=link.find('inertial')
        previous_mass=float(inertial.find('mass').get('value'))
        inertial.find('origin').attrib.update(xyz=' '.join(f'{v:.15g}' for v in center),rpy='0 0 0')
        inertial.find('mass').set('value',f'{mass:.15g}')
        inertial.find('inertia').attrib.update({key:f'{inertia[i,j]:.15g}' for key,i,j in
            (('ixx',0,0),('ixy',0,1),('ixz',0,2),('iyy',1,1),('iyz',1,2),('izz',2,2))})
        ET.indent(inertial,space='  ',level=2)
        replacement=ET.tostring(inertial,encoding='unicode').strip().replace('\n',newline)
        pattern=r'(<link\b[^>]*\bname="'+re.escape(name)+r'"[^>]*>)(.*?)(</link>)'
        def replace(match):
            body,count=re.subn(r'<inertial>.*?</inertial>',lambda _:replacement,match[2],count=1,flags=re.S)
            if count!=1: raise ValueError(f'Missing inertial: {name}')
            return match[1]+body+match[3]
        text,count=re.subn(pattern,replace,text,count=1,flags=re.S)
        if count!=1: raise ValueError(f'Link block not found: {name}')
        report.append({'link':name,'material':inputs.get('material', material),'density_kg_m3':density,
            'input': inputs,
            'approximation': approximation,
            'previous_mass_kg':previous_mass,'mass_kg':mass,'center_of_mass_m':center.tolist(),
            'inertia_kg_m2':inertia.tolist(),**checks,'topology':topology})
    if write: urdf.write_bytes(text.encode('utf-8'))
    return report


def main():
    package=Path(__file__).resolve().parents[1]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--urdf',type=Path,default=package/'urdf/zentai3.urdf')
    parser.add_argument('--materials',type=Path,default=package/'config/link_materials.json')
    parser.add_argument('--csv',type=Path,help='Per-link mass or density CSV; replaces --materials')
    parser.add_argument('--prefer-mass',action='store_true',help='Use mass when both CSV fields are filled')
    parser.add_argument('--convex-hull-link',action='append',default=[],
                        help='Explicitly approximate this link by a uniform convex hull (repeatable; requires mass)')
    parser.add_argument('--write',action='store_true',help='Update the URDF; default only reports calculated values')
    parser.add_argument('--report',type=Path)
    args=parser.parse_args()
    settings = csv_settings(args.csv, args.prefer_mass) if args.csv else json.loads(args.materials.read_text())
    settings['convex_hull_links'] = args.convex_hull_link
    if args.csv:
        known = {link.get('name') for link in ET.parse(args.urdf).getroot().findall('link')}
        provided = set(settings['links']) | set(settings['skipped'])
        if known != provided: raise ValueError(f'CSV/URDF links differ: {known ^ provided}')
        if not set(args.convex_hull_link) <= set(settings['links']):
            raise ValueError('Convex hull links must be present in the calculation inputs')
    report=update(args.urdf,settings,args.write)
    output=json.dumps(report,indent=2)+'\n'
    if args.report: args.report.write_text(output)
    print(output,end='')


if __name__=='__main__': main()
