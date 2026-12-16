"""Export the exact runtime chain and referenced CAD collision elements."""
from hashlib import file_digest
import json
from pathlib import Path
import os
import xml.etree.ElementTree as ET

import numpy as np
import torch

from build_model import OUT, RESEARCH, runner
from arm_torch import ArmKinematics


def sha(path):
    with path.open('rb') as f:
        return file_digest(f,'sha256').hexdigest()


def origin(element):
    node=element.find('origin')
    attrs={} if node is None else node.attrib
    return {k:[float(x) for x in attrs.get(k,'0 0 0').split()] for k in ('xyz','rpy')}


def export():
    urdf=RESEARCH.parent/'urdf_zentai'/'urdf'/'zentai3.urdf'
    root=ET.parse(urdf).getroot()
    joints={j.attrib['name']:j for j in root.findall('joint')}
    links={j.attrib['name']:j for j in root.findall('link')}
    _,cfg,r,s,_=runner.load()
    env=runner.env_for('V22-D',cfg,r,s,1,'cpu',False,runner.SPEC)
    try:
        arm=env.references[0].arm
        assert sha(urdf)==arm.model.hash
        children={'Arm_Base_Link'}
        pending={n for n in joints if n!='Arm_Base'}
        changed=True
        while changed:
            changed=False
            for n in list(pending):
                j=joints[n]
                if j.find('parent').attrib['link'] in children:
                    children.add(j.find('child').attrib['link'])
                    pending.remove(n)
                    changed=True
        shapes=[]
        for child in sorted(children):
            for c in links[child].findall('collision'):
                geometry=next(iter(c.find('geometry')))
                row=dict(link=child,origin=origin(c),geometry=geometry.tag,parameters=dict(geometry.attrib))
                if geometry.tag=='mesh':
                    filename=geometry.attrib['filename']
                    package_path=filename.split('/',3)[-1]
                    mesh=urdf.parent.parent/package_path
                    row.update(mesh_path=os.path.relpath(mesh,OUT),sha256=sha(mesh),
                               scale=[float(x) for x in geometry.attrib.get('scale','1 1 1').split()])
                shapes.append(row)
        chain=[]
        idx=0
        for j in arm.model.chain:
            moving=j['type']!='fixed'
            assert j['name'] in joints
            definition=joints[j['name']]
            axis=j['axis']
            chain.append(dict(name=j['name'],type=j['type'],
                parent=definition.find('parent').attrib['link'],child=definition.find('child').attrib['link'],
                q_index=idx if moving else None,origin_matrix=j['origin'].tolist(),
                origin_translation_norm_m=float(np.linalg.norm(j['origin'][:3,3])),
                axis_raw=axis.tolist(),axis_unit=(axis/np.linalg.norm(axis)).tolist() if moving else None))
            idx+=int(moving)
        arm_joints=[]
        for name,j in joints.items():
            child=j.find('child').attrib['link']
            if child in children:
                axis=j.find('axis')
                arm_joints.append(dict(name=name,parent=j.find('parent').attrib['link'],child=child,type=j.attrib['type'],
                    origin=origin(j),axis=None if axis is None else [float(x) for x in axis.attrib['xyz'].split()]))
        data=dict(urdf_path=os.path.relpath(urdf,OUT),urdf_sha256=sha(urdf),runtime_chain=chain,
                  tool_extension_local_x_m=cfg.tool_offset,full_joint_lower_rad=arm.model.lower.tolist(),
                  full_joint_upper_rad=arm.model.upper.tolist(),independent_joint_lower_rad=arm.lower.tolist(),
                  independent_joint_upper_rad=arm.upper.tolist(),
                  height_constraint=dict(height_m=cfg.height,coefficients=arm.kin.coeff.tolist(),
                                         elbow_height_coefficients=arm.kin.elbow_coeff.tolist()),
                  urdf_arm_joints=arm_joints,urdf_arm_collision=shapes,
                  runtime_gripper_aabbs=[dict(link=name,min=lo.tolist(),max=hi.tolist(),opening_axis=a.tolist())
                                         for name,lo,hi,a in arm.model.gripper_boxes],
                  planar_gripper=dict(finger_length_m=cfg.finger_length,thickness_m=cfg.finger_thickness,
                                      nominal_opening_m=cfg.opening))
        file=OUT/'arm_model.json'
        file.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
        rng=np.random.default_rng(42)
        u=rng.uniform(arm.lower,arm.upper,(1024,3))
        expect=[]
        valid=[]
        for row in u:
            try:
                expect.append(arm.kin.full(row))
                valid.append(True)
            except ValueError:
                valid.append(False)
        results={}
        for device in ['cpu']+(['cuda'] if torch.cuda.is_available() else []):
            model=ArmKinematics(file).to(device)
            q,mask=model.constrained_angles(torch.tensor(u,dtype=torch.float64,device=device))
            np.testing.assert_array_equal(mask.cpu().numpy(),valid)
            q=q[mask]
            runtime=env.geometry
            rt_tool,_,rt_origins=runtime.fk(q.cpu())
            transform,tool,frames=model(q)
            fk_ref=np.stack([arm.model.fk(x) for x in expect])
            errors=dict(joint_rad=float(np.max(np.abs(q.cpu().numpy()-expect))),
                        gripper_transform=float(np.max(np.abs(transform.cpu().numpy()-fk_ref))),
                        tool_xyz_m=float((tool.cpu()-rt_tool).abs().max()),
                        origin_xyz_m=float((frames.cpu()[...,:3,3]-rt_origins[...,:-1,:]).abs().max()))
            assert max(errors.values())<1e-12,errors
            results[device]=errors
        (OUT/'arm_validation.json').write_text(json.dumps(dict(samples=len(u),valid=sum(valid),invalid=len(u)-sum(valid),
            urdf_collision_shapes=len(shapes),urdf_and_runtime_hash_match=True,device_max_abs_error=results,
            collision_scope='Mesh file presence and SHA-256 checked. Collision algorithms not compared.'),indent=2)+'\n')
        print(results,len(shapes))
    finally:
        env.close()


if __name__=='__main__':
    export()
