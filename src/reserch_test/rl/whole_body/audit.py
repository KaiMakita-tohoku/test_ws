"""Bounded static geometric feasibility/source audit, not a trained grasp test."""
import argparse,json
from pathlib import Path
import numpy as np
from ..configs import load_config
from ...manipulator_environment import Scene
from ...mobile_manipulator_2d import MobileManipulator2D,ARM_JOINTS,HOME_SLIDE
from .arm import ArmModel,rpy,rotation_log,transform
from .geometry import WorldGeometry
from .grasp import GeometricGripper


def audit(config,scene):
    arm=ArmModel(config);q=np.array(config.initial_q);ee,points=arm.fk(q,points=True)
    current=ee.copy();h=1e-5
    jac=np.column_stack([np.r_[(arm.fk(q+np.eye(5)[i]*h)[:3,3]-current[:3,3])/h,
         rotation_log(arm.fk(q+np.eye(5)[i]*h)[:3,:3]@current[:3,:3].T)/h] for i in range(5)])
    obj=np.array([*scene.object.pose[:2],scene.object.z]);offset=ee[:3,3]+ee[:3,:3]@np.array([sum(config.grasp_x)/2,0.,0.])
    base=transform([*(obj-offset)[:2],0.])
    robot=MobileManipulator2D();robot.set_state([*base[:2,3],0.],{**dict(zip(ARM_JOINTS,q)),
        'Left_Slide_Unit':HOME_SLIDE,'Right_Slide_Unit':HOME_SLIDE})
    geometry=WorldGeometry(config,scene);contacts=geometry.arm_contacts(points@base[:3,:3].T+base[:3,3])
    contacts+=geometry.gripper_contacts(base@ee,config.gripper_opening,arm)
    grip=GeometricGripper(config);object_t=transform(obj,[config.object_rpy[0],config.object_rpy[1],scene.object.pose[2]+config.object_rpy[2]])
    for _ in range(int(np.ceil(config.close_seconds/config.arm_dt))+2):grip.update(base@ee,object_t,config.object_size,config.arm_dt)
    return {'urdf':config.urdf,'sha256':arm.hash,'arm_joints':[{'name':j['name'],'type':j['type'],'axis':j['axis'].tolist(),'urdf_limits':j['limit']} for j in arm.chain if j['type']!='fixed'],
        'jacobian_shape':list(jac.shape),'jacobian_rank':int(np.linalg.matrix_rank(jac,tol=1e-6)),
        'constraint_note':'5 joints cannot generally satisfy independent XYZ+roll+pitch+yaw. Roll target is zero; actual residual is logged.',
        'operational_limits_not_hardware':{'lower':arm.lower.tolist(),'upper':arm.upper.tolist(),'speed':config.joint_speed,'acceleration':config.joint_acceleration},
        'initial_ee_body_xyz_rpy':np.r_[ee[:3,3],rpy(ee[:3,:3])].tolist(),
        'gripper_mesh_bounds':[{ 'link':n,'lower':lo.tolist(),'upper':hi.tolist()} for n,lo,hi,d in arm.gripper_boxes],
        'static_preflight':{'base_pose':[*base[:2,3],0.],'q':q.tolist(),'clearance_m':geometry.clearance(robot)[0],
            'arm_gripper_contacts':contacts,'geometric_hold':grip.geometric_grasp,'physical_grasp':False,
            'note':'Static pose and geometric closure only. This is NOT a nonstop rollout or a PPO success.'},
        'mjcf_available':[str(p) for p in Path(config.urdf).parents[1].joinpath('mujoco').glob('*.xml')]}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',required=True);p.add_argument('--output',required=True);a=p.parse_args(argv)
    config,_,data=load_config(a.config);report=audit(config,Scene.from_dict(data['scene']))
    target=Path(a.output);target.parent.mkdir(parents=True,exist_ok=True)
    with target.open('x',encoding='utf-8') as f:json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
