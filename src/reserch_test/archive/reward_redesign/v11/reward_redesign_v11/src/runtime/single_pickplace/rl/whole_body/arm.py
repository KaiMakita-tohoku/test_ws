"""URDF-based full 3D FK and bounded DLS IK; continuous joints are not guessed."""
from pathlib import Path
import xml.etree.ElementTree as ET
import hashlib
import struct
import numpy as np
from ...mobile_manipulator_2d import MobileManipulator2D,ARM_JOINTS
from ...manipulator_environment import wrap_angle


FROZEN_URDF_SHA256='e2d2df3163556fd3877320794110eab80edb6b29717262cf5abf1db8cba99109'
FROZEN_CHAIN=[{'name': 'Chasis', 'type': 'fixed', 'origin': [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.345999999999996], [0.0, 0.0, 0.0, 1.0]], 'axis': [0.0, 0.0, 0.0], 'limit': {}}, {'name': 'Arm_Base', 'type': 'fixed', 'origin': [[0.9999996378519349, -0.000851055814263009, 0.0, -0.220399429650029], [0.000851055814263009, 0.9999996378519349, 0.0, -0.000178891925750108], [0.0, 0.0, 1.0, 0.169999999999995], [0.0, 0.0, 0.0, 1.0]], 'axis': [0.0, 0.0, 0.0], 'limit': {}}, {'name': 'Shoulder_Revolve', 'type': 'continuous', 'origin': [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.00799999999999979], [0.0, 0.0, 0.0, 1.0]], 'axis': [0.0, 0.0, -1.0], 'limit': {}}, {'name': 'Shoulder_Bend', 'type': 'continuous', 'origin': [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.143999999999999], [0.0, 0.0, 0.0, 1.0]], 'axis': [0.0, 1.0, 0.0], 'limit': {}}, {'name': 'Elbow_Bend', 'type': 'continuous', 'origin': [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.350000000000001], [0.0, 0.0, 0.0, 1.0]], 'axis': [0.0, -1.0, 0.0], 'limit': {}}, {'name': 'Elbow_Twist', 'type': 'continuous', 'origin': [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0610000000000002], [0.0, 0.0, 0.0, 1.0]], 'axis': [0.0, 0.0, -0.999999999999815], 'limit': {}}, {'name': 'Wrist_Twist', 'type': 'continuous', 'origin': [[-1.7224567012801323e-08, -2.689861650976389e-07, 0.9999999999999637, 0.0500000022570176], [0.8660251201009624, -0.5000004913538577, -1.1957630700026535e-07, 0.0], [0.5000004913538717, 0.866025120100929, 2.4156106790393816e-07, 0.0649999959609209], [0.0, 0.0, 0.0, 1.0]], 'axis': [0.0, 0.0, 0.999999999999594], 'limit': {}}, {'name': 'Gripper_Base', 'type': 'fixed', 'origin': [[-6.298542360349443e-09, 0.8660252099894556, 0.5000003356626066, 0.0], [-4.839601118584626e-07, -0.5000003356625506, 0.8660252099893527, 0.0], [0.9999999999998829, -2.3652552190629547e-07, 4.2227093079310503e-07, 0.250000009496617], [0.0, 0.0, 0.0, 1.0]], 'axis': [0.0, 0.0, 0.0], 'limit': {}}]
FROZEN_GRIPPER_BOXES=[('Gripper_Base_Link', [-5.286925156000599e-07, -0.0774999548311886, -0.03999997892484665], [0.06709950508763718, 0.07750004927797062, 0.040000012739982355], [0.0, 0.0, 0.0]), ('Finger_1_Link', [0.07009947946243544, 2.504165254534063e-05, -0.029999953308239152], [0.14509951763710716, 0.025025048250183375, 0.030000049567920822], [0.0, 0.999999999999968, -3.23108914886507e-15]), ('Finger_2_Link', [0.07009948293762752, -0.025024956050463315, -0.02999995285309559], [0.14509951829019463, -2.495614798195267e-05, 0.03000005376085682], [0.0, -1.0, 0.0])]

def transform(xyz=(0.,0.,0.),rpy=(0.,0.,0.)):
    t=np.eye(4);t[:3,:3]=MobileManipulator2D._rpy_matrix(rpy);t[:3,3]=xyz;return t


def rpy(rotation):
    pitch=np.arctan2(-rotation[2,0],np.hypot(rotation[0,0],rotation[1,0]))
    return np.array([np.arctan2(rotation[2,1],rotation[2,2]),pitch,np.arctan2(rotation[1,0],rotation[0,0])])


def rotation_log(rotation):
    cosine=np.clip((np.trace(rotation)-1)/2,-1.,1.);angle=np.arccos(cosine)
    skew=np.array([rotation[2,1]-rotation[1,2],rotation[0,2]-rotation[2,0],rotation[1,0]-rotation[0,1]])/2
    if angle<1e-7:return skew
    if np.pi-angle<1e-5:
        values,vectors=np.linalg.eigh((rotation+np.eye(3))/2);axis=vectors[:,np.argmax(values)]
        if np.dot(axis,skew)<0:axis=-axis
        return axis*angle
    return skew*angle/np.sin(angle)


class ArmModel:
    def __init__(self,config):
        # Exact double-precision transforms and mesh-derived boxes extracted once
        # from the successful experiment. No URDF or mesh file is read.
        self.config=config
        self.hash=FROZEN_URDF_SHA256
        self.chain=[dict(j,origin=np.array(j['origin'],float),axis=np.array(j['axis'],float)) for j in FROZEN_CHAIN]
        if tuple(j['name'] for j in self.chain if j['type']!='fixed')!=ARM_JOINTS:
            raise ValueError('Embedded five-joint chain mismatch')
        self.lower=np.array(config.joint_lower,dtype=float);self.upper=np.array(config.joint_upper,dtype=float)
        for i,j in enumerate(j for j in self.chain if j['type']!='fixed'):
            if j['type']!='continuous':
                self.lower[i]=max(self.lower[i],float(j['limit']['lower']));self.upper[i]=min(self.upper[i],float(j['limit']['upper']))
        if np.any(self.lower>=self.upper):raise ValueError('Empty embedded/operational joint limits')
        self.mount=self.chain[0]['origin']@self.chain[1]['origin']
        self.outer_radius=sum(np.linalg.norm(j['origin'][:3,3]) for j in self.chain[2:])
        self.gripper_boxes=[(name,np.array(lo),np.array(hi),np.array(direction)) for name,lo,hi,direction in FROZEN_GRIPPER_BOXES]


    def fk(self,q,points=False):
        values=dict(zip(ARM_JOINTS,q));t=np.eye(4);positions=[]
        for joint in self.chain:
            t=t@joint['origin']
            if joint['type']!='fixed':
                motion=np.eye(4);motion[:3,:3]=MobileManipulator2D._axis_rotation(joint['axis'],values[joint['name']]);t=t@motion
            positions.append(t[:3,3].copy())
        return (t,np.array(positions)) if points else t

    def solve(self,desired,q_previous):
        """desired=(x,y,z,pitch,yaw), roll target 0. Failure is numerical unless outside proven sphere."""
        desired=np.asarray(desired,dtype=float);q=np.clip(np.array(q_previous,dtype=float),self.lower,self.upper)
        if desired.shape!=(5,) or not np.isfinite(desired).all():raise ValueError('finite 5D EE target required')
        target=transform(desired[:3],[0.,desired[3],desired[4]])
        def errors(angles):
            actual=self.fk(angles)
            return np.r_[target[:3,3]-actual[:3,3],rotation_log(target[:3,:3]@actual[:3,:3].T)]
        outside=np.linalg.norm(desired[:3]-self.mount[:3,3])>self.outer_radius+1e-9
        weights=np.array([1.,1.,1.,.08,.25,.25])
        for _ in range(0 if outside else self.config.ik_iterations):
            error=errors(q);norm=np.linalg.norm(error*weights)
            if norm<1e-6:break
            h=1e-5
            jacobian=np.column_stack([(errors(q+np.eye(5)[i]*h)-error)/h for i in range(5)])*weights[:,None]
            try:step=-np.linalg.solve(jacobian.T@jacobian+1e-4*np.eye(5),jacobian.T@(error*weights))
            except np.linalg.LinAlgError:break
            if not np.isfinite(step).all():break
            step*=min(1.,.2/max(np.linalg.norm(step),1e-15))
            for scale in (1.,.5,.2,.05):
                candidate=np.clip(q+step*scale,self.lower,self.upper)
                if np.linalg.norm(errors(candidate)*weights)<norm:q=candidate;break
            else:break
        actual=self.fk(q);orientation=rpy(actual[:3,:3]);position_error=float(np.linalg.norm(target[:3,3]-actual[:3,3]))
        angle_error=np.array([wrap_angle(orientation[0]),wrap_angle(orientation[1]-desired[3]),wrap_angle(orientation[2]-desired[4])])
        primary=position_error<=self.config.ik_position_tolerance and np.linalg.norm(angle_error[1:])<=self.config.ik_angle_tolerance
        roll_ok=abs(angle_error[0])<=self.config.roll_tolerance
        accepted=bool(not outside and primary and (roll_ok or self.config.allow_roll_residual))
        return {'q':q if accepted else np.array(q_previous,dtype=float).copy(),'accepted':accepted,
                'status':'outside_bound' if outside else 'converged' if accepted and roll_ok else 'roll_residual' if accepted else 'numerical_failure',
                'position_error_m':position_error,'orientation_error_rad':float(np.linalg.norm(rotation_log(target[:3,:3]@actual[:3,:3].T))),
                'roll_residual_rad':float(angle_error[0]),'pitch_yaw_error_rad':float(np.linalg.norm(angle_error[1:]))}

FROZEN_URDF_SHA256='e2d2df3163556fd3877320794110eab80edb6b29717262cf5abf1db8cba99109'
FROZEN_CHAIN=[{'name': 'Chasis', 'type': 'fixed', 'origin': [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.345999999999996], [0.0, 0.0, 0.0, 1.0]], 'axis': [0.0, 0.0, 0.0], 'limit': {}}, {'name': 'Arm_Base', 'type': 'fixed', 'origin': [[0.9999996378519349, -0.000851055814263009, 0.0, -0.220399429650029], [0.000851055814263009, 0.9999996378519349, 0.0, -0.000178891925750108], [0.0, 0.0, 1.0, 0.169999999999995], [0.0, 0.0, 0.0, 1.0]], 'axis': [0.0, 0.0, 0.0], 'limit': {}}, {'name': 'Shoulder_Revolve', 'type': 'continuous', 'origin': [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.00799999999999979], [0.0, 0.0, 0.0, 1.0]], 'axis': [0.0, 0.0, -1.0], 'limit': {}}, {'name': 'Shoulder_Bend', 'type': 'continuous', 'origin': [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.143999999999999], [0.0, 0.0, 0.0, 1.0]], 'axis': [0.0, 1.0, 0.0], 'limit': {}}, {'name': 'Elbow_Bend', 'type': 'continuous', 'origin': [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.350000000000001], [0.0, 0.0, 0.0, 1.0]], 'axis': [0.0, -1.0, 0.0], 'limit': {}}, {'name': 'Elbow_Twist', 'type': 'continuous', 'origin': [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0610000000000002], [0.0, 0.0, 0.0, 1.0]], 'axis': [0.0, 0.0, -0.999999999999815], 'limit': {}}, {'name': 'Wrist_Twist', 'type': 'continuous', 'origin': [[-1.7224567012801323e-08, -2.689861650976389e-07, 0.9999999999999637, 0.0500000022570176], [0.8660251201009624, -0.5000004913538577, -1.1957630700026535e-07, 0.0], [0.5000004913538717, 0.866025120100929, 2.4156106790393816e-07, 0.0649999959609209], [0.0, 0.0, 0.0, 1.0]], 'axis': [0.0, 0.0, 0.999999999999594], 'limit': {}}, {'name': 'Gripper_Base', 'type': 'fixed', 'origin': [[-6.298542360349443e-09, 0.8660252099894556, 0.5000003356626066, 0.0], [-4.839601118584626e-07, -0.5000003356625506, 0.8660252099893527, 0.0], [0.9999999999998829, -2.3652552190629547e-07, 4.2227093079310503e-07, 0.250000009496617], [0.0, 0.0, 0.0, 1.0]], 'axis': [0.0, 0.0, 0.0], 'limit': {}}]
FROZEN_GRIPPER_BOXES=[('Gripper_Base_Link', [-5.286925156000599e-07, -0.0774999548311886, -0.03999997892484665], [0.06709950508763718, 0.07750004927797062, 0.040000012739982355], [0.0, 0.0, 0.0]), ('Finger_1_Link', [0.07009947946243544, 2.504165254534063e-05, -0.029999953308239152], [0.14509951763710716, 0.025025048250183375, 0.030000049567920822], [0.0, 0.999999999999968, -3.23108914886507e-15]), ('Finger_2_Link', [0.07009948293762752, -0.025024956050463315, -0.02999995285309559], [0.14509951829019463, -2.495614798195267e-05, 0.03000005376085682], [0.0, -1.0, 0.0])]
