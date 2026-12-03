"""URDF-based full 3D FK and bounded DLS IK; continuous joints are not guessed."""
from pathlib import Path
import xml.etree.ElementTree as ET
import hashlib
import struct
import numpy as np
from ...mobile_manipulator_2d import MobileManipulator2D,ARM_JOINTS
from ...manipulator_environment import wrap_angle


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
        self.config=config;path=Path(config.urdf)
        root=ET.parse(path).getroot();self.hash=hashlib.sha256(path.read_bytes()).hexdigest()
        joints={j.find('child').attrib['link']:j for j in root.findall('joint')}
        chain=[];child='Gripper_Base_Link'
        while child!='base_link':
            j=joints[child];origin=j.find('origin');axis=j.find('axis');limit=j.find('limit')
            vector=lambda text:np.fromstring(text,sep=' ')
            chain.append({'name':j.attrib['name'],'type':j.attrib['type'],
                'origin':transform(vector(origin.attrib.get('xyz','0 0 0')),vector(origin.attrib.get('rpy','0 0 0'))),
                'axis':vector(axis.attrib['xyz']) if axis is not None else np.zeros(3),'limit':limit.attrib if limit is not None else {}})
            child=j.find('parent').attrib['link']
        self.chain=chain[::-1]
        if tuple(j['name'] for j in self.chain if j['type']!='fixed')!=ARM_JOINTS:raise ValueError('URDF arm joint chain does not match five controlled joints')
        self.lower=np.array(config.joint_lower,dtype=float);self.upper=np.array(config.joint_upper,dtype=float)
        for i,j in enumerate(j for j in self.chain if j['type']!='fixed'):
            if j['type']!='continuous':
                self.lower[i]=max(self.lower[i],float(j['limit']['lower']));self.upper[i]=min(self.upper[i],float(j['limit']['upper']))
        if np.any(self.lower>=self.upper):raise ValueError('Empty URDF/operational joint limits')
        self.mount=self.chain[0]['origin']@self.chain[1]['origin']
        self.outer_radius=sum(np.linalg.norm(j['origin'][:3,3]) for j in self.chain[2:])
        self.gripper_boxes=[]
        for link_name in ('Gripper_Base_Link','Finger_1_Link','Finger_2_Link'):
            collision=root.find(f"link[@name='{link_name}']/collision")
            mesh=collision.find('geometry/mesh');filename=mesh.attrib['filename'].split('/')[-1]
            data=(path.parents[1]/'meshes'/filename).read_bytes();count=struct.unpack('<I',data[80:84])[0]
            if len(data)!=84+50*count:raise ValueError('Expected binary STL for gripper collision geometry')
            vertices=np.frombuffer(data[84:],dtype=np.dtype([('n','<f4',(3,)),('v','<f4',(3,3)),('a','<u2')]))['v'].reshape(-1,3)
            co=collision.find('origin');xyz=np.fromstring(co.attrib.get('xyz','0 0 0'),sep=' ');angles=np.fromstring(co.attrib.get('rpy','0 0 0'),sep=' ')
            local=transform(xyz,angles);direction=np.zeros(3)
            if link_name!='Gripper_Base_Link':
                joint=root.find(f"joint[@name='{link_name[:-5]}']");o=joint.find('origin')
                mount=transform(np.fromstring(o.attrib['xyz'],sep=' '),np.fromstring(o.attrib['rpy'],sep=' '))
                local=mount@local;direction=mount[:3,:3]@np.fromstring(joint.find('axis').attrib['xyz'],sep=' ')
            points=vertices@local[:3,:3].T+local[:3,3]
            self.gripper_boxes.append((link_name,points.min(0),points.max(0),direction))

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
