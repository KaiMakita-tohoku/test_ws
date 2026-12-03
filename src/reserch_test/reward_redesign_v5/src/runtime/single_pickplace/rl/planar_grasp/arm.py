"""URDF FK constrained to a two-DOF height manifold; no iterative IK.

Independent: Shoulder_Revolve, Shoulder_Bend. Dependent: Elbow_Bend.
Elbow_Twist/Wrist_Twist fixed at zero. EE = centre between fingers, +0.11 m
from Gripper_Base along local X. Gripper contact is a planar approximation.
"""
import numpy as np
from ..whole_body.arm import ArmModel
from ..whole_body.joint_config import JointControlConfig
from ..whole_body.joint_motion import JointReference


class HeightArm:
    def __init__(self,config):
        self.config=config;self.model=ArmModel(JointControlConfig())
        self.lower=np.array([config.shoulder_revolve[0],config.shoulder_bend[0]])
        self.upper=np.array([config.shoulder_revolve[1],config.shoulder_bend[1]])
        samples=np.linspace(*config.shoulder_bend,513)
        dependent=np.array([self.dependent(s) for s in samples])
        first=np.gradient(dependent,samples);second=np.gradient(first,samples)
        self.slope_bound=max(1.,float(max(abs(first)))*2)
        self.curvature_bound=max(1.,float(max(abs(second)))*2)
        self.speed=np.array([config.joint_speed,min(config.joint_speed/self.slope_bound,
            np.sqrt(config.joint_acceleration/(4*self.curvature_bound)))])
        self.acceleration=np.array([config.joint_acceleration,config.joint_acceleration/(4*self.slope_bound)])
        self.reset(config.initial_arm)

    def dependent(self,shoulder):
        def height(elbow):
            t=self.model.fk([0,shoulder,elbow,0,0])
            return float(t[2,3]+t[2,0]*self.config.tool_offset)
        h0,h90,h180=height(0),height(np.pi/2),height(np.pi)
        centre=(h0+h180)/2;a=h0-centre;b=h90-centre
        ratio=(self.config.height-centre)/np.hypot(a,b)
        if abs(ratio)>1+1e-10:raise ValueError('height constraint has no analytic solution')
        phase=np.arctan2(b,a);angle=np.arccos(np.clip(ratio,-1,1))
        roots=[(phase+s*angle+np.pi)%(2*np.pi)-np.pi for s in (-1,1)]
        valid=[q for q in roots if abs(q)<=np.pi/2+1e-9]
        if len(valid)!=1:raise ValueError('configured range must have exactly one +/-90 degree elbow branch')
        _,points=self.model.fk([0,shoulder,valid[0],0,0],True)
        if points[4,2]<self.config.height-1e-8:raise ValueError('elbow below EE; narrow shoulder_bend interval')
        return valid[0]

    def full(self,independent):return np.array([independent[0],independent[1],self.dependent(independent[1]),0.,0.])

    def reset(self,q):
        q=np.asarray(q,float)
        if q.shape!=(2,) or np.any(q<self.lower) or np.any(q>self.upper):raise ValueError('invalid independent joint initial state')
        self.reference=JointReference(q,self.lower,self.upper,self.speed,self.acceleration)
        self.q=self.full(q);self.qd=np.zeros(5);self.qdd=np.zeros(5);self.target=q.copy()

    def step(self,target,dt):
        old=self.q.copy();velocity=self.qd.copy();self.target=np.clip(target,self.lower,self.upper)
        independent,_,_=self.reference.step(self.target,dt);self.q=self.full(independent)
        self.qd=(self.q-old)/dt;self.qdd=(self.qd-velocity)/dt
        if max(abs(self.qd))>self.config.joint_speed+1e-6 or max(abs(self.qdd))>self.config.joint_acceleration+1e-5:
            raise RuntimeError('dependent joint rate bound violated')

    def fk(self):
        t,points=self.model.fk(self.q,True);tool=t[:3,3]+t[:3,0]*self.config.tool_offset
        if abs(tool[2]-self.config.height)>1e-7 or points[4,2]<tool[2]-1e-7:raise RuntimeError('height invariant')
        return tool,np.arctan2(t[1,0],t[0,0]),np.vstack((points,tool))
