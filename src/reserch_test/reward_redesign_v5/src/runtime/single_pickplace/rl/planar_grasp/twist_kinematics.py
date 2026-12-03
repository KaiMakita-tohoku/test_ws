"""Three independent URDF joints, analytic dependent elbow, exact chain rule."""
import numpy as np
from functools import lru_cache
from .intervals import Interval as I,atan2_interval
from ..whole_body.arm import ArmModel
from ..whole_body.joint_config import JointControlConfig


@lru_cache(maxsize=256)
def basis(x,order=0):
    s=x.sin() if isinstance(x,I) else np.sin(x);c=x.cos() if isinstance(x,I) else np.cos(x)
    return ([1.,c,s],[0.,-s,c],[0.,-c,-s])[order]


class TwistKinematics:
    def __init__(self,c):
        self.c=c;self.model=ArmModel(JointControlConfig())
        self.lower=np.array([c.shoulder_revolve[0],c.shoulder_bend[0],c.elbow_twist[0]])
        self.upper=np.array([c.shoulder_revolve[1],c.shoulder_bend[1],c.elbow_twist[1]])
        angles=(0.,np.pi/2,np.pi);b=np.array([basis(a) for a in angles]);inv=np.linalg.inv(b)
        heights=np.empty((3,3,3));elbow=[]
        for i,s in enumerate(angles):
            for j,e in enumerate(angles):
                for k,t in enumerate(angles):
                    q=[0,s,e,t,0];ee,points=self.model.fk(q,True)
                    heights[i,j,k]=ee[2,3]+ee[2,0]*c.tool_offset
            elbow.append(self.model.fk([0,s,0,0,0],True)[1][4,2])
        self.coeff=np.einsum('ai,bj,ck,ijk->abc',inv,inv,inv,heights)
        self.elbow_coeff=inv@elbow
        # Certification reuses the identical angle intervals and derivative
        # orders. Memoize exact results; retain every coefficient and rounding.
        # Interval objects are never mutated by the arithmetic implementation.
        self.coefficients=lru_cache(maxsize=128)(self.coefficients)
        # Verify the height trigonometric tensor and swivel invariance against
        # real FK. Never substitute guessed lengths or axes.
        for q in ([.8,.43,.21,-.37,0],[-.9,.91,-.2,.29,0]):
            ee=self.model.fk(q);a=self.coefficients(q[1],q[3]);height=a[0]+a[1]*np.cos(q[2])+a[2]*np.sin(q[2])
            if abs(height-(ee[2,3]+ee[2,0]*c.tool_offset))>1e-9:raise ValueError('URDF does not match height-manifold assumptions')

    def coefficients(self,s,t,ds=0,dt=0):
        bs=basis(s,ds);bt=basis(t,dt)
        return [sum(float(self.coeff[i,k,j])*bs[i]*bt[j] for i in range(3) for j in range(3)) for k in range(3)]

    def elbow_height(self,s):return sum(float(a)*b for a,b in zip(self.elbow_coeff,basis(s)))

    def dependent(self,u):
        cc,a,b=self.coefficients(u[1],u[2]);ratio=(self.c.height-cc)/np.hypot(a,b)
        if abs(ratio)>1:raise ValueError('height has no solution')
        phi=np.arctan2(b,a);angle=np.arccos(ratio);roots=[]
        for sign in (-1,1):
            raw=phi+sign*angle;e=(raw+np.pi)%(2*np.pi)-np.pi
            if abs(e)<=np.pi/2-1e-9:roots.append((e,sign,round((e-raw)/(2*np.pi))))
        if len(roots)!=1 or self.elbow_height(u[1])<self.c.height-1e-10:raise ValueError('invalid or ambiguous elbow branch')
        return roots[0]

    def full(self,u):
        u=np.asarray(u,float)
        if u.shape!=(3,) or not np.isfinite(u).all() or np.any(u<self.lower-1e-10) or np.any(u>self.upper+1e-10):raise ValueError('independent joint bounds')
        e,_,_=self.dependent(u);q=np.array([u[0],u[1],e,u[2],0.])
        if np.any(q<self.model.lower-1e-9) or np.any(q>self.model.upper+1e-9):raise ValueError('URDF joint bounds')
        return q

    def derivatives(self,s,t,e):
        sine=e.sin() if isinstance(e,I) else np.sin(e);cosine=e.cos() if isinstance(e,I) else np.cos(e)
        cc,a,b=self.coefficients(s,t);fe=-a*sine+b*cosine;fee=-a*cosine-b*sine
        first=[self.coefficients(s,t,1,0),self.coefficients(s,t,0,1)]
        f=[d[0]+d[1]*cosine+d[2]*sine for d in first]
        mixed=[-d[1]*sine+d[2]*cosine for d in first];g=[-v/fe for v in f]
        h=[]
        for i in range(2):
            row=[]
            for j in range(2):
                d=self.coefficients(s,t,int(i==0)+int(j==0),int(i==1)+int(j==1))
                fij=d[0]+d[1]*cosine+d[2]*sine
                row.append(-(fij+mixed[i]*g[j]+mixed[j]*g[i]+fee*g[i]*g[j])/fe)
            h.append(row)
        return g,h

    def motion(self,u,velocity,acceleration):
        q=self.full(u);g,h=self.derivatives(u[1],u[2],q[2]);v=np.array(velocity)[1:];a=np.array(acceleration)[1:]
        qd=np.array([velocity[0],velocity[1],np.dot(g,v),velocity[2],0.])
        qdd=np.array([acceleration[0],acceleration[1],np.dot(g,a)+v@np.array(h)@v,acceleration[2],0.])
        return q,qd,qdd

    def enclosure(self,u,v,a,midpoint):
        e,sign,k=self.dependent(midpoint);cc,aa,bb=self.coefficients(u[1],u[2])
        radius=(aa.square()+bb.square()).sqrt();angle=((self.c.height-cc)/radius).acos()
        mid_c,mid_a,mid_b=self.coefficients(midpoint[1],midpoint[2])
        phi=atan2_interval(bb,aa,np.arctan2(mid_b,mid_a));er=phi+sign*angle+2*np.pi*k
        if not er.inside(-np.pi/2+1e-8,np.pi/2-1e-8):raise ValueError('elbow interval bound')
        if not self.elbow_height(u[1]).inside(self.c.height-1e-10,float('inf')):raise ValueError('elbow height interval')
        g,h=self.derivatives(u[1],u[2],er)
        ev=g[0]*v[1]+g[1]*v[2]
        ea=g[0]*a[1]+g[1]*a[2]+sum(h[i][j]*v[i+1]*v[j+1] for i in range(2) for j in range(2))
        return [u[0],u[1],er,u[2],I(0)], [v[0],v[1],ev,v[2],I(0)], [a[0],a[1],ea,a[2],I(0)]
