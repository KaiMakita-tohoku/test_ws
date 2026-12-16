"""Batched arm kinematics in body coordinates, on the input tensor's device."""
from pathlib import Path
import json
import math
import torch


class ArmKinematics(torch.nn.Module):
    def __init__(self, model_file=Path(__file__).with_name('arm_model.json')):
        super().__init__()
        model=json.loads(Path(model_file).read_text())
        chain=model['runtime_chain']
        self.indices=tuple(x['q_index'] for x in chain)
        self.tool_offset=model['tool_extension_local_x_m']
        self.height=model['height_constraint']['height_m']
        for name,value in {
            'origins':[x['origin_matrix'] for x in chain],
            'axes':[x['axis_unit'] or [0.,0.,0.] for x in chain],
            'height_coefficients':model['height_constraint']['coefficients'],
            'elbow_height_coefficients':model['height_constraint']['elbow_height_coefficients'],
            'lower':model['full_joint_lower_rad'],'upper':model['full_joint_upper_rad'],
            'u_lower':model['independent_joint_lower_rad'],'u_upper':model['independent_joint_upper_rad'],
        }.items():
            self.register_buffer(name,torch.tensor(value,dtype=torch.float64))

    def forward(self,q):
        """Return gripper-frame transform, tool XYZ and each joint-frame transform."""
        t=torch.eye(4,dtype=q.dtype,device=q.device).expand(q.shape[:-1]+(4,4))
        eye=torch.eye(3,dtype=q.dtype,device=q.device)
        frames=[]
        for i,j in enumerate(self.indices):
            t=t@self.origins[i]
            if j is not None:
                a=self.axes[i]
                a0,a1,a2=a.unbind()
                z=torch.zeros_like(a0)
                skew=torch.stack((z,-a2,a1,a2,z,-a0,-a1,a0,z)).reshape(3,3)
                angle=q[...,j,None,None]
                co,si=angle.cos(),angle.sin()
                rot=co*eye+(1-co)*torch.outer(a,a)+si*skew
                rotation=t[...,:3,:3]@rot
                t=torch.cat((torch.cat((rotation,t[...,:3,3:]),dim=-1),t[...,3:,:]),dim=-2)
            frames.append(t)
        tool=t[...,:3,3]+self.tool_offset*t[...,:3,0]
        return t,tool,torch.stack(frames,dim=-3)

    def constrained_angles(self,u):
        """Return full q and validity mask. Reject invalid lanes before using q."""
        def basis(x):
            return torch.stack((torch.ones_like(x),x.cos(),x.sin()),dim=-1)
        s,t=basis(u[...,1]),basis(u[...,2])
        c,a,b=torch.einsum('...i,ikj,...j->...k',s,self.height_coefficients,t).unbind(-1)
        radius=torch.hypot(a,b)
        ratio=(self.height-c)/radius
        angle=ratio.clamp(-1,1).acos()
        phi=torch.atan2(b,a)
        roots=torch.stack((phi-angle,phi+angle),dim=-1)
        roots=torch.remainder(roots+math.pi,2*math.pi)-math.pi
        admissible=(roots.abs()<=math.pi/2-1e-9)
        e=torch.where(admissible[...,0],roots[...,0],roots[...,1])
        elbow=s@self.elbow_height_coefficients
        q=torch.stack((u[...,0],u[...,1],e,u[...,2],torch.zeros_like(e)),dim=-1)
        valid=(torch.isfinite(u).all(-1)&(u>=self.u_lower-1e-10).all(-1)&(u<=self.u_upper+1e-10).all(-1)&
               torch.isfinite(ratio)&(ratio.abs()<=1)&(admissible.sum(-1)==1)&(elbow>=self.height-1e-10)&
               (q>=self.lower-1e-9).all(-1)&(q<=self.upper+1e-9).all(-1))
        return q,valid
