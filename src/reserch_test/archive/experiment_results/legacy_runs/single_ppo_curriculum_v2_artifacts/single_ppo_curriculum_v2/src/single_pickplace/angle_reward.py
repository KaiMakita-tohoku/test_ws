"""Pre-grasp heading toward the object center, in the gripper frame."""
import numpy as np
import torch

def heading_error(relative):
    """Signed bearing: 0=front, +/-pi/2=side, +/-pi=behind (radians)."""
    if isinstance(relative,torch.Tensor):return torch.atan2(relative[...,1],relative[...,0])
    relative=np.asarray(relative)
    return np.arctan2(relative[...,1],relative[...,0])

def heading_potential(relative):
    """Bounded [0,1] alignment, without a fabricated bearing at zero distance.

    This is a potential, never a per-step bonus or a grasp acceptance rule.
    It aligns the gripper +x axis with the vector to the target object; it
    does not prescribe a table/base waypoint or the object's world yaw.
    """
    if isinstance(relative,torch.Tensor):
        distance=torch.linalg.vector_norm(relative,dim=-1)
        cosine=(relative[...,0]/distance.clamp_min(1e-12)).clamp(-1,1)
        return torch.where(distance>1e-12,(1+cosine)/2,0.)
    relative=np.asarray(relative,dtype=float);distance=np.linalg.norm(relative,axis=-1)
    cosine=np.divide(relative[...,0],distance,out=np.zeros_like(distance),where=distance>1e-12)
    return np.where(distance>1e-12,(1+np.clip(cosine,-1,1))/2,0.)
