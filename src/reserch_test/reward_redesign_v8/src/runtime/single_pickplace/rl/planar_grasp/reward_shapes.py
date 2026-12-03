"""Shared pre-contact shaping for scalar and batched notebook environments."""
import numpy as np
import torch


def entry_potential(c,relative,relative_yaw):
    """Bounded positive potential for alignment just outside the finger tips.

    This is a training signal, not a detection/capture/termination condition.
    Projected object extent accounts for its yaw relative to the gripper.
    """
    if isinstance(relative,torch.Tensor):
        half=(relative_yaw.cos().abs()*c.object_size[0]+relative_yaw.sin().abs()*c.object_size[1])/2
        x=relative[...,0]-(c.finger_length/2+half+c.approach_entry_margin)
        error=(x/c.approach_longitudinal_scale).square()+(relative[...,1]/c.approach_lateral_scale).square()
        return torch.exp(-error)
    relative=np.asarray(relative)
    half=(np.abs(np.cos(relative_yaw))*c.object_size[0]+np.abs(np.sin(relative_yaw))*c.object_size[1])/2
    x=relative[...,0]-(c.finger_length/2+half+c.approach_entry_margin)
    error=(x/c.approach_longitudinal_scale)**2+(relative[...,1]/c.approach_lateral_scale)**2
    return np.exp(-error)
