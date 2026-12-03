"""Reuse device certification setup across sequential training/evaluation envs.

Only immutable certification geometry and the compiled check are shared.
Candidate plans, arm state and certification results are never cached.
"""
import numpy as np
import torch
from .rl.gpu_certificate import DeviceArmCertifier

_CERTIFIERS={}
_HITS=0

def _array_key(value):
    array=np.ascontiguousarray(value,dtype=np.float64)
    return array.shape,array.tobytes()

def _key(arm,device,chunk_size,max_nodes,compile_checks):
    device=torch.device(device)
    if device.type=='cuda' and device.index is None:
        device=torch.device('cuda',torch.cuda.current_device())
    config=arm.config
    return (str(device),int(chunk_size),int(max_nodes),bool(compile_checks),
        float(config.height),float(config.joint_speed),float(config.joint_acceleration),
        int(config.reference_max_depth),float(config.reference_max_seconds),
        *(_array_key(value) for value in (arm.kin.coeff,arm.kin.elbow_coeff,
            arm.lower,arm.upper,arm.model.lower,arm.model.upper)))

def get_certifier(arm,device,chunk_size=2048,max_nodes=131072,compile_checks=True):
    """For the single-process sequential VecEnv runner, not concurrent threads."""
    global _HITS
    key=_key(arm,device,chunk_size,max_nodes,compile_checks)
    if key not in _CERTIFIERS:
        _CERTIFIERS[key]=DeviceArmCertifier(arm,key[0],chunk_size=chunk_size,
            max_nodes=max_nodes,compile_checks=compile_checks)
    else:_HITS+=1
    return _CERTIFIERS[key]

def cache_info():
    return {'certifiers':len(_CERTIFIERS),'reuse_hits':_HITS,
        'profile_scope':'certificate profile counters accumulate across environments'}
