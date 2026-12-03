"""Resolve a single object-size profile without changing grasp/control rules."""
import copy
import numpy as np
from .arm import transform


def resolve_object_geometry(data):
    data=copy.deepcopy(data);profile=data['object_geometry']
    size=np.asarray(profile['size_m'],float)
    if size.shape!=(3,) or not np.isfinite(size).all() or np.any(size<=0):
        raise ValueError('object size must contain three positive finite metres')
    if profile.get('placement')!='bottom_on_table':raise ValueError('unsupported placement')
    env=data['environment'];scene=data['scene'];obj=scene['object']
    angles=np.array(env.get('object_rpy',(0,0,0)),float);angles[2]+=obj['pose'][2]
    rotation=transform((0,0,0),angles)[:3,:3]
    z=float(scene['table']['height']+np.abs(rotation[2])@size/2)
    # Profile is authoritative, including when a resolved configuration is saved.
    env['object_size']=size.tolist();obj['size']=size[:2].tolist();obj['z']=z
    return data
