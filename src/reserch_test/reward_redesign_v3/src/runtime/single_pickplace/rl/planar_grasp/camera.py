"""Horizontal pinhole camera, +X forward, +Y image-left, mounted to planar EE.

Reuse the existing polygon clipper to retain partial OBB visibility. No RGB,
detector network, or camera-dependent grasp decision is involved.
"""
from dataclasses import dataclass,asdict
import numpy as np
from ...manipulator_environment import rotation,Box2D
from ..whole_body.camera import clip_image


@dataclass
class Observation:
    camera_detected:bool
    camera_u:float=0.
    camera_depth:float=0.
    position:tuple=(0.,0.)
    yaw:float=0.
    partial:bool=False
    def vector(self):return np.array([self.camera_detected,self.camera_u,self.camera_depth],np.float32)
    def to_dict(self):return asdict(self)


def observe(config,ee,yaw,object_xy,object_yaw):
    origin=np.asarray(ee)[:2]+rotation(yaw)@np.array([-config.camera_offset,0.])
    angle=yaw+config.camera_yaw
    polygon=(Box2D((*object_xy,object_yaw),tuple(config.object_size[:2])).polygon()-origin)@rotation(angle)
    centre=(np.asarray(object_xy)-origin)@rotation(angle)
    # Clip in (depth, lateral/depth-FOV scale) coordinates: a triangular sector
    # bounded by near/far planes. This also handles an OBB centre outside FOV.
    tangent=np.tan(np.deg2rad(config.camera_fov_degrees)/2)
    # General half-plane clip, using existing image polygon clipping after a
    # projective transform. Near/far clipping precedes projection.
    lateral_limit=config.camera_max_depth*tangent
    clipped=clip_image(np.column_stack((polygon[:,0]-config.camera_near,polygon[:,1]+lateral_limit)),
        config.camera_max_depth-config.camera_near,2*lateral_limit)
    if len(clipped)<3:return Observation(False,position=tuple(origin),yaw=float(angle))
    clipped=clipped-np.array([-config.camera_near,lateral_limit])
    uv=-clipped[:,1]/(clipped[:,0]*tangent)
    # Horizontal interval overlap suffices in this purely horizontal sensor.
    if uv.max()<-1 or uv.min()>1:return Observation(False,position=tuple(origin),yaw=float(angle))
    u=float(np.clip(-centre[1]/(max(centre[0],config.camera_near)*tangent),-1,1))
    depth=float(np.clip(centre[0]/config.camera_max_depth,0,1))
    partial=bool(np.any(polygon[:,0]<config.camera_near) or np.any(polygon[:,0]>config.camera_max_depth) or uv.min()<-1 or uv.max()>1)
    return Observation(True,u,depth,tuple(origin),float(angle),partial)
