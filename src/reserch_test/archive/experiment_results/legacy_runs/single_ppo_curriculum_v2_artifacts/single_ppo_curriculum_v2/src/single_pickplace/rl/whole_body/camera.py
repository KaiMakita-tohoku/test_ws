"""Replaceable 5D detection interface: simulated OBB projection or real YOLO bbox.

Camera optical axes: +x image right, +y image down, +z forward. Default mount
is 100 mm behind Gripper_Base_Link along -EE x, looking along +EE x.
All optics are provisional simulation parameters, NOT C270 calibration data.
"""
from dataclasses import dataclass,asdict
import numpy as np
from .arm import transform
from .grasp import box_corners


@dataclass(frozen=True)
class CameraConfig:
    translation:tuple=(-.1,0.,0.)
    rpy:tuple=(-np.pi/2,0.,-np.pi/2)
    width:int=640
    height:int=480
    horizontal_fov_deg:float=60.
    fx:float|None=None
    fy:float|None=None
    cx:float|None=None
    cy:float|None=None
    near:float=.01
    maximum_age:float=.2
    confidence_threshold:float=.25

    def __post_init__(self):
        for name in ('translation','rpy'):
            a=np.asarray(getattr(self,name),float)
            if a.shape!=(3,) or not np.isfinite(a).all():raise ValueError(name)
            object.__setattr__(self,name,tuple(a))
        if not isinstance(self.width,int) or not isinstance(self.height,int) or min(self.width,self.height)<2:raise ValueError('camera resolution')
        if not np.isfinite([self.horizontal_fov_deg,self.near,self.maximum_age,self.confidence_threshold]).all() or not 0<self.horizontal_fov_deg<179 or self.near<=0 or self.maximum_age<0 or not 0<=self.confidence_threshold<=1:raise ValueError('camera parameters')
        for name in ('fx','fy','cx','cy'):
            x=getattr(self,name)
            if x is not None and (not np.isfinite(x) or (name in ('fx','fy') and x<=0)):raise ValueError(name)

    def intrinsics(self):
        fx=self.fx if self.fx is not None else self.width/(2*np.tan(np.deg2rad(self.horizontal_fov_deg)/2))
        return fx,self.fy if self.fy is not None else fx,self.cx if self.cx is not None else self.width/2,self.cy if self.cy is not None else self.height/2


@dataclass
class CameraObservation:
    detected:bool
    bbox:tuple=(0.,0.,0.,0.)  # clipped xyxy pixels, right/bottom bounds W/H
    center_uv:tuple=(0.,0.)
    normalized_center:tuple=(0.,0.)  # [-1,1], clipped bbox centre
    normalized_size:tuple=(0.,0.)    # [0,1]
    in_fov:bool=False
    partial:bool=False
    fully_visible:bool=False
    behind_camera:bool=False
    object_camera_xyz:tuple|None=None  # truth/debug only; never in camera policy vector
    timestamp:float=0.
    source:str='ground_truth_projection'
    invalid_reason:str=''

    def policy_vector(self):
        return np.array([float(self.detected),*self.normalized_center,*self.normalized_size],dtype=np.float32)

    def to_dict(self):return asdict(self)


def detection_from_bbox(config,bbox,*,timestamp=0.,now=None,confidence=1.,source='yolo',valid=True):
    """Real-image adapter: missing, stale, invalid or low-confidence -> no detection.

    Inputs must already use the configured image resolution (no letterbox pixels).
    No 3D position is inferred from the bbox. The policy interface stays 5D.
    """
    if not valid or bbox is None:return CameraObservation(False,timestamp=timestamp,source=source,invalid_reason='missing')
    if not np.isfinite(timestamp) or (now is not None and (not np.isfinite(now) or now-timestamp>config.maximum_age or timestamp>now)):
        return CameraObservation(False,source=source,invalid_reason='timestamp')
    a=np.asarray(bbox,float)
    if a.shape!=(4,) or not np.isfinite(a).all() or not np.isfinite(confidence) or confidence<config.confidence_threshold:
        return CameraObservation(False,timestamp=timestamp,source=source,invalid_reason='invalid_or_low_confidence')
    x0,y0,x1,y1=a
    if x1<=x0 or y1<=y0:return CameraObservation(False,timestamp=timestamp,source=source,invalid_reason='empty_bbox')
    clipped=np.clip(a,[0,0,0,0],[config.width,config.height,config.width,config.height])
    x0,y0,x1,y1=clipped
    if x1<=x0 or y1<=y0:return CameraObservation(False,timestamp=timestamp,source=source,invalid_reason='outside_fov')
    u,v=(x0+x1)/2,(y0+y1)/2;partial=not np.allclose(a,clipped)
    return CameraObservation(True,tuple(clipped),(u,v),(2*u/config.width-1,2*v/config.height-1),
        ((x1-x0)/config.width,(y1-y0)/config.height),True,partial,not partial,timestamp=timestamp,source=source)


class PinholeCamera:
    def __init__(self,config):self.config=config;self.mount=transform(config.translation,config.rpy)
    def world_transform(self,ee_world):return ee_world@self.mount

    def observe(self,ee_world,object_world,size,timestamp=0.):
        c=self.config;relative=np.linalg.inv(self.world_transform(ee_world))@object_world
        corners=box_corners(relative[:3,3],relative[:3,:3],size);points=list(corners[corners[:,2]>=c.near])
        # Clip the twelve OBB edges against the near plane before projection.
        for i in range(8):
            for bit in (1,2,4):
                j=i^bit
                if j<=i:continue
                a,b=corners[i],corners[j]
                if (a[2]<c.near)!=(b[2]<c.near):points.append(a+(b-a)*((c.near-a[2])/(b[2]-a[2])))
        if points:
            p=np.asarray(points);fx,fy,cx,cy=c.intrinsics();uv=p[:,:2]/p[:,2,None]*[fx,fy]+[cx,cy]
            hull=convex_hull(uv);visible=clip_image(hull,c.width,c.height)
            if len(visible)>=3:
                result=detection_from_bbox(c,(*visible.min(0),*visible.max(0)),timestamp=timestamp,source='ground_truth_projection')
                outside=bool(np.any(hull<0) or np.any(hull[:,0]>c.width) or np.any(hull[:,1]>c.height))
                result.partial=outside;result.fully_visible=not outside
            else:result=CameraObservation(False,timestamp=timestamp,invalid_reason='outside_fov')
        else:result=CameraObservation(False,timestamp=timestamp,invalid_reason='behind_or_near_plane')
        result.object_camera_xyz=tuple(relative[:3,3]);result.behind_camera=bool(np.all(corners[:,2]<=0))
        if result.detected and np.any(corners[:,2]<c.near):result.partial=True;result.fully_visible=False
        return result


def convex_hull(points):
    """Small projected OBB hull; avoids false detection at image corners."""
    points=sorted(set(map(tuple,points)))
    def cross(o,a,b):return (a[0]-o[0])*(b[1]-o[1])-(a[1]-o[1])*(b[0]-o[0])
    chains=[]
    for sequence in (points,points[::-1]):
        chain=[]
        for p in sequence:
            while len(chain)>=2 and cross(chain[-2],chain[-1],p)<=0:chain.pop()
            chain.append(p)
        chains.append(chain[:-1])
    return np.array(chains[0]+chains[1],dtype=float).reshape(-1,2)


def clip_image(polygon,width,height):
    for axis,bound,greater in ((0,0,True),(0,width,False),(1,0,True),(1,height,False)):
        result=[]
        if len(polygon)==0:break
        for a,b in zip(polygon,np.roll(polygon,-1,axis=0)):
            ina=a[axis]>=bound if greater else a[axis]<=bound
            inb=b[axis]>=bound if greater else b[axis]<=bound
            if ina:result.append(a)
            if ina!=inb:result.append(a+(b-a)*((bound-a[axis])/(b[axis]-a[axis])))
        polygon=np.array(result,dtype=float).reshape(-1,2)
    return polygon
