"""Planar risk features using only range measurements and robot proprioception."""
from dataclasses import dataclass
import numpy as np

PARTS=('Left_Wheel_Tire_Link','Right_Wheel_Tire_Link','Chasis_Link')
HORIZONS=(.2,.5,1.)
GRID=np.array([(v,w) for v in (.25,.625,1.) for w in (-1.,0.,1.)],np.float32)
DISTANCE_SCALE=.5

@dataclass(frozen=True)
class Geometry:
    bounds: np.ndarray
    origin: np.ndarray
    beams: np.ndarray
    range_max: float
    limits: np.ndarray
    acceleration: np.ndarray
    control: float
    polygons: np.ndarray
    centers: np.ndarray
    axes: np.ndarray
    half: np.ndarray
    axle: np.ndarray
    heading: float

def point_cloud(ranges,g,mode='P0'):
    ranges=np.asarray(ranges,dtype=np.float32)
    valid=np.isfinite(ranges)&(ranges>=0)&(ranges<g.range_max-1e-6)
    safe=np.where(valid,ranges,0)
    points=g.origin+safe[...,None]*g.beams
    uncertainty=np.zeros_like(safe)
    if mode!='P0':
        other=np.roll(points,-1,axis=1)
        nxt=np.roll(safe,-1,axis=1)
        pair=valid&np.roll(valid,-1,axis=1)
        arclength=np.minimum(safe,nxt)*np.linalg.norm(g.beams-np.roll(g.beams,-1,axis=0),axis=-1)
        pair&=(abs(safe-nxt)<=.08+.30*arclength)&(np.linalg.norm(other-points,axis=-1)<=.08+1.2*arclength)
        points=np.concatenate([points,points*.75+other*.25,(points+other)*.5,points*.25+other*.75],axis=1)
        valid=np.concatenate([valid,pair,pair,pair],axis=1)
        if mode=='P2':
            pad=np.minimum(.06,.35*arclength)
            uncertainty=np.concatenate([np.zeros_like(pad),pad,pad,pad],axis=1)
        else:
            uncertainty=np.zeros(valid.shape,np.float32)
    return points,valid,uncertainty

def signed_distance(points,g):
    # Exact oriented rectangles from the model, including tyre toe angle.
    distances=[]
    for center,axes,half in zip(g.centers,g.axes,g.half):
        x,y=points[...,0]-center[0],points[...,1]-center[1]
        a=np.abs(x*axes[0,0]+y*axes[0,1])-half[0]
        b=np.abs(x*axes[1,0]+y*axes[1,1])-half[1]
        distances.append(np.sqrt(np.maximum(a,0)**2+np.maximum(b,0)**2)+np.minimum(np.maximum(a,b),0))
    return np.stack(distances,axis=-1)

def radial(ranges,g):
    # Slab intersection in each rectangle coordinate frame.
    origin=np.einsum('pi,pji->pj',g.origin-g.centers,g.axes)
    direction=np.einsum('bi,pji->bpj',g.beams,g.axes)
    moving=abs(direction)>1e-7
    denominator=np.where(moving,direction,1)
    inside=abs(origin)<=g.half
    low=(-g.half-origin)/denominator
    high=(g.half-origin)/denominator
    enter=np.where(moving,np.minimum(low,high),np.where(inside,-np.inf,np.inf)).max(-1)
    leave=np.where(moving,np.maximum(low,high),np.where(inside,np.inf,-np.inf)).min(-1)
    edge=np.where(leave>=np.maximum(enter,0),leave,0).max(-1)
    mask=np.isfinite(ranges)&(ranges>=0)&(ranges<g.range_max-1e-6)
    return np.where(mask,ranges-edge,np.nan)

def minima(points,valid,pad,g):
    distances=signed_distance(points,g)-pad[...,None]
    d=np.where(valid[...,None],distances,np.inf).min(-2)
    return d

def static(ranges,g,mode='P1'):
    points,valid,pad=point_cloud(ranges,g,mode)
    all_d=signed_distance(points,g)-pad[...,None]
    part=np.where(valid[...,None],all_d,np.inf).min(1)
    bearings=np.arctan2(points[...,1],points[...,0])
    sector=np.floor((bearings+np.pi/8)/(np.pi/4)).astype(int)%8
    distance=all_d.min(-1)
    directional=np.stack([np.where(valid&(sector==i),distance,np.inf).min(1) for i in range(8)],axis=1)
    return np.concatenate([part,directional],axis=1)

def prediction(ranges,velocity,previous,g,mode='P0',dt=.05,horizons=HORIZONS,candidate=True):
    points,valid,pad=point_cloud(ranges,g,mode)
    n=len(points)
    # 0 = constant measured motion, 1 = hold previous command, 2+ = fixed candidates.
    goal=np.concatenate([velocity[:,None],previous[:,None],
                         np.broadcast_to(GRID*g.limits,(n,len(GRID),2)) if candidate else np.empty((n,0,2))],axis=1)
    command=np.broadcast_to(velocity[:,None],goal.shape).copy()
    pose=np.zeros((n,goal.shape[1],3),np.float32)
    minimum=np.broadcast_to(minima(points,valid,pad,g)[:,None,:],(*pose.shape[:2],3)).copy()
    first=np.where(minimum.min(-1)<=0,0.,np.inf)
    result=[]
    current=0.
    next_tick=0.
    for horizon in horizons:
        while current<horizon-1e-7:
            if current>=next_tick-1e-7:
                command+=np.clip(goal-command,-g.acceleration*g.control,g.acceleration*g.control)
                next_tick+=g.control
            h=min(dt,horizon-current,next_tick-current)
            turn=command[...,1]*h
            yaw=pose[...,2].copy()
            heading=yaw+g.heading+turn/2
            travel=command[...,0]*h*np.sinc(turn/(2*np.pi))
            pose[...,0]+=travel*np.cos(heading)
            pose[...,1]+=travel*np.sin(heading)
            pose[...,2]+=turn
            dc=np.cos(yaw)-np.cos(pose[...,2])
            ds=np.sin(yaw)-np.sin(pose[...,2])
            pose[...,0]+=g.axle[0]*dc-g.axle[1]*ds
            pose[...,1]+=g.axle[0]*ds+g.axle[1]*dc
            current+=h
            dx=points[:,None,:,0]-pose[...,0,None]
            dy=points[:,None,:,1]-pose[...,1,None]
            c=np.cos(pose[...,2,None])
            s=np.sin(pose[...,2,None])
            local=np.stack((dx*c+dy*s,-dx*s+dy*c),axis=-1)
            instant=minima(local,valid[:,None,:],pad[:,None,:],g)
            minimum=np.minimum(minimum,instant)
            first=np.where((instant.min(-1)<=0)&(first==np.inf),current,first)
        result.append(dict(horizon=horizon,clearance=minimum.copy(),first=first.copy(),pose=pose.copy()))
    return result

def encode(distance):
    return np.clip(np.where(np.isfinite(distance),distance,0)/DISTANCE_SCALE,-1,1).astype(np.float32)

def features(ranges,velocity,previous,g,static_on,dynamic_on,return_distances=False):
    blocks=[]
    distances=[]
    if static_on:
        s=static(ranges,g)
        distances.append(s)
        blocks.extend([encode(s),np.isfinite(s).astype(np.float32)])
    if dynamic_on:
        pred=prediction(ranges,velocity,previous,g)
        # O4 retains all three parts for current/previous motion. Candidate
        # features use the minimum across parts at 0.5 s to limit dimensions.
        moving=np.concatenate([x['clearance'][:,:2].reshape(len(ranges),6) for x in pred],axis=1)
        center=pred[1]['clearance'][:,2:].min(-1)
        seen=np.isfinite(moving[:,:1]).astype(np.float32)
        distances.extend([moving,center])
        blocks.extend([encode(moving),encode(center),seen])
    encoded=np.concatenate(blocks,axis=1) if blocks else np.empty((len(ranges),0),np.float32)
    if return_distances:
        return encoded,np.concatenate(distances,axis=1) if distances else encoded
    return encoded
