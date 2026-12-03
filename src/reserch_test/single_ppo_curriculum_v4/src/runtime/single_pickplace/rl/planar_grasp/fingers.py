"""Swept planar OBB/finger geometry and front-only entry audit."""
import numpy as np
from ...manipulator_environment import Box2D,polygons_overlap
from ..whole_body.camera import convex_hull


def polygon(config,centre,yaw):return Box2D((*centre,yaw),tuple(config.object_size[:2])).polygon()


def boxes(config,opening):
    x=config.finger_length/2;t=config.finger_thickness
    return {'left':np.array([[-x,opening/2],[x,opening/2],[x,opening/2+t],[-x,opening/2+t]]),
            'right':np.array([[-x,-opening/2-t],[x,-opening/2-t],[x,-opening/2],[-x,-opening/2]]),
            'root':np.array([[-x-t,-opening/2-t],[-x,-opening/2-t],[-x,opening/2+t],[-x-t,opening/2+t]])}


def cavity(config,opening):
    x=config.finger_length/2;y=max(opening/2,1e-9)
    return np.array([[-x,-y],[x,-y],[x,y],[-x,y]])


def audit(config,old,old_yaw,new,new_yaw,opening,normal_entry,state=None):
    """Interpolate relative SE(2) motion, sweep every intermediate polygon.

    The endpoint convex hull is expanded by the circular-arc sagitta bound,
    so a thin finger cannot be skipped between samples. Translation is swept
    exactly. Before legal entry positive-area finger penetration fails. After
    entry contact is allowed until the whole object leaves the inner cavity.
    A departing object can clear the finger thickness without a false failure;
    turning back into the cavity must pass the front-entry check again.
    """
    old=np.asarray(old);new=np.asarray(new);dyaw=(new_yaw-old_yaw+np.pi)%(2*np.pi)-np.pi
    radius=np.linalg.norm(config.object_size[:2])/2
    count=max(1,int(np.ceil((np.linalg.norm(new-old)+radius*abs(dyaw))/config.sweep_resolution)))
    state={} if state is None else state
    state.setdefault('departing',False);state.setdefault('entry_count',0);state.setdefault('exit_count',0)
    if normal_entry and state['entry_count']==0:state['entry_count']=1
    state['post_entry_contact']=False;state['contact_parts']=[]
    obstacles=boxes(config,opening);gap=cavity(config,opening)
    entry=normal_entry;last=polygon(config,old,old_yaw)
    tip=config.finger_length/2
    for i in range(1,count+1):
        fraction=i/count;centre=old+(new-old)*fraction;angle=old_yaw+dyaw*fraction
        current=polygon(config,centre,angle)
        hull=convex_hull(np.vstack((last,current)))
        sag=radius*(1-np.cos(abs(dyaw)/(2*count)))
        inside=polygons_overlap(current,gap)
        front=(last[:,0].min()>tip-1e-9 and current[:,0].min()<=tip and new[0]<old[0]-1e-10
            and current[:,1].min()>=-opening/2-1e-9 and current[:,1].max()<=opening/2+1e-9)
        if entry:
            contacts=[name for name,obstacle in obstacles.items() if polygons_overlap(hull,obstacle)]
            if contacts:
                state['post_entry_contact']=True;state['contact_parts']=sorted(set(state['contact_parts']+contacts))
                state['ever_post_entry_contact']=True
            if not inside:
                entry=False;state['departing']=True;state['exit_count']+=1
            last=current
            continue
        if state['departing']:
            if front:
                # Fall through to the same swept finger test as first entry.
                state['departing']=False
            elif inside or polygons_overlap(hull,gap):
                name='root' if last[:,0].max()<=-tip+1e-8 else 'left' if last[:,1].mean()>0 else 'right'
                return False,{'part':name,'point_local':current.mean(0).tolist(),'fraction':fraction,'kind':'invalid_reentry'}
            else:
                if not any(polygons_overlap(current,shape) for shape in obstacles.values()):state['departing']=False
                last=current
                continue
        for name,obstacle in obstacles.items():
            low=obstacle.min(0)-sag+1e-9;high=obstacle.max(0)+sag-1e-9
            box=np.array([[low[0],low[1]],[high[0],low[1]],[high[0],high[1]],[low[0],high[1]]])
            if polygons_overlap(hull,box):
                point=np.clip(current.mean(0),low,high)
                return entry,{'part':name,'point_local':point.tolist(),'fraction':fraction}
        if front:entry=True;state['entry_count']+=1
        last=current
    return entry,None
