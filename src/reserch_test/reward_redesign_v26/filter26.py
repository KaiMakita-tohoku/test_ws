"""Local LiDAR-based velocity filter. Geometry and measured state are its only inputs."""
from dataclasses import dataclass
import numpy as np
from risk25 import point_cloud, minima


@dataclass(frozen=True)
class Settings:
    mode: str = 'F2'
    geometry: str = 'P1'
    horizon: float = .5
    margin: float = .02
    speed_weight: float = 4.
    yaw_samples: int = 9
    speed_samples: int = 5
    timing: str = "fixed"
    refinement: str = "none"


def predict(points, valid, pad, velocity, goals, geometry, horizon, dt, brake=False, connected=None):
    """Hold a command; optionally evaluate achievable stopping from its endpoint."""
    g = geometry
    command = np.broadcast_to(velocity[:, None], goals.shape).copy()
    pose = np.zeros((*goals.shape[:2], 3), dtype=np.float32)
    if connected is None:
        def clearance_at(local):
            return minima(local,valid[:,None],pad[:,None],g)
    else:
        from continuous26 import distances
        def clearance_at(local):
            return distances(local,valid,connected,g.centers,g.axes,g.half)
    initial = clearance_at(points[:,None])[:,0]
    clearance = np.broadcast_to(initial[:, None], (*goals.shape[:2], 3)).copy()
    braking_clearance = np.full_like(clearance, np.inf)
    radius = np.linalg.norm(g.polygons-g.axle, axis=-1).max()
    remaining_brake = float(np.max(g.limits/g.acceleration)) if brake else 0.
    for span, target, output in ((horizon, goals, clearance), (remaining_brake, np.zeros_like(goals), braking_clearance)):
        elapsed = 0.
        while elapsed < span-1e-9:
            command += np.clip(target-command, -g.acceleration*g.control, g.acceleration*g.control)
            duration = min(g.control, span-elapsed)
            count = max(1, int(np.ceil(duration/dt-1e-9)))
            h = duration/count
            for _ in range(count):
                yaw = pose[..., 2].copy()
                turn = command[..., 1]*h
                heading = yaw+g.heading+turn/2
                travel = command[..., 0]*h*np.sinc(turn/(2*np.pi))
                new_yaw = yaw+turn
                dc, ds = np.cos(yaw)-np.cos(new_yaw), np.sin(yaw)-np.sin(new_yaw)
                pose[..., 0] += travel*np.cos(heading)+g.axle[0]*dc-g.axle[1]*ds
                pose[..., 1] += travel*np.sin(heading)+g.axle[0]*ds+g.axle[1]*dc
                pose[..., 2] = new_yaw
                dx = points[:, None, :, 0]-pose[..., None, 0]
                dy = points[:, None, :, 1]-pose[..., None, 1]
                c, s = np.cos(new_yaw[..., None]), np.sin(new_yaw[..., None])
                local = np.stack((dx*c+dy*s,-dx*s+dy*c),axis=-1)
                # Lipschitz bound from the right endpoint over this entire substep.
                sweep = h*(abs(command[..., 0])+radius*abs(command[..., 1]))
                distance = clearance_at(local)-sweep[..., None]
                np.minimum(output,distance,out=output)
            elapsed += duration
    stopped = (np.abs(command)<1e-6).all(-1) if brake else np.ones(goals.shape[:2],bool)
    return clearance, braking_clearance, stopped


def select(ranges, velocity, desired, geometry, dt, settings):
    g = geometry
    if settings.mode not in ('F0','F1','F2','F3','F4') or not 0 < dt <= g.control or settings.horizon <= 0:
        raise ValueError('Invalid filter settings or substep')
    n = len(desired)
    applied = desired.copy()
    kind = np.full(n,'none',dtype='<U16')
    trial_count = np.ones(n,int)
    valid_count = np.zeros(n,int)
    unknown = ~(np.isfinite(ranges)&(ranges>=0)).all(-1)
    if settings.mode == 'F0':
        return applied,dict(kind=kind,feasible=np.zeros(n,bool),evaluated=np.zeros(n,bool),
                            original_clearance=np.full(n,np.nan),clearance=np.full(n,np.nan),
                            candidates=np.zeros(n,int),safe_candidates=valid_count,unknown=unknown)
    continuous = settings.geometry == 'P3'
    points, valid, pad = point_cloud(ranges,g,'P0' if continuous else settings.geometry)
    connected = None
    if continuous:
        from continuous26 import connections
        connected = connections(ranges,points,valid,g)
    if settings.geometry in ('P1','P2'):
        # Inflate the three interior samples of each accepted segment.
        # Endpoint-adjacent gaps remain part of this scan approximation.
        endpoints = points[:, :ranges.shape[1]]
        spacing = np.linalg.norm(endpoints-np.roll(endpoints,-1,axis=1),axis=-1)/8
        pad[:, ranges.shape[1]:] += np.tile(spacing,(1,3))
    braking = settings.mode == 'F3' or settings.timing=='braking'
    if settings.timing=='adaptive':
        stop = np.max(abs(velocity)/g.acceleration,axis=1)
        horizons = np.clip(np.ceil((stop+.30)/g.control)*g.control,.5,1.2)
        horizons = np.round(horizons,6)
    else:
        horizons = np.full(n,settings.horizon)

    def evaluate(indices, goals):
        minimum = np.empty(goals.shape[:2])
        safe = np.empty(goals.shape[:2],bool)
        for horizon in np.unique(horizons[indices]):
            rows = np.flatnonzero(horizons[indices]==horizon)
            lanes = indices[rows]
            distance, tail, stopped = predict(points[lanes],valid[lanes],pad[lanes],velocity[lanes],
                goals[rows],g,horizon,dt,braking,None if connected is None else connected[lanes])
            minimum[rows] = distance.min(-1)
            safe[rows] = (minimum[rows]>=settings.margin)&~unknown[lanes,None]
            if braking:
                safe[rows] &= (tail.min(-1)>=settings.margin)&stopped
        return minimum, safe

    clearance, safe = evaluate(np.arange(n),desired[:,None])
    original = clearance[:,0].copy()
    selected = original.copy()
    feasible = safe[:,0].copy()
    valid_count[:] = feasible
    ids = np.flatnonzero(~feasible)
    # A missing/invalid scan does not certify motion. Saturated, finite beams
    # are visibility to the range limit, subject to angular/occlusion uncertainty.
    ids = ids[~unknown[ids]]
    if len(ids):
        raw = desired[ids]
        yaw = np.column_stack((raw[:,1],np.broadcast_to(np.linspace(-g.limits[1],g.limits[1],settings.yaw_samples),
                                                      (len(ids),settings.yaw_samples))))
        speed = raw[:,0,None]*np.linspace(1.,0.,settings.speed_samples)
        goals = np.stack(np.broadcast_arrays(speed[:,:,None],yaw[:,None,:]),axis=-1).reshape(len(ids),-1,2)
        distance, available = evaluate(ids,goals)
        if settings.refinement != 'none':
            coarse=available[:,:yaw.shape[1]]
            if settings.refinement=='boundary':
                nominated=np.argsort(abs(distance[:,:yaw.shape[1]]-settings.margin),axis=1)[:,:2]
            else:
                score=np.where(coarse,abs(yaw-raw[:,1,None]),np.inf)
                best_yaw=np.argmin(score,axis=1)
                nearest=np.argmax(distance[:,:yaw.shape[1]],axis=1)
                nominated=np.where(coarse.any(1),best_yaw,nearest)[:,None]
            center=np.take_along_axis(yaw,nominated,axis=1)
            spacing=g.limits[1]/max(settings.yaw_samples-1,1)
            fine=np.clip(center[...,None]+spacing*np.array([-1.,-.5,.5,1.]),-g.limits[1],g.limits[1])
            y=fine.reshape(len(ids),-1)
            added=np.stack((np.broadcast_to(raw[:,0,None],y.shape),y),axis=-1)
            d,a=evaluate(ids,added)
            goals=np.concatenate((goals,added),axis=1)
            distance=np.concatenate((distance,d),axis=1)
            available=np.concatenate((available,a),axis=1)
        trial_count[ids] += goals.shape[1]
        valid_count[ids] = available.sum(-1)
        change = (goals-raw[:,None])/g.limits
        cost = settings.speed_weight*change[...,0]**2+change[...,1]**2
        if settings.mode in ('F2','F3','F4'):
            same_speed = change[...,0]==0
            available &= same_speed | ~(available & same_speed).any(1,keepdims=True)
        best = np.argmin(np.where(available,cost,np.inf),axis=1)
        ok = available.any(1)
        rows = np.flatnonzero(ok)
        lanes = ids[ok]
        feasible[lanes] = True
        applied[lanes] = goals[rows,best[ok]]
        selected[lanes] = distance[rows,best[ok]]
        kind[lanes] = np.where(applied[lanes,0]==desired[lanes,0],'turn','reduce')
    fallback = np.flatnonzero(~feasible)
    if len(fallback):
        applied[fallback] = 0.
        kind[fallback] = 'brake'
        selected[fallback] = evaluate(fallback,applied[fallback,None])[0][:,0]
        trial_count[fallback] += 1
    return applied,dict(kind=kind,feasible=feasible,evaluated=np.ones(n,bool),
                       original_clearance=original,clearance=selected,candidates=trial_count,
                       safe_candidates=valid_count,unknown=unknown)
