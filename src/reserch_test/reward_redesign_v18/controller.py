"""Short C2 velocity segments with an interval-certified brake invariant."""
from time import perf_counter

import numpy as np

from .rl.planar_grasp.twist_arm import Quintic
from .velocity import VelocityPlan, ramp

EXTRA = 51
JERK_PER_ACCEL = 20.0  # design parameter in s^-1, not a hardware rating


def cubic(ref, jerk, dt):
    plan = object.__new__(Quintic)
    plan.duration = dt
    plan.coeff = np.zeros((6, 3))
    plan.coeff[:4] = [ref.q, ref.velocity*dt, ref.acceleration*dt**2/2, jerk*dt**3/6]
    plan.goal = plan.coeff.sum(axis=0)
    return plan


def peak_jerk(plan):
    # Both supported segment types have at most first-order jerk.
    c=plan.coeff
    assert not np.any(c[5])
    return float(np.max(abs(np.stack((6*c[3],6*c[3]+24*c[4])))) / plan.duration**3)


def rejection(arm, plan):
    """Label witnessed violations; leave interval-only rejections unresolved."""
    labels=set()
    for time in np.linspace(0,plan.duration,13):
        u,v,a=plan.at(time)
        if np.any(u<arm.lower-1e-10) or np.any(u>arm.upper+1e-10):
            labels.add('independent_angle')
        try:
            q,qd,qdd=arm.kin.motion(u,v,a)
        except ValueError:
            labels.add('manifold_or_branch')
            continue
        indices=[0,1,3]
        if any(q[i]<arm.model.lower[i]-1e-10 or q[i]>arm.model.upper[i]+1e-10 for i in (2,4)):
            labels.add('dependent_angle')
        for name,values,limit in [('speed',qd,arm.config.joint_speed),
                                  ('acceleration',qdd,arm.config.joint_acceleration)]:
            if np.any(abs(values[indices])>limit+1e-9):
                labels.add('independent_'+name)
            if np.any(abs(values[[2,4]])>limit+1e-9):
                labels.add('dependent_'+name)
    return sorted(labels or {'interval_or_unsampled'})


def update(arm, velocity, solved, *, variant='jerk', jerk_factor=JERK_PER_ACCEL):
    velocity=np.asarray(velocity,dtype=float)
    if velocity.shape!=(3,) or not np.isfinite(velocity).all():
        velocity=np.zeros(3)
        solved=False
    if not np.isfinite(jerk_factor) or jerk_factor<=0:
        raise ValueError('jerk_factor must be finite and positive')
    ref=arm.reference
    started=perf_counter()
    previous_fallback=arm.audit.get("fallback_seconds",0.)
    dt=arm.config.dt
    amax=arm.config.joint_acceleration
    jmax=jerk_factor*amax
    reasons=[]
    attempts=segments=0
    scale=0.
    accepted=None
    chosen=None
    attempted_jerk=None
    if solved and np.isfinite(velocity).all():
        # End-velocity inversion at fixed initial configuration. Limit terminal
        # acceleration and jerk jointly. The manifold certificate remains decisive.
        if variant=='jerk_average':
            requested=6*(velocity-ref.velocity-.5*ref.acceleration*dt)/dt**2
        else:
            requested=2*(velocity-ref.velocity-ref.acceleration*dt)/dt**2
        lo=np.maximum(-jmax,(-amax-ref.acceleration)/dt)
        hi=np.minimum(jmax,(amax-ref.acceleration)/dt)
        neutral=np.clip(-ref.acceleration/dt,lo,hi)
        nominal=np.clip(requested,lo,hi)
        for blend in (1.,.5,.2):
            attempts+=1
            if variant=='projected':
                end=ref.velocity+blend*(velocity-ref.velocity)
                first=ramp(ref.q,ref.velocity,ref.acceleration,end,dt)
                attempted_jerk=6*first.coeff[3]/dt**3
            else:
                attempted_jerk=neutral+blend*(nominal-neutral)
                first=cubic(ref,attempted_jerk,dt)
            if peak_jerk(first)>jmax+1e-8:
                reasons.append('prefix:jerk')
                continue
            ok,n=arm.certify(first)
            segments+=n
            if not ok:
                reasons.extend('prefix:'+label for label in rejection(arm,first))
                continue
            q,v,a=first.at(dt)
            duration=max(.24,2*np.max(abs(v))/amax,2*np.sqrt(np.max(abs(v))/jmax))
            for multiplier in (1.,1.35,1.8):
                brake=ramp(q,v,a,np.zeros(3),duration*multiplier)
                if peak_jerk(brake)>jmax+1e-8:
                    reasons.append('stop:jerk')
                    continue
                ok,n=arm.certify(brake)
                segments+=n
                if ok:
                    accepted=VelocityPlan(first,brake)
                    chosen=v
                    scale=blend
                    break
                reasons.extend('stop:'+label for label in rejection(arm,brake))
            if accepted is not None:
                break
    else:
        reasons.append('solver_unavailable')

    if accepted is not None:
        arm.plan=accepted
        arm.elapsed=0.
        arm.accepted_target=accepted.goal.copy()
    elif arm.plan is None and (np.max(abs(ref.velocity))>1e-9 or np.max(abs(ref.acceleration))>1e-9):
        raise RuntimeError('Moving reference has no certified stopping continuation')
    arm.target=ref.q+velocity*dt
    arm.goal_projection_scale=scale
    arm.goal_projection_scales=np.full(3,scale)
    arm.bend_twist_projection_scale=scale
    arm.requested_goal_feasible=bool(scale==1 and np.allclose(chosen,velocity,atol=1e-6))
    arm.projection_rejections=sorted(set(reasons))
    arm.finish_replan(arm.target.copy(),arm.accepted_target,accepted is not None,attempts,segments,started)
    arm._velocity_intent=velocity.copy()
    arm.audit.update(projection_method=variant,reference_fallback=accepted is None,
        certified_stop=arm.plan is not None, velocity_before_certificate=velocity.tolist(),
        velocity_after_certificate=None if chosen is None else chosen.tolist(),
        jerk_start=None if accepted is None else attempted_jerk.tolist(),
        peak_independent_jerk=None if accepted is None else max(peak_jerk(accepted.first),peak_jerk(accepted.brake)),
        jerk_limit=jmax, fallback_seconds=0. if accepted is not None else previous_fallback+dt)


def features(arm):
    """Shared normalized representation of the certified plan and elapsed time."""
    ref=arm.reference
    plan=arm.plan
    segments=[] if plan is None else ([plan.first,plan.brake] if isinstance(plan,VelocityPlan) else [plan])
    out=[*(ref.q/np.pi),*(ref.velocity/arm.config.joint_speed),
         *(ref.acceleration/arm.config.joint_acceleration)]
    for index in range(2):
        if index>=len(segments):
            out.extend([0.]*19)
        else:
            segment=segments[index]
            out.extend((segment.coeff/np.pi).flatten())
            out.append(segment.duration)
    out.extend((arm.elapsed if plan is not None else 0.,arm.remaining,
                float(arm.audit.get('reference_fallback',False)),float(len(segments))))
    return out


def tracking_metrics(requested, actual, fallback, dt):
    requested,actual=np.asarray(requested),np.asarray(actual)
    norms=np.linalg.norm(requested[:,:2],axis=1)
    speeds=np.linalg.norm(actual[:,:2],axis=1)
    active=(norms>.015)&(speeds>.005)
    dots=np.einsum('ij,ij->i',requested[:,:2],actual[:,:2])
    cosine=dots[active]/(norms[active]*speeds[active])
    longest=run=0
    for flag in fallback:
        run=run+1 if flag else 0
        longest=max(longest,run)
    return dict(mean_actual_ee_m_s=float(speeds.mean()),
        planar_rmse=float(np.linalg.norm(requested[:,:2]-actual[:,:2])/np.sqrt(len(speeds))),
        angular_rmse=float(np.sqrt(np.mean((requested[:,2]-actual[:,2])**2))),
        mean_cosine=float(cosine.mean()) if len(cosine) else None,
        reverse_fraction=float(np.mean(cosine<0)) if len(cosine) else None,
        valid_direction_pairs=int(active.sum()),fallback_fraction=float(np.mean(fallback)),
        longest_fallback_s=longest*dt)
