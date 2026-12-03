"""Endpoint projection only; CPU/CUDA whole-trajectory checks stay unchanged."""
import numpy as np

def prepare_replan(arm,target):
    """Preserve swivel while jointly restricting height-coupled bend/twist.

    The verified height manifold is independent of the swivel coordinate.
    This selects a candidate endpoint, not an accepted trajectory. The caller
    still creates a C2 quintic from the current q/v/a and certifies it in full.
    """
    c=arm.config;requested=np.array(target,dtype=float)
    if requested.shape!=(3,) or not np.isfinite(requested).all():raise ValueError('Three finite joint targets required')
    arm.target=requested.copy();origin=arm.reference.q.copy()
    desired=np.clip(requested,arm.lower,arm.upper);goal=desired.copy()
    # The independent action limits can be wider than the URDF swivel bounds.
    lower=max(float(arm.lower[0]),float(arm.model.lower[0]))
    upper=min(float(arm.upper[0]),float(arm.model.upper[0]))
    if lower>upper:raise ValueError('No common swivel interval')
    goal[0]=np.clip(goal[0],lower,upper)
    arm.projection_rejections=[]
    if not np.array_equal(requested,desired):arm.projection_rejections.append('action_bounds')
    if goal[0]!=desired[0]:arm.projection_rejections.append('swivel_bounds')
    bend_twist_scale=1.
    try:arm.kin.full(goal)
    except ValueError as error:
        arm.projection_rejections.append(str(error))
        anchor=origin.copy();anchor[0]=goal[0]
        # Never substitute an unchecked anchor if geometry assumptions change.
        arm.kin.full(anchor)
        direction=desired[1:]-origin[1:]
        lo=0.;hi=1.;feasible=anchor.copy()
        for _ in range(24):
            scale=(lo+hi)/2;candidate=anchor.copy()
            candidate[1:]=origin[1:]+direction*scale
            try:arm.kin.full(candidate)
            except ValueError:hi=scale
            else:lo=scale;feasible=candidate
        bend_twist_scale=.9*lo;inset=anchor.copy()
        inset[1:]=origin[1:]+direction*bend_twist_scale
        try:arm.kin.full(inset)
        except ValueError:bend_twist_scale=lo;goal=feasible
        else:goal=inset
        requested_feasible=False
    else:requested_feasible=bool(np.array_equal(requested,goal))
    # Keep the legacy scalar informative: zero now means no coordinate moves.
    # Per-component scales expose bend/twist restriction even as swivel moves.
    direction=desired-origin;kept=goal-origin
    scales=np.divide(kept,direction,out=np.ones(3),where=np.abs(direction)>1e-12)
    scales=np.clip(scales,0.,1.)
    distance=float(np.linalg.norm(direction))
    arm.goal_projection_scale=min(1.,float(np.linalg.norm(kept))/distance) if distance>1e-12 else 1.
    arm.goal_projection_scales=scales
    arm.bend_twist_projection_scale=float(bend_twist_scale)
    arm.requested_goal_feasible=requested_feasible
    # Revalidate the final combined endpoint; this does not replace certification.
    delta=abs(arm.kin.full(goal)-arm.q)
    duration=max(.12,float(max(1.95*delta/c.joint_speed)),float(np.sqrt(max(6.*delta/c.joint_acceleration))))
    return requested,goal,duration
