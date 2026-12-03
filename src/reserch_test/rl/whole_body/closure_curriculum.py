"""Whole-object closure features and pure FK rejection initial states.

No IK, Pose projection, script trajectory, teacher action or policy fitting.
"""
import numpy as np
from .grasp import box_corners,region_overlap
from .arm import rpy


def features(core):
    c=core.config;relative=np.linalg.inv(core.ee_world())@core.object_world()
    corners=box_corners(relative[:3,3],relative[:3,:3],c.object_size)
    detector_low,detector_high,low,high=core.gripper.regions()
    lower=corners.min(0)-low;upper=high-corners.max(0);margin=np.minimum(lower,upper)
    width=min(float(np.ptp(corners[:,1])),c.gripper_opening)
    static_low=np.array([c.grasp_x[0],-width/2-.001,-c.grasp_height/2]);static_high=np.array([c.grasp_x[1],width/2+.001,c.grasp_height/2])
    static_margin=np.minimum(corners.min(0)-static_low,static_high-corners.max(0))
    orientation=float((relative[0,0]+relative[2,2])/2)
    orientation_ok=bool(relative[0,0]>=np.cos(c.grasp_angle_tolerance) and relative[2,2]>=np.cos(c.grasp_angle_tolerance))
    # A vertex-to-box distance is an upper bound on true OBB/box distance;
    # accepting it <= threshold cannot admit a geometrically distant object.
    gap=np.maximum(np.maximum(detector_low-corners,corners-detector_high),0.)
    return dict(margin=margin,lower_margin=lower,upper_margin=upper,static_margin=static_margin,
        contained=bool(np.all(margin>=-1e-9)),static_contained=bool(np.all(static_margin>=-1e-9) and orientation_ok),
        detector_overlap=bool(region_overlap(corners,relative[:3,:3],detector_low,detector_high)),
        detector_gap=float(np.linalg.norm(gap,axis=1).min()),orientation=orientation,orientation_ok=orientation_ok,
        object_relative=relative[:3,3],object_relative_rpy=rpy(relative[:3,:3]))


def closure_rewards(config,before,after,active,dt):
    if not active:return {f'closing_{kind}_{axis}':0. for kind in ('progress','deficit') for axis in 'xyz'}|{'closing_orientation':0.}
    scales=np.array(config.containment_scales);limit=config.containment_clip;r=config.joint_rewards
    old=np.clip(before['margin']/scales,-limit,1.);new=np.clip(after['margin']/scales,-limit,1.)
    deficit=np.clip(-after['margin']/scales,0.,limit)
    result={}
    for i,axis in enumerate('xyz'):
        result['closing_progress_'+axis]=float(getattr(r,'closing_progress_'+axis)*(new[i]-old[i]))
        result['closing_deficit_'+axis]=-float(getattr(r,'closing_deficit_'+axis)*deficit[i]**2*dt)
    result['closing_orientation']=-float(r.closing_orientation*(1-np.clip(after['orientation'],-1,1))*dt)
    return result


def describe(core,attempts=0):
    f=features(core)
    return dict(phase=core.config.curriculum_phase,attempts=attempts,q=core.joints.q.tolist(),qd=core.joints.velocity.tolist(),
        object_relative=f['object_relative'].tolist(),margin=f['margin'].tolist(),static_margin=f['static_margin'].tolist(),
        static_contained=f['static_contained'],detector_overlap=f['detector_overlap'],gripper=core.gripper.state,
        closing_progress=float(core.gripper.progress),close_seconds=core.config.close_seconds,
        generator='normal_config' if core.config.curriculum_phase=='C' else 'FK_joint_rejection_no_teacher')


def sample_initial(core,rng):
    c=core.config;base=core.base_transform();original_q=core.joints.q.copy()
    for attempt in range(1,c.curriculum_attempts+1):
        q=np.array(c.initial_q)+rng.uniform(c.curriculum_offsets_lower,c.curriculum_offsets_upper)
        if np.any(q<core.arm.lower) or np.any(q>core.arm.upper):continue
        core.joints.q=q;f=features(core)
        if f['static_contained'] or not f['orientation_ok']:continue
        if c.curriculum_phase=='A':
            if not f['detector_overlap'] or np.any(f['static_margin']<c.curriculum_margin_lower) or f['static_margin'].min()>-c.curriculum_min_deficit:continue
        else:
            if f['detector_overlap'] or f['detector_gap']>c.curriculum_detector_gap:continue
        ee,points=core.arm.fk(q,points=True)
        if core.geometry.arm_contacts(points@base[:3,:3].T+base[:3,3]):continue
        if core.geometry.gripper_contacts(base@ee,core.gripper.opening,core.arm):continue
        # Stage 1 base has already been validated; arm and object were FK-tested.
        return q.copy(),attempt
    core.joints.q=original_q
    raise ValueError(f'No valid curriculum {c.curriculum_phase} state in {c.curriculum_attempts} FK samples; revise sampling bounds')
