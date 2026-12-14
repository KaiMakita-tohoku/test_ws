"""Certified velocity proposals. Targets and selection use proprioception only."""
from pathlib import Path
from time import perf_counter
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'reward_redesign_v29'))
from runner29 import build as build29, SCALE as OLD_SCALE
from adapter29 import compensation

SCALES = ((.27,.27,.9), (.55,.45,1.4), (.80,.65,1.8), (1.0,.90,2.4))
DEFAULT = SCALES[2]


def candidate(arm, rate, duration, brake_factor=1.7):
    from single_pickplace.velocity import ramp, VelocityPlan
    ref = arm.reference
    first = ramp(ref.q, ref.velocity, ref.acceleration, rate, duration)
    q, v, a = first.at(duration)
    brake = ramp(q,v,a,np.zeros(3),max(.22,brake_factor*np.max(np.abs(rate))/arm.config.joint_acceleration))
    return VelocityPlan(first,brake)


def local_pose(g, arm, plan, elapsed, dt):
    q = arm.q if plan is None else arm.full(plan.at(min(elapsed+dt,plan.duration))[0])
    tool, yaw, _ = g.fk(g.tensor(q)[None])
    return np.r_[tool[0,:2].cpu().numpy(),float(yaw[0])]


def wrapped(x):
    return np.arctan2(np.sin(x),np.cos(x))


def select(arm, g, rate, solved, request, dt, *, details=False):
    started = perf_counter()
    ref = arm.reference
    plans = []
    attempts = []
    segments = 0
    generation = certification = selection = 0.
    if solved:
        base = local_pose(g,arm,None,0.,dt)
        # Finite proposals only. No monotonicity or convexity assumption.
        continuation = ref.velocity
        if arm.plan is not None:
            continuation = arm.plan.at(min(arm.elapsed+dt,arm.plan.duration))[1]
        proposals = ((1.,.20,1.7),(.65,.24,1.7),(.35,.30,1.7),
                     (.45,.28,2.1),(.18,.24,1.7),(.12,.34,2.1))
        for index,(blend,duration,brake_factor) in enumerate(proposals):
            t = perf_counter()
            end = ref.velocity+blend*(rate-ref.velocity) if index<3 else continuation+blend*(rate-continuation)
            plan = candidate(arm,end,duration,brake_factor)
            generation += perf_counter()-t
            reason = None
            for part, phase in ((plan.first,'ramp'),(plan.brake,'brake')):
                t = perf_counter()
                ok, n = arm.certify(part)
                certification += perf_counter()-t
                segments += n
                if not ok:
                    reason = phase
                    if details:
                        attempts.append(dict(candidate=index,phase=phase,duration=part.duration,segments=n,
                                             **explain(arm,part,n)))
                    break
            if reason:
                if not details:
                    attempts.append(dict(candidate=index,phase=reason))
                continue
            t = perf_counter()
            motion = local_pose(g,arm,plan,0.,dt)-base
            motion[2] = wrapped(motion[2])
            error = (motion/max(dt,1e-9)-request)*np.array([1.,1.,.2])
            plans.append((float(error@error),index,plan,end))
            selection += perf_counter()-t
    best=min(plans,key=lambda x:(x[0],x[1])) if plans else None
    extra=dict(generated=6 if solved else 0,rejected=len(attempts),accepted=len(plans),
               segments=segments,generation_s=generation,certification_s=certification,selection_s=selection,
               rejection_details=attempts,selected=None if best is None else best[1],total_s=perf_counter()-started)
    return best,extra


def explain(arm,plan,segments):
    """Report directly witnessed violations; interval uncertainty stays explicit."""
    for t in np.linspace(0,plan.duration,13):
        u,v,a=plan.at(t)
        violations=[]
        if np.any(u<arm.lower-1e-10):
            violations.append('independent_position_lower')
        if np.any(u>arm.upper+1e-10):
            violations.append('independent_position_upper')
        try:
            q,qd,qdd=arm.kin.motion(u,v,a)
        except ValueError as e:
            violations.append(str(e))
        else:
            for name,values,limit in [('speed',qd,arm.config.joint_speed),('acceleration',qdd,arm.config.joint_acceleration)]:
                for index in np.flatnonzero(abs(values)>limit+1e-9):
                    violations.append(f'{name}_joint{index}')
        if violations:
            return dict(first_sample_s=float(t),causes=';'.join(violations),evidence='sampled_violation')
    return dict(first_sample_s=None,causes='interval_unresolved' if segments else 'reason_unresolved',
                evidence='certificate_rejection')


def build(mode, n, scale=DEFAULT, *, detailed=False, device='cpu', training=False):
    if mode not in ('A','B','C','D'):
        raise ValueError(mode)
    model,env,cfg=build29('A' if mode=='A' else 'D',n,device,training,
                          scale=OLD_SCALE if mode=='B' else scale)
    if mode!='D':
        return model,env,cfg
    def update(ids, targets, substeps):
        begin=perf_counter()
        for i in ids:
            arm=env.references[i].arm
            if not env.local_updated[i]:
                rate = targets[i]
                request = env.workspace_command['requested'][i].cpu().numpy()
                duration = max(min(cfg.dt,float(env.episode_limit[i]-env.time[i])),1e-9)
                best, meta = select(arm,env.geometry,rate,env.local_solved[i],request,duration,details=detailed)
                if best:
                    _, idx, plan, end = best
                    arm.plan, arm.elapsed, arm.accepted_target = plan, 0., plan.goal.copy()
                    arm.goal_projection_scale=(1.,.65,.35,.45,.18,.12)[idx]
                else:
                    arm.goal_projection_scale=0.
                arm.goal_projection_scales=np.repeat(arm.goal_projection_scale,3)
                arm.bend_twist_projection_scale=arm.goal_projection_scale
                arm.requested_goal_feasible=bool(best and best[1]==0)
                arm.projection_rejections=[item['phase']+'_certificate' for item in meta['rejection_details']]
                arm.target=arm.reference.q+rate*cfg.dt
                arm.finish_replan(arm.target.copy(),arm.accepted_target,best is not None,
                                  meta['generated'],meta['segments'],begin)
                arm._velocity_intent=rate.copy()
                arm.audit.update(local_velocity=True,c2_v30=meta,reference_fallback=best is None,
                                 qp_fallback=not env.local_solved[i],velocity_before_certificate=rate.tolist(),
                                 velocity_after_certificate=end.tolist() if best else None)
                env.local_updated[i]=True
            arm.advance(float(substeps[i]))
        env.profile['cpu_arm_s']+=perf_counter()-begin
        env._read_arms()
    env._update_arm=update
    return model,env,cfg
