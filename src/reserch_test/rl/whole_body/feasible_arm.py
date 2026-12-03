"""FK-certified constrained target projection and consistent SO(3) IK.

No reward, drive, sensing, collision, or gripper logic lives here. Projection
minimizes task error ON the height/roll manifold: hard constraints are checked
after every retraction, never approximated by large least-squares weights.
"""
import time
import numpy as np
from .arm import transform, rpy, rotation_log
from .motion import PoseTrajectory
from ...manipulator_environment import wrap_angle


def pose5(t):
    return np.r_[t[:3, 3], rpy(t[:3, :3])[1:]]


def geometric_jacobian(arm, q):
    t=np.eye(4);axes=[];origins=[];i=0
    from ...mobile_manipulator_2d import MobileManipulator2D
    for joint in arm.chain:
        t=t@joint['origin']
        if joint['type']!='fixed':
            origins.append(t[:3,3].copy());axes.append(t[:3,:3]@joint['axis'])
            m=np.eye(4);m[:3,:3]=MobileManipulator2D._axis_rotation(joint['axis'],q[i]);t=t@m;i+=1
    return t,np.vstack((np.column_stack([np.cross(a,t[:3,3]-o) for a,o in zip(axes,origins)]),np.array(axes).T))


def euler_jacobian(t, geometric):
    _,pitch,yaw=rpy(t[:3,:3]);cp=np.cos(pitch)
    if abs(cp)<1e-5:raise ValueError('Euler singularity: constraint chart unavailable')
    cy,sy=np.cos(yaw),np.sin(yaw)
    inverse=np.array([[cy/cp,sy/cp,0],[-sy,cy,0],[cy*np.tan(pitch),sy*np.tan(pitch),1]])
    return inverse@geometric[3:]


def log_error_jacobian(error,geometric):
    """Negative derivative of log(R_target R_actual.T), right Jacobian inverse."""
    v=error[3:];theta=np.linalg.norm(v)
    skew=np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]])
    coefficient=1/12 if theta<1e-5 else 1/theta**2-np.cos(theta/2)/(2*theta*np.sin(theta/2))
    inverse=np.eye(3)+.5*skew+coefficient*(skew@skew)
    return np.vstack((geometric[:3],inverse@geometric[3:]))


class PoseProjector:
    def __init__(self,arm):
        self.arm=arm;self.c=arm.config

    def constraint(self,q):
        t,j=geometric_jacobian(self.arm,q);ej=euler_jacobian(t,j)
        return np.array([t[2,3]-self.c.ee_height,wrap_angle(rpy(t[:3,:3])[0])]),np.vstack((j[2],ej[0]))

    def certified(self,q):
        if not np.isfinite(q).all() or np.any(q<self.arm.lower) or np.any(q>self.arm.upper):return False
        try:e,_=self.constraint(q)
        except ValueError:return False
        return bool(abs(e[0])<=self.c.projection_height_tolerance and abs(e[1])<=self.c.projection_roll_tolerance)

    def retract(self,q):
        q=np.clip(np.array(q,float),self.arm.lower,self.arm.upper)
        for _ in range(16):
            try:e,j=self.constraint(q)
            except ValueError:return None
            if abs(e[0])<=self.c.projection_height_tolerance and abs(e[1])<=self.c.projection_roll_tolerance:return q
            step=-j.T@np.linalg.solve(j@j.T+1e-10*np.eye(2),e)
            step*=min(1.,.15/max(np.linalg.norm(step),1e-15))
            for scale in (1.,.5,.25,.1):
                trial=np.clip(q+scale*step,self.arm.lower,self.arm.upper)
                try:trial_e,_=self.constraint(trial)
                except ValueError:continue
                if np.linalg.norm(trial_e)<np.linalg.norm(e):q=trial;break
            else:return None
        return q if self.certified(q) else None

    def project(self,desired,previous,warm=None,iterations=None):
        begin=time.perf_counter();desired=np.asarray(desired,float)
        if desired.shape!=(5,) or not np.isfinite(desired).all():raise ValueError('finite xyz/pitch/yaw target required')
        # The requested z is diagnostic input; the configured fixed z is hard.
        weights=np.array([1.,1.,self.c.projection_orientation_weight,self.c.projection_orientation_weight])
        def task(q):
            t,j=geometric_jacobian(self.arm,q);angles=rpy(t[:3,:3]);ej=euler_jacobian(t,j)
            e=np.array([t[0,3]-desired[0],t[1,3]-desired[1],wrap_angle(angles[1]-desired[3]),wrap_angle(angles[2]-desired[4])])
            return e,np.vstack((j[:2],ej[1:]))
        best=None;best_score=float('inf');count=0
        seeds=[previous] if warm is None else [warm,previous]
        if len(seeds)==2 and np.allclose(seeds[0],seeds[1],atol=1e-12,rtol=0):seeds=seeds[:1]
        for seed in seeds:
            q=self.retract(seed)
            if q is None:continue
            for _ in range(iterations or self.c.projection_iterations):
                count+=1;e,j=task(q);_,cj=self.constraint(q)
                # Tangent nullspace of exact height/roll equality constraints.
                _,_,vh=np.linalg.svd(cj,full_matrices=True);n=vh[2:].T
                a=(j*weights[:,None])@n;b=e*weights
                step=-n@np.linalg.solve(a.T@a+1e-5*np.eye(3),a.T@b)
                step*=min(1.,.15/max(np.linalg.norm(step),1e-15))
                if np.linalg.norm(step)<1e-7:break
                score=np.linalg.norm(b)
                for scale in (1.,.5,.25,.1):
                    trial=self.retract(q+step*scale)
                    if trial is not None and np.linalg.norm(task(trial)[0]*weights)<score-1e-10:q=trial;break
                else:break
            score=float(np.linalg.norm(task(q)[0]*weights))
            # Ties prefer the first (continuous warm) branch.
            if score<best_score-1e-9:best=q.copy();best_score=score
        accepted=best is not None and self.certified(best)
        q=best if accepted else np.array(previous,float).copy();t=self.arm.fk(q);p=pose5(t)
        difference=np.r_[p[:3]-desired[:3],wrap_angle(p[3]-desired[3]),wrap_angle(p[4]-desired[4])]
        return dict(accepted=bool(accepted),status='certified' if accepted else 'projection_numerical_failure',q=q,pose=p,transform=t,
            position_change_m=float(np.linalg.norm(difference[:3])),pitch_change_rad=float(difference[3]),yaw_change_rad=float(difference[4]),
            height_error_m=float(t[2,3]-self.c.ee_height),roll_error_rad=float(rpy(t[:3,:3])[0]),
            pose_difference=difference,iterations=count,seconds=time.perf_counter()-begin)


class ConsistentIK:
    """Adaptive-damping SO(3) solver: same position/SO(3) errors for stopping
    and acceptance. A certified FK witness is a valid additional initial value,
    not a successful solve fabricated from an unverified Cartesian target.
    """
    def __init__(self,arm):self.arm=arm;self.c=arm.config

    def solve(self,target,previous,witness=None,multistart=True):
        begin=time.perf_counter();target=np.asarray(target,float)
        if target.shape!=(4,4) or not np.isfinite(target).all():raise ValueError('finite target transform required')
        outside=np.linalg.norm(target[:3,3]-self.arm.mount[:3,3])>self.arm.outer_radius+1e-9
        def error(q):
            t=self.arm.fk(q)
            return np.r_[target[:3,3]-t[:3,3],rotation_log(target[:3,:3]@t[:3,:3].T)]
        def ok(e):return np.linalg.norm(e[:3])<=self.c.consistent_ik_position_tolerance and np.linalg.norm(e[3:])<=self.c.consistent_ik_orientation_tolerance
        def accepted_q(q,e):
            return ok(e) and (witness is None or PoseProjector(self.arm).certified(q))
        seeds=[np.asarray(previous,float)]
        if witness is not None:
            candidate=np.asarray(witness,float)
            if np.any(candidate<self.arm.lower) or np.any(candidate>self.arm.upper) or not ok(error(candidate)):
                raise ValueError('IK witness fails FK verification')
            # Previous actual q is always tried first. The witness branch is
            # used only if a local solve fails; it is recorded explicitly.
            seeds.append(candidate)
        if multistart and witness is None:
            seeds.append(np.array(self.c.initial_q))
            seeds.extend(np.random.default_rng(971).uniform(self.arm.lower,self.arm.upper,(30,5)))
            # Uniform random starts undersample folded configurations near the
            # operational shoulder bounds. Cover those branches explicitly.
            from itertools import product
            for shoulder,fold,elbow,twist in product((-1.5,1.5),(-1.,1.),(-1.5,1.5),(-1.5,1.5)):
                bend=self.arm.lower[1]+.15 if fold<0 else self.arm.upper[1]-.15
                seeds.append(np.clip([shoulder,bend,elbow,twist,0.],self.arm.lower,self.arm.upper))
        weights=np.array([1.,1.,1.,.25,.25,.25]);best=None;best_norm=float('inf');used=0;source=-1;accepted=False
        for source,seed in enumerate(seeds if not outside else seeds[:1]):
            q=np.clip(seed,self.arm.lower,self.arm.upper);damping=1e-3
            budget=min(12,self.c.consistent_ik_iterations) if witness is not None and source==0 else self.c.consistent_ik_iterations
            for _ in range(0 if outside else budget):
                used+=1;e=error(q);norm=float(np.linalg.norm(e*weights))
                if norm<best_norm:best=q.copy();best_norm=norm
                if accepted_q(q,e):accepted=True;break
                t,j=geometric_jacobian(self.arm,q)
                # Exact local derivative of the same SO(3)-log residual used
                # by both the objective and acceptance (including large errors).
                a=log_error_jacobian(e,j)*weights[:,None]
                step=np.linalg.solve(a.T@a+damping*np.eye(5),a.T@(e*weights))
                step*=min(1.,.45/max(np.linalg.norm(step),1e-15))
                for scale in (1.,.5,.25,.1,.025):
                    candidate=np.clip(q+scale*step,self.arm.lower,self.arm.upper)
                    if np.linalg.norm(error(candidate)*weights)<norm:
                        q=candidate;damping=max(1e-8,damping*.5);break
                else:
                    damping*=10
                    if damping>1e4:break
            e=error(q)
            if accepted_q(q,e) and not outside:accepted=True;best=q.copy();break
            if np.linalg.norm(e*weights)<best_norm:best=q.copy();best_norm=float(np.linalg.norm(e*weights))
        if best is None:best=np.array(previous,float).copy()
        e=error(best);angles=rpy(self.arm.fk(best)[:3,:3]);ta=rpy(target[:3,:3])
        return dict(q=best.copy() if accepted else np.array(previous,float).copy(),candidate_q=best,accepted=bool(accepted),
            status='outside_bound' if outside else 'converged' if accepted else 'numerical_failure',
            position_error_m=float(np.linalg.norm(e[:3])),orientation_error_rad=float(np.linalg.norm(e[3:])),
            roll_residual_rad=float(wrap_angle(angles[0]-ta[0])),
            pitch_yaw_error_rad=float(np.linalg.norm([wrap_angle(angles[1]-ta[1]),wrap_angle(angles[2]-ta[2])])),
            seed_index=source,iterations=used,seconds=time.perf_counter()-begin)


class FeasibleArmController:
    """Project raw -> Cartesian slew -> reproject -> IK -> existing joint slew.

    Keeps a separate Cartesian proposal state and FK-certified executed reference.
    Projection is not assumed to preserve Cartesian acceleration bounds: a dynamic
    acceptance gate checks final reference velocity/acceleration at every sample.
    If no candidate satisfies the gate, a certified previous reference is held
    and that exceptional reference stop is explicitly flagged (joint slew still
    enforces the actual joint velocity/acceleration constraints).
    """
    def __init__(self,arm,q,projection=True,improved_ik=True):
        self.arm=arm;self.c=arm.config;self.use_projection=projection;self.use_ik=improved_ik
        self.projector=PoseProjector(arm);self.solver=ConsistentIK(arm)
        initial=self.projector.project(pose5(arm.fk(q)),q,iterations=2)
        if projection and not initial['accepted']:raise ValueError('No certified initial arm reference')
        self.reference_q=initial['q'] if projection else np.array(q,float).copy()
        self.pose=pose5(arm.fk(self.reference_q));self.velocity=np.zeros(5)
        if not projection:self.pose[2]=self.c.ee_height
        self.reference_rotation=arm.fk(self.reference_q)[:3,:3].copy();self.angular_velocity=np.zeros(3)
        self.planner=PoseTrajectory(self.pose,self.c);self.cached_target=None;self.projected=None

    def step(self,raw,actual_q,dt):
        begin=time.perf_counter();raw=np.array(raw,float)
        if self.cached_target is None or not np.array_equal(raw,self.cached_target):
            self.projected=self.projector.project(raw,actual_q,self.reference_q) if self.use_projection else None
            self.cached_target=raw.copy()
        target=self.projected['pose'] if self.use_projection and self.projected['accepted'] else raw
        projection_failed=self.use_projection and not self.projected['accepted']
        proposed,pv,pa=self.planner.step(target,dt)
        final=self.projector.project(proposed,self.reference_q,self.reference_q,iterations=12) if self.use_projection else None
        if self.use_projection:
            final_ok=bool(not projection_failed and final['accepted'])
            target_t=final['transform'] if final_ok else self.arm.fk(self.reference_q)
            witness=final['q'] if final_ok else self.reference_q.copy()
            command=pose5(target_t)
        else:
            final_ok=True;command=proposed.copy();target_t=transform(command[:3],(0,*command[3:]));witness=None
        # Small-step backtracking limits re-projection jumps. At each trial,
        # retraction restores height/roll; interpolation alone isn't certified.
        gate_ok=not self.use_projection
        def dynamic_ok(t,p):
            delta=p-self.pose;delta[3:]=[wrap_angle(x) for x in delta[3:]]
            v=delta/dt;a=(v-self.velocity)/dt
            w=rotation_log(t[:3,:3]@self.reference_rotation.T)/dt
            alpha=(w-self.angular_velocity)/dt
            return (np.linalg.norm(v[:3])<=self.c.ee_speed+1e-9 and
                    np.linalg.norm(w)<=self.c.ee_angular_speed+1e-9 and
                    np.linalg.norm(a[:3])<=self.c.ee_acceleration+1e-9 and
                    np.linalg.norm(alpha)<=self.c.ee_angular_acceleration+1e-9)
        if self.use_projection and final_ok:
            for scale in (*[2.**(-i) for i in range(15)],0.):
                q=self.projector.retract(self.reference_q+scale*(witness-self.reference_q))
                if q is None:continue
                tt=self.arm.fk(q);p=pose5(tt);delta=p-self.pose;delta[3:]=[wrap_angle(x) for x in delta[3:]]
                if dynamic_ok(tt,p):
                    target_t=tt;command=p;witness=q;gate_ok=True;break
        if self.use_projection and final_ok and not gate_ok:
            # Continue/brake along the previous feasible tangent instead of
            # abruptly zeroing a moving reference when the pursuit direction
            # changes. Every braking candidate is retracted and checked too.
            for scale in (1.,.98,.95,.9,.8,.5,0.):
                prediction=self.pose+self.velocity*dt*scale
                candidate=self.projector.project(prediction,self.reference_q,self.reference_q,iterations=8)
                if not candidate['accepted']:continue
                p=candidate['pose'];delta=p-self.pose;delta[3:]=[wrap_angle(x) for x in delta[3:]]
                if dynamic_ok(candidate['transform'],p):
                    target_t=candidate['transform'];command=p;witness=candidate['q'];gate_ok=True;break
        held=bool(self.use_projection and (not final_ok or not gate_ok))
        if held:
            target_t=self.arm.fk(self.reference_q);command=pose5(target_t);witness=self.reference_q.copy()
        if self.use_ik:
            ik=self.solver.solve(target_t,actual_q,witness=witness,multistart=False)
        else:
            ik=self.arm.solve(command,actual_q)
        if projection_failed or held:
            ik={**ik,'q':np.array(actual_q,float).copy(),'accepted':False,'status':'projection_hold' if projection_failed else 'reference_limit_hold'}
        delta=command-self.pose;delta[3:]=[wrap_angle(x) for x in delta[3:]]
        velocity=delta/dt;acceleration=(velocity-self.velocity)/dt
        angular_velocity=rotation_log(target_t[:3,:3]@self.reference_rotation.T)/dt
        angular_acceleration=(angular_velocity-self.angular_velocity)/dt
        self.reference_rotation=target_t[:3,:3].copy();self.angular_velocity=angular_velocity.copy()
        self.pose=command;self.velocity=velocity
        if self.use_projection and not held:self.reference_q=witness.copy()
        if self.use_projection:
            # Feed the feasible reference state back to the planner: an
            # unconstrained hidden proposal must not run ahead of execution.
            self.planner.pose=command.copy();self.planner.velocity=velocity.copy()
        return dict(ik=ik,command=command,velocity=velocity,acceleration=acceleration,raw=raw,
                    projected=self.projected,smoothed=proposed,post_projection=final,
                    projection_failed=bool(projection_failed),reference_hold=held,
                    reference_acceleration_exception=bool(held and np.linalg.norm(acceleration)>1e-8),
                    angular_velocity=angular_velocity,angular_acceleration=angular_acceleration,
                    seconds=time.perf_counter()-begin)
