"""C2 online references on the analytic height manifold.

Every accepted finite plan is interval-checked over its entire remaining
duration. An unsuccessful replan continues the previous safe plan; it never
instantaneously freezes a moving arm. No IK is used by the PPO control path.
"""
from types import SimpleNamespace
from time import perf_counter
import numpy as np
from .twist_kinematics import TwistKinematics
from .intervals import Interval as I


class Quintic:
    def __init__(self,u,v,a,target,duration):
        self.duration=duration;self.goal=np.array(target);self.coeff=np.zeros((6,3))
        self.coeff[0]=u;self.coeff[1]=np.array(v)*duration;self.coeff[2]=np.array(a)*duration**2/2
        rhs=np.vstack((target-self.coeff[:3].sum(0),-self.coeff[1]-2*self.coeff[2],-2*self.coeff[2]))
        self.coeff[3:]=np.linalg.solve(np.array([[1.,1.,1.],[3.,4.,5.],[6.,12.,20.]]),rhs)

    def at(self,t):
        x=np.clip(t/self.duration,0,1);c=self.coeff
        return (sum(c[i]*x**i for i in range(6)),
                sum(i*c[i]*x**(i-1) for i in range(1,6))/self.duration,
                sum(i*(i-1)*c[i]*x**(i-2) for i in range(2,6))/self.duration**2)

    def bounds(self,start,end):
        # The polynomial and its stationary points do not change during recursive
        # interval subdivision. Solve each derivative's roots once per plan,
        # lazily, after the inexpensive rejection checks have passed.
        if not hasattr(self,'_bound_polynomials'):
            self._bound_polynomials=[]
            for order in range(3):
                group=[]
                for joint in range(3):
                    c=self.coeff[:,joint].copy()
                    for _ in range(order):c=np.arange(1,len(c))*c[1:]
                    derivative=np.arange(1,len(c))*c[1:]
                    roots=np.polynomial.polynomial.polyroots(derivative) if np.any(abs(derivative)>1e-14) else []
                    group.append((c,[r.real for r in roots if abs(r.imag)<1e-9]))
                self._bound_polynomials.append(group)
        lo=start/self.duration;hi=end/self.duration;output=[]
        for order,polynomials in enumerate(self._bound_polynomials):
            group=[]
            for c,roots in polynomials:
                points=[lo,hi,*[r for r in roots if lo<r<hi]]
                values=np.polynomial.polynomial.polyval(points,c)/self.duration**order
                group.append(I.rounded(float(min(values)),float(max(values))))
            output.append(group)
        return output


class TwistArm:
    def __init__(self,c):
        self.config=c;self.kin=TwistKinematics(c);self.model=self.kin.model
        self.lower=self.kin.lower;self.upper=self.kin.upper
        self.speed=np.full(3,c.joint_speed);self.acceleration=np.full(3,c.joint_acceleration)
        self.reset(c.initial_arm)

    def reset(self,q,velocity=None,acceleration=None):
        q=np.array(q,float);v=np.zeros(3) if velocity is None else np.array(velocity,float)
        a=np.zeros(3) if acceleration is None else np.array(acceleration,float)
        self.reference=SimpleNamespace(q=q.copy(),velocity=v.copy(),acceleration=a.copy())
        self.q,self.qd,self.qdd=self.kin.motion(q,v,a)
        if max(abs(self.qd))>self.config.joint_speed+1e-8 or max(abs(self.qdd))>self.config.joint_acceleration+1e-8:raise ValueError('invalid initial full-joint velocity/acceleration')
        self.target=q.copy();self.accepted_target=q.copy();self.plan=None;self.elapsed=0.;self.last_requested=None
        self.audit={'replan_accepted':True,'continuing_safe_plan':False,'target_restriction_rad':0.,'velocity_restriction_rad_s':0.,'acceleration_restriction_rad_s2':0.,'replan_attempts':0}
        if max(abs(v))>1e-10:
            for duration in np.geomspace(.12,self.config.reference_max_seconds,18):
                goal=q+v*duration/2+a*duration**2/12
                plan=Quintic(q,v,a,goal,float(duration))
                if self.certify(plan)[0]:
                    self.plan=plan;self.accepted_target=goal;break
            else:raise ValueError('no certified braking continuation from supplied moving state')

    @property
    def remaining(self):return 0. if self.plan is None else max(0.,self.plan.duration-self.elapsed)

    def full(self,u):return self.kin.full(u)

    def certify(self,plan):
        c=self.config
        # Cheap actual-derivative rejection before interval subdivision.
        for time in np.linspace(0,plan.duration,13):
            try:q,v,a=self.kin.motion(*plan.at(time))
            except ValueError:return False,0
            if max(abs(v))>c.joint_speed+1e-9 or max(abs(a))>c.joint_acceleration+1e-9:return False,0
        segments=0
        def visit(lo,hi,depth):
            nonlocal segments
            segments+=1
            try:
                u,v,a=plan.bounds(lo,hi)
                independent=all(u[i].inside(self.lower[i]-1e-10,self.upper[i]+1e-10) for i in range(3))
                if not independent:raise ValueError('independent interval')
                full,vel,acc=self.kin.enclosure(u,v,a,plan.at((lo+hi)/2)[0])
                valid=(all(x.inside(-c.joint_speed-1e-9,c.joint_speed+1e-9) for x in vel) and
                    all(x.inside(-c.joint_acceleration-1e-9,c.joint_acceleration+1e-9) for x in acc) and
                    all(full[i].inside(self.model.lower[i]-1e-10,self.model.upper[i]+1e-10) for i in range(5)))
                if valid:return True
            except ValueError:pass
            if depth>=c.reference_max_depth:return False
            middle=(lo+hi)/2
            return visit(lo,middle,depth+1) and visit(middle,hi,depth+1)
        return visit(0.,plan.duration,0),segments

    def prepare_replan(self,target):
        from ...arm_projection import prepare_replan
        return prepare_replan(self,target)

    def finish_replan(self,requested,goal,accepted,attempts,segments,start):
        c=self.config
        ideal=np.clip((goal-self.reference.q)/c.dt,-c.joint_speed,c.joint_speed)
        self._velocity_intent=ideal;self._acceleration_intent=(ideal-self.reference.velocity)/c.dt
        self.audit={'replan_accepted':accepted,'continuing_safe_plan':not accepted,
            'target_restriction_rad':float(np.linalg.norm(requested-self.accepted_target)),
            'velocity_restriction_rad_s':float(np.linalg.norm(ideal-self.reference.velocity)),
            'acceleration_restriction_rad_s2':float(np.linalg.norm((ideal-self.reference.velocity)/c.dt-self.reference.acceleration)),
            'replan_attempts':attempts,'certification_segments':segments,'accepted_duration_s':self.remaining,
            'planning_seconds':perf_counter()-start,
            'goal_projection_scale':self.goal_projection_scale,
            'requested_goal_feasible':self.requested_goal_feasible,
            'goal_projection_scales':self.goal_projection_scales.tolist(),
            'swivel_projection_scale':float(self.goal_projection_scales[0]),
            'bend_twist_projection_scale':self.bend_twist_projection_scale,
            'projected_goal_rad':np.array(goal).tolist(),
            'projection_rejections':list(getattr(self,'projection_rejections',[])),
            'projection_method':'independent_swivel_coupled_bend_twist'}

    def replan(self,target):
        start=perf_counter();requested,goal,duration=self.prepare_replan(target)
        accepted=False;attempts=0;segments=0
        while duration<=self.config.reference_max_seconds:
            attempts+=1
            plan=Quintic(self.reference.q,self.reference.velocity,self.reference.acceleration,goal,duration)
            valid,count=self.certify(plan);segments+=count
            if valid:
                self.plan=plan;self.elapsed=0.;self.accepted_target=goal.copy();accepted=True;break
            duration*=1.18
        self.finish_replan(requested,goal,accepted,attempts,segments,start)

    def peek(self,dt):
        if self.plan is None:return self.q.copy(),self.qd.copy(),self.qdd.copy()
        return self.kin.motion(*self.plan.at(min(self.plan.duration,self.elapsed+dt)))

    def step(self,target,dt):
        target=np.asarray(target,float)
        if target.shape!=(3,) or not np.isfinite(target).all() or not np.isfinite(dt) or dt<=0:raise ValueError('3 finite goals, positive dt')
        retry_at_rest=self.plan is None and np.linalg.norm(target-self.reference.q)>1e-7
        if self.last_requested is None or not np.allclose(target,self.last_requested,rtol=0,atol=1e-9) or retry_at_rest:
            self.replan(target);self.last_requested=target.copy()
        self.advance(dt)

    def advance(self,dt):
        """Advance an already planned reference; batch replanning calls this directly."""
        if self.plan is not None:
            self.elapsed=min(self.plan.duration,self.elapsed+dt)
            u,v,a=self.plan.at(self.elapsed);self.reference.q=u;self.reference.velocity=v;self.reference.acceleration=a
            self.q,self.qd,self.qdd=self.kin.motion(u,v,a)
            if self.remaining<1e-10:
                self.reference.velocity=np.zeros(3);self.reference.acceleration=np.zeros(3)
                self.q,self.qd,self.qdd=self.kin.motion(u,np.zeros(3),np.zeros(3));self.plan=None
        if max(abs(self.qd))>self.config.joint_speed+1e-8 or max(abs(self.qdd))>self.config.joint_acceleration+1e-8:raise RuntimeError('certified reference rate violation')
        self.audit.update(velocity_restriction_rad_s=float(np.linalg.norm(self._velocity_intent-self.reference.velocity)),
            acceleration_restriction_rad_s2=float(np.linalg.norm(self._acceleration_intent-self.reference.acceleration)),
            target_error_rad=float(np.linalg.norm(self.target-self.reference.q)),
            max_joint_speed_rad_s=float(max(abs(self.qd))),max_joint_acceleration_rad_s2=float(max(abs(self.qdd))))

    def fk(self):
        t,points=self.model.fk(self.q,True);tool=t[:3,3]+t[:3,0]*self.config.tool_offset
        if abs(tool[2]-self.config.height)>1e-8 or points[4,2]<tool[2]-1e-8:raise RuntimeError('height/elbow invariant')
        return tool,np.arctan2(t[1,0],t[0,0]),np.vstack((points,tool))
