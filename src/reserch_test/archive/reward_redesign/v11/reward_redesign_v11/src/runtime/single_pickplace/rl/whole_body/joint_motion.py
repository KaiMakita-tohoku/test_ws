"""Joint-only reference generator with bounded capture of small target errors."""
import numpy as np
from .motion import JointTrajectory


class JointReference(JointTrajectory):
    def step(self,target,dt):
        if np.asarray(target).shape!=self.q.shape or not np.isfinite(target).all() or not np.isfinite(dt) or dt<=0:raise ValueError('finite joint target and positive dt required')
        target=np.clip(target,self.lower,self.upper);previous_q=self.q.copy();previous_v=self.velocity.copy()
        error=target-self.q;acc=self.acceleration
        # Discrete braking reserve: v*dt + v^2/(2*a) <= remaining distance.
        desired=np.sign(error)*np.minimum(self.speed,-acc*dt+np.sqrt((acc*dt)**2+2*acc*abs(error)))
        v=previous_v+np.clip(desired-previous_v,-acc*dt,acc*dt)
        upper=-acc*dt+np.sqrt((acc*dt)**2+2*acc*np.maximum(self.upper-self.q,0))
        lower=-acc*dt+np.sqrt((acc*dt)**2+2*acc*np.maximum(self.q-self.lower,0))
        v=np.clip(v,-lower,upper);q=previous_q+v*dt
        # Capture exactly only when the implied velocity AND its acceleration
        # satisfy bounds, and it can brake to zero on the next sample. This
        # prevents sqrt-braking limit cycles for float32 mapping roundoff.
        capture_v=(target-previous_q)/dt
        capture=(abs(capture_v)<=self.speed)&(abs(capture_v-previous_v)<=self.acceleration*dt)&(abs(capture_v)<=self.acceleration*dt)
        self.q=np.where(capture,target,q);self.velocity=np.where(capture,capture_v,v)
        return self.q.copy(),self.velocity.copy(),(self.velocity-previous_v)/dt
