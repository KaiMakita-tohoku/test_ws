"""Velocity/acceleration-limited trajectories. No first-order filtering claims."""
import numpy as np
from ...manipulator_environment import wrap_angle


def cap_norm(value,limit):
    return value*min(1.,limit/max(float(np.linalg.norm(value)),1e-15))


class PoseTrajectory:
    """State-continuous commands with vector speed/acceleration bounds.

    Position uses piecewise constant acceleration/trapezoidal integration.
    Target changes can cause bounded overshoot; targets are never snapped to.
    Orientation tracks pitch/unwrapped yaw. Roll is commanded exactly zero.
    """
    def __init__(self,pose,config):
        self.pose=np.array(pose,dtype=float);self.velocity=np.zeros(5);self.config=config

    def step(self,target,dt):
        target=np.array(target,dtype=float)
        if target.shape!=(5,) or not np.isfinite(target).all() or not np.isfinite(dt) or dt<=0:raise ValueError('finite pose and positive dt required')
        target[4]=self.pose[4]+wrap_angle(target[4]-self.pose[4])
        acceleration=np.zeros(5)
        angular_speed=min(self.config.ee_angular_speed,np.sqrt(self.config.ee_angular_acceleration))
        # For Rz(yaw)Ry(pitch), physical angular acceleration also includes
        # pitch_dot*yaw_dot. Reserve its worst-case contribution explicitly.
        angular_acceleration=np.sqrt(self.config.ee_angular_acceleration**2-angular_speed**4/4)
        for indices,vmax,amax in ((np.array([0,1,2]),self.config.ee_speed,self.config.ee_acceleration),
                                   (np.array([3,4]),angular_speed,angular_acceleration)):
            error=target[indices]-self.pose[indices];distance=np.linalg.norm(error)
            desired=error/max(distance,1e-15)*min(vmax,np.sqrt(2*amax*distance))
            change=cap_norm(desired-self.velocity[indices],amax*dt)
            acceleration[indices]=change/dt
        old=self.velocity.copy();self.velocity+=acceleration*dt
        self.pose+=(old+self.velocity)*dt/2
        return self.pose.copy(),self.velocity.copy(),acceleration


class JointTrajectory:
    """Semi-implicit joint slew with braking-distance viability at bounds."""
    def __init__(self,q,lower,upper,speed,acceleration):
        self.q=np.array(q,dtype=float);self.velocity=np.zeros(len(q))
        self.lower=np.array(lower);self.upper=np.array(upper);self.speed=speed;self.acceleration=acceleration

    def step(self,target,dt):
        if not np.isfinite(target).all() or not np.isfinite(dt) or dt<=0:raise ValueError('finite joints and positive dt required')
        target=np.clip(target,self.lower,self.upper);error=target-self.q;a=self.acceleration
        desired=np.sign(error)*np.minimum(self.speed,np.sqrt(2*a*abs(error)))
        next_v=self.velocity+np.clip(desired-self.velocity,-a*dt,a*dt)
        upper=-a*dt+np.sqrt((a*dt)**2+2*a*np.maximum(self.upper-self.q,0))
        lower=-a*dt+np.sqrt((a*dt)**2+2*a*np.maximum(self.q-self.lower,0))
        next_v=np.clip(next_v,-lower,upper)
        acceleration=(next_v-self.velocity)/dt
        self.q+=next_v*dt;self.velocity=next_v
        return self.q.copy(),self.velocity.copy(),acceleration
