"""Sensor/closing/geometric-hold interface; never asserts physical grasp."""
import numpy as np


def box_corners(centre,rotation,size):
    signs=np.array([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])
    return signs*np.asarray(size)/2@rotation.T+centre


def region_overlap(corners,object_rotation,lower,upper):
    region=box_corners((np.array(lower)+upper)/2,np.eye(3),np.array(upper)-lower)
    axes=[*np.eye(3),*object_rotation.T]
    axes.extend(np.cross(a,b) for a in np.eye(3) for b in object_rotation.T)
    for axis in axes:
        if np.linalg.norm(axis)<1e-10:continue
        p=corners@axis;q=region@axis
        if p.max()<q.min() or q.max()<p.min():return False
    return True


class GeometricGripper:
    states=('OPEN','CLOSING','HOLD','FAILED')
    def __init__(self,config):self.config=config;self.reset()

    def reset(self):
        self.state='OPEN';self.progress=0.;self.elapsed=0.;self.detected=False
        self.ever_detected=False;self.close_command=False;self.closed=False
        self.geometric_grasp=False;self.physical_grasp=False;self.opening=self.config.gripper_opening
        self.escaped=False;self.insertion_relative_speed=None

    def regions(self):
        c=self.config
        return (np.array([c.detector_x[0],-self.opening/2,-c.detector_height/2]),
                np.array([c.detector_x[1],self.opening/2,c.detector_height/2]),
                np.array([c.grasp_x[0],-self.opening/2-.001,-c.grasp_height/2]),
                np.array([c.grasp_x[1],self.opening/2+.001,c.grasp_height/2]))

    def update(self,ee_world,object_world,size,dt,relative_speed=0.):
        if dt<=0:raise ValueError('positive gripper dt required')
        relative=np.linalg.inv(ee_world)@object_world
        corners=box_corners(relative[:3,3],relative[:3,:3],size)
        low,high,_,_=self.regions();self.detected=region_overlap(corners,relative[:3,:3],low,high)
        triggered=False
        if self.state=='OPEN' and self.detected:
            self.state='CLOSING';self.close_command=True;self.ever_detected=True
            self.insertion_relative_speed=float(relative_speed);triggered=True
        if self.state=='CLOSING' and not triggered:
            self.elapsed+=dt;self.progress=min(1.,self.elapsed/self.config.close_seconds)
            if not self.detected:self.escaped=True
            # Closing stops at object width only if it remains in the detector.
            width=float(np.ptp(corners[:,1]))
            self.opening=max(width if self.detected else 0.,self.config.gripper_opening*(1-self.progress))
            self.opening=min(self.opening,self.config.gripper_opening)
            if self.progress>=1.:
                self.closed=True
                _,_,low,high=self.regions()
                contained=bool(np.all(corners>=low-1e-9) and np.all(corners<=high+1e-9))
                orientation_ok=relative[0,0]>=np.cos(self.config.grasp_angle_tolerance) and relative[2,2]>=np.cos(self.config.grasp_angle_tolerance)
                self.geometric_grasp=bool(contained and orientation_ok and not self.escaped)
                self.state='HOLD' if self.geometric_grasp else 'FAILED'
        return {'triggered':triggered,'detected':self.detected,'contained_corners_ee':corners,
                'state':self.state,'physical_grasp':False}
