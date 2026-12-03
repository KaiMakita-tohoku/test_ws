"""Height-aware LiDAR visibility, original body polygons and geometry monitor."""
from dataclasses import dataclass,replace
import numpy as np
from ...manipulator_environment import Box2D,Table,rotation,polygons_overlap,motion_collisions


def polygon_distance(a,b):
    if polygons_overlap(a,b):return 0.
    best=np.inf
    for points,polygon in ((a,b),(b,a)):
        edges=np.roll(polygon,-1,axis=0)-polygon
        for p in points:
            fraction=np.clip(np.sum((p-polygon)*edges,axis=1)/np.sum(edges*edges,axis=1),0.,1.)
            best=min(best,np.linalg.norm(p-polygon-fraction[:,None]*edges,axis=1).min())
    return float(best)


@dataclass
class Solid:
    centre:np.ndarray
    size:np.ndarray
    yaw:float=0.

    def xy(self):return Box2D((*self.centre[:2],self.yaw),tuple(self.size[:2]))
    def intersects_height(self,height):return bool(self.centre[2]-self.size[2]/2<=height<=self.centre[2]+self.size[2]/2)


class WorldGeometry:
    def __init__(self,config,scene):
        self.config=config;self.scene=scene;c=config
        table=scene.table;self.solids=[]
        if scene.table_enabled:
            self.solids.append(Solid(np.array([*table.pose[:2],table.height-c.table_thickness/2]),np.array([*table.size,c.table_thickness]),table.pose[2]))
            leg_height=table.height-c.table_thickness
            if leg_height<=0:raise ValueError('table top thickness exceeds table height')
            for x in (-1,1):
                for y in (-1,1):
                    xy=table.to_world(np.array([x*(table.size[0]-c.leg_width)/2,y*(table.size[1]-c.leg_width)/2]))
                    self.solids.append(Solid(np.array([*xy,leg_height/2]),np.array([c.leg_width,c.leg_width,leg_height]),table.pose[2]))
        for value in c.obstacles:
            if len(value)!=7:raise ValueError('obstacle=(x,y,z,sx,sy,sz,yaw)')
            if not np.isfinite(value).all() or min(value[3:6])<=0:raise ValueError('invalid obstacle')
            self.solids.append(Solid(np.array(value[:3]),np.array(value[3:6]),value[6]))
        self.base_boxes=[]
        # Retain the existing conservative full tabletop XY envelope for body collision.
        if scene.table_enabled:self.base_boxes.append(table)
        self.base_boxes.extend(s.xy() for s in self.solids[5 if scene.table_enabled else 0:]
                               if s.centre[2]-s.size[2]/2<c.base_collision_height and s.centre[2]+s.size[2]/2>0)

    def lidar_boxes(self):
        return tuple(s.xy() for s in self.solids if s.intersects_height(self.config.lidar_height))

    def clearance(self,robot):
        pairs=[(polygon_distance(p,b.xy().polygon() if isinstance(b,Solid) else b.polygon()),name)
               for name,p in robot.collision_footprints().items() for b in self.base_boxes]
        return min(pairs) if pairs else (5.,'none')

    def swept(self,robot,drive,v,w,dt):
        parts=set()
        for box in self.base_boxes:
            proxy=replace(self.scene,table=Table(box.pose,box.size),table_enabled=True)
            parts.update(motion_collisions(robot,drive,proxy,v,w,dt,.01,.01)['parts'])
        return sorted(parts)

    def safety(self,robot,drive,v,w):
        c=self.config;clearance,_=self.clearance(robot)
        stopping_distance=v*c.safety_reaction_seconds+v*v/(2*c.max_acceleration)
        # Test decelerating rollout with original axle offset and swept polygons.
        saved=drive.state();saved_values=(drive.speed,drive.yaw_rate,drive.time)
        horizon=min(3.,max(v/c.max_acceleration,abs(w)/c.max_yaw_acceleration)+c.safety_reaction_seconds+.1)
        predicted=False;elapsed=0.;speed=float(v);rate=float(w)
        local_pose=robot.base_pose.copy();joint_values=robot.joint_values.copy()
        try:
            while elapsed<horizon-1e-10:
                h=min(.05,horizon-elapsed)
                if self.swept(robot,drive,speed,rate,h):predicted=True;break
                pose,wheels=drive.step(speed,rate,h);robot.set_state(pose,{**joint_values,**wheels})
                elapsed+=h
                if elapsed>=c.safety_reaction_seconds:
                    speed=max(0.,speed-c.max_acceleration*h)
                    rate=np.sign(rate)*max(0.,abs(rate)-c.max_yaw_acceleration*h)
        finally:
            drive.base_pose=saved[0];drive.wheel_angles=saved[1]
            drive.speed,drive.yaw_rate,drive.time=saved_values
            # Restore the exact validated snapshot; re-expanding motor coupling
            # through set_state would introduce tiny round-off changes in q.
            robot.base_pose=local_pose;robot.joint_values=joint_values;robot.forward_kinematics()
        return {'near_obstacle':bool(clearance<c.safe_clearance),'stopping_distance_m':float(stopping_distance),
                'predicted_collision':predicted,'clearance_m':clearance,'prediction_horizon_s':float(horizon)}

    def arm_contacts(self,points):
        """Joint-origin capsules vs actual tabletop/legs, coarse mesh-independent proxy."""
        if not self.config.arm_collision:return []
        contacts=[]
        for index,(a,b) in enumerate(zip(points[:-1],points[1:])):
            for solid in self.solids:
                R=np.eye(3);R[:2,:2]=rotation(solid.yaw)
                start=(a-solid.centre)@R;end=(b-solid.centre)@R;delta=end-start
                half=solid.size/2+self.config.arm_radius;lo,hi=0.,1.
                for k in range(3):
                    if abs(delta[k])<1e-12:
                        if abs(start[k])>half[k]:lo=2.;break
                    else:
                        first,second=sorted(((-half[k]-start[k])/delta[k],(half[k]-start[k])/delta[k]))
                        lo=max(lo,first);hi=min(hi,second)
                if lo<=hi:contacts.append(index);break
        return contacts

    def gripper_contacts(self,ee_world,opening,arm):
        from .grasp import box_corners,region_overlap
        if not self.config.arm_collision:return []
        contacts=[];displacement=max(0.,(opening-.00005)/2)
        for name,lower,upper,direction in arm.gripper_boxes:
            centre=(lower+upper)/2+direction*displacement;size=np.maximum(upper-lower-2e-5,1e-6)
            world_centre=ee_world[:3,3]+ee_world[:3,:3]@centre
            for solid in self.solids:
                R=np.eye(3);R[:2,:2]=rotation(solid.yaw)
                relative_centre=(world_centre-solid.centre)@R;relative_rotation=R.T@ee_world[:3,:3]
                # Cheap separating world-box bounds before full OBB SAT.
                half_projected=np.abs(relative_rotation)@size/2
                if np.any(np.abs(relative_centre)>solid.size/2+half_projected):continue
                corners=box_corners(relative_centre,relative_rotation,size)
                if region_overlap(corners,relative_rotation,-solid.size/2,solid.size/2):contacts.append(name);break
        return contacts
