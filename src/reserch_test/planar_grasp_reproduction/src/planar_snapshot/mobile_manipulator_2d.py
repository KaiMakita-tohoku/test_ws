"""Top-down 2D mobile manipulator visualization using Matplotlib.

Run: python mobile_manipulator_2d.py
Save: python mobile_manipulator_2d.py --output mobile_manipulator.html
Target: python mobile_manipulator_2d.py --hand-target 0.40 0.10 0.30
Hand target is (x [m], y [m], theta [rad]) in Arm_Base_Link;
the hand reference is Gripper_Base_Link, at a fixed mount-relative height.
Self-contained: no external robot/model files required.
Requires: numpy, matplotlib (GUI uses an available Matplotlib backend).

Edit demo settings below the geometry, and demo_hand_target() for the trajectory.
MobileManipulator2D: geometry and FK/IK; DifferentialDrive2D: no-slip drive.
MobileManipulatorSimulation: reset()/step() for learning without rendering.
RobotView: plotting; PlaybackControls: buttons/slider; main(): assembly.

Learning-loop example (units: m, s, rad):
    sim = MobileManipulatorSimulation()
    observation = sim.reset()
    observation = sim.step((0.25, 0.10), (0.40, 0.10, 0.30), dt=0.02)
    observation = sim.step((0.10, -0.20), (0.42, 0.08, 0.20), dt=0.02)
"""
import argparse
from functools import lru_cache
import sys
from pathlib import Path

import numpy as np
def load_plotting():
    """Import plotting only when a view is created; model imports stay headless."""
    global plt, FuncAnimation, Rectangle, Circle, Polygon, Button, Slider
    import matplotlib
    if __name__ == '__main__' and '--no-display' in sys.argv:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from matplotlib.patches import Rectangle, Circle, Polygon
    from matplotlib.widgets import Button, Slider
    matplotlib.rc('animation', html='jshtml')


# Fixed geometry from zentai3.urdf (2026-11-14 snapshot).
# Units: metres and radians. Each row is:
# (joint, type, parent, child, origin_xyz, origin_rpy, local_axis).
# These are Python parameters; no URDF, ROS, STL, or other model files are read.
def fixed_link(name, parent, child):
    """Accessory sharing its parent frame (no independent motion)."""
    return name, 'fixed', parent, child, (0., 0., 0.), (0., 0., 0.), (0., 0., 0.)


JOINT_SPECS = (
    ('Chasis', 'fixed', 'base_link', 'Chasis_Link',
     (0.0, 0.0, 0.345999999999996), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
    ('Right_Slide_Unit', 'prismatic', 'Chasis_Link', 'Right_Slide_Unit_Link',
     (-0.0644098949700963, -0.260646230340833, 0.0406062493397108), (0.0, -1.22173047639603, -3.14074159187834), (-0.999999999999999, 0.0, 0.0)),
    ('Right_Wheel', 'continuous', 'Right_Slide_Unit_Link', 'Right_Wheel_Link',
     (-0.161657199226356, 0.0379999991505995, 3.6002178591263e-08), (0.00233826829106302, -1.22172948139021, 3.13910432014798), (0.000851061608732043, -0.999999637847004, 0.0)),
    fixed_link('Right_Wheel_Tire', 'Right_Wheel_Link', 'Right_Wheel_Tire_Link'),
    fixed_link('Right_Slide_Unit_Steel_Parts', 'Right_Slide_Unit_Link', 'Right_Slide_Unit_Steel_Parts_Link'),
    fixed_link('Right_Wheel_Motor', 'Right_Slide_Unit_Link', 'Right_Wheel_Motor_Link'),
    ('Left_Slide_Unit', 'prismatic', 'Chasis_Link', 'Left_Slide_Unit_Link',
     (-0.0648541491298544, 0.261353580615303, 0.0406062493397075), (3.14159265358977, -1.22173047639603, -3.1407415918783), (-0.999999999999999, 0.0, 0.0)),
    ('Left_Wheel', 'continuous', 'Left_Slide_Unit_Link', 'Left_Wheel_Link',
     (-0.161657193264191, 0.037999999150599, -4.39676441443041e-08), (-3.13925438529874, 1.22172948139021, -3.13910432014797), (-0.000851061608734536, 0.999999637847004, 0.0)),
    fixed_link('Left_Wheel_Tire', 'Left_Wheel_Link', 'Left_Wheel_Tire_Link'),
    ('Left_Slide_Unit_Steel_Parts', 'fixed', 'Left_Slide_Unit_Link', 'Left_Slide_Unit_Steel_Parts_Link',
     (0.0, -0.522000000000001, 0.0), (-3.14159265358979, 0.0, 0.0), (0.0, 0.0, 0.0)),
    fixed_link('Left_Wheel_Motor', 'Left_Slide_Unit_Link', 'Left_Wheel_Motor_Link'),
    ('Right_Brake', 'fixed', 'Chasis_Link', 'Right_Brake_Link',
     (-0.19015602781577, -0.286753255743559, 0.0850000000000032), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
    ('Left_Brake', 'fixed', 'Chasis_Link', 'Left_Brake_Link',
     (-0.190644545577113, 0.28724653461535, 0.0850000000000054), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
    ('Arm_Base', 'fixed', 'Chasis_Link', 'Arm_Base_Link',
     (-0.220399429650029, -0.000178891925750108, 0.169999999999995), (0.0, 0.0, 0.000851055916999096), (0.0, 0.0, 0.0)),
    ('Shoulder_Revolve', 'continuous', 'Arm_Base_Link', 'Shoulder_Revolve_Link',
     (0.0, 0.0, 0.00799999999999979), (0.0, 0.0, 0.0), (0.0, 0.0, -1.0)),
    ('Shoulder_Bend', 'continuous', 'Shoulder_Revolve_Link', 'Shoulder_Bend_Link',
     (0.0, 0.0, 0.143999999999999), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    ('Elbow_Bend', 'continuous', 'Shoulder_Bend_Link', 'Elbow_Bend_Link',
     (0.0, 0.0, 0.350000000000001), (0.0, 0.0, 0.0), (0.0, -1.0, 0.0)),
    ('Elbow_Twist', 'continuous', 'Elbow_Bend_Link', 'Elbow_Twist_Link',
     (0.0, 0.0, 0.0610000000000002), (0.0, 0.0, 0.0), (0.0, 0.0, -0.999999999999815)),
    ('Wrist_Twist', 'continuous', 'Elbow_Twist_Link', 'Wrist_Twist_Link',
     (0.0500000022570176, 0.0, 0.0649999959609209), (1.57079604786411, -0.523599342964972, 1.57079634668412), (0.0, 0.0, 0.999999999999594)),
    ('Gripper_Base', 'fixed', 'Wrist_Twist_Link', 'Gripper_Base_Link',
     (0.0, 0.0, 0.250000009496617), (-0.510585308063703, -1.5707958427938, -1.58381018191933), (0.0, 0.0, 0.0)),
    ('Gripper_Robate', 'continuous', 'Gripper_Base_Link', 'Gripper_Rotate_Link',
     (0.0452, 0.0, 0.0), (0.295847159719896, 0.0, 0.0), (-0.999999999999938, 0.0, 0.0)),
    ('Finger_1', 'prismatic', 'Gripper_Base_Link', 'Finger_1_Link',
     (0.0751, 2.49999999995775e-05, 0.0), (3.14159265358979, 0.0, 0.0), (0.0, -0.999999999999968, 0.0)),
    fixed_link('Finger_1_Linear_Guide_Block', 'Finger_1_Link', 'Finger_1_Linear_Guide_Block_Link'),
    ('Finger_2', 'prismatic', 'Gripper_Base_Link', 'Finger_2_Link',
     (0.0751, -2.50000000000059e-05, 0.0), (0.0, 0.0, 0.0), (0.0, -1.0, 0.0)),
    fixed_link('Finger_2_Linear_Guide_Block', 'Finger_2_Link', 'Finger_2_Linear_Guide_Block_Link'),
    fixed_link('Gripper_Motor', 'Gripper_Base_Link', 'Gripper_Motor_Link'),
    fixed_link('Gripper_Rail', 'Gripper_Base_Link', 'Gripper_Rail_Link'),
    fixed_link('Lower_Arm_Frame', 'Wrist_Twist_Link', 'Lower_Arm_Frame_Link'),
    fixed_link('Wrist_Twist_Bearing', 'Wrist_Twist_Link', 'Wrist_Twist_Bearing_Link'),
    fixed_link('Elbow_Twist_Bearings', 'Elbow_Twist_Link', 'Elbow_Twist_Bearings_Link'),
    fixed_link('Elbow_Twist_AlminumParts', 'Elbow_Twist_Link', 'Elbow_Twist_AlminumParts_Link'),
    fixed_link('Wrist_Twist_Motor', 'Elbow_Twist_Link', 'Wrist_Twist_Motor_Link'),
    fixed_link('Elbow_Bend_SUS304Parts', 'Elbow_Bend_Link', 'Elbow_Bend_SUS304Parts_Link'),
    fixed_link('Elbow_Bend_Bearings', 'Elbow_Bend_Link', 'Elbow_Bend_Bearings_Link'),
    ('Elbow_Motor_1', 'continuous', 'Shoulder_Bend_Link', 'Elbow_Motor_1_Link',
     (0.0, -0.0758999999303269, 0.349999999271023), (0.0, 0.0, -0.000851055917057965), (0.000851055814263009, -0.999999637851935, 0.0)),
    ('Elbow_Motor_2', 'continuous', 'Shoulder_Bend_Link', 'Elbow_Motor_2_Link',
     (0.0, 0.0759000001112227, 0.350000020200595), (0.0, 0.0, -0.000851055917057965), (0.000851055814263009, -0.999999637851935, 0.0)),
    fixed_link('Upper_Arm_Frame', 'Shoulder_Bend_Link', 'Upper_Arm_Frame_Link'),
    fixed_link('Shoulder_Bend_SUS304Parts', 'Shoulder_Bend_Link', 'Shoulder_Bend_SUS304Parts_Link'),
    fixed_link('Shoulder_Bend_AlminumParts', 'Shoulder_Bend_Link', 'Shoulder_Bend_AlminumParts_Link'),
    fixed_link('Elbow_Motors', 'Shoulder_Bend_Link', 'Elbow_Motors_Link'),
    fixed_link('Shoulder_Bearings', 'Shoulder_Bend_Link', 'Shoulder_Bearings_Link'),
    fixed_link('Shoulder_Revolve_SUS304Parts', 'Shoulder_Revolve_Link', 'Shoulder_Revolve_SUS304Parts_Link'),
    fixed_link('Shoulder_Brake', 'Shoulder_Revolve_Link', 'Shoulder_Brake_Link'),
    fixed_link('Shoulder_Bend_Motor', 'Shoulder_Revolve_Link', 'Shoulder_Bend_Motor_Link'),
    fixed_link('Shoulder_Cover', 'Shoulder_Revolve_Link', 'Shoulder_Cover_Link'),
    fixed_link('Shoulder_Revolve_Motor', 'Arm_Base_Link', 'Shoulder_Revolve_Motor_Link'),
    fixed_link('BA6590', 'Arm_Base_Link', 'BA6590_Link'),
    ('Caster', 'continuous', 'Chasis_Link', 'Caster_Link',
     (-0.480200185810669, 0.0, -0.295999999999996), (0.0, 0.0, -1.56994523557256), (-1.0, 0.0, 0.0)),
    fixed_link('Chasis_Steel_Parts', 'Chasis_Link', 'Chasis_Steel_Parts_Link'),
    fixed_link('Chasis_Plastic_Parts', 'Chasis_Link', 'Chasis_Plastic_Parts_Link'),
    ('Left_Slide_Motor', 'fixed', 'Chasis_Link', 'Left_Slide_Motor_Link',
     (-0.190644545577113, 0.28724653461535, 0.0850000000000054), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
    ('Right_Slide_Motor', 'fixed', 'Chasis_Link', 'Right_Slide_Motor_Link',
     (-0.19015602781577, -0.286753255743559, 0.0850000000000032), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
)

JOINT_LIMITS = {
    'Right_Slide_Unit': (0.0, 0.252),
    'Left_Slide_Unit': (0.0, 0.252),
    'Finger_1': (0.0, 0.0475),
    'Finger_2': (0.0, 0.0475),
}

# Chassis footprint in its link frame [m], including the original visual offset.
CHASSIS_CORNERS = (
    (-0.5405865033576203, -0.2867958000354004, 0.0, 1.0),
    (0.0001867542555618329, -0.2867958000354004, 0.0, 1.0),
    (0.0001867542555618329, 0.28730610995967865, 0.0, 1.0),
    (-0.5405865033576203, 0.28730610995967865, 0.0, 1.0),
)

# Demo settings: change the trajectory in demo_hand_target() below.
FRAME_COUNT = 220
FRAME_DT = 0.04
DRIVE_SPEED = 0.35
DRIVE_YAW_RATE = 0.10
HOME_SLIDE = 0.1433428
# Tyres approximated as cylinders; dimensions measured from the source STL [m].
# Both local joint axes point outward; tyre centres are 3.5 mm along those axes.
WHEEL_RADIUS = 0.10
WHEEL_WIDTH = 0.05
WHEEL_AXIAL_OFFSET = 0.0035
ARM_JOINTS = ('Shoulder_Revolve', 'Shoulder_Bend', 'Elbow_Bend',
              'Elbow_Twist', 'Wrist_Twist')
IK_SEEDS = ((0., .65, -1.1, 0., 0.), (0., 1.2, 1.2, 0., 0.),
            (3.141592653589793, -.65, 1.1, 0., 0.), (0., -1.2, -1.2, 0., 0.))


class IKConvergenceError(ValueError):
    """Numerical IK did not converge; this does not prove unreachability."""


class MobileManipulator2D:
    """Self-contained 3D kinematics projected onto the world XY plane."""

    def __init__(self):
        self.joints = [
            dict(name=name, type=kind, parent=parent, child=child,
                 xyz=np.array(xyz), rpy=np.array(rpy), axis=np.array(axis),
                 origin=self._transform(self._rpy_matrix(rpy), xyz))
            for name, kind, parent, child, xyz, rpy, axis in JOINT_SPECS
        ]
        self.joint_limits = dict(JOINT_LIMITS)
        self.root_link = 'base_link'
        self.base_pose = np.zeros(3)
        self.joint_values = {}
        self.transforms = {}
        self._base_local_corners = np.array(CHASSIS_CORNERS)
        by_child = {joint['child']: joint for joint in self.joints}
        self._arm_chain = []
        link = 'Gripper_Base_Link'
        while link != 'Arm_Base_Link':
            joint = by_child[link]
            self._arm_chain.insert(0, joint)
            link = joint['parent']
        self.forward_kinematics()

    @staticmethod
    def _rpy_matrix(rpy):
        roll, pitch, yaw = rpy
        cr, sr = np.cos(roll), np.sin(roll)
        cp, sp = np.cos(pitch), np.sin(pitch)
        cy, sy = np.cos(yaw), np.sin(yaw)
        rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
        ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
        rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        return rz @ ry @ rx

    @staticmethod
    def _axis_rotation(axis, angle):
        norm = np.linalg.norm(axis)
        if norm == 0:
            return np.eye(3)
        x, y, z = axis / norm
        c, s, one_c = np.cos(angle), np.sin(angle), 1 - np.cos(angle)
        return np.array([
            [c + x*x*one_c, x*y*one_c - z*s, x*z*one_c + y*s],
            [y*x*one_c + z*s, c + y*y*one_c, y*z*one_c - x*s],
            [z*x*one_c - y*s, z*y*one_c + x*s, c + z*z*one_c],
        ])

    @staticmethod
    def _transform(rotation=None, translation=None):
        result = np.eye(4)
        if rotation is not None:
            result[:3, :3] = rotation
        if translation is not None:
            result[:3, 3] = translation
        return result

    def set_state(self, base_pose, joint_values):
        pose = np.asarray(base_pose, dtype=float)
        if pose.shape != (3,) or not np.isfinite(pose).all():
            raise ValueError('base_pose must contain finite x, y, yaw')
        values = dict(joint_values)
        if not all(np.isfinite(value) for value in values.values()):
            raise ValueError('Joint values must be finite')
        # Motor inputs take precedence; output angles can also be supplied.
        if 'Elbow_Motor_1' in values or 'Elbow_Motor_2' in values:
            m1 = values.get('Elbow_Motor_1', 0.0)
            m2 = values.get('Elbow_Motor_2', 0.0)
            values['Elbow_Bend'] = (m1 + m2) / 2
            values['Elbow_Twist'] = (m1 - m2) / 2
        else:
            bend = values.get('Elbow_Bend', 0.0)
            twist = values.get('Elbow_Twist', 0.0)
            values['Elbow_Motor_1'] = bend + twist
            values['Elbow_Motor_2'] = bend - twist
        # Fingers are driven by the crank, as in joint_control_gui.py.
        displacement = finger_displacement(values.get('Gripper_Robate', 0.0))
        values['Finger_1'] = values['Finger_2'] = displacement
        for name, (lower, upper) in self.joint_limits.items():
            value = values.get(name, 0.0)
            if not lower - 1e-12 <= value <= upper + 1e-12:
                raise ValueError(f'{name}={value} is outside [{lower}, {upper}]')
        self.base_pose = pose
        self.joint_values = values
        self.forward_kinematics()

    def forward_kinematics(self):
        x, y, yaw = self.base_pose
        root = self._transform(self._rpy_matrix([0, 0, yaw]), [x, y, 0])
        transforms = {self.root_link: root}
        for joint in self.joints:
            transforms[joint['child']] = (
                transforms[joint['parent']]
                @ self._joint_transform(joint, self.joint_values))
        self.transforms = transforms
        return transforms

    def _joint_transform(self, joint, values):
        """Fixed origin followed by joint motion; shared by FK and IK."""
        value = values.get(joint['name'], 0.0)
        if joint['type'] == 'continuous':
            motion = self._transform(self._axis_rotation(joint['axis'], value))
        elif joint['type'] == 'prismatic':
            motion = self._transform(translation=joint['axis'] * value)
        else:
            return joint['origin']
        return joint['origin'] @ motion

    def _arm_pose(self, angles):
        """Mount-relative x, y, z, yaw for the five arm joint angles."""
        values = dict(zip(ARM_JOINTS, angles))
        transform = np.eye(4)
        for joint in self._arm_chain:
            transform = transform @ self._joint_transform(joint, values)
        return np.r_[transform[:3, 3], np.arctan2(transform[1, 0], transform[0, 0])]

    @staticmethod
    def _pose_error(target, actual):
        error = target - actual
        error[3] = np.arctan2(np.sin(error[3]), np.cos(error[3]))
        return error

    def point(self, link_name):
        return self.transforms[link_name][:3, 3]

    def hand_position(self):
        """Gripper_Base_Link origin in Arm_Base_Link coordinates [m]."""
        mount = self.transforms['Arm_Base_Link']
        return mount[:3, :3].T @ (self.point('Gripper_Base_Link') - mount[:3, 3])

    def hand_pose(self):
        """Return mount-relative x, y, yaw [m, m, rad] of Gripper_Base_Link."""
        relative = (np.linalg.inv(self.transforms['Arm_Base_Link'])
                    @ self.transforms['Gripper_Base_Link'])
        return np.array([relative[0, 3], relative[1, 3],
                         np.arctan2(relative[1, 0], relative[0, 0])])

    def set_hand_target(self, base_pose, target, joint_values=None,
                        height=0.40, tolerance=1e-5):
        """Solve mount-relative (x, y, theta), with a fixed height above the mount.

        Units are metres and radians. Theta is the yaw of the gripper's local
        +X axis in Arm_Base_Link. Roll/pitch and collisions are unconstrained.
        Non-convergent targets raise IKConvergenceError without changing state.
        """
        target = np.asarray(target, dtype=float)
        if target.shape != (3,) or not np.isfinite(target).all():
            raise ValueError('target must contain finite mount-relative x, y, theta')
        if not np.isfinite(height) or not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError('height must be finite and tolerance positive and finite')
        values = dict(joint_values or {})
        values.pop('Elbow_Motor_1', None)
        values.pop('Elbow_Motor_2', None)
        desired = np.array([target[0], target[1], height, target[2]])
        angles = self._solve_hand_ik(desired, tolerance)
        values.update(zip(ARM_JOINTS, angles))
        self.set_state(base_pose, values)
        return self.hand_pose()

    def _solve_hand_ik(self, desired, tolerance, max_iterations=120, seeds=IK_SEEDS):
        """Damped least-squares IK with deterministic seeds for seeking/replay."""
        best_error = np.inf
        for seed in seeds:
            q = np.array(seed)
            for _ in range(max_iterations):
                current = self._arm_pose(q)
                error = self._pose_error(desired, current)
                norm = np.linalg.norm(error)
                best_error = min(best_error, norm)
                if norm <= tolerance:
                    return q
                h = 1e-6
                jacobian = np.column_stack([
                    self._pose_error(self._arm_pose(q + np.eye(5)[i] * h), current) / h
                    for i in range(5)])
                step = jacobian.T @ np.linalg.solve(
                    jacobian @ jacobian.T + 1e-5 * np.eye(4), error)
                step *= min(1.0, .3 / max(np.linalg.norm(step), 1e-15))
                for scale in (1., .5, .25, .1):
                    candidate = q + scale * step
                    if np.linalg.norm(self._pose_error(desired, self._arm_pose(candidate))) < norm:
                        q = candidate
                        break
                else:
                    break
        raise IKConvergenceError(f'Numerical IK did not converge (x, y, z, yaw): {desired}; '
                         f'best residual {best_error:.6f}')

    def base_corners(self):
        chassis = self.transforms['Chasis_Link']
        return (chassis @ self._base_local_corners.T).T[:, :2]

    def wheel_footprints(self):
        """World-XY tyre rectangles [m], shared by drawing and planar collision checks.

        The planar model keeps wheel axles horizontal. A cylinder projects to a
        diameter-by-width rectangle. Use the axle direction, not the spinning
        wheel frame's X direction, so rolling never rotates this outline.
        """
        footprints = {}
        for side in ('Left', 'Right'):
            joint = next(j for j in self.joints if j['name'] == side + '_Wheel')
            transform = self.transforms[joint['child']]
            axis = transform[:3, :3] @ joint['axis']
            axis /= np.linalg.norm(axis)
            lateral = axis[:2] / np.linalg.norm(axis[:2])
            forward = np.array([lateral[1], -lateral[0]])
            center = transform[:2, 3] + WHEEL_AXIAL_OFFSET * axis[:2]
            half_length = WHEEL_RADIUS * forward
            half_width = WHEEL_WIDTH / 2 * lateral
            footprints[side + '_Wheel_Tire_Link'] = np.array([
                center - half_length - half_width,
                center + half_length - half_width,
                center + half_length + half_width,
                center - half_length + half_width,
            ])
        return footprints

    def collision_footprints(self):
        """Ground-plane chassis/tyre polygons, not a full 3D arm collision model.

        Returns independent (N, 2) arrays. This only exposes geometry; collision
        detection and contact response are not performed by step().
        """
        return {'Chasis_Link': self.base_corners(), **self.wheel_footprints()}


def finger_displacement(theta):
    """Opening-branch slider-crank displacement, matching joint_control_gui.py."""
    if not np.isfinite(theta) or not 0 <= theta <= np.pi / 2:
        raise ValueError('Gripper_Robate must be on the opening branch [0, pi/2]')

    def position(angle):
        a = np.deg2rad(107.0) - angle
        return (0.0375 * np.cos(a)
                + np.sqrt(0.030**2 - (0.020 - 0.0375 * np.sin(a))**2))

    return float(position(theta) - position(0.0))


class DifferentialDrive2D:
    """No-slip planar drive at the midpoint of the URDF wheel axles.

    Wheel geometry is projected onto a common planar axle. The root frame is
    offset from that midpoint, so its motion includes the corresponding offset.
    """

    wheel_radius = WHEEL_RADIUS

    def __init__(self, robot):
        robot.set_state((0, 0, 0), {'Right_Slide_Unit': HOME_SLIDE,
                                   'Left_Slide_Unit': HOME_SLIDE})
        left = robot.point('Left_Wheel_Link')[:2]
        right = robot.point('Right_Wheel_Link')[:2]
        self.axle_offset = (left + right) / 2
        lateral = (left - right) / np.linalg.norm(left - right)
        self.track = float(np.linalg.norm(left - right))
        self.heading_offset = np.arctan2(-lateral[0], lateral[1])
        self.wheel_signs = {}
        for name in ('Left_Wheel', 'Right_Wheel'):
            joint = next(j for j in robot.joints if j['name'] == name)
            axis = robot.transforms[joint['child']][:3, :3] @ joint['axis']
            self.wheel_signs[name] = -np.sign(axis[:2] @ lateral)

        self.reset()

    def reset(self, base_pose=(-1.4, -0.35, 0.0)):
        """Reset integrated pose, wheel angles and elapsed time."""
        pose = np.asarray(base_pose, dtype=float)
        if pose.shape != (3,) or not np.isfinite(pose).all():
            raise ValueError('base_pose must contain finite x, y, yaw')
        self.base_pose = pose.copy()
        self.wheel_angles = {'Left_Wheel': 0.0, 'Right_Wheel': 0.0}
        self.speed = self.yaw_rate = 0.0
        self.time = 0.0
        return self.state()

    def state(self):
        """Current root pose and wheel angles; returned values are independent copies."""
        return self.base_pose.copy(), dict(self.wheel_angles)

    def predict(self, speed, yaw_rate, dt):
        """Preview one step, holding the supplied velocities constant over dt."""
        if not np.isfinite([speed, yaw_rate, dt]).all() or dt <= 0:
            raise ValueError('speed/yaw_rate must be finite; dt must be positive and finite')
        x, y, yaw = self.base_pose
        c, sn = np.cos(yaw), np.sin(yaw)
        rotation = np.array([[c, -sn], [sn, c]])
        axle = np.array([x, y]) + rotation @ self.axle_offset
        turn = yaw_rate * dt
        # Exact circular arc for a held input, stable at zero angular velocity.
        distance = speed * dt * np.sinc(turn / (2 * np.pi))
        heading = yaw + self.heading_offset + turn / 2
        axle += distance * np.array([np.cos(heading), np.sin(heading)])
        next_yaw = yaw + turn
        c, sn = np.cos(next_yaw), np.sin(next_yaw)
        root = axle - np.array([[c, -sn], [sn, c]]) @ self.axle_offset
        wheels = dict(self.wheel_angles)
        for name, velocity in (
                ('Left_Wheel', speed - yaw_rate * self.track / 2),
                ('Right_Wheel', speed + yaw_rate * self.track / 2)):
            wheels[name] += self.wheel_signs[name] * velocity * dt / self.wheel_radius
        return np.array([root[0], root[1], next_yaw]), wheels

    def step(self, speed, yaw_rate, dt=FRAME_DT):
        """Integrate a new (v [m/s], omega [rad/s]) input without rewriting history."""
        pose, wheels = self.predict(speed, yaw_rate, dt)
        self.base_pose, self.wheel_angles = pose, wheels
        self.speed, self.yaw_rate = float(speed), float(yaw_rate)
        self.time += dt
        return self.state()


class MobileManipulatorSimulation:
    """Kinematic learning-loop interface, independent of plotting and GUI.

    step((v, omega), (x, y, theta), dt) integrates the base and solves the
    mount-relative hand position. Targets are applied immediately: there are no
    joint-rate, acceleration, contact or collision dynamics. A failed IK/input
    validation raises ValueError and leaves both base and arm unchanged.
    """

    def __init__(self, hand_height=0.40):
        self.robot = MobileManipulator2D()
        self.drive = DifferentialDrive2D(self.robot)
        self.hand_height = hand_height
        self.reset()

    def reset(self, base_pose=(-1.4, -0.35, 0.0), hand_target=(.4, .1, .3)):
        joints = {'Left_Slide_Unit': HOME_SLIDE, 'Right_Slide_Unit': HOME_SLIDE,
                  'Left_Wheel': 0.0, 'Right_Wheel': 0.0}
        self.robot.set_hand_target(base_pose, hand_target, joints, height=self.hand_height)
        self.drive.reset(base_pose)
        return self.observation()

    def observation(self):
        """Copies safe to keep in a replay buffer or modify outside the simulator."""
        return {'time': float(self.drive.time),
                'base_pose': self.robot.base_pose.copy(),
                'hand_pose': self.robot.hand_pose(),
                'joint_values': dict(self.robot.joint_values)}

    def step(self, drive_velocity, hand_target, dt=FRAME_DT):
        """Input: (v, omega), mount-relative hand (x, y, theta), duration [s]."""
        velocity = np.asarray(drive_velocity, dtype=float)
        if velocity.shape != (2,) or not np.isfinite(velocity).all():
            raise ValueError('drive_velocity must contain finite v, omega')
        pose, wheels = self.drive.predict(*velocity, dt)
        joints = dict(self.robot.joint_values)
        joints.update(wheels)
        # Solve/validate first, so a rejected target cannot advance the drive.
        self.robot.set_hand_target(pose, hand_target, joints, height=self.hand_height)
        self.drive.step(*velocity, dt)
        return self.observation()


def demo_drive_input(t):
    """Time-varying demo input: v [m/s], omega [rad/s]."""
    return np.array([DRIVE_SPEED + .05 * np.sin(.6 * t),
                     DRIVE_YAW_RATE * np.cos(.4 * t)])


@lru_cache(maxsize=1)
def demo_trajectory():
    """Record incremental drive states once; playback reads without changing history."""
    drive = DifferentialDrive2D(MobileManipulator2D())
    states = [drive.state()]
    for frame in range(1, FRAME_COUNT):
        # Sample each held command at the middle of its interval.
        velocity = demo_drive_input((frame - .5) * FRAME_DT)
        states.append(drive.step(*velocity, FRAME_DT))
    return states


def demo_state(t):
    """Sample the recorded demo; live/learning code should call simulation.step()."""
    if not np.isfinite(t) or not 0 <= t <= (FRAME_COUNT - 1) * FRAME_DT + 1e-12:
        raise ValueError('demo time is outside the recorded interval')
    frame = int(round(t / FRAME_DT))
    if not np.isclose(t, frame * FRAME_DT, atol=1e-12, rtol=0):
        raise ValueError('demo_state expects a frame time (multiple of FRAME_DT)')
    pose, wheels = demo_trajectory()[frame]
    joints = {'Right_Slide_Unit': HOME_SLIDE, 'Left_Slide_Unit': HOME_SLIDE,
              'Gripper_Robate': .20 * (1 + np.sin(.7 * t)), **wheels}
    return pose.copy(), joints


def demo_hand_target(t):
    """Edit this (x [m], y [m], theta [rad]) trajectory in Arm_Base_Link."""
    return np.array([0.38 + 0.06 * np.cos(0.7 * t),
                     0.14 * np.sin(0.7 * t),
                     0.35 * np.sin(0.5 * t)])


class RobotView:
    """Matplotlib artists and rendering; no playback or file-output logic."""

    def __init__(self, hand_target=None, hand_height=0.40, with_controls=False):
        load_plotting()
        self.frame_count = FRAME_COUNT
        self.frame_dt = FRAME_DT
        self.hand_target = hand_target
        self.hand_height = hand_height
        self.robot = MobileManipulator2D()
        if self.hand_target is not None:
            # Validate before opening the animation rather than inside a GUI callback.
            self.robot.set_hand_target(demo_state(0)[0], self.hand_target, demo_state(0)[1],
                                  height=self.hand_height)
        self._create_axes(with_controls)
        self._create_environment()
        self._create_robot_artists()
        self.base_trace = np.array([demo_state(i * FRAME_DT)[0][:2]
                                    for i in range(FRAME_COUNT)])

    def _create_axes(self, with_controls):
        self.fig, self.ax = plt.subplots(figsize=(12, 7))
        self.fig.subplots_adjust(right=0.80)
        if with_controls:
            self.fig.subplots_adjust(top=0.80)
        self.ax.set_aspect('equal', adjustable='box')
        self.ax.set_xlim(-2.3, 2.3)
        self.ax.set_ylim(-1.5, 1.5)
        self.ax.set_xlabel('x [m]')
        self.ax.set_ylabel('y [m]')
        self.ax.set_title('2D Mobile Manipulator (Top View)')
        self.ax.grid(alpha=0.2)

    def _create_environment(self):
        # Environment: table and an object to pick up.
        table = Rectangle((-0.6, 0.65), 2.0, 0.6, facecolor='#c6ad86',
                          edgecolor='#8b7355', linewidth=2, alpha=0.65)
        self.ax.add_patch(table)
        self.ax.text(0.35, 1.12, 'Table', ha='center', va='center')
        obj = Circle((0.2, 0.78), radius=0.03, color='#df8c30', zorder=5)
        self.ax.add_patch(obj)

    def _create_robot_artists(self):
        self.base_patch = Polygon(self.robot.base_corners(), closed=True,
                             facecolor='#8ca5c4', edgecolor='#2c4767', linewidth=2, zorder=4)
        self.ax.add_patch(self.base_patch)
        self.heading_line, = self.ax.plot([], [], color='#15395d', linewidth=3, zorder=6)
        self.arm_line, = self.ax.plot([], [], '-', color='#186c8d', linewidth=5, zorder=7)
        # Each point is a URDF link-frame origin, projected onto world XY.
        self.arm_links = ('Arm_Base_Link', 'Shoulder_Bend_Link', 'Elbow_Bend_Link',
                     'Elbow_Twist_Link', 'Wrist_Twist_Link', 'Gripper_Base_Link')
        self.point_specs = (
            ('Arm_Base_Link', 'Mount', '#343434'),
            ('Shoulder_Bend_Link', 'Shoulder', '#0072b2'),
            ('Elbow_Bend_Link', 'Elbow bend', '#e69f00'),
            ('Elbow_Twist_Link', 'Elbow twist', '#009e73'),
            ('Wrist_Twist_Link', 'Wrist', '#cc79a7'),
            ('Gripper_Base_Link', 'Hand', '#d55e00'),
            ('Finger_1_Link', 'Finger 1', '#56b4e9'),
            ('Finger_2_Link', 'Finger 2', '#8b6b22'),
        )
        self.point_artists = []
        for link, description, color in self.point_specs:
            artist, = self.ax.plot([], [], linestyle='None', marker='o', color=color,
                              markersize=6, markeredgecolor='white', zorder=10,
                              label=description)
            self.point_artists.append(artist)
        self.gripper_left, = self.ax.plot([], [], color='#bd5b36', linewidth=3, zorder=8)
        self.gripper_right, = self.ax.plot([], [], color='#bd5b36', linewidth=3, zorder=8)
        self.wheel_patches = {}
        for name, vertices in self.robot.wheel_footprints().items():
            patch = Polygon(vertices, closed=True, facecolor='#263238',
                            edgecolor='#101719', linewidth=1.2, zorder=6)
            self.ax.add_patch(patch)
            self.wheel_patches[name] = patch
        self.trace_line, = self.ax.plot([], [], '--', color='#587a99', linewidth=1.5, alpha=0.7)
        self.target_marker, = self.ax.plot([], [], 'x', color='#c32c43', markersize=10, zorder=9,
                                label='Target')
        self.target_heading, = self.ax.plot([], [], color='#c32c43', linewidth=2, zorder=9)
        self.ax.legend(handles=[*self.point_artists, self.target_marker], loc='upper left',
                  bbox_to_anchor=(1.02, 1.0), borderaxespad=0, fontsize=9,
                  labelspacing=0.35, frameon=False)
        self.status = self.ax.text(0.02, 0.98, '', transform=self.ax.transAxes, va='top',
                         family='monospace', fontsize=10)

    def update(self, frame):
        self.trace_index = frame
        t = frame * FRAME_DT
        pose, joints = demo_state(t)
        target = demo_hand_target(t) if self.hand_target is None else np.asarray(self.hand_target)
        actual = self.robot.set_hand_target(pose, target, joints, height=self.hand_height)
        joints = self.robot.joint_values
        return self.draw_state(t, pose, joints, target, actual)

    def draw_state(self, t, pose, joints, target, actual):
        """Render already computed state; trajectory playback can supply its own data."""
        mount = self.robot.transforms['Arm_Base_Link']
        world_target = mount[:3, :3] @ np.r_[target[:2], self.hand_height] + mount[:3, 3]
        self.target_marker.set_data([world_target[0]], [world_target[1]])
        direction = mount[:3, :3] @ np.array([np.cos(target[2]), np.sin(target[2]), 0])
        end = world_target + 0.10 * direction
        self.target_heading.set_data([world_target[0], end[0]], [world_target[1], end[1]])
        self.base_patch.set_xy(self.robot.base_corners())
        heading = np.array(pose[:2]) + 0.30 * np.array([np.cos(pose[2]), np.sin(pose[2])])
        self.heading_line.set_data([pose[0], heading[0]], [pose[1], heading[1]])
        arm_points = np.array([self.robot.point(name) for name in self.arm_links])
        self.arm_line.set_data(arm_points[:, 0], arm_points[:, 1])
        for spec, artist in zip(self.point_specs, self.point_artists):
            point = self.robot.point(spec[0])[:2]
            artist.set_data([point[0]], [point[1]])

        tip = self.robot.point('Gripper_Base_Link')[:2]
        finger_1 = self.robot.point('Finger_1_Link')[:2]
        finger_2 = self.robot.point('Finger_2_Link')[:2]
        self.gripper_left.set_data([tip[0], finger_1[0]], [tip[1], finger_1[1]])
        self.gripper_right.set_data([tip[0], finger_2[0]], [tip[1], finger_2[1]])

        for name, vertices in self.robot.wheel_footprints().items():
            self.wheel_patches[name].set_xy(vertices)
        self.trace_line.set_data(self.base_trace[:self.trace_index + 1, 0], self.base_trace[:self.trace_index + 1, 1])
        self.status.set_text(self._status_text(t, pose, joints, target, actual))
        return (self.base_patch, self.heading_line, self.arm_line, self.gripper_left, self.gripper_right,
                *self.wheel_patches.values(), self.trace_line, self.status,
                self.target_marker, self.target_heading,
                *self.point_artists)

    @staticmethod
    def _status_text(t, pose, joints, target, actual):
        speed, yaw_rate = demo_drive_input(t)
        error_mm = np.linalg.norm(actual[:2] - target[:2]) * 1000
        return (
            f't={t:4.1f} s   base=({pose[0]:+.2f}, {pose[1]:+.2f}, '
            f'{np.rad2deg(pose[2]):+.1f} deg)\n'
            f'slide L/R=({joints["Left_Slide_Unit"]:.4f}, '
            f'{joints["Right_Slide_Unit"]:.4f}) m\n'
            f'shoulder/elbow=({np.rad2deg(joints["Shoulder_Bend"]):+.1f}, '
            f'{np.rad2deg(joints["Elbow_Bend"]):+.1f}) deg\n'
            f'drive: v={speed:.2f} m/s, omega={yaw_rate:.2f} rad/s\n'
            f'hand (mount): x={target[0]:+.3f} m, y={target[1]:+.3f} m, '
            f'theta={target[2]:+.3f} rad\n'
            f'position error = {error_mm:.3f} mm'
        )


class PlaybackControls:
    """Play, pause, reverse, replay and seek without replacing animation internals."""

    def __init__(self, view):
        self.view = view
        self.frame = 0
        self.direction = 1
        self.animation = None
        self.slider = Slider(view.fig.add_axes([.12, .91, .76, .035]),
                             'Frame', 0, self.view.frame_count - 1, valinit=0, valstep=1)
        self.slider.on_changed(self.seek)
        actions = (('Play', lambda _: self.start(1)),
                   ('Pause', self.pause),
                   ('Reverse', lambda _: self.start(-1)),
                   ('Replay', self.replay))
        self.buttons = []
        for i, (label, callback) in enumerate(actions):
            button = Button(view.fig.add_axes([.22 + .15 * i, .835, .11, .05]), label)
            button.on_clicked(callback)
            self.buttons.append(button)

    def frames(self):
        while 0 <= self.frame < self.view.frame_count:
            frame = self.frame
            self.frame += self.direction
            yield frame

    def update(self, frame):
        artists = self.view.update(frame)
        self.slider.eventson = False
        self.slider.set_val(frame)
        self.slider.eventson = True
        return artists

    def pause(self, _event=None):
        self.animation.pause()

    def seek(self, value):
        self.pause()
        self.frame = int(value)
        self.view.update(self.frame)
        self.view.fig.canvas.draw_idle()

    def start(self, direction):
        self.direction = direction
        self.frame = int(self.slider.val)
        if direction > 0 and self.frame == self.view.frame_count - 1:
            self.frame = 0
        elif direction < 0 and self.frame == 0:
            self.frame = self.view.frame_count - 1
        self.animation.frame_seq = self.frames()
        self.animation.resume()

    def replay(self, _event=None):
        self.slider.set_val(0)
        self.start(1)


def animate_view(view, close_figure=False, with_controls=False):
    """Animate an existing view with optional seek/reverse/replay controls."""
    if with_controls:
        controls = PlaybackControls(view)
        animation = FuncAnimation(view.fig, controls.update, frames=controls.frames,
                                  interval=view.frame_dt * 1000, repeat=False,
                                  save_count=view.frame_count, cache_frame_data=False)
        controls.animation = animation
        view.fig._controls = controls
    else:
        animation = FuncAnimation(view.fig, view.update, frames=view.frame_count,
                                  interval=view.frame_dt * 1000, repeat=False)
    view.fig._animation = animation
    if close_figure:
        plt.close(view.fig)
    return animation


def main(close_figure=False, with_controls=False, hand_target=None, hand_height=0.40):
    """Original demo entry point; model and trajectory tools do not import plotting."""
    view = RobotView(hand_target, hand_height, with_controls)
    return animate_view(view, close_figure, with_controls)



def save_animation(animation, output, fps=25):
    """Save an animation as HTML, GIF, or MP4 based on the file extension."""
    output_path = Path(output).expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = output_path.suffix.lower()

    if suffix == '.html':
        output_path.write_text(animation.to_jshtml(fps=fps), encoding='utf-8')
    elif suffix == '.gif':
        animation.save(output_path, writer='pillow', fps=fps)
    elif suffix == '.mp4':
        animation.save(output_path, writer='ffmpeg', fps=fps)
    else:
        raise ValueError('保存形式は .html、.gif、.mp4 のいずれかを指定してください。')

    return output_path.resolve()


def parse_args():
    parser = argparse.ArgumentParser(description='2D mobile manipulator animation')
    parser.add_argument('-o', '--output', help='保存先（.html、.gif、または .mp4）')
    parser.add_argument('--fps', type=int, default=25, help='保存時のFPS（既定値: 25）')
    parser.add_argument('--hand-target', type=float, nargs=3, metavar=('X', 'Y', 'THETA'),
                        help='アーム付け根基準の手先目標 x [m], y [m], θ [rad]')
    parser.add_argument('--hand-height', type=float, default=0.40,
                        help='付け根基準の固定手先高さ [m]（既定値: 0.40）')
    parser.add_argument('--no-display', action='store_true',
                        help='Notebook上でアニメーションを表示しない')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    anim = main(close_figure=args.no_display, with_controls=not args.no_display,
                hand_target=args.hand_target, hand_height=args.hand_height)
    if args.output:
        saved_path = save_animation(anim, args.output, args.fps)
        print(f'Saved animation: {saved_path}')
    if not args.no_display:
        plt.show()
