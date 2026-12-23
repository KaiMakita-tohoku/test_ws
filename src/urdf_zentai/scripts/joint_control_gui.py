#!/usr/bin/python3
"""Publish URDF joint positions, optionally controlled by Tk sliders."""
import math
import xml.etree.ElementTree as ET

import rclpy
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from sensor_msgs.msg import JointState


def movable_joints(description):
    joints = []
    for joint in ET.fromstring(description).findall('joint'):
        kind = joint.get('type')
        if kind not in ('continuous', 'revolute', 'prismatic'):
            continue
        limit = joint.find('limit')
        if kind == 'continuous':
            lower, upper = -math.pi, math.pi
        else:
            lower, upper = float(limit.get('lower')), float(limit.get('upper'))
        joints.append((joint.get('name'), kind, lower, upper))
    return joints


ROTATE_JOINT = 'Gripper_Robate'  # Existing URDF spelling; child: Gripper_Rotate_Link.
FINGER_JOINTS = ('Finger_1', 'Finger_2')
ELBOW_JOINTS = ('Elbow_Bend', 'Elbow_Twist')
ELBOW_MOTORS = ('Elbow_Motor_1', 'Elbow_Motor_2')
PASSIVE = ('Caster', 'Caster_Roll', 'Caster_Left', 'Caster_Right')
CRANK_PHASE = math.radians(107)
REFERENCE_CRANK_ROLL = 0.295847159719896


def control_joints(joints):
    """Only independent URDF joints receive sliders, including the two motors."""
    return [j for j in joints if j[0] not in ELBOW_JOINTS + FINGER_JOINTS + PASSIVE]


def elbow_differential(motor_1, motor_2):
    """Return bend and twist angles for a unity-ratio bevel differential."""
    if not all(math.isfinite(v) for v in (motor_1, motor_2)):
        raise ValueError('Elbow motor angles must be finite')
    return (motor_1 + motor_2) / 2.0, (motor_1 - motor_2) / 2.0


def crank_position(theta, phase=CRANK_PHASE):
    """Slider position in metres; theta is the rotate joint angle in radians."""
    if not math.isfinite(theta):
        raise ValueError('The crank angle must be finite')
    angle = phase - theta
    radicand = 0.030 ** 2 - (0.020 - 0.0375 * math.sin(angle)) ** 2
    if radicand < -1e-15:
        raise ValueError('Crank angle is outside the real assembly branch')
    return 0.0375 * math.cos(angle) + math.sqrt(max(0.0, radicand))


def finger_displacement(theta, phase=CRANK_PHASE):
    return crank_position(theta, phase) - crank_position(0.0, phase)


def crank_upper_angle(stroke, phase=CRANK_PHASE):
    """First angle reaching the finger stroke on the opening branch."""
    lower, upper = 0.0, phase - math.asin(.020 / (.0375 + .030))
    if not 0.0 < stroke <= finger_displacement(upper, phase):
        raise ValueError('Finger stroke must fit the monotonic opening branch')
    for _ in range(60):
        middle = (lower + upper) / 2
        if finger_displacement(middle, phase) < stroke:
            lower = middle
        else:
            upper = middle
    return lower


class JointControl(Node):
    def __init__(self):
        super().__init__('joint_control_gui')
        description = self.declare_parameter('robot_description', '').value
        self.show_gui = self.declare_parameter('gui', True).value
        self.joints = movable_joints(description)
        limits = {name: (lower, upper) for name, _, lower, upper in self.joints}
        crank = ET.fromstring(description).find(f"joint[@name='{ROTATE_JOINT}']/origin")
        self.crank_phase = CRANK_PHASE + float(crank.get('rpy').split()[0]) - REFERENCE_CRANK_ROLL
        self.crank_max = crank_upper_angle(min(limits[name][1] for name in FINGER_JOINTS), self.crank_phase)
        self.elbow_bend_limits = limits['Elbow_Bend']
        self.positions = {name: min(upper, max(lower, 0.0))
                          for name, _, lower, upper in self.joints}
        self.publisher = self.create_publisher(JointState, 'joint_states', 10)
        self.create_timer(1.0 / 30.0, self.publish_positions)

    def set_control(self, name, value):
        if name in ELBOW_MOTORS:
            other = next(motor for motor in ELBOW_MOTORS if motor != name)
            lower, upper = self.elbow_bend_limits
            value = min(2 * upper - self.positions[other],
                        max(2 * lower - self.positions[other], value))
        self.positions[name] = value

    def update_elbow(self):
        bend, twist = elbow_differential(
            self.positions[ELBOW_MOTORS[0]],
            self.positions[ELBOW_MOTORS[1]])
        self.positions['Elbow_Bend'] = bend
        self.positions['Elbow_Twist'] = twist

    def update_fingers(self):
        theta = min(self.crank_max, max(0.0, self.positions[ROTATE_JOINT]))
        self.positions[ROTATE_JOINT] = theta
        displacement = finger_displacement(theta, self.crank_phase)
        for name in FINGER_JOINTS:
            self.positions[name] = displacement

    def publish_positions(self):
        self.update_fingers()
        self.update_elbow()
        message = JointState()
        message.header.stamp = self.get_clock().now().to_msg()
        message.name = list(self.positions)
        message.position = list(self.positions.values())
        self.publisher.publish(message)


def main():
    rclpy.init()
    node = JointControl()
    root = None
    try:
        if not node.show_gui:
            rclpy.spin(node)
            return
        import tkinter as tk
        root = tk.Tk()
        root.title('zentai3 - Joint control')
        root.protocol('WM_DELETE_WINDOW', root.quit)
        scales = []
        controls = control_joints(node.joints)
        for name, kind, lower, upper in controls:
            if name == ROTATE_JOINT:
                lower, upper = 0.0, math.floor(math.degrees(node.crank_max) * 10) / 10 * math.pi / 180
            factor = 1.0 if kind == 'prismatic' else 180.0 / math.pi
            unit = 'm' if kind == 'prismatic' else 'deg'
            scale = tk.Scale(root, label=f'{name} ({unit})', orient=tk.HORIZONTAL,
                             from_=lower * factor, to=upper * factor,
                             resolution=0.0001 if kind == 'prismatic' else 0.1,
                             length=460,
                             command=lambda value, n=name, f=factor:
                             node.set_control(n, float(value) / f))
            scale.set(node.positions[name] * factor)
            scale.pack(fill=tk.X, padx=12)
            scales.append((scale, name, lower, upper, factor))

        def reset():
            for motor in ELBOW_MOTORS:
                node.positions[motor] = 0.0
            for scale, name, lower, upper, factor in scales:
                value = min(upper, max(lower, 0.0))
                node.set_control(name, value)
                scale.set(value * factor)

        finger_readout = tk.StringVar()
        tk.Label(root, textvariable=finger_readout).pack(pady=4)

        elbow_readout = tk.StringVar()
        tk.Label(root, textvariable=elbow_readout).pack(pady=4)

        tk.Button(root, text='Reset to zero', command=reset).pack(pady=8)

        def tick():
            if not rclpy.ok():
                root.quit()
                return
            try:
                rclpy.spin_once(node, timeout_sec=0)
            except (KeyboardInterrupt, ExternalShutdownException):
                root.quit()
                return
            finger_readout.set('Finger_1 / Finger_2: '
                               f'{node.positions["Finger_1"] * 1000:.2f} mm (linked)')
            elbow_readout.set(
                f'Elbow Bend: {math.degrees(node.positions["Elbow_Bend"]):.1f} deg / '
                f'Twist: {math.degrees(node.positions["Elbow_Twist"]):.1f} deg')
            root.after(10, tick)

        root.after(0, tick)
        root.mainloop()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if root is not None:
            root.destroy()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
