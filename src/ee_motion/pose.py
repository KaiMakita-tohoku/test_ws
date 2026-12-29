"""Pose of the TCP with pitch (and room for roll): the one definition used by plans, IR beam, simulator, whole-body search and F1.

  R(yaw, pitch, roll) = Rz(yaw) Ry(pitch) Rx(roll)      world <- TCP frame;  TCP frame: x forward (fingers), y left, z up (as in ee_trajectory_isaac/gripper.py)
  yaw    heading of the gripper: atan2 of the horizontal part of its x axis. Unchanged against the four numbers used until now
  pitch  > 0: finger tips DOWN (x axis below the horizon), rotation about the lateral axis y through the TCP. pitch = asin(-x_z)
  roll   about the forward axis, > 0: left side up. Fixed at 0 in the plans for now
The URDF frame G of Gripper_Base_Link (z down in the level grasp) is R Rx(180 deg): G = R diag(1, -1, -1), origin of the TCP at (0.1076, 0, 0) in it. The virtual joints of the simulator are x, y, z, yaw, pitch in this order, axes Z then Y,
through the TCP: their coordinates are the pose. Checked against the forward kinematics of the URDF and against the simulator in tests/test_pose.py and grasp.py."""
import math
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
for p in ('ee_trajectory_isaac', 'ee_reachability'):
    sys.path.append(str(HERE.parent / p)) if str(HERE.parent / p) not in sys.path else None

FLIP = (1., -1., -1.)


def matrix(yaw, pitch, roll=None):
    """[N] -> [N, 3, 3]."""
    c, s, cp, sp = torch.cos(yaw), torch.sin(yaw), torch.cos(pitch), torch.sin(pitch)
    z = torch.zeros_like(yaw)
    R = torch.stack((torch.stack((c * cp, -s, c * sp), -1), torch.stack((s * cp, c, s * sp), -1), torch.stack((-sp, z, cp), -1)), -2)
    if roll is None:
        return R
    cr, sr, o = torch.cos(roll), torch.sin(roll), torch.ones_like(yaw)
    return R @ torch.stack((torch.stack((o, z, z), -1), torch.stack((z, cr, -sr), -1), torch.stack((z, sr, cr), -1)), -2)


def angles(R):
    """[..., 3, 3] -> yaw, pitch, roll."""
    return torch.atan2(R[..., 1, 0], R[..., 0, 0]), torch.asin((-R[..., 2, 0]).clamp(-1, 1)), torch.atan2(R[..., 2, 1], R[..., 2, 2])


def from_g(R):
    """Rotation of the URDF frame G -> that of the TCP frame."""
    return R * torch.tensor(FLIP, device=R.device, dtype=R.dtype)


def points(x, p):
    """Points x [P, 3] or [N, P, 3] of the TCP frame at poses p [N, 5] (x, y, z, yaw, pitch) -> world [N, P, 3]."""
    return x @ matrix(p[:, 3], p[:, 4]).transpose(1, 2) + p[:, None, :3]


def gripper_points(G, p, q):
    """gripper.GripperPoints with pitch. p [M, 5], q [M, 2]."""
    x = G.p[None].expand(len(p), -1, -1).clone()
    x[..., 1] = G.p[:, 1] + G.s1 * q[:, :1] + G.s2 * q[:, 1:]
    return points(x, p)


def ir_segment(p, q):
    """Emitter and receiver [N, 3] in the world: gripper.ir_segment with pitch."""
    import gripper as G
    x = torch.full_like(p[:, 0], G.IR_X)
    a = torch.stack((torch.stack((x, -(G.IR_Y0 + q[:, 0]), 0 * x), -1), torch.stack((x, G.IR_Y0 + q[:, 1], 0 * x), -1)), 1)
    w = points(a, p)
    return w[:, 0], w[:, 1]


def rate(p, v):
    """Angular velocity in the world [N, 3] for pose p and rates v (yaw, pitch rate at 3, 4)."""
    s, c = torch.sin(p[:, 3]), torch.cos(p[:, 3])
    return torch.stack((-s * v[:, 4], c * v[:, 4], v[:, 3]), -1)


def deg(x):
    return x * 180 / math.pi
