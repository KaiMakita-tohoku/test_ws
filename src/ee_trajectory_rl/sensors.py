"""Observation models that stand in for the robot's sensors (kept minimal).

camera_bbox  geometric projection of the object box with the C270 parameters from the robot model
             (no rendering, no detector). Interfaces for centre/size noise and detection dropout; delay,
             mounting error and occlusion are not modelled yet.
lidar_table  interface only: 72 directions of table-edge distances seen from the MID-360 on the base. Not
             implemented (needs the base pose); the EE-centred virtual LiDAR is not robot-equivalent.
"""
import math

import torch

from config import CAMERA_FOVY, CAMERA_POS_G, CAMERA_SIZE, TCP_G


def camera_intrinsics():
    w, h = CAMERA_SIZE
    f = h / (2 * math.tan(CAMERA_FOVY / 2))
    return f, w / 2, h / 2, w, h


def rotation_rp(roll, pitch, device, dtype=torch.float32):
    """Ry(pitch) @ Rx(roll): G axes in the yaw frame."""
    cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
    Rx = torch.tensor([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], device=device, dtype=dtype)
    Ry = torch.tensor([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], device=device, dtype=dtype)
    return Ry @ Rx


def to_gripper(points, tcp, yaw, Rrp):
    """World points [N, P, 3] -> G frame coordinates [N, P, 3] for TCP position tcp [N, 3], yaw [N]."""
    d = points - tcp[:, None]
    c, s = torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]
    local = torch.stack((c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1], d[..., 2]), -1)
    return local @ Rrp + torch.tensor(TCP_G, device=points.device, dtype=points.dtype)


def camera_bbox(corners, tcp, yaw, Rrp, noise=0.0, dropout=0.0, gen=None):
    """Object box corners [N, 8, 3] (world) -> (detected [N], centre [N, 2], size [N, 2]) in normalised image
    units (centre in [-1, 1], size as a fraction of the image). Camera: CAMERA_POS_G, optical axis +x of G,
    image right = +y of G, image down = +z of G."""
    f, cx, cy, w, h = camera_intrinsics()
    g = to_gripper(corners, tcp, yaw, Rrp) - torch.tensor(CAMERA_POS_G, device=corners.device, dtype=corners.dtype)
    front = g[..., 0] > 0.02
    u = cx + f * g[..., 1] / g[..., 0].clamp_min(0.02)
    v = cy + f * g[..., 2] / g[..., 0].clamp_min(0.02)
    u0, u1 = u.amin(-1).clamp(0, w), u.amax(-1).clamp(0, w)
    v0, v1 = v.amin(-1).clamp(0, h), v.amax(-1).clamp(0, h)
    det = front.all(-1) & (u1 - u0 > 1) & (v1 - v0 > 1)
    centre = torch.stack(((u0 + u1) / 2 / cx - 1, (v0 + v1) / 2 / cy - 1), -1)
    size = torch.stack(((u1 - u0) / w, (v1 - v0) / h), -1)
    if noise > 0:
        centre = centre + torch.randn(centre.shape, generator=gen, device=centre.device) * noise
        size = (size + torch.randn(size.shape, generator=gen, device=size.device) * noise).clamp_min(0)
    if dropout > 0:
        det &= torch.rand(det.shape, generator=gen, device=det.device) >= dropout
    z = torch.zeros_like(centre)
    return det, torch.where(det[:, None], centre, z), torch.where(det[:, None], size, z)


def lidar_table(*args, **kwargs):
    raise NotImplementedError('table observation from the base MID-360: interface for a later stage (E6)')
