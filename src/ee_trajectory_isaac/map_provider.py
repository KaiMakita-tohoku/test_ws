"""Map features for the policy and the penetration terms.

OracleMap knows the exact table (ideal map condition, NOT a LiDAR simulation). A later point-cloud map only has to
provide the same four methods. Distances: horizontal, outside the table outline positive, inside negative.
"""
import math

import torch


def to_local(p_xy, centre, yaw):
    """World [N, P, 2] -> table frame."""
    d = p_xy - centre[:, None]
    c, s = torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]
    return torch.stack((c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]), -1)


class OracleMap:
    confidence = 1.0

    def __init__(self, centre, yaw, half, top, thick):
        """centre [N, 2], yaw [N], half [N, 2], top [N] (height of the upper face), thick [N]."""
        self.centre, self.yaw, self.half, self.top, self.thick = centre, yaw, half, top, thick

    def sdf(self, p_xy):
        """[N, P, 2] -> signed distance [N, P]."""
        q = to_local(p_xy, self.centre, self.yaw).abs() - self.half[:, None]
        return q.clamp_min(0).norm(dim=-1) + q.amax(-1).clamp_max(0)

    def normal(self, p_xy):
        """Outward direction of increasing distance [N, P, 2] (world)."""
        l = to_local(p_xy, self.centre, self.yaw)
        q = l.abs() - self.half[:, None]
        sg = torch.where(l >= 0, 1., -1.)
        out = q.clamp_min(0)
        inside = torch.stack((q[..., 0] >= q[..., 1], q[..., 0] < q[..., 1]), -1).float()
        n = torch.where((q.amax(-1) > 0)[..., None], out / out.norm(dim=-1, keepdim=True).clamp_min(1e-9), inside) * sg
        c, s = torch.cos(self.yaw)[:, None], torch.sin(self.yaw)[:, None]
        return torch.stack((c * n[..., 0] - s * n[..., 1], s * n[..., 0] + c * n[..., 1]), -1)

    def rays(self, p_xy, heading, n_dirs, r_max):
        """Horizontal rays from p_xy [N, 2] at heading + k 360/n_dirs. -> distance [N, D] to the first crossing of
        the outline, positive from outside (distance to entering), negative from inside (distance to leaving);
        valid [N, D]: a crossing exists within r_max (else the distance is r_max with the sign of the side)."""
        ang = heading[:, None] - self.yaw[:, None] + torch.arange(n_dirs, device=heading.device) * (2 * math.pi / n_dirs)
        d = torch.stack((torch.cos(ang), torch.sin(ang)), -1)                               # table frame
        o = to_local(p_xy[:, None], self.centre, self.yaw)
        d = torch.where(d.abs() < 1e-6, 1e-6, d)
        t1, t2 = (-self.half[:, None] - o) / d, (self.half[:, None] - o) / d
        near, far = torch.minimum(t1, t2).amax(-1), torch.maximum(t1, t2).amin(-1)
        inside = (o.abs() <= self.half[:, None]).all(-1)
        dist = torch.where(inside, far, near)
        hit = inside | ((near <= far) & (near >= 0))
        valid = hit & (dist <= r_max)
        return torch.where(valid, dist, r_max) * torch.where(inside, -1., 1.), valid

    def edge_depth(self, p_xy, ref_xy):
        """Depth of p_xy [N, P, 2] measured from the edge nearest to ref_xy [N, 2] along that edge's normal
        (differs from the sdf near corners); negative before the edge."""
        r = to_local(ref_xy[:, None], self.centre, self.yaw)[:, 0]
        ax = (r.abs() - self.half).argmax(-1)
        ar = torch.arange(len(ax), device=ax.device)
        sg = torch.where(r[ar, ax] >= 0, 1., -1.)
        l = to_local(p_xy, self.centre, self.yaw)
        return self.half[ar, ax][:, None] - sg[:, None] * torch.where(ax[:, None] == 0, l[..., 0], l[..., 1])

    def hits(self, p):
        """Points [N, P, 3] inside the table board."""
        z = p[..., 2]
        return (self.sdf(p[..., :2]) < 0) & (z < self.top[:, None]) & (z > (self.top - self.thick)[:, None])
