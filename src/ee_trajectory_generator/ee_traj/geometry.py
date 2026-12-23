"""Batched planar geometry: SE(2) helpers, shape generation, SAT overlap, distances, ray casting.

Every shape is a set of convex parts with the same number of vertices V (short polygons repeat their last
vertex; a repeated vertex gives a zero-length edge that never separates and adds no distance error).
Absent parts are moved to FAR so they never overlap, hit or come close.
"""
import math

import torch

FAR = 1.0e3
SHAPES = ('rect', 'square', 'circle', 'ellipse', 'trapezoid', 'L')


def wrap(a):
    return torch.remainder(a + math.pi, 2 * math.pi) - math.pi


def rotate(theta, xy):
    """Rotate points xy[..., 2] by theta (broadcast over the leading dimensions)."""
    c, s = torch.cos(theta), torch.sin(theta)
    x, y = xy[..., 0], xy[..., 1]
    return torch.stack((c * x - s * y, s * x + c * y), -1)


def transform(pose, pts):
    """pose[..., 3] (x, y, yaw) applied to local points pts[..., 2]; pose broadcasts against pts[..., :]."""
    return rotate(pose[..., 2, None], pts) + pose[..., None, :2]


def gripper_parts(cfg, dtype=torch.float32, device='cpu'):
    """Palm and two fingers as 3 rectangles [3, 4, 2] in the EE frame (x = approach direction)."""
    h, t, L, d = cfg.opening / 2, cfg.finger_thickness, cfg.finger_length, cfg.palm_depth

    def box(x0, y0, x1, y1):
        return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    parts = [box(-d, -h - t, 0., h + t), box(0., h, L, h + t), box(0., -h - t, L, -h)]
    return torch.tensor(parts, dtype=dtype, device=device)


def _pad(poly, V):
    return torch.cat((poly, poly[..., -1:, :].expand(*poly.shape[:-2], V - poly.shape[-2], 2)), -2)


def random_shapes(n, kinds, size, V, gen, dtype=torch.float32, device='cpu'):
    """n random shapes as local convex parts [n, 2, V, 2], part validity [n, 2], kind index [n] and
    bounding radius [n]. kinds is a subset of SHAPES; size = (min, max) of the outer dimensions."""
    assert V >= 4 and kinds and all(k in SHAPES for k in kinds)
    def u(lo, hi, *shape):
        return lo + (hi - lo) * torch.rand(*shape, n, generator=gen, dtype=dtype, device=device)
    a, b = u(*size), u(*size)
    allowed = torch.tensor([SHAPES.index(k) for k in kinds], device=device)
    kind = allowed[torch.randint(len(kinds), (n,), generator=gen, device=device)]
    ang = torch.arange(V, dtype=dtype, device=device) * (2 * math.pi / V)
    ring = torch.stack((ang.cos(), ang.sin()), -1)                          # V, 2

    def box(hx, hy, cx=0., cy=0.):
        return torch.stack((torch.stack((cx - hx, cy - hy), -1), torch.stack((cx + hx, cy - hy), -1),
                            torch.stack((cx + hx, cy + hy), -1), torch.stack((cx - hx, cy + hy), -1)), -2)
    zero = torch.zeros_like(a)
    cand = torch.zeros(len(SHAPES), n, 2, V, 2, dtype=dtype, device=device)
    cand[0, :, 0] = _pad(box(a / 2, b / 2), V)
    cand[1, :, 0] = _pad(box(a / 2, a / 2), V)
    cand[2, :, 0] = ring * (a / 2)[:, None, None]
    cand[3, :, 0] = ring * torch.stack((a / 2, b / 2), -1)[:, None]
    top = a * u(.3, .8)
    trap = torch.stack((torch.stack((-a / 2, -b / 2), -1), torch.stack((a / 2, -b / 2), -1),
                        torch.stack((top / 2, b / 2), -1), torch.stack((-top / 2, b / 2), -1)), -2)
    cand[4, :, 0] = _pad(trap, V)
    t = torch.minimum(a, b) * u(.3, .5)                                     # arm width of the L
    cand[5, :, 0] = _pad(box(a / 2, t / 2, zero, -b / 2 + t / 2), V)        # bottom arm
    cand[5, :, 1] = _pad(box(t / 2, (b - t) / 2, -a / 2 + t / 2, t / 2), V)  # left arm above it
    parts = cand.gather(0, kind[None, :, None, None, None].expand(1, n, 2, V, 2))[0]
    valid = torch.stack((torch.ones_like(kind, dtype=torch.bool), kind == 5), -1)
    parts = torch.where(valid[..., None, None], parts, torch.full_like(parts, FAR))
    radius = torch.where(valid, parts.norm(dim=-1).amax(-1), 0.).amax(-1)
    return parts, valid, kind, radius


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def overlap(A, B):
    """Separating-axis test for convex polygons A[..., Va, 2] and B[..., Vb, 2] (broadcast). Touching counts."""
    def normals(P):
        e = P.roll(-1, -2) - P
        return torch.stack((-e[..., 1], e[..., 0]), -1)
    A, B = _broadcast_lead(A, B)
    axes = torch.cat((normals(A), normals(B)), -2)                         # ..., Va+Vb, 2
    pa = torch.einsum('...kd,...vd->...kv', axes, A)
    pb = torch.einsum('...kd,...vd->...kv', axes, B)
    separated = (pa.amax(-1) < pb.amin(-1)) | (pb.amax(-1) < pa.amin(-1))
    return ~separated.any(-1)


def _point_segment(p, a, b):
    """Distance from points p[..., P, 2] to segments a, b[..., S, 2] -> [..., P, S]."""
    ab = (b - a)[..., None, :, :]
    ap = p[..., :, None, :] - a[..., None, :, :]
    t = ((ap * ab).sum(-1) / (ab * ab).sum(-1).clamp_min(1e-18)).clamp(0, 1)
    return (ap - t[..., None] * ab).norm(dim=-1)


def distance(A, B):
    """Distance between convex polygons (0 when they overlap)."""
    A, B = _broadcast_lead(A, B)
    d = torch.minimum(_point_segment(A, B, B.roll(-1, -2)).flatten(-2).amin(-1),
                      _point_segment(B, A, A.roll(-1, -2)).flatten(-2).amin(-1))
    return torch.where(overlap(A, B), torch.zeros_like(d), d)


def _broadcast_lead(A, B):
    lead = torch.broadcast_shapes(A.shape[:-2], B.shape[:-2])
    return A.expand(*lead, *A.shape[-2:]), B.expand(*lead, *B.shape[-2:])


def ray_cast(origin, direction, polygons, reach):
    """origin [N, 2], direction [N, R, 2] unit, polygons [N, P, V, 2] -> hit distance [N, R] (reach if none)."""
    start = polygons.flatten(1, 2)                                          # N, E, 2
    edge = (polygons.roll(-1, -2) - polygons).flatten(1, 2)
    offset = (start - origin[:, None])[:, None]                             # N, 1, E, 2
    ray = direction[:, :, None]                                             # N, R, 1, 2
    den = _cross(ray, edge[:, None])
    safe = torch.where(den.abs() > 1e-12, den, torch.ones_like(den))
    t = _cross(offset, edge[:, None]) / safe
    s = _cross(offset, ray) / safe
    hit = (den.abs() > 1e-12) & (t >= 0) & (s >= 0) & (s <= 1)
    return torch.where(hit, t, torch.full_like(t, reach)).amin(-1).clamp_max(reach)
