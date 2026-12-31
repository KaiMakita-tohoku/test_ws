"""One description of a level board top for observation, reward, placing, judging and (later) the collision shape: a closed outline as a polygon, one per lane, any shape. Curves are polygons with many corners.

  signed distance everywhere the same way: outside > 0, edge 0, inside < 0 [m]
  Outline(points [N, V, 2], count [N])   corners counter-clockwise, lanes with fewer corners repeat the last one.  seen [N, V]: False for pieces nobody has measured (sense.py), they only close the shape
  Board(outline, top, thick)             the methods of OracleMap (sdf, normal, rays, hits) and the beam test of gripper.segment_board for any outline
  Grid(outline)                          the signed distance on a raster, for many points against many corners
Nothing here asks what kind of shape it is. Not used by V0, V1, V3, V4: they keep the formulas of the rectangle."""
import math

import torch

FAR = 1e9


def turn(a, v):
    c, s = torch.cos(a), torch.sin(a)
    return torch.stack((c * v[..., 0] - s * v[..., 1], s * v[..., 0] + c * v[..., 1]), -1)


def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


class Outline:
    def __init__(self, points, count=None, seen=None):
        N, V = points.shape[:2]
        count = torch.full((N,), V, device=points.device) if count is None else count
        k = torch.arange(V, device=points.device)[None]
        a = points.gather(1, torch.minimum(k, count[:, None] - 1)[..., None].expand(-1, -1, 2))
        area = cross(a, torch.cat((a[:, 1:], a[:, :1]), 1)).sum(1) / 2
        if bool((area < 0).any()):                                           # clockwise ones are turned round
            back = torch.where(k < count[:, None], count[:, None] - 1 - k, 0)
            flip = (area < 0)[:, None]
            a = torch.where(flip[..., None], a.gather(1, back[..., None].expand(-1, -1, 2)), a)
            a = a.gather(1, torch.minimum(k, count[:, None] - 1)[..., None].expand(-1, -1, 2))
            if seen is not None:                                             # piece k goes from corner k to k + 1
                seen = torch.where(flip, seen.gather(1, torch.remainder(count[:, None] - 2 - k, count[:, None])), seen)
        self.a, self.count, self.area = a, count, area.abs()
        self.b = torch.cat((a[:, 1:], a[:, :1]), 1)
        self.e = self.b - self.a
        self.len = self.e.norm(dim=-1)
        self.real = self.len > 1e-9
        self.n = torch.stack((self.e[..., 1], -self.e[..., 0]), -1) / self.len[..., None].clamp_min(1e-9)      # outward normal of every piece
        self.seen = self.real if seen is None else seen & self.real
        self.at = torch.cat((torch.zeros_like(self.len[:, :1]), self.len.cumsum(1)), 1)      # way along the outline

    def pick(self, i):
        o = object.__new__(Outline)
        o.__dict__ = {k: v[i] for k, v in self.__dict__.items()}
        return o

    # ------------------------------------------------------------------ distances
    def _pieces(self, p):
        """p [N, P, 2] -> nearest point of every piece [N, P, V, 2], its distance [N, P, V], place on the piece 0 .. 1"""
        r = p[:, :, None] - self.a[:, None]
        t = ((r * self.e[:, None]).sum(-1) / self.len[:, None].square().clamp_min(1e-18)).clamp(0, 1)
        q = self.a[:, None] + t[..., None] * self.e[:, None]
        return q, torch.where(self.real[:, None], (p[:, :, None] - q).norm(dim=-1), FAR), t

    def inside(self, p):
        """Even number of edges on one side: also right for shapes that are not convex."""
        y, x = p[:, :, None, 1], p[:, :, None, 0]
        a, b = self.a[:, None], self.b[:, None]
        m = (a[..., 1] > y) != (b[..., 1] > y)
        at = a[..., 0] + (y - a[..., 1]) * (b[..., 0] - a[..., 0]) / torch.where(m, b[..., 1] - a[..., 1], 1.)
        return (m & (x < at)).sum(-1) % 2 == 1

    def sdf(self, p):
        d = self._pieces(p)[1].amin(-1)
        return torch.where(self.inside(p), -d, d)

    def nearest(self, p, tol=1e-4):
        """-> dict: d signed distance, point, normal (outward, unit: the direction in which the distance grows; on the edge that of the piece), piece, along (way along the outline), one: False where another point of the outline is as near (tol): middle line, no single normal."""
        q, d, t = self._pieces(p)
        m, k = d.min(-1)
        take = lambda x: x.gather(2, k[..., None, None].expand(-1, -1, 1, 2))[:, :, 0]
        at, ins = take(q), self.inside(p)
        sign = torch.where(ins, -1., 1.).to(p.dtype)
        i = torch.arange(len(p), device=p.device)[:, None]
        n = torch.where((m > 1e-6)[..., None], sign[..., None] * (p - at) / m[..., None].clamp_min(1e-9), self.n[i, k])
        to = torch.where((d > 1e-6)[..., None], sign[..., None, None] * (p[:, :, None] - q) / d[..., None].clamp_min(1e-9), self.n[:, None])
        other = (d - m[..., None] < tol) & ((to * n[:, :, None]).sum(-1) < .99)      # as near, but in another direction (> 8 deg)
        return dict(d=sign * m, point=at, normal=n, piece=k, along=self.at[i, k] + t.gather(2, k[..., None])[..., 0] * self.len[i, k], one=~other.any(-1))

    def push(self, p, blend=.03):
        """-> signed distance, outward direction |n| <= 1 without jumps: mean over the pieces, those `blend` farther than the nearest count 1/e. Between two edges they cancel, as in geometry.board. Short pieces count by their length, so more corners on a curve change nothing."""
        q, d, _ = self._pieces(p)
        sign = torch.where(self.inside(p), -1., 1.).to(p.dtype)
        w = torch.exp(-(d - d.amin(-1, keepdim=True)) / blend) * (self.len[:, None] / blend).clamp_max(1.) * self.real[:, None]
        n = sign[..., None, None] * (p[:, :, None] - q) / d[..., None].clamp_min(1e-9)
        n = torch.where((d > 1e-6)[..., None], n, self.n[:, None])
        return sign * d.amin(-1), (n * w[..., None]).sum(2) / w.sum(-1, keepdim=True).clamp_min(1e-12)

    # ------------------------------------------------------------------ rays
    def rays(self, o, ang, most=4):
        """o [N, 2], ang [N, R]: level rays. -> all crossings in order, `most` of them [N, R, most] (inf: none), how many [N, R], piece of each. A corner belongs to one piece only, so the number stays right."""
        d = torch.stack((torch.cos(ang), torch.sin(ang)), -1)[:, :, None]
        a, b = (x[:, None] - o[:, None, None] for x in (self.a, self.b))
        sa, sb = cross(d, a), cross(d, b)
        m = ((sa >= 0) != (sb >= 0)) & self.real[:, None]
        u = sa / torch.where(m, sa - sb, 1.)
        t = ((a + u[..., None] * (b - a)) * d).sum(-1)
        t = torch.where(m & (t > 0), t, torch.inf)
        s, k = t.sort(-1)
        return s[..., :most], torch.isfinite(t).sum(-1), k[..., :most]

    # ------------------------------------------------------------------ things on the board
    def carries(self, p, r, tol=1e-6):
        """The disc of radius r [N] around p [N, 2] lies on the board as a whole."""
        return self.sdf(p[:, None])[:, 0] <= -r + tol

    def off(self, p, r):
        """p [N, P, 2], r [N, P] or [N, 1]: nothing of the disc is over the board."""
        return self.sdf(p) > r

    def shorter_way_round(self, u, w):
        """Way along the outline between two places `along` [N], the shorter of both directions."""
        x, L = (u - w).abs(), self.at[:, -1]
        return torch.minimum(x, L - x)

    def segment(self, a, b):
        """Does the level segment a b [N, 2] touch the board?"""
        d = b - a
        L = d.norm(dim=-1)
        t, _, _ = self.rays(a, torch.atan2(d[:, 1], d[:, 0])[:, None], 1)
        return self.inside(a[:, None])[:, 0] | (t[:, 0, 0] <= L)


class Board:
    """An outline with a height: takes the place of OracleMap."""

    def __init__(self, outline, top, thick):
        self.o, self.top, self.thick = outline, top, thick

    def sdf(self, p):
        return self.o.sdf(p)

    def normal(self, p):
        return self.o.nearest(p)['normal']

    def rays(self, p, heading, n, reach):
        t, _, _ = self.o.rays(p, heading[:, None] + torch.arange(n, device=p.device) * (2 * math.pi / n), 1)
        ok = t[..., 0] <= reach
        return torch.where(ok, t[..., 0], reach) * torch.where(self.o.inside(p[:, None]), -1., 1.), ok

    def hits(self, p):
        z = p[..., 2]
        return (self.sdf(p[..., :2]) < 0) & (z < self.top[:, None]) & (z > (self.top - self.thick)[:, None])

    def segment(self, a, b):
        """gripper.segment_board: the part of the segment between the lower and the upper face, against the outline."""
        d = b - a
        dz = torch.where(d[:, 2].abs() < 1e-9, 1e-9, d[:, 2])
        t1, t2 = (self.top - self.thick - a[:, 2]) / dz, (self.top - a[:, 2]) / dz
        u, w = torch.minimum(t1, t2).clamp_min(0), torch.maximum(t1, t2).clamp_max(1)
        return (u <= w) & self.o.segment(a[:, :2] + u.clamp(0, 1)[:, None] * d[:, :2], a[:, :2] + w.clamp(0, 1)[:, None] * d[:, :2])


class Grid:
    """Signed distance on a raster of `cell` m that reaches `margin` beyond the outline, bilinear between; farther away: distance to the raster added (a rough value, always > margin / 2)."""

    def __init__(self, outline, cell=.01, margin=.6):
        lo, hi = outline.a.amin(1) - margin, outline.a.amax(1) + margin
        self.lo, self.cell = lo, cell
        self.size = (torch.ceil((hi - lo).amax(0) / cell).long() + 1).tolist()
        x, y = (torch.arange(k, device=lo.device, dtype=lo.dtype) * cell for k in self.size)
        g = torch.stack(torch.meshgrid(x, y, indexing='ij'), -1).view(1, -1, 2)
        self.d = torch.cat([outline.sdf((lo[:, None] + q)) for q in g.split(4096, 1)], 1).view(len(lo), 1, *self.size)

    def sdf(self, p):
        u = (p - self.lo[:, None]) / self.cell
        m = torch.tensor(self.size, device=p.device) - 1
        w = torch.minimum(u.clamp_min(0), m.to(u.dtype))
        g = 2 * w / m - 1
        v = torch.nn.functional.grid_sample(self.d, g[:, None].flip(-1), align_corners=True, mode='bilinear')[:, 0, 0]
        return v + (u - w).norm(dim=-1) * self.cell


# ------------------------------------------------------------------ shapes, only to make outlines; nobody else knows them
def rectangle(s):
    """The boards of all trainings until now."""
    q = torch.tensor([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]], device=s['half'].device, dtype=s['half'].dtype)
    return Outline(s['centre'][:, None] + turn(s['tyaw'][:, None], q[None] * s['half'][:, None]))


def shapes(kind, n, gen, dev='cpu', corners=96):
    """n outlines with the size of the boards (half sides .3 .. .75 m x .25 .. .6 m), turned and moved at random."""
    u = lambda a, b, *k: a + (b - a) * torch.rand(n, *k, generator=gen, device=dev)
    half, yaw, centre = torch.stack((u(.3, .75), u(.25, .6)), -1), u(-math.pi, math.pi), u(-.2, .2, 2)
    w = torch.arange(corners, device=dev)[None] * 2 * math.pi / corners
    circle = torch.stack((torch.cos(w), torch.sin(w)), -1).expand(n, -1, -1)
    poly = lambda q: torch.tensor(q, device=dev)[None].expand(n, -1, -1)
    if kind == 'rectangle':
        p = poly([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]]) * half[:, None]
    elif kind == 'circle':
        p = circle * half[:, None, :1]
    elif kind == 'ellipse':
        p = circle * half[:, None]
    elif kind == 'convex':                                                   # corners on an ellipse at uneven angles
        a = (torch.arange(6, device=dev)[None] + .7 * torch.rand(n, 6, generator=gen, device=dev)) * 2 * math.pi / 6
        p = torch.stack((torch.cos(a), torch.sin(a)), -1) * half[:, None]
    elif kind == 'L':
        c = u(.0, .4)[:, None]
        p = torch.stack([torch.cat((x + 0 * c, y + 0 * c), 1) for x, y in ((-1., -1.), (1., -1.), (1., -c), (c, -c), (c, 1.), (-1., 1.))], 1) * half[:, None]
    elif kind == 'U':
        c = u(.3, .5)[:, None]
        p = torch.stack([torch.cat((x + 0 * c, y + 0 * c), 1) for x, y in ((-1., -1.), (1., -1.), (1., 1.), (c, 1.), (c, -c), (-c, -c), (-c, 1.), (-1., 1.))], 1) * half[:, None]
    elif kind == 'free':                                                     # wavy closed curve, not convex
        k = torch.arange(2, 6, device=dev)
        r = 1 + (.12 * torch.rand(n, 1, 4, generator=gen, device=dev) * torch.cos(w[..., None] * k + 2 * math.pi * torch.rand(n, 1, 4, generator=gen, device=dev))).sum(-1) * 1.5
        p = circle * r[..., None] * half[:, None]
    else:
        raise KeyError(kind)
    return Outline(centre[:, None] + turn(yaw[:, None], p))


KINDS = ('rectangle', 'circle', 'ellipse', 'convex', 'L', 'U', 'free')


def beside(o, p, r, room, out=None, step=.005):
    """Object of radius r [N] to `room` [N] from the edge, for any outline: from its place p [N, 2] along `out` [N, 2] (None: to the nearest edge) to the edge, then back by r + room along the normal there. Where the disc does not lie on the board as a whole (sharp corner, narrow place) the nearest place along the outline where it does.
    -> place, normal of the edge, room really left to ANY edge, moved along the outline [m]"""
    N = len(p)
    if out is None:
        w = o.nearest(p[:, None])
        b, n = w['point'][:, 0], w['normal'][:, 0]
    else:
        t, _, k = o.rays(p, torch.atan2(out[:, 1], out[:, 0])[:, None], 1)
        b, n = p + t[:, 0] * out, o.n[torch.arange(N, device=p.device), k[:, 0, 0]]
    x = b - (r + room)[:, None] * n
    ok, moved = o.carries(x, r, 1e-5), torch.zeros(N, device=p.device, dtype=p.dtype)
    for i in (~ok).nonzero()[:, 0].tolist():
        q = o.pick(slice(i, i + 1))
        s0 = q.nearest(b[i][None, None])['along'][0, 0]
        s = torch.arange(0, float(q.at[0, -1]), step, device=p.device, dtype=p.dtype)
        k = (torch.searchsorted(q.at[0].contiguous(), s, right=True) - 1).clamp(0, q.a.shape[1] - 1)
        at = q.a[0, k] + ((s - q.at[0, k]) / q.len[0, k].clamp_min(1e-9))[:, None] * q.e[0, k]
        c = at - (r[i] + room[i]) * q.n[0, k]
        good = q.sdf(c[None])[0] <= -(r[i] + room[i]) + 1e-5
        if bool(good.any()):
            way = torch.where(good, q.shorter_way_round(s, s0), FAR)
            j = int(way.argmin())
            x[i], n[i], moved[i] = c[j], q.n[0, k[j]], way[j]
        else:
            moved[i] = torch.nan                                             # no place on this board
    return x, n, -o.sdf(x[:, None])[:, 0] - r, moved


def prism(points, top, thick):
    """The SAME outline as a closed body for the simulator (one lane, [V, 2]): corners [2 V, 3] and triangles, cut by ears so that any simple polygon works. For the later physics; no simulator here."""
    P = Outline(points[None]).a[0].double().cpu()
    n, left, tri = len(P), list(range(len(P))), []
    while len(left) > 3:
        for j in range(len(left)):
            a, b, c = left[j - 1], left[j], left[(j + 1) % len(left)]
            if cross(P[b] - P[a], P[c] - P[b]) <= 1e-12:
                continue
            t = Outline(P[[a, b, c]][None])
            rest = [k for k in left if k not in (a, b, c)]
            if rest and bool((t.sdf(P[rest][None]) < -1e-9).any()):
                continue
            tri.append((a, b, c)), left.pop(j)
            break
        else:
            raise ValueError('no ear: the outline crosses itself')
    tri.append(tuple(left))
    up = torch.tensor(tri)
    side = [(k, (k + 1) % n) for k in range(n)]
    faces = torch.cat((up, up.flip(1) + n, torch.tensor([(a + n, b + n, b) for a, b in side]), torch.tensor([(a + n, b, a) for a, b in side])))
    z = torch.ones(n, 1, dtype=P.dtype)
    return torch.cat((torch.cat((P, float(top) * z), 1), torch.cat((P, (float(top) - float(thick)) * z), 1))), faces
