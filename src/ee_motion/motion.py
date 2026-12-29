"""One motion of the TCP as one action: approach, grasp and leaving are knots of the same curve. No simulator, no network here.

  knots   present state | 0, 1 or 2 via states | grasp | via state of the leaving | end (passes on with its velocity, nothing stops) ; per knot: place, yaw, pitch and their velocities (5 numbers each)
  curve   a quintic between neighbouring knots. The accelerations at the inner knots are not asked for: they are those for which the jerk is continuous too, which for given knots and times is the curve with the least integral of the squared
          jerk (zero = True: accelerations 0 at the knots, as in all stages until now). C2 always, C3 at the knots
  times   shortest that keep the limits (speed, acceleration, jerk; groups: level, vertical, yaw, pitch), times a requested factor >= 1
  again   solved again from any state on the curve with the same knots, the rest is the same curve: replanning alone changes nothing (tests/test_motion.py). Corrections move knots that are still ahead

Nothing knows the table: no corner, no side, no direction of a grasp or of the leaving is given. pitch may be fixed (N1) or free (N2)."""
import math

import torch

D = math.pi / 180
A_LIM, J_LIM = (3., 1.5, 180 * D, 180 * D), (20., 10., 720 * D, 720 * D)     # level, vertical, yaw as in stage 18; pitch: provisional
V_LIM = (None, .5, 90 * D, 60 * D)                                          # level: of the lane
FAC = (.5, .6, .7, .8, .9, 1., 1.1, 1.2, 1.35, 1.5, 1.7, 2., 2.4, 3., 4., 6.)


def quintic(p0, v0, a0, p1, v1, a1, T):
    """[..., 5] states, T [...] -> [..., 5, 6] powers 0 .. 5."""
    T = T[..., None]
    d = p1 - p0
    return torch.stack((p0, v0, a0 / 2, (20 * d - (8 * v1 + 12 * v0) * T - (3 * a0 - a1) * T ** 2) / (2 * T ** 3), (-30 * d + (14 * v1 + 16 * v0) * T + (3 * a0 - 2 * a1) * T ** 2) / (2 * T ** 4),
                        (12 * d - 6 * (v1 + v0) * T + (a1 - a0) * T ** 2) / (2 * T ** 5)), -1)


def poly(c, t):
    """c [..., 5, 6], t [..., S] -> p, v, a, j [..., S, 5]."""
    t, c = t[..., None, :], c[..., None]
    c0, c1, c2, c3, c4, c5 = (c[..., i, :] for i in range(6))
    p = c0 + t * (c1 + t * (c2 + t * (c3 + t * (c4 + t * c5))))
    v = c1 + t * (2 * c2 + t * (3 * c3 + t * (4 * c4 + t * 5 * c5)))
    a = 2 * c2 + t * (6 * c3 + t * (12 * c4 + t * 20 * c5))
    j = 6 * c3 + t * (24 * c4 + t * 60 * c5)
    return tuple(x.transpose(-1, -2) for x in (p, v, a, j))


def groups(x):
    return torch.stack((x[..., :2].norm(dim=-1), x[..., 2].abs(), x[..., 3].abs(), x[..., 4].abs()), -1)


def limits(v_max):
    """[N] -> [N, 3, 4]."""
    f = lambda q: torch.tensor(q, device=v_max.device).expand(len(v_max), 4)
    return torch.stack((torch.cat((v_max[:, None], f((0., *V_LIM[1:]))[:, 1:]), 1), f(A_LIM), f(J_LIM)), 1)


def ratio(c, T, L, S=24):
    """Largest value / limit [..., 3] (speed, acceleration, jerk); c [N, .., 5, 6], T [N, ..], L [N, 3, 4]."""
    u = torch.linspace(0, 1, S, device=T.device, dtype=T.dtype)
    d = poly(c, T[..., None] * u)[1:]
    sh = (len(T), *([1] * T.dim()), 4)
    return torch.stack([(groups(x) / L[:, i].view(sh)).amax((-1, -2)) for i, x in enumerate(d)], -1)


def shortest(x0, x1, L, seg_T):
    """Shortest of the times seg_T x FAC within the limits (accelerations 0 at both ends except where given)."""
    F = torch.tensor(FAC, device=seg_T.device)
    Ts = seg_T[..., None] * F
    e = lambda y: y[..., None, :].expand(*Ts.shape, 5)
    r = ratio(quintic(*(e(y) for y in (*x0, *x1)), Ts), Ts, L).amax(-1)
    ok = r <= .98
    i = torch.where(ok.any(-1), ok.float().argmax(-1), r.argmin(-1))
    return Ts.gather(-1, i[..., None])[..., 0]


def accelerations(P, V, a0, a1, T):
    """Inner accelerations for a continuous jerk. P, V [N, K, 5], a0, a1 [N, 5] (ends), T [N, K - 1] -> [N, K, 5]."""
    N, K = P.shape[:2]
    if K == 2:
        return torch.stack((a0, a1), 1)
    d, t = P[:, 1:] - P[:, :-1], T[..., None]
    end = (60 * d - (36 * V[:, 1:] + 24 * V[:, :-1]) * t) / t ** 3          # jerk at the end / beginning of a segment without the parts of the accelerations
    beg = (60 * d - (24 * V[:, 1:] + 36 * V[:, :-1]) * t) / t ** 3
    n = K - 2
    M, b = torch.zeros(N, n, n, device=P.device, dtype=P.dtype), beg[:, 1:] - end[:, :-1]
    i = torch.arange(n, device=P.device)
    M[:, i, i] = 9 * (1 / T[:, :-1] + 1 / T[:, 1:])
    if n > 1:
        M[:, i[1:], i[1:] - 1] = M[:, i[:-1], i[:-1] + 1] = -3 / T[:, 1:-1]
    b = b.clone()
    b[:, 0] += 3 * a0 / t[:, 0]
    b[:, -1] += 3 * a1 / t[:, -1]
    return torch.cat((a0[:, None], torch.linalg.solve(M, b), a1[:, None]), 1)


class Motion:
    """N curves with the same number of knots."""

    def __init__(self, P, V, A, T, L, ok=None):
        self.P, self.V, self.A, self.T, self.L = P, V, A, T, L
        self.c = quintic(P[:, :-1], V[:, :-1], A[:, :-1], P[:, 1:], V[:, 1:], A[:, 1:], T)
        self.t = torch.cat((torch.zeros_like(T[:, :1]), T.cumsum(1)), 1)    # times of the knots
        self.r = ratio(self.c, T, L).amax(-1)                               # [N, segments]
        self.ok = (self.r.amax(1) <= 1.001) & (True if ok is None else ok)

    def sample(self, t):
        """States at the times t [N, S] (after the end: straight on with the last velocity). -> p, v, a, j."""
        k = (torch.searchsorted(self.t[:, 1:].contiguous(), t.contiguous(), right=True)).clamp_max(self.T.shape[1] - 1)
        u = t - self.t.gather(1, k)
        over = (t - self.t[:, -1:]).clamp_min(0)[..., None]
        u = torch.minimum(u, self.T.gather(1, k))
        n = torch.arange(len(t), device=t.device)[:, None]
        p, v, a, j = (x[..., 0, :] for x in poly(self.c[n, k], u[..., None]))
        last = over > 0
        return p + over * self.V[:, -1:], v, a.masked_fill(last, 0.), j.masked_fill(last, 0.)

    def pick(self, i):
        m = object.__new__(Motion)
        m.__dict__ = {k: v[i] for k, v in self.__dict__.items()}
        return m

    def jerk2(self):
        """Integral of the squared jerk: translation, yaw, pitch [N]."""
        a, b, d, T = 6 * self.c[..., 3], 24 * self.c[..., 4], 60 * self.c[..., 5], self.T[..., None]
        s = (a * a * T + a * b * T ** 2 + (b * b + 2 * a * d) * T ** 3 / 3 + b * d * T ** 4 / 2 + d * d * T ** 5 / 5).sum(1)
        return s[:, :3].sum(1), s[:, 3], s[:, 4]


def build(P, V, a0, L, slow, zero=False, rounds=6):
    """Knots P, V [N, K, 5] (yaw continuous), a0 [N, 5], slow [N, K - 1] >= 1. -> Motion. Times first with accelerations 0, then the smooth accelerations; where those break a limit the times grow by 6 % up to `rounds` times."""
    N, K = P.shape[:2]
    z = torch.zeros_like(P)
    d = P[:, 1:] - P[:, :-1]
    s = (V[:, 1:, :2].norm(dim=-1) + V[:, :-1, :2].norm(dim=-1)) / 2
    lv = L[:, 0]
    T0 = torch.stack((d[..., :2].norm(dim=-1) / torch.maximum(s, .25 * lv[:, None, 0]), 1.5 * d[..., 2].abs() / lv[:, None, 1], 1.5 * d[..., 3].abs() / lv[:, None, 2], 1.5 * d[..., 4].abs() / lv[:, None, 3]), -1).amax(-1).clamp_min(.12)
    A0 = z.clone()
    A0[:, 0] = a0
    T = shortest((P[:, :-1], V[:, :-1], A0[:, :-1]), (P[:, 1:], V[:, 1:], z[:, 1:]), L, T0) * slow
    m = Motion(P, V, A0, T, L)
    if zero:
        return m
    best = m
    for k in range(rounds):
        x = Motion(P, V, accelerations(P, V, a0, z[:, 0], T), T, L)
        # the smooth curve where it keeps the limits, else the one with accelerations 0 if that does
        better = x.ok & (~best.ok | (x.jerk2()[0] < best.jerk2()[0]) & (k == 0))
        best = Motion(P, V, torch.where(better[:, None, None], x.A, best.A), torch.where(better[:, None], x.T, best.T), L)
        if bool(best.ok.all()):
            break
        T = torch.where((best.ok[:, None]), T, T * torch.where(x.r > .98, 1.06, 1.))
    return best


def again(m, t, shift=None):
    """The rest of a motion seen from the time t (one number), solved anew from the state there; shift [N, K, 5]: moves of the knots still ahead (0 for those passed). Lanes whose number of knots ahead differs are not handled together:
    all lanes have to be in the same segment (callers group them)."""
    k = int((m.t[0, 1:] <= t + 1e-4).sum())                                 # double precision: 1 / T^3 of a short rest
    if m.T.dtype != torch.float64:
        m = Motion(*(x.double() for x in (m.P, m.V, m.A, m.T, m.L)))
    p, v, a, _ = (x[:, 0] for x in m.sample(torch.full((len(m.T), 1), t, device=m.T.device, dtype=m.T.dtype)))
    Q = m.P[:, k + 1:] if shift is None else m.P[:, k + 1:] + shift[:, k + 1:].to(m.P)
    P, V = torch.cat((p[:, None], Q), 1), torch.cat((v[:, None], m.V[:, k + 1:]), 1)
    T = torch.cat((m.t[:, k + 1:k + 2] - t, m.T[:, k + 1:]), 1)
    return Motion(P, V, accelerations(P, V, a, torch.zeros_like(a), T), T, m.L)


# ------------------------------------------------------------------ the action
"""Numbers of one action (all in -1 .. 1 except `kind`), frames: angles of places are counted from the line object -> gripper (approach) or object -> exit (leaving), headings from the direction of travel.
 per via state (2 x approach, 1 x leaving): distance to the object (log scale), angle, height, speed, deviation of the direction of travel, yaw, pitch, slowness of the segment that ends there
 grasp: 3 offsets of the TCP, yaw, pitch, speed, slowness            end (the exit asked for by the task is passed): speed, deviation of the direction, yaw, pitch, height, slowness"""
VIA, GRASP, END = 8, 7, 6
SIZE = 3 * VIA + GRASP + END
RADIUS, RADIUS_OUT, TOP = (.3, 2.), (.25, 1.2), 1.5                         # m, m, m/s (and 0.9 of the lane)
PITCH, PITCH_GRASP, FAST = (-30., 30.), (0., 15.), (.2, .75)                # deg, deg (grasp.py), m/s
SLOWEST = 1.3


def decode(kind, x, start, scene, pitch=True):
    """kind (0, 1, 2 via states of the approach, one number for the batch), x [N, SIZE]; start: p, v, a [N, 5]; scene: obj, region [N, 2], top, h, d, v_max, z_grasp(pitch) [callable]. -> knots P, V, slow."""
    N, dev = len(x), x.device
    x = x.clamp(-1, 1)
    o, ex, vm = scene['obj'][:, :2], scene['region'], scene['v_max']
    u = lambda a: torch.stack((torch.cos(a), torch.sin(a)), -1)
    lin = lambda y, r: r[0] + (r[1] - r[0]) * (y + 1) / 2
    log = lambda y, r: r[0] * (r[1] / r[0]) ** ((y + 1) / 2)
    ang = lambda d: torch.atan2(d[..., 1], d[..., 0])
    cap = torch.minimum(torch.full_like(vm, TOP), .9 * vm)
    sl = lambda y: 1 + (SLOWEST - 1) * (y + 1) / 2
    B, Bo = ang(start['p'][:, :2] - o), ang(ex - o)
    vias = [x[:, i * VIA:(i + 1) * VIA] for i in range(3)]
    g, e = x[:, 3 * VIA:3 * VIA + GRASP], x[:, 3 * VIA + GRASP:]
    PI = math.pi
    at, th = [], B
    for i in range(kind):
        th = th + PI * vias[i][:, 1]
        at.append(o + log(vias[i][:, 0], RADIUS)[:, None] * u(th))
    yaw_g = PI * g[:, 3] + ang(o - (at[-1] if at else start['p'][:, :2]))    # heading of the grasp, counted from the line of the last place to the object
    pg = lin(g[:, 4], PITCH_GRASP) * D * float(pitch)
    room = (scene['room'] - .003).clamp_min(0)
    lo = scene['low'](pg)                                                   # lowest height of the TCP above the table for this pitch
    hi = torch.maximum(scene['h'] - .012 + scene['ir_x'] * torch.sin(pg), lo)
    G = o + .015 * g[:, :1] * u(yaw_g) + (room * g[:, 1])[:, None] * u(yaw_g + PI / 2)
    lp = o + log(vias[2][:, 0], RADIUS_OUT)[:, None] * u(Bo + PI * vias[2][:, 1])
    place = [start['p'][:, :2], *at, G, lp, ex]
    unit = lambda d: d / d.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    P, V, S = [start['p']], [start['v']], []
    wrap = lambda a: torch.remainder(a + PI, 2 * PI) - PI
    prev = start['p'][:, 3]
    n = len(place)
    for k in range(1, n):
        last, grasp = k == n - 1, k == kind + 1
        y = g if grasp else e if last else vias[2] if k == n - 2 else vias[k - 1]
        way = unit(unit(place[k] - place[k - 1]) + (unit(place[k + 1] - place[k]) if not last else 0.))
        if grasp:
            head, sp, dz, yaw, pit, s = yaw_g, lin(g[:, 5], FAST).minimum(cap), lin(g[:, 2], (0., 1.)), yaw_g, pg, g[:, 6]
            z = scene['top'] + lo + (hi - lo) * dz
        else:
            i_sp, i_dev, i_yaw, i_p, i_z, i_s = (0, 1, 2, 3, 4, 5) if last else (3, 4, 5, 6, 2, 7)
            head = ang(way) + PI / 2 * y[:, i_dev]
            sp = lin(y[:, i_sp], (.15, 1.)) * cap
            out = k > kind + 1
            z = scene['top'] + lin(y[:, i_z], (.12, .45) if out else (.06, .45))
            yaw = (yaw_g + PI * y[:, i_yaw] * (1. if last else .5)) if out else yaw_g + PI / 2 * y[:, i_yaw] * (1. if k < kind else .5)      # turns to the grasp early, may turn on the way out
            pit = lin(y[:, i_p], PITCH) * D * float(pitch)
            s = y[:, i_s]
        yaw = prev + wrap(yaw - prev)
        prev = yaw
        P.append(torch.cat((place[k], z[:, None], yaw[:, None], pit[:, None]), -1))
        V.append(torch.cat((sp[:, None] * u(head), torch.zeros(N, 3, device=dev)), -1))      # yaw and pitch stand still at the knots only in the action; between them they move
        S.append(sl(s))
    return torch.stack(P, 1), torch.stack(V, 1), torch.stack(S, 1)
