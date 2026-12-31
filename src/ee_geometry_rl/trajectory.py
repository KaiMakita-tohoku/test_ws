"""One action = one whole motion: start -> 0 .. 2 via states -> grasp -> via state of the leaving -> exit, one curve (motion.py: quintic pieces, C2, limits of speed, acceleration, jerk).

Different from motion.decode: yaw belongs to the direction of travel (via states: travel + beta, |beta| <= 90 deg; grasp: direction last place -> object + up to 90 deg, travel = yaw) and there is no stretch straight ahead behind the start.
Numbers of an action as in motion.py (37, -1 .. 1). Full turns, that may wrap: only the angles of the three via places. Everything else is cut to -1 .. 1."""
import math

import torch

import candidates as C
import motion as M

from . import config as K

D, PI = math.pi / 180, math.pi
G0, E0 = 3 * M.VIA, 3 * M.VIA + M.GRASP
ANGLES = (1, M.VIA + 1, 2 * M.VIA + 1)
unit = lambda a: torch.stack((torch.cos(a), torch.sin(a)), -1)
angle = lambda d: torch.atan2(d[..., 1], d[..., 0])
wrap = lambda a: torch.remainder(a + PI, 2 * PI) - PI


def to_plan(x):
    """What was drawn -> what is planned. log pi always belongs to what was drawn."""
    y = x.clone()
    full = [*ANGLES, E0 + 2] if K.LEAVING == 'free' else list(ANGLES)
    y[:, full] = torch.remainder(x[:, full] + 1, 2) - 1
    return y.clamp(-1, 1)


def to_plan_free(x):
    """to_plan for a leaving with a free yaw, whatever config.LEAVING says (event.py)."""
    y, full = x.clone(), [*ANGLES, E0 + 2]
    y[:, full] = torch.remainder(x[:, full] + 1, 2) - 1
    return y.clamp(-1, 1)


def ray(s, a, grow=0.):
    """Distance from the object to the outline of the board, made larger by `grow` on every side, in the direction a [N]."""
    w = a - s['tyaw']
    c, sn, q = torch.cos(s['tyaw']), torch.sin(s['tyaw']), s['obj'][:, :2] - s['centre']
    l, u = torch.stack((c * q[:, 0] + sn * q[:, 1], -sn * q[:, 0] + c * q[:, 1]), 1), unit(w)
    return (((s['half'] + grow) * torch.where(u >= 0, 1., -1.) - l) / torch.where(u.abs() < 1e-6, 1e-6, u)).amin(-1).clamp_min(0)


def turn_time(T):
    """Largest change of pitch [rad] from rest to rest (quintic) in the time T that keeps the limits of speed, acceleration and jerk."""
    return .98 * torch.minimum(torch.minimum(T * M.V_LIM[3] / 1.875, T ** 2 * M.A_LIM[3] / (10 / 3 ** .5)), T ** 3 * M.J_LIM[3] / 60)


class Pitch:
    """Pitch along a curve that is there already (it never changes place, yaw or times): at rest at every knot, still from PITCH_HOLD[0] before to PITCH_HOLD[1] behind the grasp, quintic between, so C2 everywhere.
    What was asked for (want [N, K], rad) is brought as near as the time of the pieces allows, BEFORE the curve is made; nothing is cut on the way. cut [N]: largest change by that."""

    def __init__(self, m, g, want):
        a, b = K.PITCH_HOLD
        self.t0, self.t1 = m.t[:, :-1].clone(), m.t[:, 1:].clone()
        self.t1[:, g - 1] -= a
        if g < m.T.shape[1]:
            self.t0[:, g] += b
        self.T = (self.t1 - self.t0).clamp_min(0)
        d, q = turn_time(self.T), [torch.zeros_like(want[:, 0])]
        left = d[:, :g].flip(1).cumsum(1).flip(1)                            # what can still be turned until the grasp, from knot k on
        q_g = torch.minimum(torch.maximum(want[:, g], -left[:, 0]), left[:, 0])
        for k in range(1, want.shape[1]):
            w = torch.minimum(torch.maximum(want[:, k], q[-1] - d[:, k - 1]), q[-1] + d[:, k - 1])
            q.append(q_g if k == g else torch.minimum(torch.maximum(w, q_g - left[:, k]), q_g + left[:, k]) if k < g else w)
        self.q, self.m, self.grasp = torch.stack(q, 1), m, q_g
        self.cut = (self.q - want).abs().amax(1)

    def sample(self, t):
        """t [N, S] -> pitch, rate, acceleration, jerk [N, S]."""
        k = torch.searchsorted(self.m.t[:, 1:].contiguous(), t.contiguous(), right=True).clamp_max(self.T.shape[1] - 1)
        f = lambda x: x.gather(1, k)
        T = f(self.T).clamp_min(.02)
        u = (t - f(self.t0)) / T
        on, u, a, d = ((u > 0) & (u < 1)).float(), u.clamp(0, 1), f(self.q[:, :-1]), f(self.q[:, 1:] - self.q[:, :-1])
        return a + d * u ** 3 * (10 - 15 * u + 6 * u * u), d / T * 30 * u * u * (1 - u) ** 2 * on, d / T ** 2 * 60 * u * (1 - u) * (1 - 2 * u) * on, d / T ** 3 * (60 - 360 * u + 360 * u * u) * on


def wanted(kind, x, knots_, still):
    """Pitch asked for at every knot [N, K], rad."""
    lin = lambda y, r: (r[0] + (r[1] - r[0]) * (y + 1) / 2) * D
    z = torch.zeros_like(x[:, 0])
    w = [z] * (1 + still) + [lin(x[:, i * M.VIA + 6], K.PITCH_WAY) for i in range(kind)] + [lin(x[:, G0 + 4], K.PITCH_GRASP), lin(x[:, 2 * M.VIA + 6], K.PITCH_WAY), lin(x[:, E0 + 3], K.PITCH_WAY)]
    assert len(w) == knots_
    return torch.stack(w, 1)


def knots(kind, x, p, v, s, pg=None):
    """Places and velocities behind the first state p, v [N, 5]. -> P, V [N, kind + 4, 5] (first: p, v), slowness, place of the exit."""
    N, o, vm = len(x), s['obj'][:, :2], s['v_max']
    lin = lambda y, r: r[0] + (r[1] - r[0]) * (y + 1) / 2
    log = lambda y, r: r[0] * (r[1] / r[0]) ** ((y + 1) / 2)
    norm = lambda d: d / d.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    cap = torch.minimum(torch.full_like(vm, M.TOP), .9 * vm)
    vias, g, e = [x[:, i * M.VIA:(i + 1) * M.VIA] for i in range(3)], x[:, G0:E0], x[:, E0:]
    at, th = [], angle(p[:, :2] - o)
    for i in range(kind):
        th = th + PI * vias[i][:, 1]
        at.append(o + log(vias[i][:, 0], M.RADIUS)[:, None] * unit(th))
    yaw_g = angle(o - (at[-1] if at else p[:, :2])) + K.GRASP * D * g[:, 3]
    room, zero = (s['room'] - .003).clamp_min(0), torch.zeros_like(vm)
    pg = zero if pg is None else pg                                          # pitch at the grasp: how low the gripper may go and how low its beam then is
    lo = s['low'](pg)
    hi = torch.maximum(s['h'] - .012 + (s['ir_x'] * torch.sin(pg) if K.PITCH else 0.), lo)
    grasp = o + .015 * g[:, :1] * unit(yaw_g) + (room * g[:, 1])[:, None] * unit(yaw_g + PI / 2)
    if K.EXIT == 'free':                                                     # way out chosen by the policy: a full turn, counted from the way of the grasp
        a = yaw_g + PI * vias[2][:, 1]
        far = ray(s, a, K.OUT)
        ex = o + far[:, None] * unit(a)
        lp = o + (far * lin(vias[2][:, 0], (.3, .7)))[:, None] * unit(a)
    else:
        ex = s['region']
        lp = o + log(vias[2][:, 0], M.RADIUS_OUT)[:, None] * unit(angle(ex - o) + PI * vias[2][:, 1])
    place = [p[:, :2], *at, grasp, lp, ex]
    P, V, S, prev = [p], [v], [], p[:, 3]
    n = len(place)
    for k in range(1, n):
        last, at_grasp, out = k == n - 1, k == kind + 1, k > kind + 1
        if at_grasp:
            head, yaw, sp, z, slow = yaw_g, yaw_g, lin(g[:, 5], M.FAST).minimum(cap), s['top'] + lo + (hi - lo) * lin(g[:, 2], (0., 1.)), g[:, 6]
        else:
            y = e if last else vias[2] if out else vias[k - 1]
            i_sp, i_dev, i_beta, i_z, i_s = (0, 1, 2, 4, 5) if last else (3, 4, 5, 2, 7)
            way = norm(norm(place[k] - place[k - 1]) + (norm(place[k + 1] - place[k]) if not last else 0.))
            head = angle(way) + PI / 2 * y[:, i_dev]
            yaw = head + K.BETA * D * y[:, i_beta] if not out or K.LEAVING == 'relative' else yaw_g + PI * y[:, i_beta] * (1. if last else .5)
            sp, z, slow = lin(y[:, i_sp], (.15, 1.)) * cap, s['top'] + lin(y[:, i_z], (.12, .45) if out else (.06, .45)), y[:, i_s]
        prev = prev + wrap(yaw - prev)
        P.append(torch.cat((place[k], z[:, None], prev[:, None], zero[:, None]), 1))
        V.append(torch.cat((sp[:, None] * unit(head), torch.zeros(N, 3, device=x.device)), 1))
        S.append(1 + (M.SLOWEST - 1) * (slow + 1) / 2)
    return torch.stack(P, 1), torch.stack(V, 1), torch.stack(S, 1), ex


def build(P, V, a0, L, S, g):
    """Curve through the knots; g: knot of the grasp."""
    if K.SPLINE == 'one':
        return M.build(P, V, a0, L, S)
    u, w = M.build(P[:, :g + 1], V[:, :g + 1], a0, L, S[:, :g]), M.build(P[:, g:], V[:, g:], torch.zeros_like(a0), L, S[:, g:])
    return M.Motion(P, V, torch.cat((u.A, w.A[:, 1:]), 1), torch.cat((u.T, w.T), 1), L)


def curve(kind, x, s, still):
    """`level` with, if PITCH, the height of the grasp for its pitch. -> Motion, knot of the grasp, exit, Pitch or None"""
    if not K.PITCH:
        return *level(kind, x, s, still), None
    pg = (K.PITCH_GRASP[0] + (K.PITCH_GRASP[1] - K.PITCH_GRASP[0]) * (x[:, G0 + 4] + 1) / 2) * D
    for _ in range(3):
        m, g, e = level(kind, x, s, still, pg)
        w = wanted(kind, x, m.P.shape[1], still)
        q = Pitch(m, g, w)
        less = (q.grasp - pg).abs() > 1e-4                                   # an approach too short for this pitch: height for the one that is reached
        if not bool(less.any()):
            break
        pg = torch.where(less, q.grasp, pg)
    return m, g, e, q


def level(kind, x, s, still, pg=None):
    """x: numbers of to_plan, starts s, all moving or all standing still. -> Motion, number of the knot of the grasp, exit."""
    pad = lambda q: torch.nn.functional.pad(q, (0, 1))
    p0, v0, a0 = pad(s['p0']), pad(s['v0']), pad(s['a0'])
    if not still:                                                            # the state as it is
        P, V, S, ex = knots(kind, x, p0, v0, s, pg)
        return build(P, V, a0, M.limits(s['v_max']), S, kind + 1), kind + 1, ex
    f, sp, L, best = unit(p0[:, 3]), v0[:, :2].norm(dim=-1), M.limits(s['v_max']), None
    for T in (.3, .45, .6):                                                  # shortest that keeps the limits, to 0.25 m/s straight ahead
        q, w, t = p0.clone(), torch.zeros_like(p0), torch.full_like(sp, T)
        q[:, :2] += ((sp + .25) / 2 * T)[:, None] * f
        q[:, 2:] += v0[:, 2:] * T / 2
        w[:, :2] = .25 * f
        r = M.ratio(M.quintic(p0, v0, a0, q, w, 0 * w, t), t, L).amax(-1)
        best = (q, w, r) if best is None else tuple(torch.where(((best[2] > .95) & (r < best[2])).view(-1, *([1] * (b.dim() - 1))), n, b) for n, b in zip((q, w, r), best))
    P, V, S, ex = knots(kind, x, best[0], best[1], s, pg)
    return build(torch.cat((p0[:, None], P), 1), torch.cat((v0[:, None], V), 1), a0, L, torch.cat((torch.ones_like(S[:, :1]), S), 1), kind + 2), kind + 2, ex


def plans(s, kind, x):
    """Rows of actions as drawn -> dict: R (reference p, v, a, j [N, T, 5] at 0.01 .. s), ticks, fine (limits kept, short enough), tg (time of the planned grasp), end of the first piece, exit [N, 2], knots of the grasp [N, 5]."""
    N, y, dev = len(x), to_plan(x), x.device
    still, got = s['v0'][:, :2].norm(dim=-1) < K.STILL, []
    te, tg, fine, ex, pg = torch.ones(N, device=dev), torch.ones(N, device=dev), torch.zeros(N, dtype=torch.bool, device=dev), torch.zeros(N, 2, device=dev), torch.zeros(N, 5, device=dev)
    cut = torch.zeros(N, device=dev)
    for k in range(3):
        for st in (False, True):
            i = ((kind == k) & (still == st)).nonzero()[:, 0]
            if len(i):
                q = C.tile(s, i)
                m, g, e, th = curve(k, y[i], q, st)
                q = q | dict(region=e)
                t = C.over(m, q, m.t[:, g])
                ok = m.ok & (t < K.LONGEST) & torch.isfinite(m.P).all(-1).all(-1) & torch.isfinite(m.c).flatten(1).all(1)
                te[i], tg[i], fine[i], ex[i], pg[i] = torch.where(ok, t, 1.), m.t[:, g], ok, e, m.P[:, g]
                if th is not None:
                    pg[i, 4], cut[i] = th.grasp, th.cut
                got.append((i, m, th))
    ticks = (te * 100).round().long()
    T = int(ticks.max())
    R = [torch.zeros(N, T, 5, device=dev) for _ in range(4)]
    for i, m, th in got:
        t = K.DT * torch.arange(1, T + 1, device=dev)[None].expand(len(i), T)
        for r, u in zip(R, m.sample(t)):
            r[i] = u
        if th is not None:
            for r, u in zip(R, th.sample(t)):
                r[i, :, 4] = u
    p0 = torch.nn.functional.pad(s['p0'], (0, 1))
    R[0] = torch.where(fine[:, None, None], R[0], p0[:, None])               # not run: stands still, its result is not used
    for i in (1, 2, 3):
        R[i] = R[i] * fine[:, None, None]
    return dict(R=R, ticks=ticks, fine=fine, tg=tg, exit=ex, grasp=pg, pitch_cut=cut)


def observe(s):
    """actor5.observe; a free exit is not told a place."""
    import actor5 as A
    o = A.observe(s)
    if K.EXIT == 'free':
        o[:, 13:16] = 0.
    return o
