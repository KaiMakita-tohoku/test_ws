"""One action = one whole motion, as in ee_geometry_rl/trajectory.py (the same knots, curves, limits, 37 numbers), with a wider grasp.

  yaw of the grasp    direction last place -> object + up to 90 deg (as before)
  travel at the grasp yaw + alpha
  place of the grasp  object + along * e_v + (AIM sin(alpha) + across) * e_l        e_v: direction of travel, e_l: 90 deg to its left (the frame of the search, NOT that of the gripper)
  pitch               0 at all knots, chosen at the grasp; quintic between, still around the grasp

Two numbers that g2 drew but never used (pitch of the grasp, pitch of the exit) carry pitch and alpha: the network and its first weights are the same in all variants, only the mask differs."""
import math

import torch

import candidates as C
import motion as M
from ee_geometry_rl import config as K
from ee_geometry_rl import trajectory as T

from . import config as F

D, PI = math.pi / 180, math.pi
G0, E0, VIA = T.G0, T.E0, M.VIA
N_PITCH, N_ALPHA = G0 + 4, E0 + 3
unit, angle, wrap, observe = T.unit, T.angle, T.wrap, T.observe
lin = lambda y, r: r[0] + (r[1] - r[0]) * (y + 1) / 2


def used(form, dev=F.DEV):
    """[kinds, 37] numbers that reach the motion."""
    import actor5 as A
    m = A.used(False, dev)
    m[:, N_PITCH], m[:, N_ALPHA] = form['PITCH'] is not None, form['ALPHA'] > 0
    if form.get('LEAVE'):
        assert form['LEAVE'] in ('quick', 'single')
        m[:, [2 * VIA + 7, E0 + 5]] = False                                  # slowness of both pieces of the leaving
        if form['LEAVE'] == 'single':
            m[:, 2 * VIA:3 * VIA] = False                                    # the whole via state
    return m


def grasp_place(o, yaw, alpha, along, across):
    """-> place of the TCP [N, 2], direction of travel [N]."""
    head = yaw + alpha
    return o + along[:, None] * unit(head) + across[:, None] * unit(head + PI / 2), head


def pitch_asked(x, f):
    return torch.zeros_like(x[:, 0]) if f['PITCH'] is None else lin(x[:, N_PITCH], f['PITCH']) * D


def heights(s, pg, f):
    """Lowest and highest TCP above the board at the grasp for the pitch pg."""
    lo = s['low'](pg)
    top = s['h'] - .012 + (s['ir_x'] * torch.sin(pg) if f['PITCH'] is not None else 0.)      # the beam 12 mm below the top of the object
    if f['CLEAR'] is None:
        return lo, torch.maximum(top, lo)
    a = lo - .011                                                            # s['low'] holds 11 mm of room
    return a + f['CLEAR'][0], torch.minimum(a + f['CLEAR'][1], torch.maximum(top, a + f['CLEAR'][0]))


def knots(kind, x, p, v, s, pg, f):
    """As T.knots."""
    N, o, vm = len(x), s['obj'][:, :2], s['v_max']
    log = lambda y, r: r[0] * (r[1] / r[0]) ** ((y + 1) / 2)
    norm = lambda d: d / d.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    cap = torch.minimum(torch.full_like(vm, M.TOP), .9 * vm)
    vias, g, e = [x[:, i * VIA:(i + 1) * VIA] for i in range(3)], x[:, G0:E0], x[:, E0:]
    at, th = [], angle(p[:, :2] - o)
    for i in range(kind):
        th = th + PI * vias[i][:, 1]
        at.append(o + log(vias[i][:, 0], M.RADIUS)[:, None] * unit(th))
    yaw_g = angle(o - (at[-1] if at else p[:, :2])) + K.GRASP * D * g[:, 3]
    zero = torch.zeros_like(vm)
    al = f['ALPHA'] * D * x[:, N_ALPHA] if f['ALPHA'] else zero
    room = (s['room'] - .003).clamp_min(0) if f['ACROSS'] is None else zero + f['ACROSS']
    grasp, head_g = grasp_place(o, yaw_g, al, .015 * g[:, 0], (f['AIM'] * torch.sin(al) if f['AIM'] else 0.) + room * g[:, 1])
    lo, hi = heights(s, pg, f)
    ex = s['region']
    lp = [] if f.get('LEAVE') == 'single' else [o + log(vias[2][:, 0], M.RADIUS_OUT)[:, None] * unit(angle(ex - o) + PI * vias[2][:, 1])]
    place = [p[:, :2], *at, grasp, *lp, ex]
    P, V, S, prev = [p], [v], [], p[:, 3]
    n = len(place)
    for k in range(1, n):
        last, at_grasp, out = k == n - 1, k == kind + 1, k > kind + 1
        if at_grasp:
            head, yaw, sp, z, slow = head_g, yaw_g, lin(g[:, 5], f['FAST']).minimum(cap), s['top'] + lo + (hi - lo) * lin(g[:, 2], (0., 1.)) + .004 * (f['VZ'] != 0), g[:, 6]
        else:
            y = e if last else vias[2] if out else vias[k - 1]
            i_sp, i_dev, i_beta, i_z, i_s = (0, 1, 2, 4, 5) if last else (3, 4, 5, 2, 7)
            way = norm(norm(place[k] - place[k - 1]) + (norm(place[k + 1] - place[k]) if not last else 0.))
            head = angle(way) + PI / 2 * y[:, i_dev]
            yaw = head + K.BETA * D * y[:, i_beta] if not out else yaw_g + PI * y[:, i_beta] * (1. if last else .5)
            sp, z, slow = lin(y[:, i_sp], (.15, 1.)) * cap, s['top'] + lin(y[:, i_z], (.12, .45) if out else (.06, .45)), y[:, i_s]
        prev = prev + wrap(yaw - prev)
        P.append(torch.cat((place[k], z[:, None], prev[:, None], zero[:, None]), 1))
        V.append(torch.cat((sp[:, None] * unit(head), (zero + f['VZ'] * at_grasp)[:, None], torch.zeros(N, 2, device=x.device)), 1))
        S.append(torch.ones_like(slow) if out and f.get('LEAVE') else 1 + (M.SLOWEST - 1) * (slow + 1) / 2)
    return torch.stack(P, 1), torch.stack(V, 1), torch.stack(S, 1)


def level(kind, x, s, still, pg, f):
    """As T.level."""
    pad = lambda q: torch.nn.functional.pad(q, (0, 1))
    p0, v0, a0 = pad(s['p0']), pad(s['v0']), pad(s['a0'])
    if not still:
        P, V, S = knots(kind, x, p0, v0, s, pg, f)
        return T.build(P, V, a0, M.limits(s['v_max']), S, kind + 1), kind + 1, S
    h, sp, L, best = unit(p0[:, 3]), v0[:, :2].norm(dim=-1), M.limits(s['v_max']), None
    for t_ in (.3, .45, .6):
        q, w, t = p0.clone(), torch.zeros_like(p0), torch.full_like(sp, t_)
        q[:, :2] += ((sp + .25) / 2 * t_)[:, None] * h
        q[:, 2:] += v0[:, 2:] * t_ / 2
        w[:, :2] = .25 * h
        r = M.ratio(M.quintic(p0, v0, a0, q, w, 0 * w, t), t, L).amax(-1)
        best = (q, w, r) if best is None else tuple(torch.where(((best[2] > .95) & (r < best[2])).view(-1, *([1] * (b.dim() - 1))), n, b) for n, b in zip((q, w, r), best))
    P, V, S = knots(kind, x, best[0], best[1], s, pg, f)
    S = torch.cat((torch.ones_like(S[:, :1]), S), 1)
    return T.build(torch.cat((p0[:, None], P), 1), torch.cat((v0[:, None], V), 1), a0, L, S, kind + 2), kind + 2, S


def windows(v):
    return F.BEFORE[0] + F.BEFORE[1] / v, F.BEHIND[0] + F.BEHIND[1] / v


def pitch_of(m, g, pg):
    """The Pitch of ee_geometry_rl with windows that depend on the speed of the grasp; level at every other knot."""
    want = torch.zeros_like(m.P[..., 0])
    want[:, g] = pg
    was = K.PITCH_HOLD
    K.PITCH_HOLD = windows(m.V[:, g, :2].norm(dim=-1))
    try:
        return T.Pitch(m, g, want)
    finally:
        K.PITCH_HOLD = was


class Height:
    """Only for the comparison: height at rest at every knot and still around the grasp."""

    def __init__(self, m, g, L):
        a, b = windows(m.V[:, g, :2].norm(dim=-1))
        self.t0, self.t1 = m.t[:, :-1].clone(), m.t[:, 1:].clone()
        self.t1[:, g - 1] -= a
        self.t0[:, g] += b
        self.T, self.m = (self.t1 - self.t0).clamp_min(.05), m
        A, V, Z = torch.zeros_like(m.P), torch.zeros_like(m.P), torch.zeros_like(m.P)
        Z[..., 2], V[:, 0, 2], A[:, 0, 2] = m.P[..., 2], m.V[:, 0, 2], m.A[:, 0, 2]
        self.c = M.quintic(Z[:, :-1], V[:, :-1], A[:, :-1], Z[:, 1:], 0 * V[:, 1:], 0 * A[:, 1:], self.T)
        self.r = M.ratio(self.c, self.T, L).amax(-1)
        self.ok = (self.r <= 1.001).all(1)

    def sample(self, t):
        k = torch.searchsorted(self.m.t[:, 1:].contiguous(), t.contiguous(), right=True).clamp_max(self.T.shape[1] - 1)
        u = t - self.t0.gather(1, k)
        on = (u > 0) & (u < self.T.gather(1, k))
        n = torch.arange(len(t), device=t.device)[:, None]
        q = [y[..., 0, 2] for y in M.poly(self.c[n, k], torch.minimum(u.clamp_min(0), self.T.gather(1, k))[..., None])]
        return q[0], *(y * on for y in q[1:])


def curve(kind, x, s, still, f):
    """-> Motion, knot of the grasp, Pitch or None, Height or None, pitch of the grasp"""
    pg = asked = pitch_asked(x, f)
    for _ in range(4):
        m, g, S = level(kind, x, s, still, pg, f)
        if f['PITCH'] is None:
            break
        q = pitch_of(m, g, asked)
        less = (q.grasp - pg).abs() > 1e-4                                   # an approach too short for this pitch: height for the one that is reached
        if not bool(less.any()):
            break
        pg = torch.where(less, q.grasp, pg)
    h = None
    if f['FLAT']:
        L = M.limits(s['v_max'])
        for _ in range(4):                                                   # more time for the pieces next to the grasp until the height can stand still
            h = Height(m, g, L)
            if bool(h.ok.all()):
                break
            S = torch.where(h.r > 1.001, S * 1.15, S)
            m = T.build(m.P, m.V, m.A[:, 0], L, S, g)
        h = Height(m, g, L)
        q = pitch_of(m, g, asked) if f['PITCH'] is not None else None
    return m, g, q if f['PITCH'] is not None else None, h, pg


def plans(s, kind, x, f):
    """As T.plans: numbers as drawn -> dict of the references and what is known about them; besides alpha [N] (rad), pitch asked for."""
    N, y, dev = len(x), T.to_plan(x), x.device
    still, got = s['v0'][:, :2].norm(dim=-1) < K.STILL, []
    te, tg, fine, pg, cut = torch.ones(N, device=dev), torch.ones(N, device=dev), torch.zeros(N, dtype=torch.bool, device=dev), torch.zeros(N, 5, device=dev), torch.zeros(N, device=dev)
    for k in range(3):
        for st in (False, True):
            i = ((kind == k) & (still == st)).nonzero()[:, 0]
            if len(i):
                q = C.tile(s, i)
                m, g, th, h, _ = curve(k, y[i], q, st, f)
                t = C.over(m, q, m.t[:, g])
                ok = m.ok & (t < K.LONGEST) & torch.isfinite(m.P).all(-1).all(-1) & torch.isfinite(m.c).flatten(1).all(1) & (True if h is None else h.ok)
                te[i], tg[i], fine[i], pg[i] = torch.where(ok, t, 1.), m.t[:, g], ok, m.P[:, g]
                if th is not None:
                    pg[i, 4], cut[i] = th.grasp, th.cut
                got.append((i, m, th, h))
    ticks = (te * 100).round().long()
    L = int(ticks.max())
    R = [torch.zeros(N, L, 5, device=dev) for _ in range(4)]
    for i, m, th, h in got:
        t = K.DT * torch.arange(1, L + 1, device=dev)[None].expand(len(i), L)
        for r, u in zip(R, m.sample(t)):
            r[i] = u
        for c, o in ((4, th), (2, h)):
            if o is not None:
                for r, u in zip(R, o.sample(t)):
                    r[i, :, c] = u
    p0 = torch.nn.functional.pad(s['p0'], (0, 1))
    R[0] = torch.where(fine[:, None, None], R[0], p0[:, None])
    for i in (1, 2, 3):
        R[i] = R[i] * fine[:, None, None]
    return dict(R=R, ticks=ticks, fine=fine, tg=tg, exit=s['region'].clone(), grasp=pg, pitch_cut=cut, alpha=f['ALPHA'] * D * y[:, N_ALPHA])
