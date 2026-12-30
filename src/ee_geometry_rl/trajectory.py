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


def knots(kind, x, p, v, s):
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
    lo = s['low'](zero)
    hi = torch.maximum(s['h'] - .012, lo)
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
    """x: numbers of to_plan, starts s, all moving or all standing still. -> Motion, number of the knot of the grasp, exit."""
    pad = lambda q: torch.nn.functional.pad(q, (0, 1))
    p0, v0, a0 = pad(s['p0']), pad(s['v0']), pad(s['a0'])
    if not still:                                                            # the state as it is
        P, V, S, ex = knots(kind, x, p0, v0, s)
        return build(P, V, a0, M.limits(s['v_max']), S, kind + 1), kind + 1, ex
    f, sp, L, best = unit(p0[:, 3]), v0[:, :2].norm(dim=-1), M.limits(s['v_max']), None
    for T in (.3, .45, .6):                                                  # shortest that keeps the limits, to 0.25 m/s straight ahead
        q, w, t = p0.clone(), torch.zeros_like(p0), torch.full_like(sp, T)
        q[:, :2] += ((sp + .25) / 2 * T)[:, None] * f
        q[:, 2:] += v0[:, 2:] * T / 2
        w[:, :2] = .25 * f
        r = M.ratio(M.quintic(p0, v0, a0, q, w, 0 * w, t), t, L).amax(-1)
        best = (q, w, r) if best is None else tuple(torch.where(((best[2] > .95) & (r < best[2])).view(-1, *([1] * (b.dim() - 1))), n, b) for n, b in zip((q, w, r), best))
    P, V, S, ex = knots(kind, x, best[0], best[1], s)
    return build(torch.cat((p0[:, None], P), 1), torch.cat((v0[:, None], V), 1), a0, L, torch.cat((torch.ones_like(S[:, :1]), S), 1), kind + 2), kind + 2, ex


def plans(s, kind, x):
    """Rows of actions as drawn -> dict: R (reference p, v, a, j [N, T, 5] at 0.01 .. s), ticks, fine (limits kept, short enough), tg (time of the planned grasp), end of the first piece, exit [N, 2], knots of the grasp [N, 5]."""
    N, y, dev = len(x), to_plan(x), x.device
    still, got = s['v0'][:, :2].norm(dim=-1) < K.STILL, []
    te, tg, fine, ex, pg = torch.ones(N, device=dev), torch.ones(N, device=dev), torch.zeros(N, dtype=torch.bool, device=dev), torch.zeros(N, 2, device=dev), torch.zeros(N, 5, device=dev)
    for k in range(3):
        for st in (False, True):
            i = ((kind == k) & (still == st)).nonzero()[:, 0]
            if len(i):
                q = C.tile(s, i)
                m, g, e = curve(k, y[i], q, st)
                q = q | dict(region=e)
                t = C.over(m, q, m.t[:, g])
                ok = m.ok & (t < K.LONGEST) & torch.isfinite(m.P).all(-1).all(-1) & torch.isfinite(m.c).flatten(1).all(1)
                te[i], tg[i], fine[i], ex[i], pg[i] = torch.where(ok, t, 1.), m.t[:, g], ok, e, m.P[:, g]
                got.append((i, m))
    ticks = (te * 100).round().long()
    T = int(ticks.max())
    R = [torch.zeros(N, T, 5, device=dev) for _ in range(4)]
    for i, m in got:
        for r, u in zip(R, m.sample(K.DT * torch.arange(1, T + 1, device=dev)[None].expand(len(i), T))):
            r[i] = u
    p0 = torch.nn.functional.pad(s['p0'], (0, 1))
    R[0] = torch.where(fine[:, None, None], R[0], p0[:, None])               # not run: stands still, its result is not used
    for i in (1, 2, 3):
        R[i] = R[i] * fine[:, None, None]
    return dict(R=R, ticks=ticks, fine=fine, tg=tg, exit=ex, grasp=pg)


def observe(s):
    """actor5.observe; a free exit is not told a place."""
    import actor5 as A
    o = A.observe(s)
    if K.EXIT == 'free':
        o[:, 13:16] = 0.
    return o
