"""Why the leaving of V4 is slow, and what other ways of drawing it could do. Stored plans only: no training, no simulator. A changed curve has NOT been tried: nothing here says that the object is held on it.

  python -m ee_field_rl.leaving_study why n1 25      -> results/leaving_why.json
  python -m ee_field_rl.leaving_study forms n1 25    -> results/leaving_forms.json, results/figures/leaving_forms.png

Time of a piece of the curve (motion.build) = shortest time of a raster of factors (.5 .. 6) that keeps the limits with acceleration 0 at both knots  x  1 .. 1.3 chosen by the policy  x  1.06^k where the smooth curve broke a limit.
The policy never gives a time. Yaw and height come to rest at the leaving knot and share the time of the level motion, so the slowest of the three decides.

  ideal       straight distance / mean speed of both knots
  spline      + what the quintic needs to keep the level limits if the direction at the leaving knot points half way between the way there and the way on
  direction   + what the direction chosen by the policy adds to it
  pose        + what yaw and height add (the largest of them, if longer than the level motion)
  raster      + the next coarser factor            policy   + slowness 1 .. 1.3            smooth   + growth by 6 % steps"""
import json
import math
import sys

import torch

from ee_geometry_rl import config as K

from . import config as F
from . import detour as DT
from . import passage as A
from . import place as L
from .passage import C, DEV, M, angle, ci, q3, wrap

PLACES = ('E0', 'E1', 'E2', 'E3')
RUNS = dict(V0=('f1', 25), V1=('f1', 25), V3=('n1', 25), V4=('n1', 25))
PARTS = ('ideal', 'spline', 'direction', 'pose', 'raster', 'policy', 'smooth')
FULL = .5
_n = lambda y: y / y.norm(dim=-1, keepdim=True).clamp_min(1e-6)


def least(P0, V0, P1, V1, lim):
    """Shortest time of one piece, acceleration 0 at both ends, for level / vertical / yaw alone [N, 3], fine raster."""
    Ts = (.1 * (80 ** (torch.arange(260, device=DEV) / 259)))[None].expand(len(P0), -1)      # .1 .. 8 s, 1.7 % apart
    e = lambda y: y[:, None].expand(-1, Ts.shape[1], -1)
    z = torch.zeros_like(P0)
    c = M.quintic(e(P0), e(V0), e(z), e(P1), e(V1), e(z), Ts)
    d = M.poly(c, Ts[..., None] * torch.linspace(0, 1, 24, device=DEV))[1:]
    r = torch.stack([(M.groups(x) / lim[:, i][:, None, None].clamp_min(1e-9)).amax(-2) for i, x in enumerate(d)], -1).amax(-1)[..., :3]
    ok = r <= .98
    return torch.where(ok.any(1), Ts[0][ok.float().argmax(1)], 9.)


def leaving_of(run, v, u, e):
    s, c, p = A.load(run, u, v, e)
    return s, c, p, A.pieces(s, c)


def half_way(P):
    """Direction at the leaving knot half way between the way there and the way on [N, 2]; at the exit that of the last piece."""
    a, b = _n(P[:, 1, :2] - P[:, 0, :2]), _n(P[:, 2, :2] - P[:, 1, :2])
    return _n(a + b), b


def split(k, lim):
    """Seconds of both pieces [N, 2] by what they are needed for, in the order of PARTS; and who decides."""
    P, V, S, T = k['P'], k['V'], k['S'], k['T']
    w1, w2 = half_way(P)
    W = V.clone()
    W[:, 1, :2] = V[:, 1, :2].norm(dim=-1, keepdim=True) * w1
    W[:, 2, :2] = V[:, 2, :2].norm(dim=-1, keepdim=True) * w2
    z = torch.zeros_like(P[:, 0])
    rule = M.build(P, V, z, lim, torch.ones_like(S), zero=True).T            # the rule without the wish of the policy and without the smooth accelerations
    o = {q: [] for q in PARTS} | dict(who=[], groups=[])
    for i in (0, 1):
        sp = (V[:, i, :2].norm(dim=-1) + V[:, i + 1, :2].norm(dim=-1)) / 2
        ideal = (P[:, i + 1, :2] - P[:, i, :2]).norm(dim=-1) / sp.clamp_min(.05)
        g = least(P[:, i], V[:, i], P[:, i + 1], V[:, i + 1], lim)
        ga = least(P[:, i], W[:, i], P[:, i + 1], W[:, i + 1], lim)
        x = torch.stack((ideal, ga[:, 0], g[:, 0], g.amax(1), rule[:, i], rule[:, i] * S[:, i], T[:, i]), 1)
        for q, y in zip(PARTS, torch.cat((x[:, :1], x[:, 1:] - x[:, :-1]), 1).T):
            o[q].append(y)
        o['who'].append(g.argmax(1)), o['groups'].append(g)
    return {q: torch.stack(y, 1) for q, y in o.items()}


def speeds(P, m, region, n=400):
    """Plan of the leaving alone: -> slowest level speed until 15 cm before the exit, where (share of the way, piece), time there, curve length, level length of every piece, largest shares of the limits [N, 3 + yaw ..]"""
    t = m.t[:, -1:] * torch.linspace(0, 1, n, device=DEV)[None]
    p, v, a, j = m.sample(t)
    into = (p[..., :2] - region[:, None]).norm(dim=-1) <= .15
    stop = torch.where(into.any(1), into.float().argmax(1), n - 1)[:, None]
    w = torch.arange(n, device=DEV)[None] <= stop
    sp = v[..., :2].norm(dim=-1)
    low, at = torch.where(w, sp, 99.).min(1)
    step = torch.nn.functional.pad((p[:, 1:, :2] - p[:, :-1, :2]).norm(dim=-1), (1, 0))
    i = torch.arange(len(P), device=DEV)
    first = t <= m.t[:, 1:2]
    return dict(low=low, when=t[i, at], piece=(~first)[i, at].long(), at_knot=((t[i, at] - m.t[:, 1]).abs() < .05), share=(step * w).cumsum(1)[i, at] / (step * w).sum(1).clamp_min(1e-6), seconds=t[i, stop[:, 0]], way=(step * w).sum(1), way1=(step * first).sum(1), way2=(step * ~first).sum(1), reached=into.any(1))


def geometry_class(s):
    """From the start conditions alone [deg]: exit against the outward normal of the edge of the object; exit against the line start -> object."""
    e = s['region'] - s['obj'][:, :2]
    return dict(exit_against_the_edge=wrap(angle(e) - angle(s['edge_n'])).abs() / A.D, exit_against_the_line_from_the_start=wrap(angle(e) - angle(s['obj'][:, :2] - s['p0'][:, :2])).abs() / A.D)


def why(run, u):
    out = dict(note=__doc__, limits='one seed, 128 starts, four places of each; numbers are 10, 50, 90 % unless said otherwise', runs={})
    for v, (r, n) in RUNS.items():
        X = []
        for e in PLACES:
            s, c, p, k = leaving_of(r, v, n, e)
            lim = M.limits(s['v_max'])
            m = M.build(k['P'], k['V'], torch.zeros_like(k['p']), lim, k['S'])
            P, V, T = k['P'], k['V'], k['T']
            q, x = split(k, lim), speeds(P, m, s['region'])
            _, _, a_, j_ = m.sample(m.t[:, -1:] * torch.linspace(0, 1, 400, device=DEV)[None])
            v_ = m.sample(m.t[:, -1:] * torch.linspace(0, 1, 400, device=DEV)[None])[1]
            near = [(M.groups(y).amax(1) / lim[:, i].clamp_min(1e-9))[:, :3] for i, y in enumerate((v_, a_, j_))]
            w1, w2 = half_way(P)
            hd = lambda i, w: wrap(angle(V[:, i, :2]) - angle(w)).abs() / A.D
            o = dict(ok=c['some'].to(DEV) & p['judged']['held_after'].bool().to(DEV), start=torch.arange(128, device=DEV), side=A.sides().to(DEV), low=x['low'], when_s=x['when'], share_of_the_way=x['share'], slow_piece=x['piece'], slow_at_the_knot=x['at_knot'], seconds=x['seconds'], growth=(m.T - T).abs().amax(1),
                     knot_distance_from_the_object=(P[:, 1, :2] - s['obj'][:, :2]).norm(dim=-1), knot_angle_against_the_exit=wrap(angle(P[:, 1, :2] - s['obj'][:, :2]) - angle(s['region'] - s['obj'][:, :2])).abs() / A.D, knot_angle_against_the_travel=wrap(angle(P[:, 1, :2] - P[:, 0, :2]) - angle(V[:, 0, :2])).abs() / A.D,
                     straight_1=(P[:, 1, :2] - P[:, 0, :2]).norm(dim=-1), straight_2=(P[:, 2, :2] - P[:, 1, :2]).norm(dim=-1), curve_1=x['way1'], curve_2=x['way2'], seconds_1=T[:, 0], seconds_2=T[:, 1], slowness_1=k['S'][:, 0], slowness_2=k['S'][:, 1],
                     speed_grasp=V[:, 0, :2].norm(dim=-1), speed_knot=V[:, 1, :2].norm(dim=-1), speed_exit=V[:, 2, :2].norm(dim=-1), direction_off_at_the_knot=hd(1, w1), direction_off_at_the_exit=hd(2, w2), direction_off_at_the_grasp=hd(0, _n(P[:, 1, :2] - P[:, 0, :2])),
                     yaw_1=(P[:, 1, 3] - P[:, 0, 3]).abs() / A.D, yaw_2=(P[:, 2, 3] - P[:, 1, 3]).abs() / A.D, pitch_1=k['pg'].abs() / A.D, up_1=P[:, 1, 2] - P[:, 0, 2], up_2=P[:, 2, 2] - P[:, 1, 2], who_1=q['who'][:, 0], who_2=q['who'][:, 1],
                     **{f'{b}_{g}': near[i][:, h] for i, b in enumerate(('speed', 'acceleration', 'jerk')) for h, g in enumerate(('level', 'vertical', 'yaw'))}, **{f'{a}_{i + 1}_s': q[a][:, i] for a in PARTS for i in (0, 1)}, **geometry_class(s))
            X.append(o)
        x = {k_: torch.cat([o[k_] for o in X]) for k_ in X[0]}
        g = x['ok']
        slow = g & (x['low'] < FULL)
        num = [k_ for k_ in x if x[k_].is_floating_point()]
        t = lambda w: dict(motions=int(w.sum()), starts=len(x['start'][w].unique()), **{k_: q3(x[k_][w], 3) for k_ in num}) if bool(w.any()) else dict(motions=0)
        who = lambda w, i: {n_: int((x[f'who_{i}'][w] == j).sum()) for j, n_ in enumerate(('level', 'vertical', 'yaw'))}
        mean = lambda w: {f'{a}_{i}': round(float(x[f'{a}_{i}_s'][w].mean()), 3) for i in (1, 2) for a in PARTS}
        y = out['runs'][v] = dict(held=t(g), slow=t(slow), fast=t(g & ~slow), mean_seconds=dict(all=mean(g), slow=mean(slow), fast=mean(g & ~slow)), who_decides_the_time={n_: dict(piece_1=who(w, 1), piece_2=who(w, 2)) for n_, w in dict(all=g, slow=slow).items()},
                                  slowest_place=dict(at_the_grasp=int((slow & (x['when_s'] < .05)).sum()), piece_1=int((slow & (x['slow_piece'] == 0) & ~x['slow_at_the_knot'] & (x['when_s'] >= .05)).sum()), at_the_leaving_knot=int((slow & x['slow_at_the_knot']).sum()), piece_2=int((slow & (x['slow_piece'] == 1) & ~x['slow_at_the_knot']).sum()), knot_itself_asked_below_05=int((slow & (x['speed_knot'] < FULL)).sum())), largest_error_of_the_time_again=round(float(x['growth'].max()), 5))
        for c_ in ('exit_against_the_edge', 'exit_against_the_line_from_the_start'):
            y[f'by_{c_}'] = {f'{a} .. {b} deg': dict(starts=len(x['start'][g & w].unique()), motions=int((g & w).sum()), fast=round(float((x['low'][g & w] >= FULL).float().mean()), 3), low=q3(x['low'][g & w], 3)) for a, b in ((0, 60), (60, 120), (120, 181)) for w in [(x[c_] >= a) & (x[c_] < b)] if bool((g & w).any())}
    json.dump(out, open(F.RESULTS / 'leaving_why.json', 'w'), indent=1)
    for v, y in out['runs'].items():
        print(v, y['mean_seconds']), print('  who', y['who_decides_the_time']), print('  where', y['slowest_place'], 'again', y['largest_error_of_the_time_again']), print('  edge', y['by_exit_against_the_edge']), print('  line', y['by_exit_against_the_line_from_the_start'])
    for k_ in num:
        print(k_.ljust(40), 'V4 slow', out['runs']['V4']['slow'][k_], 'fast', out['runs']['V4']['fast'][k_], '| V3 all', out['runs']['V3']['held'][k_])


# ------------------------------------------------------------------ other ways to draw the leaving
class Pose:
    """Yaw and height behind the grasp as ONE piece from the grasp to the exit, whatever the knots of the level motion are: no rest at the leaving knot."""

    def __init__(self, P, V, T):
        z = torch.zeros_like(P[:, 0])
        self.T, self.c = T, M.quintic(P[:, 0], V[:, 0] * 0, z, P[:, -1], z, z, T)

    def sample(self, t):
        on = (t < self.T[:, None])[..., None]
        q = M.poly(self.c, torch.minimum(t, self.T[:, None]))
        return q[0], *(y * on for y in q[1:])


def fine_times(P, V, lim, S=None):
    """Shortest times of both pieces with the smooth accelerations, each on its own raster (the sum decides)."""
    f = torch.tensor([.35, .4, .45, .5, .55, .6, .65, .7, .75, .8, .85, .9, .95, 1., 1.06, 1.12, 1.2], device=DEV)
    z = torch.zeros_like(P[:, 0])
    T0 = M.build(P, V, z, lim, torch.ones_like(V[:, 1:, 0])).T
    best, bt = T0.clone(), torch.full((len(P),), 1e9, device=DEV)
    for a in f:
        for b in f if T0.shape[1] > 1 else f[:1]:
            T = T0 * (torch.stack((a, b)) if T0.shape[1] > 1 else a)
            m = M.Motion(P, V, M.accelerations(P, V, z, z, T), T, lim)
            good = m.ok & (T.sum(1) < bt)
            best, bt = torch.where(good[:, None], T, best), torch.where(good, T.sum(1), bt)
    return best


def forms(k, lim):
    """name -> (Motion of the leaving, Pose or None). Knots, speeds and the state at the grasp (speed, acceleration 0) are those of V4 unless the name says otherwise."""
    P, V, S = k['P'], k['V'], k['S']
    z, one = torch.zeros_like(P[:, 0]), torch.ones_like(S)
    w1, w2 = half_way(P)

    def turned(both=True):
        W = V.clone()
        W[:, 1, :2] = V[:, 1, :2].norm(dim=-1, keepdim=True) * w1
        if both:
            W[:, 2, :2] = V[:, 2, :2].norm(dim=-1, keepdim=True) * w2
        return W

    def smooth(P, V, T):
        return M.Motion(P, V, M.accelerations(P, V, z, z, T), T, lim)

    def apart(P, V, S, quick=False):
        """Times from the level motion alone; yaw and height get the whole time, and only if that is too short everything grows."""
        Q, W = P.clone(), V.clone()
        Q[:, :, 2:], W[:, :, 2:] = P[:, :1, 2:], 0.
        T = fine_times(Q, W, lim) if quick else M.build(Q, W, z, lim, S).T
        need = least(P[:, 0], V[:, 0] * 0, P[:, -1], V[:, -1] * 0, lim)[:, 1:].amax(1)
        T = T * (need / T.sum(1)).clamp_min(1.)[:, None]
        m = smooth(Q, W, T)
        for _ in range(8):                                                   # a longer time can break a level limit of a curve that turns: 6 % as in motion.build
            if bool(m.ok.all()):
                break
            T = torch.where(m.ok[:, None], T, T * 1.06)
            m = smooth(Q, W, T)
        return m, Pose(P, V, T.sum(1))
    W = turned()
    P2, V2, S2 = P[:, [0, 2]], V[:, [0, 2]], S[:, 1:]
    V2 = V2.clone()
    V2d = V2.clone()
    V2d[:, 1, :2] = V2[:, 1, :2].norm(dim=-1, keepdim=True) * _n(P2[:, 1, :2] - P2[:, 0, :2])
    return {'A as planned': (M.build(P, V, z, lim, S), None),
            'B0 wish of the policy taken away': (M.build(P, V, z, lim, one), None),
            'B shortest time, same knots': (smooth(P, V, fine_times(P, V, lim)), None),
            'C1 direction at the knot': (M.build(P, turned(False), z, lim, S), None),
            'C direction at knot and exit': (M.build(P, W, z, lim, S), None),
            'D no knot': (M.build(P2, V2, z, lim, S2), None),
            'D2 no knot, exit straight on': (M.build(P2, V2d, z, lim, S2), None),
            'E yaw and height apart': apart(P, V, S),
            'B + C': (smooth(P, W, fine_times(P, W, lim)), None),
            'C + E': apart(P, W, S),
            'B + C + E': apart(P, W, one, True),
            'D2 + E': apart(P2, V2d, S2)}


def whole(c, m, pose, tg, region, off):
    """The stored approach up to the planned grasp, then the changed leaving. -> R (p, v, a, j) [N, T, 5] at 0.01 .. s, ticks (0.5 s after coming into the exit, as candidates.over), entered."""
    n = len(tg)
    t2 = m.t[:, -1:] + .01 * torch.arange(-500, 1, device=DEV)[None]
    d = (m.sample(t2.clamp_min(0))[0][..., :2] - region[:, None]).norm(dim=-1)
    into = (d <= .13) & (t2 > 0)
    end = tg + torch.where(into.any(1), t2[torch.arange(n, device=DEV), into.float().argmax(1)], m.t[:, -1]) + .5
    ticks = (end * 100).round().long().clamp_max(1700)
    T = int(ticks.max())
    t = K.DT * torch.arange(1, T + 1, device=DEV)[None].expand(n, T)
    q = list(m.sample((t - tg[:, None]).clamp_min(0)))
    R = [torch.nn.functional.pad(c['motion'][x].to(DEV), (0, 0, 0, max(T - c['motion'][x].shape[1], 0)))[:, :T] for x in ('pref', 'vref', 'aref', 'jref')]
    if pose is not None:
        for y, w in zip(q, pose.sample((t - tg[:, None]).clamp_min(0))):
            y[..., 2:4] = w[..., 2:4]
    late = (t > tg[:, None])[..., None]
    o = []
    for i, (a, b) in enumerate(zip(R, q)):
        # the pitch has its own curve behind the grasp: the stored one, and at rest when it is over (it ends at the old leaving knot; checked on the new curve with the table)
        x = torch.where(late, b, a)
        k = (c['ticks'].to(DEV) - 1)[:, None].expand(-1, T)
        keep = torch.minimum(torch.arange(T, device=DEV)[None].expand(n, -1), k)
        x[..., 4] = a[..., 4].gather(1, keep) * ((torch.arange(T, device=DEV)[None] <= k) | (i == 0))
        o.append(x)
    return o, ticks, into.any(1)


def checked(s, c, p, R, ticks, entered, ok):
    """What can be said without physics [N] each. Fingers, and the object in the gripper, as recorded; the object goes on rigidly from the hold."""
    import gripper as G
    import judge5
    import pose as PS
    from map_provider import OracleMap
    N, T = R[0].shape[:2]
    lim = M.limits(s['v_max'])
    t = torch.arange(T, device=DEV)[None]
    on = t < ticks[:, None]
    share = torch.stack([((M.groups(x) * on[..., None]).amax(1) / lim[:, i].clamp_min(1e-9)) for i, x in enumerate(R[1:])], 1)
    b = ((c['t_grasp'].to(DEV) * 100).round().long() - 2)[:, None]
    near = (t >= b - 1) & (t <= b + 3)
    dp = (R[0][:, 1:] - R[0][:, :-1]) / K.DT - (R[1][:, 1:] + R[1][:, :-1]) / 2
    dv = (R[1][:, 1:] - R[1][:, :-1]) / K.DT - (R[2][:, 1:] + R[2][:, :-1]) / 2
    jump = lambda x, w: (M.groups(x) * (near[:, 1:] & on[:, 1:])[..., None]).amax(1)[:, w].amax(-1)
    m = OracleMap(*(s[k] for k in ('centre', 'tyaw', 'half', 'top', 'thick')))
    X = G.GripperPoints(DEV)
    S = p['series']
    keep = torch.minimum(t.expand(N, -1), (c['ticks'].to(DEV) - 1)[:, None])
    q = S['q'].to(DEV).float()
    q = q.gather(1, keep.clamp_max(q.shape[1] - 1)[..., None].expand(-1, -1, 2))
    hit = (judge5._hits(X, m, R[0], q) & on).any(1)
    # the object, fixed to the gripper from the hold on
    h = p['judged']['hold'].long().to(DEV).clamp_min(0)
    i = torch.arange(N, device=DEV)
    at, obj, ax = (S[k].to(DEV).float()[i, h] for k in ('p', 'obj', 'ax'))      # ax is given in the frame of the gripper
    H = PS.matrix(at[:, 3], at[:, 4])
    rel = (H.transpose(1, 2) @ (obj - at[:, :3])[..., None])[..., 0]
    ax = _n(ax)
    u = _n(torch.linalg.cross(ax, torch.tensor([1., 0., 0.], device=DEV).expand_as(ax)))
    w = torch.linalg.cross(ax, u)
    f = 2 * math.pi * torch.arange(12, device=DEV) / 12
    ring = s['d'][:, None, None] / 2 * (torch.cos(f)[None, :, None] * u[:, None] + torch.sin(f)[None, :, None] * w[:, None])
    low = torch.full((N,), 9., device=DEV)
    for a in range(0, T, 200):
        x = R[0][:, a:a + 200]
        HH = PS.matrix(x[..., 3].reshape(-1), x[..., 4].reshape(-1)).view(N, -1, 3, 3)
        for e in (-1, 1):
            pt = rel[:, None] + e * s['h'][:, None, None] / 2 * ax[:, None] + ring      # [N, 12, 3]
            z = torch.einsum('ntij,nkj->ntki', HH, pt) + x[:, :, None, :3]
            over = (m.sdf(z[..., :2].flatten(1, 2)).view(N, -1, 12) < 0) & (on & (t >= h[:, None]))[:, a:a + 200, None]
            low = torch.minimum(low, torch.where(over, z[..., 2] - s['top'][:, None, None], 9.).amin((1, 2)))
    far = (((R[0][..., :2] - s['obj'][:, None, :2]).norm(dim=-1) > 8) | (R[0][..., 2] - s['top'][:, None] < -.10) | (R[0][..., 2] - s['top'][:, None] > .80)) & on
    o = dict(limits=(share.amax((1, 2)) <= 1.02) & ok, place_and_speed_without_a_jump=(jump(dp, [0, 1, 2, 3]) < .03) & (jump(dv, [0, 1, 2, 3]) < .6), gripper_free_of_the_board=~hit, object_free_of_the_board=low > -.003, exit_reached=entered, in_the_work_space=~far.any(1), short_enough=ticks < 1600)
    return o, share


def forms_run(run, u):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    r, n = RUNS['V4']
    Z, keep = {}, {}
    for e in PLACES:
        s, c, p, k = leaving_of(r, 'V4', n, e)
        lim, y = M.limits(s['v_max']), DT.yardstick(s)
        base = (c['some'] & p['judged']['held_after'].bool()).to(DEV)
        tg, beam = c['t_grasp'].to(DEV), p['judged']['beam'].long().to(DEV)
        old = c['motion']['pref'].to(DEV)
        for name, (m, pose) in forms(k, lim).items():
            R, ticks, into = whole(c, m, pose, tg, s['region'], None)
            good, share = checked(s, c, p, R, ticks, into, m.ok)
            T = R[0].shape[1]
            t = torch.arange(T, device=DEV)[None]
            d = DT.measure(dict(R=R, ticks=ticks, tg=tg), s, y=y)
            sp = R[1][..., :2].norm(dim=-1)
            there = ((R[0][..., :2] - s['region'][:, None]).norm(dim=-1) <= .15) & (t > beam[:, None])
            x = torch.where(there.any(1), there.float().argmax(1), ticks - 1)[:, None]
            w = (t >= beam[:, None] - 50) & (t <= x)
            a = R[2][..., :2]
            bend = (sp[..., None] * 0 + (R[1][..., :1] * a[..., 1:] - R[1][..., 1:2] * a[..., :1])).abs()[..., 0] / sp.clamp_min(.1) ** 3
            out = (t > (tg * 100).long()[:, None]) & (t <= x)
            q = min(T, old.shape[1])
            tt = ((tg * 100).long()[:, None] + torch.arange(1, 31, device=DEV)[None]).clamp_max(q - 1)
            i = torch.arange(128, device=DEV)[:, None]
            fine = torch.stack(list(good.values()), 1).all(1)
            o = dict(base=base, start=torch.arange(128, device=DEV), ok=fine, **{f'ok_{a_}': b_ for a_, b_ in good.items()}, low=torch.where(w, sp, 99.).amin(1), seconds=d['seconds_out'], way=d['out'], excess=d['excess'], excess_out=d['excess_out'], turned=d['turned_out'] / A.D, jerk=torch.where(out, R[3][..., :2].norm(dim=-1), 0.).square().sum(1).mul(K.DT).sqrt(), jerk_yaw=(R[3][..., 3] * out).square().sum(1).mul(K.DT).sqrt(), tightest_bend_radius=1 / torch.where(out, bend, 0.).amax(1).clamp_min(1e-3),
                     moved_within_03_s_mm=1000 * (R[0][i, tt, :3] - old[i, tt, :3]).norm(dim=-1).amax(1), **{b_: share[:, h].amax(-1) for h, b_ in enumerate(('speed_share', 'acceleration_share', 'jerk_share'))}, **geometry_class(s), side=A.sides().to(DEV))
            Z.setdefault(name, []).append(o)
            if e == 'E0':
                keep[name] = (R[0].cpu(), sp.cpu(), ticks.cpu(), fine.cpu())
    Z = {a: {k_: torch.cat([o[k_] for o in x]) for k_ in x[0]} for a, x in Z.items()}
    res = dict(note=__doc__, unit='of the motions of V4 that physics grasped and held (base); a share counts only motions with all checks passed. Interval: the start (mean over its places). Changed curves were not run', base=int(Z['A as planned']['base'].sum()), forms={})

    def per_start(x, w):
        num, den = torch.zeros(128, device=DEV).index_add(0, Z['A as planned']['start'][w], x[w].float()), torch.zeros(128, device=DEV).index_add(0, Z['A as planned']['start'][w], torch.ones_like(x[w].float()))
        return (num / den.clamp_min(1))[den > 0]
    est = lambda y: [round(100 * float(y.mean()), 1), round(196 * float(y.std()) / len(y) ** .5, 1)]
    A0 = Z['A as planned']
    for name, x in Z.items():
        g = x['base']
        v = res['forms'][name] = dict(all_checks_passed=est(per_start(x['ok'], g)), failed={k_[3:]: int((g & ~x[k_]).sum()) for k_ in x if k_.startswith('ok_')})
        both = g & x['ok'] & A0['ok']
        for q in (.2, .3, .5, .75):
            f, f0 = x['ok'] & (x['low'] >= q), A0['ok'] & (A0['low'] >= q)
            v[f'never_below_{q}'] = est(per_start(f, g))
            if q == .5:
                v['never_below_0.5_against_A'] = est(per_start(f.float() - f0.float(), g))
        v['of_those_passed'] = {k_: q3(x[k_][g & x['ok']], 3) for k_ in ('low', 'seconds', 'way', 'excess', 'excess_out', 'turned', 'jerk', 'jerk_yaw', 'tightest_bend_radius', 'moved_within_03_s_mm', 'speed_share', 'acceleration_share', 'jerk_share')}
        v['against_A_mean'] = {k_: round(float((x[k_] - A0[k_])[both].mean()), 3) for k_ in ('low', 'seconds', 'way', 'excess_out', 'turned', 'jerk', 'jerk_yaw')}
        for c_ in ('exit_against_the_edge', 'exit_against_the_line_from_the_start'):
            v[f'never_below_0.5_by_{c_}'] = {f'{a} .. {b}': est(per_start(x['ok'] & (x['low'] >= .5), g & w)) for a, b in ((0, 60), (60, 120), (120, 181)) for w in [(x[c_] >= a) & (x[c_] < b)] if bool((g & w).any())}
    json.dump(res, open(F.RESULTS / 'leaving_forms.json', 'w'), indent=1)
    for name, v in res['forms'].items():
        print(name.ljust(34), 'ok', v['all_checks_passed'], {q: v[f'never_below_{q}'] for q in (.2, .5, .75)}, 'vs A', v['never_below_0.5_against_A'], v['against_A_mean'], {k_: n_ for k_, n_ in v['failed'].items() if n_}, 'moved', v['of_those_passed']['moved_within_03_s_mm'])
    show = [q for q in ('A as planned', 'B shortest time, same knots', 'C direction at knot and exit', 'D2 no knot, exit straight on', 'E yaw and height apart', 'B + C + E') if q in keep]
    s, c, p, k = leaving_of(r, 'V4', n, 'E0')
    low, g = keep['A as planned'][1], (c['some'] & p['judged']['held_after'].bool())
    ang = geometry_class(s)['exit_against_the_edge'].cpu()
    w = Z['A as planned']['low'][:128].cpu()
    pick = [int(torch.where(g & (w < .5) & (ang >= a) & (ang < b), (w - .35).abs(), torch.tensor(9.)).argmin()) for a, b in ((0, 60), (60, 120), (120, 181))] + [int(torch.where(g & (w < .5), w, torch.tensor(9.)).argmin())]
    fig, ax = plt.subplots(2, 4, figsize=(19, 8.5), layout='constrained')
    col = ('#374151', '#2a78d6', '#eb6834', '#1baf7a', '#4a3aa7', '#e87ba4')
    for a, b, i in zip(ax[0], ax[1], pick):
        a.fill(*box(s, i).T, color='#e5e7eb'), a.plot(*s['obj'][i, :2].cpu(), 'o', color='#e34948', ms=6), a.plot(*s['region'][i].cpu(), 'x', color='#374151', ms=8)
        t0 = int(c['t_grasp'][i] * 100)
        for q, cc in zip(show, col):
            P_, sp, tk, ok = keep[q]
            n_ = int(tk[i])
            lab = q + ('' if ok[i] else ' (not allowed)')
            a.plot(*P_[i, t0 - 30:n_, :2].T, color=cc, lw=1.8, ls='-' if ok[i] else ':'), b.plot((torch.arange(t0 - 50, n_) - t0) * .01, sp[i, t0 - 50:n_], color=cc, lw=1.8, ls='-' if ok[i] else ':', label=lab)
        a.set_aspect('equal'), a.set_title(f'start {i}, exit {float(ang[i]):.0f} deg from the edge normal', fontsize=10), b.axhline(.5, color='#9ca3af', ls='--', lw=1), b.set_ylim(0), b.set_xlabel('time against the planned grasp [s]'), b.legend(frameon=False, fontsize=7)
        [q.spines[['top', 'right']].set_visible(False) for q in (a, b)], b.grid(alpha=.25)
    ax[1, 0].set_ylabel('planned level speed [m/s]')
    fig.savefig(F.RESULTS / 'figures/leaving_forms.png', dpi=90), plt.close(fig)


def box(s, i):
    from .outline import rectangle
    return rectangle({k: s[k][i:i + 1] for k in ('centre', 'tyaw', 'half')}).a[0].cpu()


if __name__ == '__main__':
    dict(why=why, forms=forms_run)[sys.argv[1]](sys.argv[2], int(sys.argv[3]))
