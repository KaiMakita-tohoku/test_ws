"""The same 64 motions of the hand, solved for a base that only drives forwards and never stops (rules: knowledge/tasks/ee_forward.md, 1.1).

  python -m ee_whole_body.forward solve BN|BF|BFP pilot|rest   (BN: B with this stronger search)   -> cache/forward_<cond>_<part>.pt
  python -m ee_whole_body.forward follow ball|cylinder      -> cache/forward_followed_<shape>.pt     B, BN, BF, BFP x 64 in the simulator with track.Hand (true pose of the body: ideal state estimate)
  python -m ee_whole_body.forward report                    -> results/forward.json
B: the solutions of resolve.py as they are.  BF: + signed speed of the base >= 0.1 m/s everywhere.  BFP: + base within 15 deg of one edge near the grasp (nearest edge or its neighbour, fixed within one attempt).
Everything is judged on the C2 spline that the robot follows, not at the knots. Not found is not 'impossible'."""
import math
import sys
import time

import torch

from . import HERE
from . import plans as PL
from . import resolve as Q
from .drive import Drives

DEV, D = 'cuda:0', math.pi / 180
SLOWEST, DESIGN_SPEED, STILL, START = .10, .15, .05, .5                      # m/s; hand slower than STILL at the start: no least speed (but no going back) during START s
TOL, DESIGN_TOL, NEAR_EDGE = 15., 13.5, .35                                  # deg; an edge counts if the object is no deeper than this behind it [m]
EVEN = (8., 16., 8., 100.)                                                   # preference (no condition) for even motions: a zigzag from knot to knot costs nothing at the knots but much on the curve
WHEEL_SPEED, WHEEL_TORQUE = 40.8, 19.8
half_turn = lambda e: torch.atan2(torch.sin(2 * e), torch.cos(2 * e)) / 2    # angle to the nearer of the two directions of a line
KINDS = ('position', 'yaw', 'tilt', 'slip', 'speed', 'acceleration', 'table', 'itself', 'balance', 'limits', 'friction', 'load', 'wheels', 'forward', 'parallel')


def forward_speed(p, v):
    return v[..., 0] * torch.cos(p[..., 2]) + v[..., 1] * torch.sin(p[..., 2])


def standing(pref):
    """Does the hand stand still at the start? [N]"""
    return (pref[:, 5, :2] - pref[:, 0, :2]).norm(dim=1) / .05 < STILL


def least_speed(t, still):
    """Least signed speed asked for at the times t [N, S]."""
    return torch.where(still[:, None] & (t < START), -.01, SLOWEST)


def both_edges(sc):
    """Directions of the nearest edge and of its neighbour [N, 2], does the edge count [N, 2]."""
    d = sc['obj'][:, :2] - sc['centre']
    c, s = torch.cos(sc['tyaw']), torch.sin(sc['tyaw'])
    room = sc['half'] - torch.stack((c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]), 1).abs()
    first = sc['tyaw'] + torch.where(room[:, 0] < room[:, 1], math.pi / 2, 0.)
    return torch.stack((first, first + math.pi / 2), 1), torch.stack((torch.ones_like(room[:, 0], dtype=torch.bool), room.amax(1) <= NEAR_EDGE), 1)


def make(ground, reach, pitch=False):
    import path as P_
    import whole as B
    base = Q.make(B.Path5 if pitch is True or pitch == 'range' else P_.Path, ground)

    class Forward(base):
        def knot(self, x, goal, box, act, w):
            r = super().knot(x, goal, box, act, w)
            if pitch != 'cone':
                return r
            b, s, q = self.split(x)                                          # the cone of path.py, around the planned axis of the hand instead of the vertical
            T = self.r.stand(b, s) @ self.r.arm(q)
            e, t = off_axis(T, (goal[:, 4] + goal[:, 5]) / 2)
            return torch.cat((r, e / e.norm(dim=-1, keepdim=True).clamp_min(1e-6) * (t - CONE).clamp_min(0)[:, None] / .01 * w[0]), 1)

        def link(self, a, b, c, dt, on2, w):
            r = super().link(a, b, c, dt, on2, w)
            h, d = (a[:, 2] + b[:, 2]) / 2, b - a
            f = (torch.cos(h) * d[:, 0] + torch.sin(h) * d[:, 1]) / dt
            g = (torch.cos((b[:, 2] + c[:, 2]) / 2) * (c - b)[:, 0] + torch.sin((b[:, 2] + c[:, 2]) / 2) * (c - b)[:, 1]) / dt
            k = dt ** 2
            even = torch.cat((((g - f) / dt / EVEN[0])[:, None], ((a - 2 * b + c)[:, 2] / k / EVEN[1])[:, None], (a - 2 * b + c)[:, 3:5] / k[:, None] / EVEN[2], (a - 2 * b + c)[:, 5:] / k[:, None] / EVEN[3]), 1) * on2[:, None]
            if pitch == 'range':                                             # speed, acceleration of the pitch of the hand; its jerk against the accelerations beside it from the round before (`lagged`)
                if getattr(self, 'near_pitch', (None,))[0] is not self.base:
                    self.near_pitch = self.base, [self.pitch(u) for u in self.base]
                p = [k_ if u is v else self.pitch(u) for u, v, k_ in zip((a, b, c), self.base, self.near_pitch[1])]
                over = lambda v, h: (v.abs() - h).clamp_min(0) * v.sign()
                ac, (before, behind) = (p[0] - 2 * p[1] + p[2]) / k, self.beside
                z = torch.stack((over((p[1] - p[0]) / dt, .95 * PITCH_LIM[0]) / .1, over(ac, .8 * PITCH_LIM[1]) / .4 * on2, over(ac - before, .5 * PITCH_LIM[2] * PL.H) / .2 * on2, over(behind - ac, .5 * PITCH_LIM[2] * PL.H) / .2 * on2), 1)
                even = torch.cat((even, z * min(1., 3 * w)), 1)
            return torch.cat((r, ((self.floor - f).clamp_min(0) / .05 * min(1., .1 + 2 * w))[:, None], even), 1)

        def pitch(self, x):
            T = self.r.stand(x[:, :3], x[:, 3:5]) @ self.r.arm(x[:, 5:])
            y = torch.atan2(T[:, 1, 0], T[:, 0, 0])
            return torch.atan2(-(torch.cos(y) * T[:, 0, 2] + torch.sin(y) * T[:, 1, 2]), -T[:, 2, 2])

        def lagged(self, x, live):
            """Accelerations of the pitch at the knots before and behind each link, 0 beyond the ends."""
            N, K = live.shape
            p = self.pitch(x.reshape(-1, 10)).view(N, K)
            a = torch.zeros(N, K, device=DEV)
            a[:, 1:-1] = (p[:, :-2] - 2 * p[:, 1:-1] + p[:, 2:]) / PL.H ** 2 * live[:, 2:]
            on = live[:, 1:].flatten()                                       # link m: knots m, m + 1, m + 2; its acceleration belongs to m + 1
            nxt = torch.cat((a[:, 2:], torch.zeros(N, 1, device=DEV)), 1)
            last = torch.cat((live[:, 3:], torch.zeros(N, min(3, K - 1), dtype=torch.bool, device=DEV)), 1)[:, :K - 1]
            own = a[:, 1:]
            nxt, prv = torch.where(last, nxt, own), a[:, :-1].clone()
            prv[:, 0] = own[:, 0]                                            # nothing to compare with at the ends
            self.beside = prv.flatten()[on], nxt.flatten()[on]

        def optimise(self, x, goal, live, box, dt, cond, iters=45, still=None, **k):
            t = (torch.arange(live.shape[1] - 1, device=DEV) * PL.H)[None].expand(len(x), -1)
            self.floor = torch.where(still[:, None] & (t < START), 0., DESIGN_SPEED).flatten()[live[:, 1:].flatten()]
            self.floor = self.floor if self.forward else self.floor * 0 - 99.   # B: may go backwards
            self.live, self.seen = live, []
            return super().optimise(x, goal, live, box, dt, cond, iters, **k)

        def nearest(self, x, box):
            if pitch == 'range':                                             # path.py asks for the active points every third round (all of the last ones) with all knots in use, in parts: the accelerations beside are renewed with them
                self.seen.append(x)
                if sum(map(len, self.seen)) == int(self.live.sum()):
                    y = torch.zeros(self.live.numel(), 10, device=DEV)
                    y[self.live.flatten()] = torch.cat(self.seen)
                    self.lagged(y.view(*self.live.shape, 10), self.live)
                    self.seen = []
            return super().nearest(x, box)
    P = Forward(reach)
    if pitch == 'cone':
        P.tol = 9.
    return P


CONE = 5 * D
PITCH_LIM = (60 * D, 180 * D, 720 * D)                                       # as for a planned pitch (ee_motion/motion.py): provisional


def off_axis(T, th):
    """Axis of the hand (z of T) against the one it should have at its own yaw and the pitch th: part across it [N, 3], angle [N]."""
    from pose import FLIP, matrix
    yaw = torch.atan2(T[:, 1, 0], T[:, 0, 0])
    d = (matrix(yaw, th) * torch.tensor(FLIP, device=T.device, dtype=T.dtype))[:, :3, 2]
    z = T[:, :3, 2]
    c = (z * d).sum(-1)
    e = z - c[:, None] * d
    return e, torch.atan2(e.norm(dim=-1), c)


def on_curve(P, x, last, fine_at, box, phi, near, still, tol, forward=True, pitch_at=None, cone=False, within=None, step=.02, chunk=40_000):
    """Every condition on the C2 spline. x [N, K, 10]; fine_at(t [N, S]) -> place and yaw asked for [N, S, 4]; phi [N] edge, near(t) window. -> dict of [N]."""
    r, S_, z = P.r, P.S, PL.smooth(x, last)
    N, end = len(x), last[:, None] * PL.H
    S = int(round(float(end.max()) / step)) + 1
    t = (torch.arange(S, device=DEV) * step)[None].expand(N, -1)
    on = t <= end + 1e-6
    y, v, _ = PL.at(z, last, t.minimum(end))
    i = on.flatten().nonzero()[:, 0]
    X, m = y.reshape(-1, 10)[i], i // S
    from library import ground_clearance
    from model import tilt
    want = fine_at(t).reshape(-1, 4)[i]
    th = pitch_at(t).reshape(-1)[i] if pitch_at else None
    R = []
    for k in range(0, len(i), chunk):
        b, s, q = P.split(X[k:k + chunk])
        s, mm = s.clamp(0, .252), m[k:k + chunk]
        W = r.stand(b, s)
        T = W @ r.arm(q)
        tl, yw = tilt(T[:, :3, :3])
        if cone:
            tl = off_axis(T, th[k:k + chunk])[1]
        elif pitch_at:                                                         # worst of pitch beside the plan and roll
            from pose import angles, from_g
            yw, pi, ro = angles(from_g(T[:, :3, :3]))
            tl = torch.maximum((pi - th[k:k + chunk]).abs(), ro.abs())
        w = want[k:k + chunk]
        R.append(torch.stack(((T[:, :3, 3] - w[:, :3]).norm(dim=1), torch.atan2(torch.sin(yw - w[:, 3]), torch.cos(yw - w[:, 3])).abs(), tl, S_.box_distance(W, q, s, (box[0][mm], box[1][mm])),
                              torch.minimum(S_.self_distance(q, s), ground_clearance(S_, W)), r.stability(s, q), torch.minimum(r.limit_margin(q), torch.minimum(X[k:k + chunk, 3:5], .252 - X[k:k + chunk, 3:5]).amin(1) + 1e-3)), 1))
    R = torch.cat(R)
    top = lambda u: torch.zeros(N, device=DEV).index_reduce_(0, m, u, 'amax', include_self=False)
    low = lambda u: torch.zeros(N, device=DEV).index_reduce_(0, m, u, 'amin', include_self=False)
    big = lambda u, o=on: torch.where(o, u, torch.tensor(-9., device=DEV)).amax(1)
    f, h = forward_speed(y, v), y[..., 2]
    slip = (-torch.sin(h) * v[..., 0] + torch.cos(h) * v[..., 1]).abs()
    j = torch.stack((v[..., 5], v[..., 6], v[..., 7] + v[..., 8], v[..., 7] - v[..., 8], v[..., 9]), -1).abs() / P.vq
    sp = torch.stack((f.abs() / P.vb, v[..., 2].abs() / P.wb, v[..., 3:5].abs().amax(-1) / P.vs, j.amax(-1)), -1).amax(-1)
    ti = t.clamp_min(.05).minimum(end - .05)
    g = P.ground.along(z, last, ti)
    gr = P.ground
    wheel = torch.maximum((f + v[..., 2] * gr.half).abs(), (f - v[..., 2] * gr.half).abs()) / r.wheel_r
    torque = torch.maximum(g['fl'].abs(), g['fr'].abs()) * r.wheel_r
    a = torch.where(near(t) & on, half_turn(h - phi[:, None]).abs() / D, 0.).amax(1)
    out = dict(position=top(R[:, 0]), yaw=top(R[:, 1]), tilt=top(R[:, 2]), table=low(R[:, 3]), itself=low(R[:, 4]), balance=low(R[:, 5]), limit=low(R[:, 6]), slip=big(slip), speed=big(sp), need=big(g['need']), least=-big(-g['least']), wheel_speed=big(wheel), wheel_torque=big(torque),
               slowest=-big(-torch.where(still[:, None] & (t < START), 9., f)), spare_speed=-big(-(f - least_speed(t, still))), angle=a, mean_speed=(f * on).sum(1) / on.sum(1))
    # acceleration from the knots, as in path.check
    live = torch.arange(x.shape[1], device=DEV)[None] <= last[:, None]
    K1 = (x[:, 1:] - x[:, :-1]) / PL.H
    th = (x[:, 1:, 2] + x[:, :-1, 2]) / 2
    V = torch.cat(((torch.cos(th) * K1[..., 0] + torch.sin(th) * K1[..., 1])[..., None] / P.ab, K1[..., 2:3] / P.aw, K1[..., 3:5] / P.as_, torch.stack((K1[..., 5], K1[..., 6], K1[..., 7] + K1[..., 8], K1[..., 7] - K1[..., 8], K1[..., 9]), -1) / P.aq), -1)
    out['acceleration'] = ((V[:, 1:] - V[:, :-1]).abs().amax(-1) / PL.H * live[:, 2:]).amax(1)
    out['kinds'] = torch.stack((out['position'] <= .01, out['yaw'] <= 3 * D, out['tilt'] <= 6 * D, out['slip'] <= .05, out['speed'] <= 1.02, out['acceleration'] <= 1.1, out['table'] > 0, out['itself'] > 0, out['balance'] > 0, out['limit'] >= -1e-3, out['need'] <= Q.LIMIT, out['least'] >= Q.LEAST,
                                (out['wheel_speed'] <= WHEEL_SPEED) & (out['wheel_torque'] <= WHEEL_TORQUE), out['spare_speed'] >= 0, out['angle'] <= (tol if tol is not None else 91.)), 1)
    if within is not None:                                                   # range of the pitch by time (lo, hi: functions of t), roll +-5 deg, speed .. jerk of the pitch
        from pose import angles, from_g
        A = []
        for k in range(0, len(i), chunk):
            b, s, q = P.split(X[k:k + chunk])
            A.append(torch.stack(angles(from_g((r.stand(b, s.clamp(0, .252)) @ r.arm(q))[:, :3, :3])), 1)[:, 1:])
        p, ro = (torch.zeros(N * S, device=DEV).index_copy_(0, i, v).view(N, S) for v in torch.cat(A).unbind(1))
        lo, hi = within(t)
        out['pitch_over'], out['roll_over'] = big(torch.maximum(p - hi, lo - p)), big(ro.abs()) - 5 * D
        ok_ = lambda n: on[:, n:]
        v1 = (p[:, 1:] - p[:, :-1]) / step
        a1 = (p[:, 4:] - 2 * p[:, 2:-2] + p[:, :-4]) / (2 * step) ** 2
        j1 = (a1[:, 5:] - a1[:, :-5]) / (5 * step)
        w = near(t) & on
        out['pitch_rate'], out['pitch_acceleration'], out['pitch_jerk'] = (big(v.abs(), ok_(n)) for v, n in ((v1, 1), (a1, 4), (j1, 9)))
        out['pitch_turn_in_grasp'] = big(p, w) + big(-p, w)
        out['pitch_kinds'] = torch.stack((out['pitch_rate'] <= 1.02 * PITCH_LIM[0], out['pitch_acceleration'] <= 1.1 * PITCH_LIM[1], out['pitch_jerk'] <= 1.1 * PITCH_LIM[2]), 1)
        out['kinds'][:, 2] = (out['pitch_over'] <= 1 * D) & (out['roll_over'] <= 1 * D)
        out['kinds'][:, 5] &= out['pitch_kinds'].all(1)
    out['ok_but_forward'] = out['kinds'][:, :13].all(1)
    out['ok'] = out['kinds'][:, :15 if tol is not None else 14 if forward else 13].all(1)
    return out


def rolled(b, tcp, k0, live, back=.2, fast=2.8, turn=2., gain=2.):
    """A base that only drives forwards and tries to keep the hand where it was (frame of the base) at the knot k0: a beginning for the search. b [n, 3] at k0, tcp [n, K, 2] -> [n, K, 3]"""
    n, K = tcp.shape[:2]
    c, s = torch.cos(b[:, 2]), torch.sin(b[:, 2])
    i = torch.arange(n, device=DEV)
    d = tcp[i, k0] - b[:, :2]
    ox, oy = c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]
    lx = torch.where(ox.abs() < .25, torch.where(ox < 0, -.25, .25), ox)
    out = b[:, None].repeat(1, K, 1)
    for way in (1, -1):
        y = b.clone()
        for k in range(K - 1):
            a = k0 + way * k
            nxt = a + way
            go = (nxt >= 0) & (nxt < K)
            a_, n_ = a.clamp(0, K - 1), nxt.clamp(0, K - 1)
            u = (tcp[i, n_] - tcp[i, a_]) / (way * PL.H)
            c, s = torch.cos(y[:, 2]), torch.sin(y[:, 2])
            p = y[:, :2] + torch.stack((c * ox - s * oy, s * ox + c * oy), 1)
            u = u + way * gain * (tcp[i, a_] - p)
            w = ((-s * u[:, 0] + c * u[:, 1]) / lx).clamp(-turn, turn)
            v = (c * u[:, 0] + s * u[:, 1] + w * oy).clamp(back, fast)
            h = y[:, 2] + way * w * PL.H / 2
            y = torch.where(go[:, None], y + way * PL.H * torch.stack((v * torch.cos(h), v * torch.sin(h), w), 1), y)
            out[i[go], nxt[go]] = y[go]
    return out


def begin(P, M, starts, box, old, phis, use, parallel, lib=2500, look=10):
    """Start 0: the old solution; 1 .. 15 grasps carried along with the hand; 16 .. : grasps whose base only drives forwards."""
    import path as P_
    from model import tilt
    N, K = M.live.shape
    ar = torch.arange(N, device=DEV)
    g, X = M.goal[ar, M.kh], torch.zeros(N, starts, K, P_.NX, device=DEV)
    zs, last = (g[:, 2] / .02).round() * .02, M.live.sum(1) - 1
    for zz in zs.unique().tolist():
        q, s, W, T, _ = P.R.library('C2', zz, lib)
        n, yb = len(q), tilt(T[:, :3, :3])[1]
        for m in (zs == zz).nonzero()[:, 0].tolist():
            t = torch.cat((M.kh[m:m + 1], torch.linspace(0, 1, look - 1, device=DEV).mul(last[m]).round().long()))
            G, room = M.goal[m, t], torch.zeros(look, n, device=DEV)
            for j in range(look):
                Mw, b = P.R.place(W, T, G[j:j + 1, :2].expand(n, 2), G[j:j + 1, 3].expand(n))
                Mw[:, 2, 3] += G[j, 2] - zz if j else 0.
                room[j] = (.03 - P_._coarse(P, Mw, q, s, box[0][m], box[1][m])).clamp(0, .2)
                if j == 0:
                    b0 = b
            extra = torch.zeros(n, device=DEV)
            if parallel:
                e = half_turn(b0[:, 2:3] - phis[m][None]).abs() + (~use[m])[None] * 9.
                extra = 1.5 * (e.amin(1) - DESIGN_TOL * D).clamp_min(0)
            f = torch.stack((torch.cos(G[0, 3] - yb), torch.sin(G[0, 3] - yb), torch.cos(q[:, 0]) * .7, torch.sin(q[:, 0]) * .7, q[:, 1] * .7), 1)
            half = starts // 2
            for a, c0, cost in ((0, 6. * room[0] + room[1:].sum(0) + extra, half), (half, 9. * room[0] + extra, starts)):
                cost, c_end = (c0, cost)
                ks = []
                for _ in range(a, c_end):
                    k = int(cost.argmin())
                    cost = cost + .15 * torch.exp(-((f - f[k]).square().sum(1)) / .3)
                    ks.append(k)
                ks = torch.tensor(ks, device=DEV)
                X[m, a:c_end, :, 3:5], X[m, a:c_end, :, 5:] = s[ks][:, None], q[ks][:, None]
                if a == 0:
                    for c, k in enumerate(ks.tolist()):
                        X[m, c, :, :3] = P.R.place(W[k:k + 1].expand(K, 4, 4), T[k:k + 1].expand(K, 4, 4), M.goal[m, :, :2], M.goal[m, :, 3])[1]
                else:
                    X[m, a:c_end, :, :3] = rolled(b0[ks], M.goal[m, None, :, :2].expand(len(ks), -1, -1), M.kh[m:m + 1].expand(len(ks)), None)
    h = X[..., 2]
    e = h[..., 1:] - h[..., :-1]
    X[..., 2] = torch.cat((h[..., :1], h[..., :1] + torch.atan2(torch.sin(e), torch.cos(e)).cumsum(-1)), -1)
    if old is not None:
        X[:, 0] = old[:, :K]
    return X


def driven(X, V, M, phis, use, parallel, near, still, cone=False, spec=None, near_g=None):
    """The second half of the beginnings: 8 stay as `rolled`, 16 come from drive.py."""
    gen = torch.Generator(device=DEV).manual_seed(3)
    n, t = X.shape[1] // 2, M.tab
    for m in range(len(X)):
        go = lambda runs, p: V.sample(M.goal[m], M.live[m], dict(centre=t['centre'][m], tyaw=t['tyaw'][m], half=t['size'][m] / 2), phis[m][use[m]] if parallel else None, near[m], bool(still[m]), runs=runs, gen=gen, pitch=p)[0]
        if spec is not None and spec[0][1] > 7.5:                            # free pitch: a quarter begins level, the others with postures drawn evenly from the range, approach and leaving each for itself
            x, first_g = [go(n // 4, None)], int(near_g[m].float().argmax())
            for _ in range(6):
                a_, l_ = (spec[0][0] + (spec[0][1] - spec[0][0]) * torch.rand(2, generator=gen, device=DEV)) * D
                p_ = torch.where(near_g[m], 0., torch.where(torch.arange(len(near_g[m]), device=DEV) < first_g, a_, l_))
                x.append(go(n // 8, p_))
            x = torch.cat(x)
        else:
            x = go(n, (M.goal[m, :, 4] + M.goal[m, :, 5]) / 2 if cone else None)
        L = int(M.live[m].sum())
        for _ in range(3):                                                   # the drawn drives are jagged
            y = torch.cat((x[:, :1], x[:, :L], x[:, L - 1:L]), 1)
            y[..., 2] = torch.cat((y[:, :1, 2], y[:, :1, 2] + half_turn_full(y[:, 1:, 2] - y[:, :-1, 2]).cumsum(1)), 1)
            x[:, :L] = (y[:, :-2] + 2 * y[:, 1:-1] + y[:, 2:]) / 4
        h = x[..., 2]
        X[m, n // 2:n], X[m, n:] = X[m, n:n + n // 2].clone(), torch.cat((x[..., :2], torch.cat((h[:, :1], h[:, :1] + half_turn_full(h[:, 1:] - h[:, :-1]).cumsum(1)), 1)[..., None], x[..., 3:]), -1)
    return X


def half_turn_full(e):
    return torch.atan2(torch.sin(e), torch.cos(e))


def solve_set(d, parallel, forward=True, starts=32, keep=10, iters=(24, 70), part=32, old='x', log='', pitch=False, spec=None):
    """pitch: False: level hand; 'cone': planned pitch, axis of the hand within the same 5 deg of it; True: pitch and roll within +-5 deg each (labels.py tilt). d: motions as in cache/chosen.pt. -> dict with x and every figure of `on_curve` for the best attempt of every motion."""
    import whole as B
    from .dynamics import Ground
    t0, R = time.time(), B.tables.Reach()
    ground = Ground(R.r)
    P = make(ground, R, pitch)
    P.ground, V = ground, Drives(R)
    res, KM = [], int((d['ticks'].max() - 1) // 10) + 1
    for a in range(0, len(d['ticks']), part):
        torch.manual_seed(0)
        P.forward, i = forward, slice(a, a + part)
        e = {k: ({h: z[i] for h, z in v.items()} if isinstance(v, dict) else v[i]) for k, v in d.items() if k != 'rows'}
        M = B.Given('forward', e['pref'], e['ticks'], e['hold'], e['beam'], e['scene'], tol=(5 * D, 5 * D))      # with pitch: planned +-5 deg, roll +-5 deg; without: the cone of 5 deg of path.py
        if pitch == 'range':                                                 # spec: (lo, hi) of approach and leaving, (lo, hi) of the grasp [deg]; roll +-5 deg
            for q_, step_ in (('goal', .1), ('fine', .02)):
                z = getattr(M, q_)
                t_ = (torch.arange(z.shape[1], device=DEV) * step_)[None]
                z[..., 4], z[..., 5], z[..., 6] = *bounds(spec, t_, e['beam'].to(DEV), e['hold'].to(DEV)), 5 * D
        N, K = M.live.shape
        phis, use = both_edges(M.scene)
        box, still, last = M.boxes(True), standing(e['pref'].to(DEV)), M.live.sum(1) - 1
        X = begin(P, M, starts, box, e[old].to(DEV) if old else None, phis, use, parallel)
        tb, th = e['beam'].to(DEV)[:, None] * .01, e['hold'].to(DEV)[:, None] * .01
        tn = (torch.arange(K, device=DEV) * PL.H)[None]
        X = driven(X, V, M, phis, use, parallel, (tn >= tb - .3) & (tn <= th + .3), still, pitch == 'cone', spec if pitch == 'range' else None, near_g=(tn >= tb - .3) & (tn <= th + .3))
        print('BEGINNINGS', round(time.time() - t0), 's', flush=True)
        j = torch.arange(N, device=DEV).repeat_interleave(starts)
        head = X[torch.arange(N, device=DEV), :, M.kh, 2].flatten()
        off = half_turn(head[:, None] - phis[j]).abs() + (~use[j]) * 9.
        phi = phis[j].gather(1, off.argmin(1)[:, None])[:, 0]                 # one edge per attempt, never changed
        tk = (torch.arange(K, device=DEV) * PL.H)[None]
        tol = torch.where((tk >= tb - .3 - .05) & (tk <= th + .3 + .05), DESIGN_TOL * D if parallel else 2., 2.)

        def go(x, idx, phi, f, l, batch=640):
            o = []
            for k in range(0, len(x), batch):
                m, ph = idx[k:k + batch], phi[k:k + batch]
                goal = torch.cat((M.goal[m][..., :7], ph[:, None, None].expand(-1, K, 1), tol[m][..., None]), -1)
                o.append(P.optimise(x[k:k + batch], goal, M.live[m], tuple(z[m] for z in box), torch.full((len(m),), PL.H, device=DEV), 'C2', l, first=f, still=still[m]))
            return tuple(torch.cat(z) for z in zip(*o))
        x, c = go(X.view(N * starts, K, -1), j, phi, 0, iters[0])
        b = (c.view(N, starts).topk(keep, 1, largest=False).indices + torch.arange(N, device=DEV)[:, None] * starts).flatten()
        x, idx, phi, start = x[b], j[b], phi[b], b % starts
        x, c = go(x, idx, phi, iters[0], iters[1])
        q = []
        for k in range(0, len(x), 160):
            m, pr = idx[k:k + 160], e['pref'].to(DEV)
            q.append(on_curve(P, x[k:k + 160], last[m], lambda t: path_at(pr[m], e['ticks'].to(DEV)[m], t), tuple(z[m] for z in box), phi[k:k + 160], lambda t: (t >= tb[m] - .3) & (t <= th[m] + .3), still[m], TOL if parallel else None, forward, (lambda t: path_at(pr[m][..., [0, 1, 2, 4]], e['ticks'].to(DEV)[m], t)[..., 3]) if pitch and pitch != 'range' else None, pitch == 'cone', (lambda t: bounds(spec, t, e['beam'].to(DEV)[m], e['hold'].to(DEV)[m])) if pitch == 'range' else None))
        q = {k: torch.cat([z[k] for z in q]) for k in q[0]}
        v = (q['ok'].float() * 1e6 - c.clamp_max(1e5)).view(N, keep)          # one that keeps everything, else the cheapest
        b = v.argmax(1) + torch.arange(N, device=DEV) * keep
        pad = lambda z: torch.nn.functional.pad(z, (0, 0, 0, KM - K), mode='replicate') if K < KM else z
        res.append(dict(x=pad(x[b]).cpu(), cost=c[b].cpu(), phi=phi[b].cpu(), start=start[b].cpu(), attempts_ok=q['ok'].view(N, keep).sum(1).cpu(), **{k: z[b].cpu() for k, z in q.items()}))
        print('FORWARD', log, a, 'found', int(res[-1]['ok'].sum()), 'of', N, {k: int(z) for k, z in zip(KINDS, res[-1]['kinds'].sum(0))}, 'best attempts: old, carried, rolled, driven', torch.bincount(torch.tensor([0] + [1] * 7 + [2] * 8 + [3] * 16)[res[-1]['start']], minlength=4).tolist(), 'cost', [round(float(z)) for z in res[-1]['cost'].quantile(torch.tensor([.25, .5, .75]))], round(time.time() - t0), 's', flush=True)
    return {k: torch.cat([r[k] for r in res]) for k in res[0]}


def bounds(spec, t, beam, hold):
    """Allowed pitch [rad] at the times t [N or 1, S]: around the grasp (0.3 s before the beam .. 0.3 s behind the hold) spec[1], else spec[0]."""
    g = (t >= beam[:, None] * .01 - .3 - 1e-6) & (t <= hold[:, None] * .01 + .3 + 1e-6)
    return tuple(torch.where(g, spec[1][k] * D, spec[0][k] * D) for k in (0, 1))


def path_at(pref, ticks, t):
    """The way asked for (samples of 0.01 s, first one at t = 0 as in whole.Given) at any time [N, S, 4]."""
    u = (t * 100).clamp_min(0).minimum(((ticks - 1) // 10 * 10).float()[:, None])
    k = u.floor().long()
    g = lambda i: pref[..., :4].gather(1, i.minimum(ticks[:, None] - 1)[..., None].expand(-1, -1, 4))
    a, b = g(k), g(k + 1)
    return a + (b - a) * (u - k)[..., None]


def chosen(i=None):
    d = torch.load(HERE / 'cache/chosen.pt', map_location='cpu', weights_only=False)
    return d if i is None else {k: ({h: z[i] for h, z in v.items()} if isinstance(v, dict) else [v[j] for j in i.tolist()] if isinstance(v, list) else v[i]) for k, v in d.items()}


PILOT = torch.arange(0, 64, 4)
REST = torch.tensor([k for k in range(64) if k % 4])


def judged_old():
    """The solutions of resolve.py (A, B, C15) on the spline."""
    import whole as W_
    from .dynamics import Ground
    import path as P_
    d = chosen()
    R = W_.tables.Reach()
    P = P_.Path(R)
    P.ground = Ground(R.r)
    M = W_.Given('64', d['pref'], d['ticks'], d['hold'], d['beam'], d['scene'])
    phis, _ = both_edges(M.scene)
    tb, th, pr = d['beam'].to(DEV)[:, None] * .01, d['hold'].to(DEV)[:, None] * .01, d['pref'].to(DEV)
    out = {}
    for c in ('A', 'B', 'C15'):
        x = (d['x'] if c == 'A' else torch.load(HERE / f'cache/resolved_{c}.pt', weights_only=False)['x']).to(DEV)
        out[c] = {k: v.cpu() for k, v in on_curve(P, x, d['last'].to(DEV), lambda t: path_at(pr, d['ticks'].to(DEV), t), M.boxes(True), phis[:, 0], lambda t: (t >= tb - .3) & (t <= th + .3), standing(pr), TOL).items()} | dict(x=x.cpu())
        z = out[c]['kinds']
        print(c, 'all but forward', int(z[:, :13].all(1).sum()), 'with forward', int(z[:, :14].all(1).sum()), {k: int(v) for k, v in zip(KINDS, z.sum(0))}, flush=True)
    torch.save(out, HERE / 'cache/forward_old.pt')


if __name__ == '__main__':
    if sys.argv[1] == 'solve':
        i = dict(pilot=PILOT, rest=REST)[sys.argv[3]]
        torch.save(solve_set(chosen(i), sys.argv[2] == 'BFP', sys.argv[2] != 'BN', log=sys.argv[2]) | dict(item=i), HERE / f'cache/forward_{sys.argv[2]}_{sys.argv[3]}.pt')
    elif sys.argv[1] == 'old':
        judged_old()
    else:
        from . import forward_report as F
        F.follow(sys.argv[2]) if sys.argv[1] == 'follow' else F.report()
