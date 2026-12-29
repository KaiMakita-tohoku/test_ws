"""Can the whole body FOLLOW the plan from one moment to the next? A light approximation, no search and no proof in either direction: a plan with a low cost may still fail, one with a high cost may still have a motion between the samples.

F1 looks at every moment alone. Here the poses behind F1 (whole body, gripper at a height and pitch, free of itself, standing) keep what they are: base place, height, attitude; five joints; both slides; pose of the TCP; points by part.
The same seeds are carried to all heights and pitches, so that number i is one family of poses that changes little with the height. Every 0.4 s of the plan all poses are put at the TCP; that fixes the base. Then
  moment      distance to the table by part (board, legs)                                                  -> cost below 1 cm
  transition  between every pose now and every pose 0.4 s later: base must roll (sideways slip of the arc between both), speed of the base, its turning, slides, joints and elbow motors within their limits    -> cost of the excess
and dynamic programming gives the sequence with the least cost and a soft count of the cheap ones. Excess is divided by about the distance between neighbouring samples: they are coarse (4 dimensions), a small excess means nothing.
Not looked at: acceleration of the base, contact between two moments, slips of the wheels.

  python chain5.py library     -> cache/chain5.pt            python chain5.py look    -> how well the cost alone tells found from not found (stored motions), also where F1 sees nothing"""
import json
import math
import sys
import time

import torch

import whole as B
from pose import HERE, angles, from_g
from reach5 import CENTRES, Z

DEV, D, STEP, DT = 'cuda:0', math.pi / 180, 8, .4                             # STEP: poses of the plan (0.05 s) between two moments
K, CUBE, FAR = 256, .08, 1.75
GROUPS = dict(base=('base', 'lidar', 'slides'), upper_arm=('upper_arm', 'shoulder'), elbow=('elbow',), forearm=('forearm', 'wrist'), gripper=('gripper', 'camera'))
WIDTH = dict(slip=.10, base=.15, turn=.25, slide=.03, joint=.4)              # m, m, rad, m, rad per moment: about the spacing of the samples
SERIES = ('cost', 'slip', 'excess', 'base_speed', 'clearance', 'share_free')
GLOBAL = ('cost', 'soft_cost', 'cost_approach', 'cost_grasp', 'cost_leave', 'slip', 'base', 'turn', 'slide', 'joint', 'contact', 'largest_moment', 'moments_above_1', 'base_slowest', 'clearance', 'least_share_free', 'clearance_grasp', 'clearance_leave')


def project(r, q, s, W, z, th, ph, steps):
    """Gauss-Newton of whole.pitched from given joints: gripper at the height z, pitch th, roll ph."""
    I = 1e-4 * torch.eye(5, device=DEV)
    for _ in range(steps):
        T, J = r.arm(q, True)
        R = W[:, :3, :3]
        x, f = (R @ T[:, :3, 2:3])[..., 0], (R @ T[:, :3, :1])[..., 0]
        yaw = torch.atan2(f[:, 1], f[:, 0])
        c, s_, a_, b_ = torch.cos(yaw), torch.sin(yaw), math.sin(th) * torch.cos(ph), torch.sin(ph)
        want = -torch.stack((a_ * c + b_ * s_, a_ * s_ - b_ * c, math.cos(th) * torch.cos(ph)), -1)
        e = torch.linalg.cross(x, want)
        back = (x * want).sum(-1) < 0
        e = torch.where(back[:, None], torch.nn.functional.normalize(e + 1e-6, dim=-1), e)
        A = torch.cat((R @ J[:, 3:], (R @ J[:, :3])[:, 2:3] / .3), 1)
        w = want[:, :, None] @ (want[:, None] @ A[:, :3])
        A = torch.cat((A[:, :3] - w, A[:, 3:]), 1)
        b = torch.cat((e, ((z - (W @ T)[:, 2, 3]) / .3)[:, None]), 1)
        d = torch.linalg.solve(A.transpose(1, 2) @ A + I, (A.transpose(1, 2) @ b[..., None])[..., 0])
        q = q + d * (.6 / d.norm(dim=-1).clamp_min(.6))[:, None]
        q = q.clone()
        q[:, [0, 3, 4]] = torch.atan2(torch.sin(q[:, [0, 3, 4]]), torch.cos(q[:, [0, 3, 4]]))
        q = q.clamp(r.lo, r.hi)
    T = W @ r.arm(q)
    _, p, ro = angles(from_g(T[:, :3, :3]))
    ok = ((p - th).abs() < .02) & (ro.abs() < 5 * D + .02) & r.valid(q) & ((T[:, 2, 3] - z).abs() < 2e-3)
    return q, T, ok


def library(M=12000, dense=1, file='chain5'):
    from fast import Fast
    import library as L_
    t0, F = time.time(), Fast('C2', n=16, cube=CUBE)
    R = F.R
    r = R.r
    g = torch.Generator(device=DEV).manual_seed(11)
    s = L_.slides('C2', M, g, DEV)
    q0 = r.lo + torch.rand(M, 5, generator=g, device=DEV) * (r.hi - r.lo)
    ph = 5 * D * (2 * torch.rand(M, generator=g, device=DEV) - 1)
    W = r.stand(torch.zeros(M, 3, device=DEV), s)
    nz, np_, mid, lev = len(Z), len(CENTRES), 7, CENTRES.index(0)
    q, T, ok = torch.zeros(nz, np_, M, 5, device=DEV), torch.zeros(nz, np_, M, 4, 4, device=DEV), torch.zeros(nz, np_, M, dtype=torch.bool, device=DEV)

    def put(i, j, a, steps):
        q[i, j], T[i, j], k = project(r, a, s, W, Z[i], CENTRES[j] * D, ph, steps)
        ok[i, j] = k & (R.own(q[i, j], s, W) > R.S.margin) & (r.stability(s, q[i, j]) > 0)
    put(mid, lev, q0, 20)
    for i in [*range(mid + 1, nz), *range(mid - 1, -1, -1)]:
        put(i, lev, q[i - 1 if i > mid else i + 1, lev], 8)
    for j in [*range(lev + 1, np_), *range(lev - 1, -1, -1)]:
        for i in range(nz):
            put(i, j, q[i, j - 1 if j > lev else j + 1], 8)
    print('seeds that fit per height, level', [int(x) for x in ok[:, lev].sum(1)], round(time.time() - t0), 's', flush=True)
    # K families: spread over base place, heading, slides; most of them alive at many heights, the rest where the first ones die
    y = torch.atan2(T[..., 1, 0], T[..., 0, 0])
    c, sn = torch.cos(y), torch.sin(y)
    rel = torch.stack((-(c * T[..., 0, 3] + sn * T[..., 1, 3]), sn * T[..., 0, 3] - c * T[..., 1, 3], -y), -1)      # base in the frame of the TCP that heads along x
    feat = torch.cat((rel[..., :2] / .25, torch.cos(rel[..., 2:]) / .5, torch.sin(rel[..., 2:]) / .5, s.expand(nz, np_, M, 2) / .12), -1)
    chosen = []
    for i, n in ((7, 100 * dense), (4, 60 * dense), (10, 60 * dense), (2, 18 * dense), (12, 18 * dense)):            # farthest point sampling at some heights
        X, alive = feat[i, lev], ok[i, lev].clone()
        alive &= ok[max(i - 1, 0), lev] & ok[min(i + 1, nz - 1), lev]
        alive[chosen] = False
        d = torch.full((M,), 1e9, device=DEV)
        if chosen:
            d = torch.cdist(X, X[torch.tensor([k for k in chosen if ok[i, lev, k]], device=DEV)]).amin(1)
        else:
            d = d
        for _ in range(n):
            if not bool(alive.any()):
                break
            k = int(torch.where(alive, d, -1.).argmax())
            chosen.append(k), alive.__setitem__(k, False)
            d = torch.minimum(d, (X - X[k]).norm(dim=1))
    k = torch.tensor(chosen, device=DEV)
    n = len(k)
    pts = torch.zeros(nz, np_, n, F.count, 3, device=DEV)
    for i in range(nz):
        for j in range(np_):
            A = R.S.poses(q[i, j, k], s[k])
            X = torch.cat([x @ (W[k] @ A[body])[:, :3, :3].transpose(1, 2) + (W[k] @ A[body])[:, None, :3, 3] for _, body, x in F.pts], 1)
            a, b = c[i, j, k][:, None], sn[i, j, k][:, None]
            d = X[..., :2] - T[i, j, k][:, None, :2, 3]
            pts[i, j] = torch.stack((a * d[..., 0] + b * d[..., 1], -b * d[..., 0] + a * d[..., 1], X[..., 2]), -1)
    names = list(R.S.part)
    group = torch.tensor([next(a for a, v in enumerate(GROUPS.values()) if names[i] in v) for i in F.part.tolist()])
    order = group.argsort(stable=True)
    zb, pb, rb = r.attitude(s[k])
    qk = q[:, :, k]
    lim = r.set
    out = dict(rel=rel[:, :, k], q=qk, motors=torch.stack((qk[..., 0], qk[..., 1], qk[..., 2] + qk[..., 3], qk[..., 2] - qk[..., 3], qk[..., 4]), -1), slides=s[k], tcp=T[:, :, k], base_height_pitch_roll=torch.stack((zb, pb, rb), 1), ok=ok[:, :, k], pts=pts[..., order.to(DEV), :].half(), count=[int((group == a).sum()) for a in range(len(GROUPS))],
               limits=dict(base=lim['base']['v_max'], turn=lim['base']['omega_max'], slide=lim['speed_limits']['Slide'], a_slide=lim['acceleration_limits']['slide'], a_joint=lim['acceleration_limits']['arm'], motors=[lim['speed_limits'][x] for x in ('Shoulder_Revolve', 'Shoulder_Bend', 'Elbow_Motor', 'Elbow_Motor', 'Wrist_Twist')]))
    torch.save(out, HERE / f'cache/{file}.pt')
    nn_ = torch.cdist(feat[7, lev, k], feat[7, lev, k]).fill_diagonal_(9).amin(1)
    print('families', n, 'points', out['count'], 'alive per height, level', out['ok'][:, lev].sum(1).tolist(), 'per pitch at 0.88 m', out['ok'][7].sum(1).tolist(), 'nearest neighbour (0.25 m = 1)', round(float(nn_.median()), 2), 'change of the base between two heights (4 cm), median m', round(float((out['rel'][8, lev] - out['rel'][7, lev])[..., :2].norm(dim=-1)[out['ok'][8, lev] & out['ok'][7, lev]].median()), 3), out['limits'], round(time.time() - t0), 's')


class Chain:
    def __init__(self, file='chain5', margin=.01, joint=9., slip=.02):
        self.margin, self.dead = margin, slip
        d = torch.load(HERE / f'cache/{file}.pt', map_location=DEV, weights_only=False)
        self.__dict__.update(d)
        self.pts = self.pts.float()
        l = d['limits']
        self.lm = torch.tensor([min(v * DT, l['a_joint'] * DT ** 2 / 4, joint) for v in l['motors']], device=DEV)      # from rest to rest within one moment, if that is stricter
        self.ls = min(l['slide'] * DT, l['a_slide'] * DT ** 2 / 4)
        self.lb, self.lt = l['base'] * DT, l['turn'] * DT
        j = (self.slides[None] - self.slides[:, None]).abs()
        self.es = (((j - self.ls).clamp_min(0) / WIDTH['slide']).square()).sum(-1)       # [K, K], the same at all times

    def __call__(self, p, n, g, s, part=32):
        """p [N, S, 5] every 0.05 s, n: how many count, g: step of the planned grasp, s: scene. -> numbers [N, len(GLOBAL)], series [N, len(SERIES), M] at the moments 0, 8, 16 .."""
        out = [self._run(p[i], n[i], g[i], {k: s[k][i] for k in ('centre', 'tyaw', 'half', 'top')}) for i in torch.arange(len(p), device=DEV).split(part)]
        M = max(o[1].shape[-1] for o in out)
        return torch.cat([o[0] for o in out]), torch.cat([torch.nn.functional.pad(o[1], (0, M - o[1].shape[-1])) for o in out])

    def _run(self, p, n, g, s):
        N, k = len(p), torch.arange(len(p), device=DEV)
        M = int((int(n.max()) - 1) // STEP + 1)
        a = torch.arange(M, device=DEV) * STEP
        P, on = p[:, a], a[None] < n[:, None]
        iz = ((P[..., 2] - Z[0]) / (Z[1] - Z[0])).round().long().clamp(0, len(Z) - 1)
        ip = ((P[..., 4] / D - CENTRES[0]) / 5).round().long().clamp(0, len(CENTRES) - 1)
        rel, ok = self.rel[iz, ip], self.ok[iz, ip]                         # [N, M, K, ..]
        c, sn = torch.cos(P[..., 3])[..., None], torch.sin(P[..., 3])[..., None]
        x, y, h = P[..., 0:1] + c * rel[..., 0] - sn * rel[..., 1], P[..., 1:2] + sn * rel[..., 0] + c * rel[..., 1], P[..., 3:4] + rel[..., 2]
        # moment: distance by part, only near the table
        ct, st = torch.cos(s['tyaw'])[:, None], torch.sin(s['tyaw'])[:, None]
        e = P[..., :2] - s['centre'][:, None]
        lx, ly, ya = ct * e[..., 0] + st * e[..., 1], -st * e[..., 0] + ct * e[..., 1], P[..., 3] - s['tyaw'][:, None]
        near = on & (torch.stack((lx.abs() - s['half'][:, None, 0], ly.abs() - s['half'][:, None, 1]), -1).clamp_min(0).norm(dim=-1) < FAR)
        dist = torch.full((N, M, x.shape[-1], len(GROUPS)), .3, device=DEV)
        i, j = near.nonzero().T
        for b in torch.arange(len(i), device=DEV).split(400):
            a_, m = i[b], j[b]
            X = self.pts[iz[a_, m], ip[a_, m]]                              # [b, K, P, 3]
            u, w = torch.cos(ya[a_, m])[:, None, None], torch.sin(ya[a_, m])[:, None, None]
            px, py = u * X[..., 0] - w * X[..., 1] + lx[a_, m][:, None, None], w * X[..., 0] + u * X[..., 1] + ly[a_, m][:, None, None]
            pz = X[..., 2] + (P[a_, m, 2] - Z[0] - iz[a_, m] * (Z[1] - Z[0]))[:, None, None] * (X[..., 2] > .3)
            ex, ey, t = px.abs() - s['half'][a_, 0][:, None, None], py.abs() - s['half'][a_, 1][:, None, None], s['top'][a_][:, None, None]
            bz = (pz - t + .015).abs() - .015
            f = lambda q, r_, v: torch.where(torch.maximum(torch.maximum(q, r_), v) <= 0, torch.maximum(torch.maximum(q, r_), v), (q.clamp_min(0).square() + r_.clamp_min(0).square() + v.clamp_min(0).square()).sqrt())
            d = torch.minimum(f(ex, ey, bz), f((ex + .05).abs() - .02, (ey + .05).abs() - .02, pz - t + .03))
            dist[a_, m] = torch.stack([v.amin(-1) for v in d.split(self.count, -1)], -1).clamp_max(.3)
        low = dist.amin(-1)
        free = (ok & (low > .01)).float().mean(-1)
        node = ((self.margin - low).clamp_min(0) / .02).square().clamp_max(25.) + 25. * ~ok
        node = node * on[..., None]
        # transitions
        F, G, back = node[:, 0], node[:, 0], []
        mot = self.motors[iz, ip]
        comp = lambda x0, y0, h0, m0, x1, y1, h1, m1: self._link(x0, y0, h0, m0, x1, y1, h1, m1)
        for t in range(1, M):
            E = sum(comp(x[:, t - 1, :, None], y[:, t - 1, :, None], h[:, t - 1, :, None], mot[:, t - 1, :, None], x[:, t, None], y[:, t, None], h[:, t, None], mot[:, t, None])[:4]) + self.es
            E = E.clamp_max(50.)
            v, b = (F[:, :, None] + E).min(1)
            l = on[:, t, None]
            F = torch.where(l, v + node[:, t], F)
            G = torch.where(l, -torch.logsumexp(-(G[:, :, None] + E), 1) + math.log(len(self.slides)) + node[:, t], G)      # soft count: 0 more than the least cost if all are equally cheap
            back.append(torch.where(l, b, torch.arange(b.shape[1], device=DEV)))
        cost, z = F.min(1)
        way = [z]
        for b in reversed(back):
            way.append(b.gather(1, way[-1][:, None])[:, 0])
        w = torch.stack(way[::-1], 1)                                       # [N, M] family along the cheapest sequence
        at = lambda q: q.gather(2, w.view(N, M, 1, *([1] * (q.dim() - 3))).expand(N, M, 1, *q.shape[3:]))[:, :, 0]
        X, Y, H, Q = at(x), at(y), at(h), at(mot)
        sl, ba, tu, jo, f = self._link(X[:, :-1], Y[:, :-1], H[:, :-1], Q[:, :-1], X[:, 1:], Y[:, 1:], H[:, 1:], Q[:, 1:])
        es = self.es[w[:, :-1], w[:, 1:]]
        l = on[:, 1:].float()
        pad = lambda q: torch.nn.functional.pad(q * l, (1, 0))
        S = dict(slip=pad(sl), base=pad(ba), turn=pad(tu), slide=pad(es), joint=pad(jo), contact=at(node))
        per = sum(S.values())
        tr = (a[None] - g[:, None]) * .05
        ap, gr, le = tr < -.3, (tr >= -.5) & (tr <= .9), tr > .6
        dm = at(dist).amin(-1)
        v = torch.nn.functional.pad(f / DT, (1, 0))
        wv = gr & on & (torch.arange(M, device=DEV) > 0)[None]
        slow = torch.where(wv, v.abs(), 9.).amin(1) * ~((torch.where(wv, v, 9.).amin(1) < 0) & (torch.where(wv, v, -9.).amax(1) > 0))
        slow = torch.where(wv.any(1), slow, 0.)
        lg = lambda q: torch.log10(q + 1e-3)                                # most costs are far below 1: the spacing of the samples
        mn = lambda m: torch.where(m & on, dm, .3).amin(1)
        num = torch.stack((lg(cost), lg((-torch.logsumexp(-G, 1) + math.log(G.shape[1])).clamp_min(0)), *[lg((per * m).sum(1)) for m in (ap, gr & ~ap, le)], *[lg(S[q].sum(1)) for q in ('slip', 'base', 'turn', 'slide', 'joint', 'contact')], lg(per.amax(1)), (per > 1).sum(1).float(), slow, mn(on), torch.where(on, free, 1.).amin(1),
                           mn(gr), mn(le)), 1)
        ser = torch.stack((lg(per), lg(S['slip']), lg(S['base'] + S['turn'] + S['slide'] + S['joint']), v, dm / .1, free * 4), 1) * on[:, None]
        return num, ser

    def _link(self, x0, y0, h0, m0, x1, y1, h1, m1):
        """Costs of slip, base speed, turning, joints; way forward [m]."""
        dh = h1 - h0
        dh = torch.remainder(dh + math.pi, 2 * math.pi) - math.pi
        m, dx, dy = h0 + dh / 2, x1 - x0, y1 - y0
        c, s = torch.cos(m), torch.sin(m)
        f, l = c * dx + s * dy, c * dy - s * dx
        return ((l.abs() - self.dead).clamp_min(0) / WIDTH['slip']).square(), ((f.abs() - self.lb).clamp_min(0) / WIDTH['base']).square(), ((dh.abs() - self.lt).clamp_min(0) / WIDTH['turn']).square(), (((m1 - m0).abs() - self.lm).clamp_min(0) / WIDTH['joint']).square().sum(-1), f


GOOD = ('base_slowest', 'clearance', 'least_share_free', 'clearance_grasp', 'clearance_leave')


def look(files=('chain5',)):
    """A few settings, judged by how well the least cost ALONE tells found from not found: planned motions, all | those in which F1 sees nothing."""
    import evaluator5 as V
    from reach5 import F1Pitch
    c, f1, out = torch.load(HERE / 'data/motions_v2.pt', weights_only=False), F1Pitch(), {}
    i = torch.tensor([k for k, a in enumerate(c['name']) if a in ('candidates_N1', 'candidates_N2') and c['split'][k] != 2])
    s, p, n = {k: c[k][i].to(DEV) for k in V.SCENE}, c['p'][i].to(DEV), c['n'][i].to(DEV)
    X, _, _, g = V.describe(p, n, s, f1)
    y, f = c['Y'][i, V.BIN.index('whole')], X[:, 0].cpu() < .05
    print('F1 alone', round(V.auc(-X[:, 0].cpu(), y), 3), 'motions', len(i), 'F1 sees nothing', int(f.sum()))
    for file in files:
        for k in (dict(), dict(margin=.03), dict(joint=1.2), dict(joint=.6), dict(slip=0.), dict(margin=.03, joint=.6, slip=0.)):
            t0 = time.time()
            num = Chain(file, **k)(p, n, g, s)[0].cpu()
            a = {q: (round(V.auc((1 if q in GOOD else -1) * num[:, j], y), 3), round(V.auc((1 if q in GOOD else -1) * num[f, j], y[f]), 3)) for j, q in enumerate(GLOBAL) if q in ('cost', 'soft_cost', 'slip', 'joint', 'contact', 'largest_moment', 'cost_leave')}
            out[f'{file} {k}'] = a
            print('LOOK', file, k, a, round(time.time() - t0, 1), 's', flush=True)
    json.dump(dict(note=look.__doc__, settings=out), open(HERE / 'results/chain_look.json', 'w'), indent=1)


if __name__ == '__main__':
    dict(library=library, dense=lambda: library(dense=2, file='chain5_512'), look=lambda: look(sys.argv[2:] or ('chain5',)))[sys.argv[1]]()
