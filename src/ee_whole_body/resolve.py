"""Step 3 of knowledge/tasks/ee_parallel.md: the same 64 motions of the hand (place, yaw, time unchanged), solved again for the whole body.

  python -m ee_whole_body.resolve solve [CONDITION ..]   -> cache/resolved_<condition>.pt
  python -m ee_whole_body.resolve follow ball|cylinder   -> cache/followed_<shape>.pt    all conditions x 64 in the simulator, controller B of track.py (found or not)
  python -m ee_whole_body.resolve report                 -> results/resolve.json
B  grip of the wheels and load of every support with inertia (dynamics.py)    C15, C00  + base within 15 / 3 deg of the nearest edge from 0.3 s before the beam to 0.3 s after the hold    p  pitch free (+-30 deg, 0 .. 15 deg in that window, roll +-5)
Beginnings: the old solution and grasps carried along (for C the ones that stand more parallel come first). Not found is not 'impossible'."""
import json
import math
import sys
import time

import torch

from . import HERE
from . import plans as PL

DEV, D = 'cuda:0', math.pi / 180
CONDITIONS = dict(B=(None, False), C15=(15., False), C00=(3., False), Bp=(None, True), C15p=(15., True), C00p=(3., True))
DESIGN, FLOOR = .55, 20.                                                    # friction used by the optimiser and least load [N] of each support
LIMIT, LEAST = .7, 5.                                                       # what the check asks for (0.1 s mean): the wheels of the simulator let go at 0.71 .. 0.78 (friction 0.8, results/wheels.json)


def make(Base, ground):
    class Dynamic(Base):
        cols = 7 if Base.__name__ == 'Path5' else 4

        def knot(self, x, goal, box, act, w):
            r = super().knot(x, goal[:, :7], box, act, w)
            e = x[:, 2] - goal[:, 7]
            e = torch.atan2(torch.sin(2 * e), torch.cos(2 * e)) / 2            # to the nearer of the two directions of the edge
            return torch.cat((r, ((e.abs() - goal[:, 8]).clamp_min(0) * e.sign() / .02 * w[0])[:, None]), 1)

        def link(self, a, b, c, dt, on2, w):
            r = super().link(a, b, c, dt, on2, w)
            if not any(u is v for u, v in zip((a, b, c), getattr(self, 'base', (None,) * 3))):      # the optimiser changes one knot at a time: the bodies of the other two are known
                self.base, self.known = (a, b, c), [ground.bodies(u) for u in (a, b, c)]
            f = ground.balance(*[k if u is v else ground.bodies(u) for u, v, k in zip((a, b, c), self.base, self.known)], b, dt)
            z = torch.cat((ground.excess(f, DESIGN).clamp_min(0) / 4., torch.stack([(FLOOR - f[k]).clamp_min(0) for k in ('nl', 'nr', 'nc')], 1) / 4.), 1)
            return torch.cat((r, z * (on2 * min(1., 3 * w))[:, None]), 1)

        def check(self, x, live, fine, box, dt, sub=5):
            out, y, e = super().check(x, live, fine[..., :self.cols], box, dt, sub)
            F, last = y.shape[1], live.sum(1) - 1
            on = torch.arange(F, device=DEV)[None] <= last[:, None] * sub
            t = (torch.arange(F, device=DEV) * PL.H / sub)[None].expand(len(x), -1).clamp_min(.05).minimum(last[:, None] * PL.H - .05)
            f = ground.along(PL.smooth(x, last), last, t)                     # the curve that the robot follows
            out['need'], out['least'] = torch.where(on, f['need'], 0.).amax(1), torch.where(on, f['least'], 999.).amin(1)
            h = y[..., 2] - fine[..., 7]
            h = (torch.atan2(torch.sin(2 * h), torch.cos(2 * h)) / 2).abs() - fine[..., 8]
            out['beside'] = torch.where(on, h, -9.).amax(1)
            out['old_ok'] = out['ok']
            out['kinds'] = torch.cat((out['kinds'], torch.stack((out['need'] <= LIMIT, out['least'] >= LEAST, out['beside'] <= 2 * D), 1)), 1)
            out['ok'] = out['kinds'].all(1)
            return out, y, e
    return Dynamic


KINDS = ('position', 'yaw', 'tilt', 'slip', 'speed', 'acceleration', 'table', 'itself', 'balance', 'limits', 'friction', 'load', 'parallel')


def edges(sc):
    """Direction (world) of the edge nearest to the object, distance to it [N]."""
    d = sc['obj'][:, :2] - sc['centre']
    c, s = torch.cos(sc['tyaw']), torch.sin(sc['tyaw'])
    l = torch.stack((c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]), 1)
    room = sc['half'] - l.abs()
    return sc['tyaw'] + torch.where(room[:, 0] < room[:, 1], math.pi / 2, 0.), room.amin(1)


def motions(d, cond):
    import whole as B
    tol, pitch = CONDITIONS[cond]
    M = B.Given('64', d['pref'], d['ticks'], d['hold'], d['beam'], d['scene'])
    phi, _ = edges(M.scene)
    for q, step in (('goal', 10), ('fine', 2)):
        x = getattr(M, q)
        t = torch.arange(x.shape[1], device=DEV)[None] * step
        near = (t >= d['beam'].to(DEV)[:, None] - 30) & (t <= d['hold'].to(DEV)[:, None] + 30)
        if pitch:
            x[..., 4], x[..., 5], x[..., 6] = torch.where(near, 0., -30 * D), torch.where(near, 15 * D, 30 * D), 5 * D
        o = torch.where(near, (tol or 91.) * D, 2.)
        setattr(M, q, torch.cat((x, phi[:, None, None].expand(*x.shape[:2], 1), o[..., None]), -1))
    return M


def begin(P, M, cond, starts, box, old, lib=2500, look=10):
    """path.begin, with the old solution first and, for a base that must be parallel, a price on the angle to the edge."""
    import path as P_
    from model import tilt
    N, K = M.live.shape
    g = M.goal[torch.arange(N, device=DEV), M.kh]
    X = torch.zeros(N, starts, K, P_.NX, device=DEV)
    zs, last, tol = (g[:, 2] / .02).round() * .02, M.live.sum(1) - 1, CONDITIONS[cond][0]
    for zz in zs.unique().tolist():
        q, s, W, T, _ = P.R.library('C2', zz, lib)
        n, yb = len(q), tilt(T[:, :3, :3])[1]
        for m in (zs == zz).nonzero()[:, 0].tolist():
            t = torch.cat((M.kh[m:m + 1], torch.linspace(0, 1, look - 1, device=DEV).mul(last[m]).round().long()))
            G, cost = M.goal[m, t], torch.zeros(n, device=DEV)
            for j in range(look):
                Mw, b = P.R.place(W, T, G[j:j + 1, :2].expand(n, 2), G[j:j + 1, 3].expand(n))
                Mw[:, 2, 3] += G[j, 2] - zz if j else 0.
                cost += (.03 - P_._coarse(P, Mw, q, s, box[0][m], box[1][m])).clamp(0, .2) * (6. if j == 0 else 1.)
                if j == 0 and tol is not None:
                    e = b[:, 2] - G[0, 7]
                    cost += 1.5 * ((torch.atan2(torch.sin(2 * e), torch.cos(2 * e)) / 2).abs() - tol * D).clamp_min(0)
            f = torch.stack((torch.cos(G[0, 3] - yb), torch.sin(G[0, 3] - yb), torch.cos(q[:, 0]) * .7, torch.sin(q[:, 0]) * .7, q[:, 1] * .7), 1)
            for c in range(starts):
                k = int(cost.argmin())
                cost = cost + .15 * torch.exp(-((f - f[k]).square().sum(1)) / .3)
                _, b = P.R.place(W[k:k + 1].expand(K, 4, 4), T[k:k + 1].expand(K, 4, 4), M.goal[m, :, :2], M.goal[m, :, 3])
                X[m, c, :, :3], X[m, c, :, 3:5], X[m, c, :, 5:] = b, s[k], q[k]
    h = X[..., 2]
    e = h[..., 1:] - h[..., :-1]
    X[..., 2] = torch.cat((h[..., :1], h[..., :1] + torch.atan2(torch.sin(e), torch.cos(e)).cumsum(-1)), -1)
    X[:, 0] = old[:, :K]
    return X


def solve(cond, d, starts=32, keep=10, iters=(24, 70), part=32):
    import path as P_
    import whole as B
    from .dynamics import Ground
    t0, pitch = time.time(), CONDITIONS[cond][1]
    R = B.Reach5(-30 * D, 30 * D) if pitch else B.tables.Reach()
    P = make(B.Path5 if pitch else P_.Path, Ground(R.r))(R)
    res = []
    for a in range(0, len(d['last']), part):
        torch.manual_seed(0)
        i = slice(a, a + part)
        M = motions({k: ({h: z[i] for h, z in v.items()} if isinstance(v, dict) else v[i]) for k, v in d.items() if k != 'rows'}, cond)
        N, K = M.live.shape
        box = M.boxes(True)
        X = begin(P, M, cond, starts, box, d['x'][i].to(DEV))
        idx = torch.arange(N, device=DEV).repeat_interleave(starts)

        def go(x, idx, f, l, batch=640):
            r = [P.optimise(x[k:k + batch], M.goal[idx[k:k + batch]], M.live[idx[k:k + batch]], tuple(z[idx[k:k + batch]] for z in box), torch.full((len(idx[k:k + batch]),), PL.H, device=DEV), 'C2', l, first=f) for k in range(0, len(x), batch)]
            return tuple(torch.cat(z) for z in zip(*r))
        x, c = go(X.view(N * starts, K, -1), idx, 0, iters[0])
        j = (c.view(N, starts).topk(keep, 1, largest=False).indices + torch.arange(N, device=DEV)[:, None] * starts).flatten()
        x, idx = x[j], idx[j]
        x, c = go(x, idx, iters[0], iters[1])
        q, y, _ = zip(*[P.check(x[k:k + 256], M.live[idx[k:k + 256]], M.fine[idx[k:k + 256]], tuple(z[idx[k:k + 256]] for z in box), torch.full((len(idx[k:k + 256]),), PL.H, device=DEV)) for k in range(0, len(x), 256)])
        q = {k: torch.cat([z[k] for z in q]) for k in q[0] if k not in ('pitch', 'roll')}
        v = (q['kinds'].float().sum(1) * 1e6 - c.clamp_max(1e5)).view(N, keep)
        b = v.argmax(1) + torch.arange(N, device=DEV) * keep
        pad = lambda z: torch.nn.functional.pad(z, (0, 0, 0, d['x'].shape[1] - K), mode='replicate')
        res.append(dict(x=pad(x[b]).cpu(), cost=c[b].cpu(), **{k: z[b].cpu() for k, z in q.items()}))
        print('RESOLVED', cond, a, 'found', int(res[-1]['ok'].sum()), 'of', N, 'conditions kept', {k: int(z) for k, z in zip(KINDS, res[-1]['kinds'].sum(0))}, 'need, median', round(float(res[-1]['need'].median()), 2), round(time.time() - t0), 's', flush=True)
    out = {k: torch.cat([r[k] for r in res]) for k in res[0]}
    torch.save(out, HERE / f'cache/resolved_{cond}.pt')


def together():
    """All conditions one after the other as one set of motions for track.run and report.measure."""
    d = torch.load(HERE / 'cache/chosen.pt', map_location='cpu', weights_only=False)
    names = ['A'] + [c for c in CONDITIONS if (HERE / f'cache/resolved_{c}.pt').exists()]
    X = [d['x']] + [torch.load(HERE / f'cache/resolved_{c}.pt', weights_only=False)['x'] for c in names[1:]]
    n, m = len(d['last']), len(names)
    rep = lambda v: v.repeat(m, *([1] * (v.dim() - 1)))
    return {k: rep(v) if torch.is_tensor(v) else {h: rep(z) for h, z in v.items()} if isinstance(v, dict) else v * m for k, v in d.items()} | dict(x=PL.smooth(torch.cat(X), rep(d['last']))), names, n


if __name__ == '__main__':
    if sys.argv[1] == 'solve':
        d = torch.load(HERE / 'cache/chosen.pt', map_location='cpu', weights_only=False)
        [solve(c, d) for c in sys.argv[2:] or CONDITIONS]
    elif sys.argv[1] == 'follow':
        from . import robot as R
        from . import track as T
        R.SHAPE = sys.argv[2]
        hand = len(sys.argv) > 3                                             # follow ball hand: diagnosis with track.Hand
        T.run(data=together()[0], out=f'followed_{sys.argv[2]}' + '_hand' * hand, hand=hand), T.finish()
    else:
        from .resolve_report import report
        report()
