"""Step 2 of knowledge/tasks/ee_parallel.md: what can the hand do while the base drives along the table? A straight edge (table 1.2 x 3 m with legs), object `depth` behind it.

  python -m ee_whole_body.parallel poses     -> cache/parallel_poses.pt   whole-body poses by yaw (all round), pitch (-30 .. 30), depth, height, heading of the base against the edge
  python -m ee_whole_body.parallel speed     -> cache/parallel_speed.pt   speeds of the hand there, base 0 .. 3 m/s (linear programmes)
  python -m ee_whole_body.parallel window    -> cache/parallel_window.pt  base exactly parallel, straight past the object: over what length can the hand keep one pose in the world?
  python -m ee_whole_body.parallel report    -> results/parallel.json, results/figures/parallel_*.png
Pitch > 0: finger tips down. Roll 0. Yaw of the hand against the direction into the table: 0 = straight in, 180 = out of it. Heading 'parallel' in both directions of travel. Nothing found is not 'impossible'."""
import json
import math
import sys
import time

import torch

from . import HERE, OLD  # noqa: F401  (paths)

DEV, D = 'cuda:0', math.pi / 180
TOPS, DEPTHS = (.65, .775, .90), (.05, .10, .15, .20, .25, .30, .35)
YAWS, PITCHES = tuple(range(-180, 180, 15)), tuple(range(-30, 31, 5))
CONDS = dict(P00=3., P15=15., P30=30., free=91.)
SPEEDS = (0., .5, 1., 2., 3.)
SIDEWAYS = 1.5                                                              # m/s2: rolls at every speed, posture and wheel shape at friction 0.8 (results/wheels.json)
LIBRARY = 6000
CARRY = (-.30, -.15, 0., .10, .20, .35)


def off_parallel(h):
    """Angle between the heading of the base and the nearer direction of the edge (the y axis) [deg, 0 .. 90]."""
    return torch.rad2deg(torch.atan2(torch.cos(h).abs(), torch.sin(h).abs()))


def poses(carry=False):
    """carry: TCP 20 cm above the board, also outside of the table: places on the way in and out, not of a grasp."""
    DEPTHS = globals()['CARRY' if carry else 'DEPTHS']
    import tables
    import whole as B
    from collision import PARTS, table
    R, t0 = tables.Reach(), time.time()
    nP, nT, nD, nY, nC = len(PITCHES), len(TOPS), len(DEPTHS), len(YAWS), len(CONDS)
    G = dict(share=torch.zeros(nP, nT, nD, nY, nC), count=torch.zeros(nP, nT, nD, nY, nC), limit=torch.full((nP, nT, nD, nY, nC), -1.), parts=torch.full((nP, nT, nD, nY, nC, len(PARTS)), -9.), base=torch.full((nP, nT, nD, nY, nC, 2), torch.nan), drawn=torch.zeros(nP, nT, nD, nY, nC))
    keep = []
    d_, y_ = (a.reshape(-1) for a in torch.meshgrid(torch.tensor(DEPTHS, device=DEV), torch.tensor(YAWS, device=DEV).float() * D, indexing='ij'))
    g = len(d_)
    for a, pit in enumerate(PITCHES):
        for b, top in enumerate(TOPS):
            z = top + (.20 if carry else above(pit))
            q, s, W, T = B.pitched(R.r, 3 * LIBRARY, 'C2', z, pit * D, pit * D, seed=1000 * a + b)
            if not len(q):
                print('NO POSE at pitch', pit, 'height', round(z, 3), flush=True)
                continue
            own = R.own(q, s, W)
            i = (own > R.S.margin).nonzero()[:LIBRARY, 0]
            q, s, W, T = q[i], s[i], W[i], T[i]
            if not len(q):
                continue
            n, lim = len(q), R.r.limit_margin(q)
            C = dict(p=torch.stack((d_, 0 * d_), 1), yaw=y_, centre=torch.tensor([[.6, 0.]], device=DEV).expand(g, 2), tyaw=0 * d_, size=torch.tensor([[1.2, 3.]], device=DEV).expand(g, 2), top=torch.full((g,), top, device=DEV))
            box = table(C['centre'][:1], C['tyaw'][:1], C['size'][:1], C['top'][:1], thick=.03, legs=True)
            for k in range(0, g, 8):
                e = torch.arange(k, min(k + 8, g), device=DEV)
                r = lambda x: x.repeat(len(e), *([1] * (x.dim() - 1)))
                M, base = R.place(r(W), r(T), C['p'][e.repeat_interleave(n)], C['yaw'][e.repeat_interleave(n)])
                d = torch.full((len(M), len(PARTS)), -9., device=DEV)
                h = (cheap(R.S, M, r(q), r(s), box) >= R.S.margin).nonzero()[:, 0]      # some points of the robot already too near: out
                if len(h):
                    d[h], _ = R.S.box_distance(M[h], r(q)[h], r(s)[h], (box[0].expand(len(h), -1, -1, -1), box[1].expand(len(h), -1, -1)), each=True)
                d, base = d.view(len(e), n, -1), base.view(len(e), n, 3)
                ok, o = d.amin(-1) >= R.S.margin, off_parallel(base[..., 2])
                for c, w in enumerate(CONDS.values()):
                    m = o <= w
                    f = ok & m
                    for j, u in enumerate(e.tolist()):
                        x = a, b, u // nY, u % nY, c
                        G['drawn'][x], G['count'][x] = float(m[j].sum()), float(f[j].sum())
                        if f[j].any():
                            v = f[j]
                            G['limit'][x], G['base'][x] = float(lim[v].max()), torch.tensor([float((-base[j, v, 0]).min()), float((-base[j, v, 0]).max())])
                            G['parts'][x] = d[j, v].amax(0).cpu()             # each part by itself: the most room it can have
                            if b == 1 and (u // nY) in (1, 3) and c in (0, 1, 3):
                                w_ = v.nonzero()[:, 0]
                                w_ = w_[torch.randperm(len(w_), device=DEV)[:6]]
                                keep.append(torch.cat((torch.tensor([[a, u // nY, u % nY, c]], device=DEV).expand(len(w_), 4).float(), q[w_], s[w_], base[j, w_]), 1).cpu())
        print('PITCH', pit, 'poses', n, f'yaws with a pose, depth {DEPTHS[2]}, all heights:', {c: round(float((G['count'][a, :, 2, :, i] > 0).float().mean()), 3) for i, c in enumerate(CONDS)}, round(time.time() - t0), 's', flush=True)
    G['share'] = G['count'] / G['drawn'].clamp_min(1)
    torch.save(dict(G, kept=torch.cat(keep), parts_names=list(PARTS), above=[above(p) for p in PITCHES], depths=DEPTHS), HERE / ('cache/parallel_carry.pt' if carry else 'cache/parallel_poses.pt'))


def cheap(S, W, q, s, box):
    """Smallest distance of the few points to the boxes of one table [N] (an upper bound of the true one)."""
    from collision import _inv
    A, I, out = S.poses(q, s), _inv(box[0][0]), None
    for l in S.part.values():
        for body, name in l:
            M = W @ A[body]
            x = S.few[name] @ M[:, :3, :3].transpose(1, 2) + M[:, None, :3, 3]
            for b in range(len(I)):
                e = (x @ I[b, :3, :3].T + I[b, :3, 3]).abs() - box[1][0, b]
                d = (e.clamp_min(0).norm(dim=-1) + e.amax(-1).clamp_max(0)).amin(1)
                out = d if out is None else torch.minimum(out, d)
    return out


def above(pit):
    """TCP above the board: 5.2 cm as in all earlier maps, more where a corner of the open gripper would come nearer than 1.1 cm + 2 mm."""
    import candidates as C
    if not hasattr(above, 'low'):
        above.low = C.starts()['low']
    return max(.052, float(above.low(torch.tensor([pit * D], device=DEV))[0]) + .002)


# ------------------------------------------------------------------ speeds
def _lp(job):
    import numpy as np
    from scipy.optimize import linprog
    Jb, Ja, Js, yaw, sgn, lim = job
    out = []
    G = np.zeros((2, 9))
    G[0, 4], G[0, 5], G[1, 4], G[1, 5] = 1, 1, 1, -1                         # motors of the elbow
    A = np.c_[Jb, Ja, Js]
    for V in SPEEDS:
        w = min(lim['w'], SIDEWAYS / V) if V > 0 else lim['w']
        bd = [(V, V), (-w, w), (-lim['sh'], lim['sh']), (-lim['sh'], lim['sh']), (None, None), (None, None), (-lim['wr'], lim['wr']), (-lim['sl'], lim['sl']), (-lim['sl'], lim['sl'])]
        row = []
        for d in ((0., sgn), (0., -sgn), (1., 0.), (-1., 0.), (math.cos(yaw), math.sin(yaw))):      # with the travel, against it, into the table, out of it, where the fingers point. Yaw, pitch, roll and height kept
            D6 = np.array([d[0], d[1], 0, 0, 0, 0])
            r = linprog(np.r_[np.zeros(9), -1.], A_ub=np.c_[np.r_[G, -G], np.zeros((4, 1))], b_ub=np.full(4, lim['el']), A_eq=np.c_[A, -D6[:, None]], b_eq=np.zeros(6), bounds=[*bd, (0, None)], method='highs')
            row.append(-r.fun if r.status == 0 else -1.)
        # share of the speeds of the joints that a hand moving 0.5 m/s where the fingers point needs at least
        b = .5 * np.array([math.cos(yaw), math.sin(yaw), 0, 0, 0, 0])
        c = np.zeros(10)
        c[9] = 1
        rows, L = [], np.r_[lim['sh'], lim['sh'], lim['el'], lim['el'], lim['wr'], lim['sl'], lim['sl']]
        E = np.zeros((7, 9))
        E[0, 2] = E[1, 3] = E[4, 6] = E[5, 7] = E[6, 8] = 1
        E[2], E[3] = G[0], G[1]
        bd2 = [(V, V), (-w, w)] + [(None, None)] * 7 + [(0, None)]
        r = linprog(c, A_ub=np.r_[np.c_[E, -L], np.c_[-E, -L]], b_ub=np.zeros(14), A_eq=np.c_[A, np.zeros(6)], b_eq=b, bounds=bd2, method='highs')
        row.append(r.fun if r.status == 0 else 99.)
        out.append(row)
    return out


def speed():
    from multiprocessing import get_context

    from model import Robot
    P = torch.load(HERE / 'cache/parallel_poses.pt', weights_only=False)
    K, r, t0 = P['kept'].double().to(DEV), Robot(DEV, torch.float64), time.time()
    b, s, q = K[:, 11:14], K[:, 9:11], K[:, 4:9]
    Jb, Ja, Js = (torch.cat(x).cpu().numpy() for x in zip(*[r.jacobian(b[i], s[i], q[i]) for i in torch.arange(len(K), device=DEV).split(20000)]))
    v, bs = r.set['speed_limits'], r.set['base']
    lim = dict(w=bs['omega_max'], sh=v['Shoulder_Revolve'], el=v['Elbow_Motor'], wr=v['Wrist_Twist'], sl=v['Slide'])
    yaw = [YAWS[int(k)] * D for k in K[:, 2]]
    sg = torch.where(torch.sin(b[:, 2]) >= 0, 1., -1.).tolist()
    with get_context('spawn').Pool(7) as p:
        out = p.map(_lp, [(Jb[i], Ja[i], Js[i], yaw[i], sg[i], lim) for i in range(len(K))], chunksize=64)
    torch.save(dict(speed=torch.tensor(out), kept=P['kept']), HERE / 'cache/parallel_speed.pt')
    print('SPEED', len(out), round(time.time() - t0), 's')


# ------------------------------------------------------------------ straight past the object
ALONG, AWAY = [round(-1. + .05 * k, 2) for k in range(41)], [round(.25 + .05 * k, 2) for k in range(14)]
WP, WY, WD, WT, STARTS = (-30, -15, 0, 5, 10, 15, 30), tuple(range(-180, 180, 30)), (.10, .20, .30), (.65, .775, .90), 12


def solve(r, base, goal, seed, steps=22):
    """Arm and slides [n, 7] for the pose of the TCP goal (x, y, z, yaw, pitch; roll 0) with the base at `base`: damped Newton, limits. -> x, reached."""
    from model import log3
    from pose import FLIP, matrix
    n, g = len(base), torch.Generator(device=DEV).manual_seed(seed)
    q = r.lo + (r.hi - r.lo) * torch.rand(n, 5, generator=g, device=DEV)
    s = .252 * torch.rand(n, 2, generator=g, device=DEV)
    Rg = matrix(goal[:, 3], goal[:, 4]) * torch.tensor(FLIP, device=DEV)

    def err():
        T = r.stand(base, s) @ r.arm(q)
        return torch.cat((goal[:, :3] - T[:, :3, 3], .3 * log3(Rg @ T[:, :3, :3].transpose(1, 2))), 1)
    for k in range(steps):
        _, Ja, Js = r.jacobian(base, s, q)
        J, e = torch.cat((Ja, Js), 2), err()
        J = torch.cat((J[:, :3], .3 * J[:, 3:]), 1) * torch.tensor([1., 1, 1, 1, 1, .15, .15], device=DEV)
        A = J @ J.transpose(1, 2) + 1e-4 * torch.eye(6, device=DEV)
        d = (J.transpose(1, 2) @ torch.linalg.solve(A, e[..., None]))[..., 0] * torch.tensor([1., 1, 1, 1, 1, .15, .15], device=DEV)
        d = d * (.6 / d.abs().amax(1).clamp_min(.6))[:, None]
        q, s = q + d[:, :5], (s + d[:, 5:]).clamp(0, .252)
        q[:, [0, 3, 4]] = torch.atan2(torch.sin(q[:, [0, 3, 4]]), torch.cos(q[:, [0, 3, 4]]))
        q = q.clamp(r.lo, r.hi)
    e = err()
    return q, s, (e[:, :3].norm(dim=1) < .004) & (e[:, 3:].norm(dim=1) < .3 * 1.5 * D) & r.valid(q)


def window():
    import tables
    from collision import table
    R, t0 = tables.Reach(), time.time()
    r = R.r
    al, aw = (a.reshape(-1) for a in torch.meshgrid(torch.tensor(ALONG, device=DEV), torch.tensor(AWAY, device=DEV), indexing='ij'))
    nA, nW = len(ALONG), len(AWAY)
    L = torch.zeros(len(WP), len(WT), len(WD), len(WY), 2, nW)
    for a, pit in enumerate(WP):
        for b, top in enumerate(WT):
            for c, dep in enumerate(WD):
                for e, yaw in enumerate(WY):
                    for f, h in enumerate((90., -90.)):
                        n = len(al) * STARTS
                        base = torch.stack((-aw, al, torch.full_like(al, h * D)), 1).repeat_interleave(STARTS, 0)
                        goal = torch.tensor([[dep, 0., top + above(pit), yaw * D, pit * D]], device=DEV).expand(n, 5)
                        q, s, ok = solve(r, base, goal, 17 * e + f)
                        i = ok.nonzero()[:, 0]
                        if not len(i):
                            continue
                        W = r.stand(base[i], s[i])
                        T, hf = table(torch.tensor([[.6, 0.]], device=DEV).expand(len(i), 2), torch.zeros(len(i), device=DEV), torch.tensor([[1.2, 3.]], device=DEV).expand(len(i), 2), torch.full((len(i),), top, device=DEV), legs=True)
                        fit = R.S.box_distance(W, q[i], s[i], (T, hf)) > R.S.margin
                        j = i[fit]
                        if not len(j):
                            continue
                        good = torch.zeros(n, dtype=torch.bool, device=DEV)
                        good[j] = R.own(q[j], s[j], W[fit]) > R.S.margin
                        g_, Q = good.view(nA, nW, STARTS), torch.cat((q, 6 * s), 1).view(nA, nW, STARTS, 7)
                        run = torch.where(g_[0], 1., 0.)                       # longest chain of neighbouring places whose joints change little
                        best = run.amax(1)
                        for k in range(1, nA):
                            near = (Q[k][:, :, None] - Q[k - 1][:, None]).abs().amax(-1) < .45
                            pre = torch.where(near & g_[k - 1][:, None], run[:, None], 0.).amax(2)
                            run = torch.where(g_[k], 1. + pre, 0.)
                            best = torch.maximum(best, run.amax(1))
                        L[a, b, c, e, f] = ((best - 1).clamp_min(0) * .05).cpu()
        print('WINDOW pitch', pit, 'length, best distance, yaw by yaw (mean of depths and heights):', [round(float(v), 2) for v in L[a].amax(-1).amax(-1).mean((0, 1))], round(time.time() - t0), 's', flush=True)
        torch.save(dict(length=L, pitch=WP, top=WT, depth=WD, yaw=WY, away=AWAY), HERE / 'cache/parallel_window.pt')


if __name__ == '__main__':
    if sys.argv[1] == 'report':
        from .parallel_report import report
        report()
    elif sys.argv[1] == 'carry':
        poses(True)
    else:
        globals()[sys.argv[1]]()
