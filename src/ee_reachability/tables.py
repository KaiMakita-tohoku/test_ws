"""Step 6: grasps at a table. python tables.py edge | scenes    -> results/table_*.json, cache/table_*.pt

For every grasp (TCP place, yaw, height) the base may stand anywhere: a whole-body pose fixes the place of the base. Score of a pose = smallest of: every part to the table (board and legs), the robot to itself, the chassis
to the ground; it counts if the score is at least the margin (1 cm) and the centre of mass is 2 cm inside the supports. First a shared set of random poses for all grasps, then, for grasps without a pose, a search that climbs
the score from the best ones (random changes, projected back on tilt and height). Found = proved by the pose that is kept. Not found = unconfirmed."""
import json
import math
import sys
import time

import torch

from collision import FACES, PARTS, Shapes, table
from library import CONDITIONS, ground_clearance, poses
from model import HERE, Robot, rz, tilt

DEV, TOL, ABOVE, STABLE = 'cuda:0', 5., .052, .02


class Reach:
    def __init__(self, tol=TOL, legs=True):
        self.r = Robot(DEV)
        self.S, self.tol, self.legs, self.lib = Shapes(self.r), tol, legs, {}

    def own(self, q, s, W):
        """What does not depend on the table: distance to itself and to the ground; -1 if it would tip over."""
        d = torch.minimum(self.S.self_distance(q, s), ground_clearance(self.S, W))
        return torch.where(self.r.stability(s, q) >= STABLE, d, torch.full_like(d, -1.))

    def library(self, cond, z, n=4000):
        k = cond, round(z, 4), n
        if k not in self.lib:
            q, s, W, T = poses(self.r, 2 * n + 2000, cond, self.tol, z, seed=int(1000 * z))
            o = self.own(q, s, W)
            i = (o > self.S.margin).nonzero()[:n, 0]
            self.lib[k] = q[i], s[i], W[i], T[i], o[i]
        return self.lib[k]

    def place(self, W, T, p, yaw):
        """Moves poses (base at the origin) so that the TCP comes to p [N, 2] with this yaw. -> pose of base_link, base (x, y, heading)."""
        th = yaw - tilt(T[:, :3, :3])[1]
        R = rz(th)
        b = p - (R[:, :2, :2] @ T[:, :2, 3, None])[..., 0]
        M = torch.zeros_like(W)
        M[:, :3, :3], M[:, 3, 3] = R @ W[:, :3, :3], 1.
        M[:, :2, 3], M[:, 2, 3] = (R[:, :2, :2] @ W[:, :2, 3, None])[..., 0] + b, W[:, 2, 3]
        return M, torch.cat((b, th[:, None]), 1)

    def against(self, q, s, W, T, C, i):
        """Poses against the tables of the grasps i. C: grasps as tensors (p, yaw, centre, tyaw, size, top)."""
        M, b = self.place(W, T, C['p'][i], C['yaw'][i])
        box = table(C['centre'][i], C['tyaw'][i], C['size'][i], C['top'][i], thick=.03, legs=self.legs)
        d, f = self.S.box_distance(M, q, s, box, each=True)
        return d, f, b

    def solve(self, C, cond, first=1500, climb=(8, 384), chunk=60_000, only_missing=True, near=None, log=''):
        """C: grasps on tables of any height (z = top + ABOVE). -> per grasp: score, q, s, base, distances and nearest face of every part, number of poses that counted."""
        G, P = len(C['p']), len(PARTS)
        z = C['z'] if 'z' in C else C['top'] + ABOVE
        o = dict(score=torch.full((G,), -9., device=DEV), q=torch.zeros(G, 5, device=DEV), s=torch.zeros(G, 2, device=DEV), base=torch.zeros(G, 3, device=DEV), parts=torch.zeros(G, P, device=DEV), face=torch.zeros(G, P, dtype=torch.long, device=DEV), count=torch.zeros(G, device=DEV), tried=torch.zeros(G, device=DEV))
        top = torch.full((G, 48), -9., device=DEV)                          # best poses per grasp for the climb
        tq, ts = torch.zeros(G, 48, 5, device=DEV), torch.zeros(G, 48, 2, device=DEV)

        def take(i, v, q, s, b, d, f):
            """Best pose per grasp of a block [g, n]."""
            m, j = v.max(1)
            a = torch.arange(len(i), device=DEV)
            up = m > o['score'][i]
            for k, x in dict(q=q, s=s, base=b, parts=d, face=f).items():
                o[k][i[up]] = x.view(len(i), -1, x.shape[-1])[a, j][up]
            o['score'][i[up]] = m[up]
        for zz in torch.unique((z * 1e4).round()).tolist():
            gi = ((z * 1e4).round() == zz).nonzero()[:, 0]
            q, s, W, T, own = (x[:first] for x in self.library(cond, zz / 1e4))
            n, per = len(q), max(1, chunk // len(q))
            for k in range(0, len(gi), per):
                i = gi[k:k + per]
                R = lambda x: x.repeat(len(i), *([1] * (x.dim() - 1)))
                d, f, b = self.against(R(q), R(s), R(W), R(T), C, i.repeat_interleave(n))
                v = torch.minimum(d.amin(1), R(own)).view(len(i), n)
                o['count'][i] += (v >= self.S.margin).sum(1)
                o['tried'][i] += n
                take(i, v, R(q), R(s), b, d, f)
                t, j = v.topk(48, 1)
                top[i], tq[i], ts[i] = t, q[j], s[j]
        rounds, m = climb
        for k in range(rounds):
            i = ((o['score'] < self.S.margin) if only_missing else torch.ones(G, dtype=torch.bool, device=DEV)).nonzero()[:, 0]
            if near is not None:                                            # only grasps next to those already found
                i = i[near(o['score'] >= self.S.margin)[i]]
            if not len(i):
                break
            wide = .5 * .65 ** k
            for a in range(0, len(i), max(1, chunk // m)):
                g = i[a:a + max(1, chunk // m)]
                w = torch.randint(0, 48, (len(g), m), device=DEV) if k == 0 else (torch.rand(len(g), m, device=DEV) ** 2 * 48).long()
                e = torch.arange(len(g), device=DEV)[:, None]
                q0 = (tq[g][e, w] + wide * torch.randn(len(g), m, 5, device=DEV)).clamp(self.r.lo, self.r.hi).view(-1, 5)
                s0 = ts[g][e, w].view(-1, 2)
                if cond != 'C0':
                    x = .08 * wide / .5 * torch.randn(len(s0), 2, device=DEV)
                    s0 = (s0 + (x[:, :1] if cond == 'C1' else x)).clamp(0, .252)
                gg = g.repeat_interleave(m)
                q, s, W, T, idx = self._project(q0, s0, z[gg])
                gg = gg[idx]
                d, f, b = self.against(q, s, W, T, C, gg)
                v = d.amin(1)
                hope = v > torch.minimum(o['score'][gg], torch.tensor(self.S.margin, device=DEV)) - .02      # the rest needs no look at itself
                own = torch.full_like(v, -1.)
                own[hope] = self.own(q[hope], s[hope], W[hope])
                v = torch.where(hope, torch.minimum(v, own), v - 1.)
                full = lambda x, fill: torch.full((len(g) * m, *x.shape[1:]), fill, device=DEV, dtype=x.dtype).index_copy_(0, idx, x)
                V = full(v, -9.).view(len(g), m)
                o['count'][g] += (V >= self.S.margin).sum(1)
                o['tried'][g] += m
                Q, U = full(q, 0.), full(s, 0.)
                take(g, V, Q, U, full(b, 0.), full(d, 0.), full(f, 0))
                x, j = torch.cat((top[g], V), 1).topk(48, 1)
                A, B = torch.cat((tq[g], Q.view(len(g), m, 5)), 1), torch.cat((ts[g], U.view(len(g), m, 2)), 1)
                top[g], tq[g], ts[g] = x, A[e, j], B[e, j]
            if log:
                print(log, cond, 'climb', k, 'without a pose:', int((o['score'] < self.S.margin).sum()), 'of', G, flush=True)
        return o

    def _project(self, q0, s0, z):
        """library.poses for given beginnings, with the indices that survive."""
        r = self.r
        n = len(q0)
        tag = torch.arange(n, device=DEV)
        import library
        q, s, W, T, keep = library.poses(r, n, tol=self.tol, z=z, seed=int(torch.randint(1 << 30, (1,))), steps=6, s=s0, q0=q0, index=True)
        return q, s, W, T, tag[keep]


def edge_grid(tops, depths, yaws, size=(1.2, 3.)):
    """Straight edge along y through x = 0, table towards +x; yaw against the inward normal."""
    A = torch.stack(torch.meshgrid(torch.tensor(tops), torch.tensor(depths), torch.tensor(yaws), indexing='ij'), -1).view(-1, 3).to(DEV)
    n = len(A)
    z = torch.zeros(n, device=DEV)
    return dict(p=torch.stack((A[:, 1], z), 1), yaw=torch.deg2rad(A[:, 2]), centre=torch.tensor([[size[0] / 2, 0.]], device=DEV).expand(n, 2), tyaw=z, size=torch.tensor([size], device=DEV).expand(n, 2), top=A[:, 0]), A


def pack(o):
    return {k: v.cpu() for k, v in o.items()}


def edge(name='edge', conds=CONDITIONS, **k):
    """Depth x yaw x height of the table for the three conditions of the body."""
    t0, R = time.time(), Reach(**k)
    tops, depths, yaws = (.65, .70, .75, .80, .85, .90), [round(.025 * k, 3) for k in range(1, 23)], [7.5 * k for k in range(25)]
    C, A = edge_grid(tops, depths, yaws)
    shape = len(tops), len(depths), len(yaws)

    def border(ok):
        """Grasps without a pose at most three depths beyond, or one yaw or height beside, one that has a pose."""
        x = ok.view(shape).float()[None, None]
        return (torch.nn.functional.max_pool3d(torch.nn.functional.pad(x, (1, 1, 3, 3, 1, 1)), (3, 7, 3), 1)[0, 0] > 0).flatten()
    keep = dict(tops=tops, depths=depths, yaws=yaws, grid=A.cpu(), margin=R.S.margin, tol=R.tol, legs=R.legs)
    for cond in conds:
        o = R.solve(C, cond, near=border, log='EDGE')
        keep[cond] = pack(o)
        ok = (o['score'] >= R.S.margin).view(shape)
        d = torch.tensor(depths, device=DEV)
        deep = torch.where(ok, d[None, :, None], 0.).amax(1)
        for i, h in enumerate(tops):
            print('EDGE', name, cond, h, {y: round(100 * float(x), 1) for y, x in zip(yaws, deep[i]) if y % 15 == 0}, flush=True)
        print('EDGE', name, cond, round(time.time() - t0), 's', flush=True)
        torch.save(keep, HERE / f'cache/table_{name}.pt')


def vary():
    """Middle height again with other assumptions: margin of the tilt, table without legs, TCP higher above the table."""
    global ABOVE
    edge('solid', ('C0', 'C2'), legs='solid')
    scenes(200, 24, 'solid')
    edge('tilt15', ('C2',), tol=15.)
    ABOVE = .08
    edge('above8', ('C2',))
    ABOVE = .052


def scene_grasps(n, yaws, seed=0):
    """Tables and objects as drawn by ee_trajectory_isaac / _far (sizes, heights, distance to the nearest edge 3 - 20 cm, 30 % near a corner) and grasps from every direction. Nothing is said about where the base stands."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    u = lambda lo, hi: lo + (hi - lo) * torch.rand(n, generator=g, device=DEV)
    size, top = torch.stack((u(.6, 1.5), u(.5, 1.2)), 1), u(.65, .90)
    a, b = u(.03, .20), u(.03, .20)
    side = torch.randint(4, (n,), generator=g, device=DEV)
    ax, sg, ar = side % 2, torch.where(side < 2, -1., 1.), torch.arange(n, device=DEV)
    half = size / 2
    l = torch.zeros(n, 2, device=DEV)
    l[ar, ax] = sg * (half[ar, ax] - a)
    free = (half[ar, 1 - ax] - a).clamp_min(0) * u(-1, 1)
    corner = (half[ar, 1 - ax] - b) * torch.where(u(0, 1) < .5, -1., 1.)
    c = u(0, 1) < .3
    l[ar, 1 - ax] = torch.where(c, corner, free)
    e = torch.stack((half[:, 0] - l[:, 0], half[:, 1] - l[:, 1], half[:, 0] + l[:, 0], half[:, 1] + l[:, 1]), 1)      # distance to the four edges +x, +y, -x, -y
    d, k = e.min(1)
    inward = torch.tensor([math.pi, -math.pi / 2, 0., math.pi / 2], device=DEV)[k]      # inward normal of the nearest edge
    Y = torch.arange(yaws, device=DEV) * 2 * math.pi / yaws
    rep = lambda x: x.repeat_interleave(yaws, 0)
    rel = Y.repeat(n)
    z = torch.zeros(n * yaws, device=DEV)
    C = dict(p=rep(l), yaw=rep(inward) + rel, centre=torch.stack((z, z), 1), tyaw=z, size=rep(size), top=rep((top / .025).round() * .025))      # heights in steps of 2.5 cm: the poses are shared
    return C, dict(rel=rel, edges=rep(e), nearest=rep(d), second=rep(e.sort(1).values[:, 1]), corner=rep(c), scene=rep(ar), top=C['top'])


def scenes(n=400, yaws=24, legs=True):
    """What share of the grasps, and of the objects, can be served at all, by direction."""
    t0, R = time.time(), Reach(legs=legs)
    C, I = scene_grasps(n, yaws)
    keep = dict(info=pack(I), grasps=pack(C), yaws=yaws, margin=R.S.margin)
    for cond in CONDITIONS if legs is True else ('C0', 'C2'):
        o = R.solve(C, cond, first=1500, climb=(3, 384), near=lambda ok: ok.view(n, yaws).any(1).repeat_interleave(yaws), log='SCENES')
        ok = o['score'] >= R.S.margin
        a = (torch.rad2deg(torch.atan2(torch.sin(I['rel']), torch.cos(I['rel'])))).abs()
        print('SCENES', legs, cond, 'grasps', round(float(ok.float().mean()), 3), 'objects with any', round(float(ok.view(n, yaws).any(1).float().mean()), 3), {int(b): round(float(ok[(a - b).abs() < 1].float().mean()), 3) for b in range(0, 181, 15)}, round(time.time() - t0), 's', flush=True)
        keep[cond] = pack(o)
        torch.save(keep, HERE / ('cache/table_scenes.pt' if legs is True else f'cache/table_scenes_{legs}.pt'))


if __name__ == '__main__':
    torch.manual_seed(0)
    {'edge': edge, 'scenes': scenes, 'vary': vary}[sys.argv[1]]()
