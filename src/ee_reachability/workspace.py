"""Steps 4 and 5: what the arm reaches while the base stands still (axle at the origin, heading +x). -> results/workspace.json, cache/workspace.pt, figures/workspace_*.png

Cells: 5 cm cubes (TCP, world, ground z = 0) x 24 yaw bins of 15 deg. A cell is 'reached' when a pose inside it was found (own pose, no interpolation). Not found is 'unconfirmed'; 'impossible' only where the distance
to the shoulder exceeds the stretched arm for every attitude of the body in question.
W0 any orientation | W1 tilt <= tol | W2 + yaw | W3 + free of itself (1 cm) | W4 + 0.1 rad to every joint limit | W5 = W4 for C1, C2 (slides)"""
import json
import math
import sys
import time

import torch

from collision import Shapes
from level import Level
from library import CONDITIONS, LEVEL, ground_clearance, poses, slides, generator
from model import HERE, Robot, tilt

DEV, H, LOW, SHAPE, NY = 'cuda:0', .05, (-1.35, -1.15, .2), (50, 46, 32), 24


def cell(p, y=None):
    i = ((p - torch.tensor(LOW, device=p.device)) / H).floor().long()
    ok = ((i >= 0) & (i < torch.tensor(SHAPE, device=p.device))).all(-1)
    c = (i[:, 0] * SHAPE[1] + i[:, 1]) * SHAPE[2] + i[:, 2]
    if y is not None:
        c = c * NY + ((y + math.pi) / (2 * math.pi) * NY).floor().long().clamp(0, NY - 1)
    return torch.where(ok, c, -1)


def main(tols=(2., 5., 10., 20.), n=2_000_000, rounds=4):
    r, t0 = Robot(DEV), time.time()
    S, out, keep = Shapes(r), dict(cell_m=H, yaw_bins=NY, tolerances_deg=tols, conditions={}), {}
    cells, vol = math.prod(SHAPE), H ** 3
    for cond in CONDITIONS:
        g, o = generator(5), {}
        w0 = torch.zeros(cells, dtype=torch.bool, device=DEV)
        for k in range(30):
            q = r.lo + torch.rand(1_000_000, 5, generator=g, device=DEV) * (r.hi - r.lo)
            s = slides(cond, len(q), g, DEV)
            c = cell((r.stand(torch.zeros(len(q), 3, device=DEV), s) @ r.arm(q))[:, :3, 3])
            w0[c[(c >= 0) & r.valid(q)]] = True
        o['W0_volume_m3'] = round(float(w0.sum()) * vol, 3)
        for tol in tols:
            best = {}                                                       # first poses per (cell, yaw): checked for collisions until one is free
            w1, w2, w3, w4 = (torch.zeros(m, dtype=torch.bool, device=DEV) for m in (cells, cells * NY, cells * NY, cells * NY))
            m3, checked = torch.zeros(cells * NY, device=DEV), 0
            for k in range(rounds):
                q, s, W, T = poses(r, n, cond, tol, seed=1000 * k + int(tol) + 7)
                y = tilt(T[:, :3, :3])[1]
                c = cell(T[:, :3, 3], y)
                on = c >= 0
                q, s, W, c = q[on], s[on], W[on], c[on]
                w2[c] = True
                w1[c // NY] = True
                new = ~w4[c]                                                # cells that still lack a free pose with margin: one candidate each and round, those with the largest margin to the limits first
                q, s, W, c = q[new], s[new], W[new], c[new]
                m = r.limit_margin(q)
                for _ in range(2):
                    i = torch.argsort(m, descending=True, stable=True)
                    u, inv = torch.unique(c[i], return_inverse=True)
                    first = torch.full((len(u),), len(i), device=DEV).scatter_reduce_(0, inv, torch.arange(len(i), device=DEV), 'amin')
                    j = i[first]
                    d = torch.minimum(S.self_distance(q[j], s[j]), ground_clearance(S, W[j]))
                    checked += len(j)
                    free = d > S.margin
                    w3[c[j][free]] = True
                    w4[c[j][free & (m[j] > .1)]] = True
                    keepers = torch.ones(len(q), dtype=torch.bool, device=DEV)
                    keepers[j] = False
                    keepers &= ~w4[c]
                    q, s, W, c, m = q[keepers], s[keepers], W[keepers], c[keepers], m[keepers]
                    if not len(q):
                        break
            f = lambda x: round(float(x.sum()) * vol, 3)
            yaws = w3.view(cells, NY).sum(1).float()
            z = torch.arange(SHAPE[2], device=DEV) * H + LOW[2]
            o[f'tilt <= {tol:g}'] = dict(W1_volume_m3=f(w1), W2_mean_yaw_share=round(float(w2.view(cells, NY)[w1].float().mean()), 3), W3_volume_m3=f(w3.view(cells, NY).any(1)), W3_mean_yaw_share=round(float(w3.view(cells, NY)[w1].float().mean()), 3), W4_volume_m3=f(w4.view(cells, NY).any(1)),
                                           cells_with_yaw=dict(W2=int(w2.sum()), W3=int(w3.sum()), W4=int(w4.sum())), poses_checked=checked)
            keep[cond, tol] = dict(w1=w1.cpu(), w3=w3.cpu(), w4=w4.cpu(), w2=w2.cpu())
            print(cond, tol, o[f'tilt <= {tol:g}'], round(time.time() - t0), 's', flush=True)
        keep[cond, 'w0'] = w0.cpu()
        L = Level(r)
        X = torch.stack(torch.meshgrid(*[torch.arange(m, device=DEV) * H + l + H / 2 for m, l in zip(SHAPE, LOW)], indexing='ij'), -1).view(-1, 3)
        reach = L.l1 + math.hypot(L.e, L.L) + H * 3 ** .5 / 2
        s = slides(cond, 1 if cond == 'C0' else 400, generator(1), DEV)
        sh = (r.stand(torch.zeros(len(s), 3, device=DEV), s) @ torch.cat((L.shoulder, torch.ones(1, device=DEV)))[:, None])[:, :3, 0]
        o['W0_impossible_volume_m3'] = round(float((torch.cdist(X, sh).amin(1) > reach + (0 if cond == 'C0' else .02)).sum()) * vol, 3)
        o['region_m3'] = round(cells * vol, 3)
        out['conditions'][cond] = o
    out['seconds'] = round(time.time() - t0)
    json.dump(out, open(HERE / 'results/workspace.json', 'w'), indent=1)
    torch.save(keep, HERE / 'cache/workspace.pt')
    print('W0', {c: (o['W0_volume_m3'], o['W0_impossible_volume_m3']) for c, o in out['conditions'].items()}, out['seconds'], 's')


if __name__ == '__main__':
    main()
