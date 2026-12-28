"""python maps.py    how much whole body is left at a TCP pose near a table, for C0, C1, C2 -> cache/maps.pt (random places, for the light evaluator), results/maps.json, figures/maps.png

Per TCP pose, from 1,024 shared poses (sampling: fast.py): share that fits, largest clearance (all parts; and without gripper, forearm, camera: these are fixed by the TCP), range of the heading of the base (occupied bins of 15 deg),
largest margin to the joint limits, nothing found (and how often the climbing search of tables.py then finds one after all)."""
import json
import math
import time

import torch

from fast import DEV, P_NAMES, Fast, canon
from model import HERE

BODY = [i for i, p in enumerate(P_NAMES) if p not in ('gripper', 'forearm', 'camera')]


def draw(n, seed=0):
    """Tables as in the EE training; TCP anywhere within 0.45 m of the table or above it, 3 - 35 cm above the board, any yaw; half of them over the board near an edge."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    u = lambda a, b: a + (b - a) * torch.rand(n, generator=g, device=DEV)
    size, top = torch.stack((u(.6, 1.5), u(.5, 1.2)), 1), u(.65, .90)
    wide = (u(-1, 1), u(-1, 1))
    l = torch.stack([w * (size[:, i] / 2 + .45) for i, w in enumerate(wide)], 1)
    k, a = torch.randint(4, (n,), generator=g, device=DEV), u(-.05, .35)
    m = l * (size / 2 / (size / 2 + .45))
    for i in range(4):
        ax, s = i % 2, 1. if i < 2 else -1.
        on = k == i
        m[on, ax] = s * (size[on, ax] / 2 - a[on])
    l = torch.where((u(0, 1) < .5)[:, None], m, l)
    z = top + torch.where(u(0, 1) < .6, u(.03, .12), u(.03, .35))
    return dict(l=l, yaw=u(-math.pi, math.pi), z=z, size=size, top=top)


def measure(F, Q, chunk=2048):
    out = []
    n = len(Q['top'])
    for a in range(0, n, chunk):
        i = slice(a, a + chunk)
        b, d = F.ask(Q['l'][i], Q['yaw'][i], Q['z'][i], Q['size'][i], Q['top'][i], parts=True)
        m = d.amin(-1)
        free = m > F.margin
        body = torch.where(free, d[..., BODY].amin(-1), -1.).amax(1)
        lib = {int(z): F.poses(int(z)) for z in b.unique()}
        h, lim = torch.stack([lib[int(z)][1][:, 2] for z in b]), torch.stack([lib[int(z)][4] for z in b])
        k = (torch.remainder(h, 2 * math.pi) / (2 * math.pi / 24)).long().clamp_max(23)
        bins = torch.zeros(len(b), 24, device=DEV).scatter_add_(1, k, free.float())
        blame = d.masked_fill(free[..., None], 9.).argmin(-1)                # part deepest in the table in the poses that do not fit
        bl = torch.zeros(len(b), len(P_NAMES), device=DEV).scatter_add_(1, blame, (~free).float()) / (~free).sum(1, keepdim=True).clamp_min(1)
        out.append(dict(share=free.float().mean(1), clear=m.amax(1), clear_body=body, heading=15. * (bins > 0).sum(1), limit=torch.where(free, lim, -1.).amax(1), blame=bl))
    return {k: torch.cat([o[k] for o in out]) for k in out[0]}


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    t0 = time.time()
    R = None
    Q = draw(16384)
    keep, res, grids = dict(query={k: v.cpu() for k, v in Q.items()}), {}, {}
    a, along, y, w, across = canon(Q['l'], Q['yaw'], Q['size'])
    on = (a > .03) & (a < .30) & (Q['z'] - Q['top'] < .12)                  # as at a grasp
    side = torch.minimum(w / 2 - along, w / 2 + along)                      # to the neighbouring edge
    tops, depths, yaws = (.65, .75, .85), [.025 * k for k in range(0, 17)], [15. * k for k in range(-12, 12)]
    for cond in ('C2', 'C0', 'C1'):
        F = Fast(cond, cube=.035, reach=R)
        R = F.R
        o = measure(F, Q)
        keep[cond] = {k: v.cpu() for k, v in o.items()}
        dg = torch.rad2deg(y).abs()
        f = lambda v, m: round(float(v[m].float().mean()), 3) if m.any() else None
        r = dict(grasp_like=int(on.sum()))
        for nme, m0 in dict(edge=on & (side > .25), corner=on & (side < .20)).items():
            r[nme] = {f'{lo} - {hi}': dict(n=int((m0 & (dg >= lo) & (dg < hi)).sum()), share=f(o['share'], m0 & (dg >= lo) & (dg < hi)), nothing=f(o['share'] == 0, m0 & (dg >= lo) & (dg < hi)), clearance_body_cm=round(100 * float(o['clear_body'][m0 & (dg >= lo) & (dg < hi) & (o['share'] > 0)].median()), 1), heading_range_deg=round(float(o['heading'][m0 & (dg >= lo) & (dg < hi)].mean())),
                                               limit_margin_rad=round(float(o['limit'][m0 & (dg >= lo) & (dg < hi) & (o['share'] > 0)].median()), 2)) for lo, hi in ((0, 45), (45, 75), (75, 105), (105, 135), (135, 181))}
        none = (on & (o['share'] == 0)).nonzero()[:, 0][:200]
        C = dict(p=Q['l'][none], yaw=Q['yaw'][none], centre=torch.zeros(len(none), 2, device=DEV), tyaw=torch.zeros(len(none), device=DEV), size=Q['size'][none], top=Q['top'][none], z=(Q['z'][none] / .025).round() * .025)
        C['top'] = C['top'] + C['z'] - Q['z'][none]
        s = R.solve(C, cond, first=1500, climb=(3, 256))
        r['nothing_of_1024'] = f(o['share'] == 0, on)
        r['of_these_found_by_the_search'] = round(float((s['score'] >= .01).float().mean()), 3)
        # grid for the figure: long straight edge
        A = torch.stack(torch.meshgrid(torch.tensor(tops), torch.tensor(depths), torch.tensor(yaws), indexing='ij'), -1).view(-1, 3).to(DEV)
        G = dict(l=torch.stack((-.5 + A[:, 1], A[:, 1] * 0), 1), yaw=torch.deg2rad(A[:, 2]), z=A[:, 0] + .052, size=torch.tensor([[1., 1.5]], device=DEV).expand(len(A), 2), top=A[:, 0])
        g = measure(F, G)
        grids[cond] = {k: g[k].view(len(tops), len(depths), len(yaws)).cpu() for k in ('share', 'clear_body', 'heading')}
        res[cond] = r
        torch.save(keep | dict(grids=grids), HERE / 'cache/maps.pt')
        json.dump(res, open(HERE / 'results/maps.json', 'w'), indent=1)
        print('MAPS', cond, json.dumps(r), round(time.time() - t0), 's', flush=True)
    fig, ax = plt.subplots(2, 3, figsize=(15, 8), sharex=True, sharey=True)
    for i, cond in enumerate(('C0', 'C2')):
        for j, h in enumerate(tops):
            v = 100 * grids[cond]['share'][j].numpy()
            m = ax[i, j].pcolormesh(yaws, [100 * d for d in depths], np.where(v > 0, v, np.nan), cmap='Blues', vmin=0, vmax=70, shading='nearest')
            ax[i, j].set_title(f"{'level body (C0)' if cond == 'C0' else 'slides free (C2)'}, table top {h} m")
    for x in ax[:, 0]:
        x.set_ylabel('TCP behind the edge [cm]')
    for x in ax[1]:
        x.set_xlabel('gripper yaw to the inward normal [deg]')
    fig.colorbar(m, ax=ax, label='share of the sampled whole-body poses that fit [%] (white: none of 1,024)', shrink=.8)
    fig.savefig(HERE / 'figures/maps.png', dpi=100, bbox_inches='tight')


if __name__ == '__main__':
    main()
