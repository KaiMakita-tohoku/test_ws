"""Table and figures of running.py -> cache/running_table.pt, results/running.json"""
import json
import math

import torch

from . import HERE
from . import running as U

COL = {k: i for i, k in enumerate(('pitch', 'top', 'above', 'depth', 'yaw', 'side', 'away', 'l_from', 'l_to', 'l_start', 'distance', 'off_parallel', 'room', 'share_per_m_s'))}


def table():
    """Per cell: longest connected stretch among the followed poses at this distance of the base or one bin (10 cm) beside it (a base within 15 deg drifts), and the cheapest prices of speed."""
    P, M = (torch.load(HERE / f'cache/running_{k}.pt', weights_only=False) for k in ('poses', 'march'))
    s, n = M['seeds'], U.SHAPE
    size = math.prod(n)
    i = s[:, 0].long()
    for k in range(1, 7):
        i = i * n[k] + s[:, k].long()
    length = s[:, 8] - s[:, 7]
    o = length.argsort(stable=True)                                          # the longest one is written last
    cell = torch.zeros(size, 9)
    cell[i[o], 0], cell[i[o], 2], cell[i[o], 3] = 1., s[o, 7], s[o, 8]
    price = s[:, 14:19]
    o = price.sum(1).argsort(descending=True, stable=True)
    cell[i[o], 4:9] = price[o]
    good, drawn = P['good'].flatten(), P['drawn'].flatten()
    share = good / drawn.clamp_min(1)
    usual = float(share[(good > 0) & (drawn >= U.THIN)].median())
    cell[:, 1] = torch.where(drawn >= U.THIN, (share / usual).clamp_max(1), 0.)
    cell = cell.view(*n, 9)
    pad = torch.nn.functional.pad
    L = torch.where(cell[..., 0] > 0, cell[..., 3] - cell[..., 2], -1.)
    nb = torch.stack([pad(L, (1, 1), value=-1.)[..., k:k + n[6]] for k in range(3)], -1)
    j = (nb + torch.tensor([0., 1e-4, 0.])).argmax(-1)
    c = torch.stack([pad(cell, (0, 0, 1, 1))[..., k:k + n[6], :] for k in range(3)], -2)
    out = c.gather(-2, j[..., None, None].expand(*j.shape, 1, 9))[..., 0, :]
    out[..., 1] = c[..., 1].amax(-1)
    z = dict(cells=out, pitch=U.PITCH, top=U.TOP, above=U.ABOVE, depth=U.DEPTH, away=U.AWAY, usual_share=usual, thin=(P['drawn'] < U.THIN))
    torch.save(z, HERE / 'cache/running_table.pt')
    return z, P, s


def report():
    z, P, s = table()
    good, drawn = P['good'], P['drawn']
    n = U.SHAPE
    r3 = lambda v: round(float(v), 3)
    grasp = (0, slice(3, 6))                                                 # 5 cm above the board, 5 .. 25 cm behind the edge
    out = dict(note=U.__doc__, cells=math.prod(n), draws=int(drawn.sum()), usual_share=r3(z['usual_share']), thin_share_of_cells=r3(z['thin'].float().mean()), stretches=len(s), by_pitch={}, by_pitch_and_yaw={}, travel={})
    L = torch.full(n, -1.)
    c = z['cells']
    L = torch.where(c[..., 0] > 0, c[..., 3] - c[..., 2], 0.)
    for a, p in enumerate(U.PITCH):
        o = {}
        for b, h in enumerate(U.ABOVE):
            l, g = L[a, :, b, 3:6].amax(-1), good[a, :, b, 3:6].sum(-1)      # [top, depth, yaw, side]
            d = drawn[a, :, b, 3:6].sum(-1)
            o[f'{h} m above'] = dict(pose_found=r3((g > 0).float().mean()), too_few_draws=r3((d < U.THIN).float().mean()), stretch_m=[r3(v) for v in l.flatten().quantile(torch.tensor([.5, .9, 1.]))], stretch_over_20_cm=r3((l >= .2).float().mean()), stretch_over_40_cm=r3((l >= .4).float().mean()))
        out['by_pitch'][str(p)] = o
        out['by_pitch_and_yaw'][str(p)] = {str(y): r3(L[a, :, 0, 3:6, k].amax(-1).mean()) for k, y in enumerate(U.YAW)}      # best distance, mean over boards, depths and both ways
    for sd in (0, 1):
        out['travel'][('+y', '-y')[sd]] = {str(y): r3(L[4:7, :, 0, 3:6, k, sd].amax(-1).mean()) for k, y in enumerate(U.YAW)}
    q = lambda v: [r3(x) for x in v.quantile(torch.tensor([.1, .5, .9]))]
    long = s[:, 8] - s[:, 7] >= .2
    out['stretches over 20 cm'] = dict(number=int(long.sum()), room_mm=q(1000 * s[long, 12]), largest_share_of_the_joint_speeds_at_1_m_s=q(s[long, 13]), base_to_edge_m=q(s[long, 10]))
    json.dump(out, open(HERE / 'results/running.json', 'w'), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k not in ('note', 'by_pitch_and_yaw')}, indent=0)[:6000])
    print(json.dumps(out['by_pitch_and_yaw']))
