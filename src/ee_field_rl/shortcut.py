"""Does the gripper go across the board to save the way round it? For any outline (outline.py), from the plan. For V5 (design and stored motions only) and for reports.

  need     depth of the object: the shortest way in
  saved    [m] every stretch over the board before the grasp counts: way round along the outline between its two ends, minus the way really made over the board, if that is more than 0. The last stretch ends at the edge of the object (its need is added). Sliding in along the edge of the object saves nothing, a cut through the middle saves a lot, over a corner a little. Label of the reports: a short cut saves more than CUT
  behind   [m] way over the board after the grasp, deeper than the object + SPARE, each metre counted by how much deeper (full from 10 cm on); before: the same before the grasp
  Ways, not times: crossing fast costs the same as crossing slowly (the cost `deep` of g2 is a time and gets cheaper with speed). Height above the board does not matter, nothing is forbidden.

  whole=True (V8, n3)   closes three gaps of the first version, which stays as it was for the reports and V5:
    1. `before` is paid too: going deep and coming back to the object from the same side saves no way round and was free
    2. every stretch counts, not only the last MOST
    3. the last stretch ends at the object only if it is still over the board at the grasp; else it ends where it left the board (a way round that touched a corner before was charged as if it had gone on to the object)"""
import torch

from ee_geometry_rl import config as K

CUT, SPARE, FULL, MOST = .2, K.SPARE, .1, 4


def measure(plan, outline, s, part=512, whole=False):
    """plan: R (p, v, ..), ticks, tg. -> [N] each."""
    p, v, tg = plan['R'][0], plan['R'][1], plan['tg']
    N, T = p.shape[:2]
    k, out = torch.arange(T, device=p.device)[None], []
    for i in torch.arange(N, device=p.device).split(part):
        o, q = outline.pick(i), p[i][..., :2]
        on, before = k < plan['ticks'][i, None], (k + 1) * K.DT <= tg[i, None]
        d = o.sdf(q)
        step = v[i][..., :2].norm(dim=-1) * K.DT * on
        w = o.nearest(s['obj'][i][:, None, :2])
        need = (-w['d'][:, 0]).clamp_min(0)
        over = d < 0
        deeper = (((-d) - need[:, None] - SPARE) / FULL).clamp(0, 1)
        m = over & before
        into = m & ~torch.nn.functional.pad(m[:, :-1], (1, 0))               # first tick of every stretch; at most MOST of them, the last ones
        end = m & ~torch.nn.functional.pad(m[:, 1:], (0, 1))
        way = (step * m).cumsum(1)
        saved, last, same = (torch.zeros(len(i), device=p.device) for _ in range(3))
        sunk = (step * deeper * m).cumsum(1)                                 # `before` up to each tick
        a, b = (torch.where(x, k + 1, 0).topk(max(int(into.sum(1).max()), 1) if whole else min(MOST, T), 1).values - 1 for x in (into, end))      # latest first
        g = lambda x, j: x.gather(1, j.clamp_min(0))
        at = lambda j: o.nearest(torch.stack((g(q[..., 0], j), g(q[..., 1], j)), -1))['along']
        u, z = at(a), at(b)
        length = g(way, b) - g(way, a) + g(step, a)
        goes_on = (m & (k + 1 == before.sum(1, keepdim=True))).any(1)         # over the board at the last tick before the grasp
        for h in range(a.shape[1]):
            is_ = (a[:, h] > 0) if h == 0 or whole else a[:, h] >= 0         # a start over the board is no way in
            is_ = is_ & (b[:, h] >= 0)
            x = o.shorter_way_round(u[:, h], z[:, h]) - length[:, h]
            if h == 0:
                y = o.shorter_way_round(u[:, h], w['along'][:, 0]) + need - length[:, h]
                x = torch.where(goes_on, y, x) if whole else y
            saved = saved + torch.where(is_, x.clamp_min(0), 0.)
            same = same + torch.where(is_ & (x > .05), g(sunk, b)[:, h] - g(sunk, a)[:, h], 0.)
            last = torch.where(is_ & (h == 0), length[:, h], last)
        x = lambda m: (step * deeper * (over & m)).sum(1)
        out.append(dict(need=need, way=(step * m).sum(1), last_way=last, saved=saved, before=x(before), behind=x(~before), stretches=into.sum(1)))
        if whole:
            out[-1]['before_while_saving'] = same                            # part of `before` on stretches that save more than 5 cm (report)
            out[-1]['paid_m'] = saved + out[-1]['before'] + out[-1]['behind']
    return {n: torch.cat([o[n] for o in out]) for n in out[0]}


def cost(m, half=.3):
    """0 .. 1, saturating like the other costs: way saved before the grasp and needless way over the board after it, in one number [m]."""
    x = m['paid_m'] if 'paid_m' in m else m['saved'] + m['behind']            # paid_m: whole=True, `before` besides
    return x / (x + half)
