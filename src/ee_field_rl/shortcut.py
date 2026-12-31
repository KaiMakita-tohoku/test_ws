"""Does the gripper go across the board to save the way round it? For any outline (outline.py), from the plan. For V5 (design and stored motions only) and for reports.

  need     depth of the object: the shortest way in
  saved    [m] every stretch over the board before the grasp counts: way round along the outline between its two ends, minus the way really made over the board, if that is more than 0. The last stretch ends at the edge of the object (its need is added). Sliding in along the edge of the object saves nothing, a cut through the middle saves a lot, over a corner a little. Label of the reports: a short cut saves more than CUT
  behind   [m] way over the board after the grasp, deeper than the object + SPARE, each metre counted by how much deeper (full from 10 cm on); before: the same before the grasp
  Ways, not times: crossing fast costs the same as crossing slowly (the cost `deep` of g2 is a time and gets cheaper with speed). Height above the board does not matter, nothing is forbidden."""
import torch

from ee_geometry_rl import config as K

CUT, SPARE, FULL, MOST = .2, K.SPARE, .1, 4


def measure(plan, outline, s, part=512):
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
        saved, last = torch.zeros(len(i), device=p.device), torch.zeros(len(i), device=p.device)
        a, b = (torch.where(x, k + 1, 0).topk(min(MOST, T), 1).values - 1 for x in (into, end))      # latest first
        g = lambda x, j: x.gather(1, j.clamp_min(0))
        at = lambda j: o.nearest(torch.stack((g(q[..., 0], j), g(q[..., 1], j)), -1))['along']
        u, z = at(a), at(b)
        length = g(way, b) - g(way, a) + g(step, a)
        for h in range(a.shape[1]):
            is_ = (a[:, h] > 0) if h == 0 else a[:, h] >= 0                  # a start over the board is no way in
            is_ = is_ & (b[:, h] >= 0)
            x = o.shorter_way_round(u[:, h], w['along'][:, 0]) + need - length[:, h] if h == 0 else o.shorter_way_round(u[:, h], z[:, h]) - length[:, h]
            saved = saved + torch.where(is_, x.clamp_min(0), 0.)
            last = torch.where(is_ & (h == 0), length[:, h], last)
        x = lambda m: (step * deeper * (over & m)).sum(1)
        out.append(dict(need=need, way=(step * m).sum(1), last_way=last, saved=saved, before=x(before), behind=x(~before), stretches=into.sum(1)))
    return {n: torch.cat([o[n] for o in out]) for n in out[0]}


def cost(m, half=.3):
    """0 .. 1, saturating like the other costs: way saved before the grasp and needless way over the board after it, in one number [m]."""
    x = m['saved'] + m['behind']
    return x / (x + half)
