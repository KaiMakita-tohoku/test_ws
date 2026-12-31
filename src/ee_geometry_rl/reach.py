"""How well can a robot that drives on along the edge without stopping carry out a motion of the hand? A look-up and running maxima, no network, no solver (rules: knowledge/tasks/ee_forward.md, 1.4). NOT part of any reward: it failed its check (AUC 0.73, rule 0.75, and not better than rear + depth; results/labels.json of ee_whole_body).

  table: ee_whole_body/cache/running_table.pt (running.py). Every number is a smooth 0 .. 1 with 0.5 at the limit of what was found, except pose (0: nothing found):
  pose   share of the drawn poses that are feasible, against the usual share
  vel    speeds of the joints for the speed of the hand relative to the base
  run    the base has to go on by 0.1 .. 3 m/s along the edge and to be, at every moment, where the arm reaches the hand: s_hand(t) - l_to <= s_base(t) <= s_hand(t) - l_from.  With L' = L - v_min t and U' = U - v_min t such a base exists exactly if max(L' so far) <= U' at every moment
         (likewise with the largest speed); the room of that inequality in metres is what counts
One edge, one direction of travel and one distance of the base for the whole motion: the best of them, never changed on the way."""
import math

import torch

from . import HERE

DEV, D = 'cuda:0', math.pi / 180
TABLE = HERE.parent / 'ee_whole_body/cache/running_table.pt'
SLOW, FAST, STEP = .1, 3., .05                                               # m/s of the base; s between the moments looked at
ROOM, NEAR_EDGE, OUTSIDE = .2, .35, .30                                      # m of room that count as plenty; an edge counts up to this depth of the object; hand looked at up to this far outside of the edge
wrap = lambda a: torch.remainder(a + math.pi, 2 * math.pi) - math.pi


def running_room(L, U, on, dt=STEP, slow=SLOW, fast=FAST):
    """L, U [.., T]: where the base may be; on: moments that count. -> room [.., T] in m, < 0: no way of driving on keeps to all moments."""
    t = torch.arange(L.shape[-1], device=L.device) * dt
    big = torch.tensor(1e3, device=L.device)
    lo = lambda v: torch.where(on, L - v * t, -big)
    hi = lambda v: torch.where(on, U - v * t, big)
    a = hi(slow) - lo(slow).cummax(-1).values                                # not slower than `slow`: pushed forward by the past
    b = -(-hi(slow)).flip(-1).cummax(-1).values.flip(-1) - lo(slow)          # .. and by it held back for the future
    c = hi(fast).neg().cummax(-1).values.neg() - lo(fast)                    # not faster than `fast`
    return torch.where(on, torch.minimum(torch.minimum(a, b), c), big)


class Reach:
    def __init__(self, file=TABLE):
        z = torch.load(file, map_location=DEV, weights_only=False)
        self.pitch, self.top, self.above, self.depth, self.away = (torch.tensor(z[k], device=DEV, dtype=torch.float32) for k in ('pitch', 'top', 'above', 'depth', 'away'))
        self.shape = z['cells'].shape[:-1]                                   # pitch, top, above, depth, yaw, side, away
        self.cells = z['cells'].reshape(-1, z['cells'].shape[-1])            # has a stretch, pose, l_from, l_to, five prices of speed

    def look(self, th, top, z, d, yaw):
        """All [M] (rad, m) -> [M, 2 sides, away, columns]: linear in pitch, height, depth, yaw; nearest height of the board. Weighted over the corners that have a stretch; first column: weight of these."""
        def two(x, g):
            i = (torch.searchsorted(g, x.contiguous()) - 1).clamp(0, len(g) - 2)
            u = ((x - g[i]) / (g[i + 1] - g[i])).clamp(0, 1)
            return (i, 1 - u), (i + 1, u)
        y = torch.remainder(yaw / D + 180, 360) / 15
        j = y.floor().long()
        Y = (j % 24, 1 - (y - j)), ((j + 1) % 24, y - j)
        tp = (top[:, None] - self.top).abs().argmin(1)
        n, tot = self.shape, 0.
        for a, u in two(th / D, self.pitch):
            for b, v in two(z, self.above):
                for c, w in two(d, self.depth):
                    for e, x in Y:
                        k = (((a * n[1] + tp) * n[2] + b) * n[3] + c) * n[4] + e
                        q = self.cells.view(-1, n[5], n[6], self.cells.shape[-1])[k]
                        f = (u * v * w * x)[:, None, None, None]
                        tot = tot + f * torch.cat((q[..., :2], q[..., 2:] * q[..., :1]), -1)
        return torch.cat((tot[..., :2], tot[..., 2:] / tot[..., :1].clamp_min(1e-6)), -1)

    def __call__(self, plan, s, window=None):
        """plan: R (p, v at 0.01 s), ticks, tg (s); s: scene. window: (from, to) seconds around the grasp, None: as long as the hand is near the edge. -> dict of [N]: cost and worst value of M1 (pose), M2 (+ vel), M3 (+ run), what was chosen"""
        k = int(round(STEP / .01))
        p, v = plan['R'][0][:, ::k], plan['R'][1][:, ::k]
        N, T = p.shape[:2]
        t = torch.arange(T, device=DEV)[None] * STEP
        c, n = torch.cos(s['tyaw']), torch.sin(s['tyaw'])
        loc = lambda x: torch.stack((c[:, None] * x[..., 0] + n[:, None] * x[..., 1], -n[:, None] * x[..., 0] + c[:, None] * x[..., 1]), -1)
        l, o = loc(p[..., :2] - s['centre'][:, None]), loc((s['obj'][:, None, :2] - s['centre'][:, None]))[:, 0]
        w = loc(v[..., :2])
        live = t < plan['ticks'][:, None] * .01
        g = (plan['tg'] / STEP).round().long().clamp(0, T - 1)
        room = s['half'] - o.abs()
        first = (room[:, 1] < room[:, 0]).long()
        out = None
        for nb in (0, 1):                                                    # nearest edge, its neighbour
            ax = first if nb == 0 else 1 - first
            use = torch.ones(N, dtype=torch.bool, device=DEV) if nb == 0 else room.gather(1, ax[:, None])[:, 0] <= NEAR_EDGE
            q = torch.where(o.gather(1, ax[:, None])[:, 0] >= 0, 1., -1.)        # which of the two parallel edges
            i = ax[:, None, None].expand(N, T, 1)
            half = s['half'].gather(1, ax[:, None])
            depth = half - q[:, None] * l.gather(2, i)[..., 0]                # > 0: over the board
            v_in = -q[:, None] * w.gather(2, i)[..., 0]
            # inward normal, and the edge direction 90 deg to its left: the frame of running.py
            phi = torch.where(ax == 0, 0., math.pi / 2) + torch.where(q > 0, math.pi, 0.)
            e = torch.stack((-torch.sin(phi), torch.cos(phi)), -1)
            along, v_al = (l * e[:, None]).sum(-1), (w * e[:, None]).sum(-1)
            yaw = wrap(p[..., 3] - s['tyaw'][:, None] - phi[:, None])
            if window is None:                                               # connected stretch around the grasp
                near = (depth >= -OUTSIDE) & live
                bad = torch.where(near, 0, 1)
                f = lambda z: z.cumsum(1)
                before, after = f(bad) == f(bad).gather(1, g[:, None]), True
                on = near & before & after
            else:
                on = live & (t >= plan['tg'][:, None] + window[0]) & (t <= plan['tg'][:, None] + window[1])
            r, m = on.nonzero(as_tuple=True)
            C = torch.zeros(N, T, 2, len(self.away), self.cells.shape[-1], device=DEV)
            C[r, m] = self.look(p[r, m, 4], s['top'][r], p[r, m, 2] - s['top'][r], depth[r, m], yaw[r, m])
            C = C.permute(0, 2, 3, 1, 4)                                     # [N, side, away, T, column]
            on_, sg = on[:, None, None].expand(-1, 2, len(self.away), -1), torch.tensor([1., -1.], device=DEV)[None, :, None, None]
            S, V = sg * along[:, None, None], sg * v_al[:, None, None]
            has = C[..., 0].clamp(0, 1)
            sure = has >= .5
            pose = C[..., 1].clamp(0, 1)
            room_ = running_room(S - C[..., 3], S - C[..., 2], on_ & sure)
            run = torch.where(sure, (.5 + .5 * room_ / ROOM).clamp(0, 1), 0.)
            # base in the middle of its stretch, but always going on
            mid = torch.where(on_ & sure, S - (C[..., 2] + C[..., 3]) / 2 - SLOW * t[:, None, None], torch.tensor(-1e3, device=DEV)).cummax(-1).values
            ok2 = torch.nn.functional.pad((on_ & sure)[..., 1:] & (on_ & sure)[..., :-1], (1, 0))
            vb = torch.where(ok2, torch.nn.functional.pad((mid[..., 1:] - mid[..., :-1]) / STEP, (1, 0)) + SLOW, V).clamp(SLOW, FAST)
            vb = torch.nn.functional.avg_pool1d(vb.flatten(0, 2)[:, None], 5, 1, 2, count_include_pad=False).view(vb.shape)
            u = torch.stack((V - vb, *(z[:, None, None].expand_as(vb) for z in (v_in, v[..., 2], v[..., 3], v[..., 4]))), -1).abs()
            share = (u * C[..., 4:9]).sum(-1)
            vel = torch.where(sure, (1.5 - share).clamp(0, 1), 0.)
            M = dict(M1=pose, M2=torch.minimum(pose, vel), M3=torch.minimum(torch.minimum(pose, vel), run), run=run, vel=vel)
            n_on = on_.float().sum(-1).clamp_min(1)
            Z = {k: (torch.where(on_, 1 - f ** 2, 0.).sum(-1) / n_on, torch.where(on_, f, 1.).amin(-1)) for k, f in M.items()}
            Z = {k: tuple(torch.where(use[:, None, None], y, b) for y, b in zip(z, (torch.tensor(9., device=DEV), torch.tensor(-1., device=DEV)))) for k, z in Z.items()}
            Z['share'] = (on.float().sum(1) / live.float().sum(1).clamp_min(1), None)
            out = [Z] if out is None else out + [Z]
        r = {}
        for k in ('M1', 'M2', 'M3', 'run', 'vel'):
            cost = torch.stack([z[k][0] for z in out], 1).flatten(1)         # [N, 2 edges x 2 sides x away]
            low = torch.stack([z[k][1] for z in out], 1).flatten(1)
            r[k], j = cost.min(1)
            r[k + '_worst'] = low.amax(1)
            if k == 'M3':
                r |= dict(edge=j // (2 * len(self.away)), side=j // len(self.away) % 2, away=self.away[j % len(self.away)])
        r['looked_at'] = torch.where(r['edge'] == 0, out[0]['share'][0], out[1]['share'][0])
        return r
