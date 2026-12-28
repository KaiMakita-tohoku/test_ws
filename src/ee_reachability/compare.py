"""Steps 8 and 9: recorded motions of several policies, whole body. python compare.py NAME ... [n=256]   -> cache/paths_<name>.pt, results/paths.json

Per episode, in this order: (1) one continuous motion, slides free (C2) - (2) the same with the slides fixed (C0) - for episodes without (1): (3) half the speed, (4) tilt of the gripper up to 15 deg, (5) is every moment
reachable by itself (every 0.3 s, static, C2)?"""
import json
import sys
import time

import torch

import path as P_
import tables
from collision import PARTS
from model import HERE

DEV = 'cuda:0'


class Some(P_.Motions):
    def pick(self, i):
        m = object.__new__(Some)
        m.name, m.lanes, m.stats = self.name, self.lanes[i.cpu()], {k: v[i.cpu()] for k, v in self.stats.items()}
        L = int(self.live[i].sum(1).max())
        m.goal, m.live, m.kh = self.goal[i][:, :L], self.live[i][:, :L], self.kh[i]
        m.fine = self.fine[i][:, :(L - 1) * 5 + 1]
        m.tab = {k: v[i] for k, v in self.tab.items()}
        return m


def static(R, M, every=3):
    """Share of the moments (every 0.3 s, within 0.6 m of the table) that a standing robot reaches, C2, whatever the neighbours need; [N] and whether all."""
    N, K = M.live.shape
    k = torch.arange(0, K, every, device=DEV)
    g, on = M.goal[:, k], M.live[:, k].clone()
    t = M.tab
    d = g[..., :2] - t['centre'][:, None]
    c, s = torch.cos(t['tyaw'])[:, None], torch.sin(t['tyaw'])[:, None]
    l = torch.stack((c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]), -1).abs() - t['size'][:, None] / 2
    on &= l.clamp_min(0).norm(dim=-1) < .6
    i, j = on.nonzero(as_tuple=True)
    top = t['top'][i]
    # solve() takes poses at the height top + ABOVE; here the TCP height differs: the table keeps its height, the poses are asked at that of the TCP
    C = dict(p=g[i, j, :2], yaw=g[i, j, 3], centre=t['centre'][i], tyaw=t['tyaw'][i], size=t['size'][i], top=top, z=(g[i, j, 2] / .025).round() * .025)
    o = R.solve(C, 'C2', first=2500, climb=(3, 256))
    ok = o['score'] > .003
    n = torch.zeros(N, device=DEV).index_add_(0, i, torch.ones(len(i), device=DEV))
    good = torch.zeros(N, device=DEV).index_add_(0, i, ok.float())
    first = torch.zeros(N, dtype=torch.long, device=DEV) - 1
    for a in (~ok).nonzero()[:, 0].flip(0).tolist():
        first[i[a]] = k[j[a]]
    return good / n.clamp_min(1), good >= n, first


def main(names, n):
    f = HERE / 'results/paths.json'
    out = json.load(open(f)) if f.exists() else {}
    R = tables.Reach()
    for name in names:
        t0 = time.time()
        torch.manual_seed(0)
        lanes = sorted(set(range(n)) | ({833, 104, 993} if name == 'R3' else set()))
        M = Some(name, lanes)
        P = P_.Path(R)
        A = P_.solve(P, M, 'C2')
        B = P_.solve(P, M, 'C0')
        no = (~A['ok']).nonzero()[:, 0]
        S = M.pick(no)
        slow = P_.solve(P, S, 'C2', slower=2.)
        R15 = tables.Reach(tol=15.)
        wide = P_.solve(P_.Path(R15, 15.), S, 'C2')
        share, allof, first = static(R, S)
        res = dict(name=name, lanes=M.lanes, stats=M.stats, C2=A, C0=B, missing=no, slow=slow, tilt15=wide, static_share=share, static_all=allof, static_first_gap=first, hold=M.kh, live=M.live, goal=M.goal, table=M.tab)
        cpu = lambda v: {k: cpu(x) for k, x in v.items()} if isinstance(v, dict) else v.cpu() if torch.is_tensor(v) else v
        torch.save(cpu(res), HERE / f'cache/paths_{name}.pt')
        ee = M.stats['true_success'].to(DEV) > 0
        z = lambda v: round(float(v.float().mean()), 3)
        out[name] = dict(episodes=len(lanes), ee_success=z(ee), whole_body_C2=z(A['ok']), whole_body_C0=z(B['ok']), only_with_slides=z(A['ok'] & ~B['ok']), only_without_found=z(B['ok'] & ~A['ok']), of_missing=dict(n=len(no), half_speed=z(slow['ok']), tilt_15=z(wide['ok']), static_all=z(allof), static_share=z(share)), seconds=round(time.time() - t0))
        json.dump(out, open(f, 'w'), indent=1)
        print('COMPARE', name, json.dumps(out[name]), flush=True)


if __name__ == '__main__':
    n = [int(a[2:]) for a in sys.argv[1:] if a.startswith('n=')]
    main([a for a in sys.argv[1:] if '=' not in a], n[0] if n else 256)
