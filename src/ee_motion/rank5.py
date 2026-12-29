"""Is there a good motion among the candidates (oracle), and does an evaluator that knows only the plan choose it (top-1)? No simulation, no search; labels: judge5.py (PhysX, once per motion) and the whole-body search.

  python rank5.py rank       -> results/rank.json        python rank5.py latency   -> results/latency.json: one start, real times (nothing else may use the GPU)

good      true grasp AND whole-body motion found AND the TCP never below 0.2 m/s around the grasp, no turning back.   good_base: and the base never below 0.1 m/s
Chosen by: chance | the quick cost (F1 along the plan, jerk, time, speed) | cost of F1 alone | a small learned evaluator (features of the plan only; five parts of the starts, each judged by a net that has not seen its starts)
S1b, S3a: their motion exists only after it has been run (closed loop): their ranking is no online choice, it is given for comparison."""
import json
import math
import sys
import time

import torch
from torch import nn

import evaluate5 as E
from pose import HERE

DEV, D = 'cuda:0', math.pi / 180


def features(c, f1):
    """What is known before the motion is run: [N, F]."""
    from reach5 import along
    cost, f = along(c, f1)
    p, n, L = torch.nn.functional.pad(c['motion']['pref'], (0, 5 - c['motion']['pref'].shape[-1])), len(c['ticks']), c['motion']['pref'].shape[1]
    s, t5 = c['scene'], torch.arange(f.shape[1])[None] * 5
    tg = (c['t_grasp'] * 100).long() if 't_grasp' in c else None
    if tg is None:
        ir = c['motion']['ir']
        tg = torch.where(ir.any(1), ir.float().argmax(1), c['ticks'] - 1)
    lack = ((.1 - f) / .1).clamp_min(0).square()
    sec = [t5 < tg[:, None] - 30, (t5 >= tg[:, None] - 30) & (t5 <= tg[:, None] + 60), t5 > tg[:, None] + 60]
    x = [cost[:, None], *[(lack * m).sum(1, True) for m in sec], *[torch.where(m, f, 1.).amin(1, True) for m in sec], f.quantile(.1, 1, True), f.mean(1, True)]
    k = torch.arange(n)
    v = (p[:, 5:] - p[:, :-5]) / .05
    sp, live = v[..., :2].norm(dim=-1), torch.arange(L - 5)[None] < c['ticks'][:, None] - 5
    at = lambda q, d: q[k, (tg + d).clamp(0, L - 6)]
    x += [at(sp, d)[:, None] for d in (-100, -50, -25, 0, 25, 50, 100)] + [torch.where(live, sp, 0.).amax(1, True), (v[..., 3].abs() * live).amax(1, True), (v[..., 4].abs() * live).amax(1, True), c['ticks'][:, None] * .01]
    a = (v[:, 10:] - v[:, :-10])[..., :3].norm(dim=-1) / .1
    x += [(a * live[:, 10:]).amax(1, True), (a.square() * live[:, 10:]).mean(1, True)]
    co, si = torch.cos(s['tyaw']), torch.sin(s['tyaw'])
    loc = lambda q: torch.stack((co * (q[:, 0] - s['centre'][:, 0]) + si * (q[:, 1] - s['centre'][:, 1]), -si * (q[:, 0] - s['centre'][:, 0]) + co * (q[:, 1] - s['centre'][:, 1])), 1)
    for d in (-100, -50, 0, 50, 100, 150):                                  # places and headings in the frame of the table, turned to the nearest edge of the object
        q = p[k, (tg + d).clamp(0, L - 1)]
        l, o = loc(q), loc(s['obj'])
        y = q[:, 3] - s['tyaw']
        gap = s['half'] - o.abs()
        ax = gap.argmin(1)
        ang = torch.where(ax == 0, torch.where(o[:, 0] > 0, 0., math.pi), torch.where(o[:, 1] > 0, math.pi / 2, -math.pi / 2))
        r = l - o
        x += [(torch.cos(ang) * r[:, 0] + torch.sin(ang) * r[:, 1])[:, None], (-torch.sin(ang) * r[:, 0] + torch.cos(ang) * r[:, 1])[:, None], torch.cos(y - ang)[:, None], torch.sin(y - ang)[:, None], (q[:, 2] - s['top'])[:, None], q[:, 4:5]]
    x += [s['top'][:, None], s['half'], gap.amin(1, True), s['d'][:, None], s['h'][:, None]]
    return torch.cat([z.float() for z in x], 1), cost


def learned(X, Y, start, folds=5, seeds=3):
    """Out-of-fold probability of each label [N, labels]."""
    out = torch.zeros(len(X), Y.shape[1], device=DEV)
    X, Y = X.to(DEV), Y.float().to(DEV)
    for k in range(folds):
        te = (start.to(DEV) % folds) == k
        m, s = X[~te].mean(0), X[~te].std(0).clamp_min(1e-4)
        Z = ((X - m) / s).clamp(-4, 4)
        for q in range(seeds):
            torch.manual_seed(q)
            net = nn.Sequential(nn.Linear(X.shape[1], 64), nn.SiLU(), nn.Dropout(.3), nn.Linear(64, 64), nn.SiLU(), nn.Dropout(.3), nn.Linear(64, Y.shape[1])).to(DEV)
            opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=3e-2)
            tr = (~te).nonzero()[:, 0]
            for _ in range(1200):
                i = tr[torch.randint(len(tr), (256,), device=DEV)]
                loss = nn.functional.binary_cross_entropy_with_logits(net(Z[i] + .05 * torch.randn_like(Z[i])), Y[i])
                opt.zero_grad(), loss.backward(), opt.step()
            net.eval()
            with torch.no_grad():
                out[te] += torch.sigmoid(net(Z[te])) / seeds
    return out.cpu()


def rank():
    from evaluator import auc
    from reach5 import F1Pitch
    f1, out, pool = F1Pitch(), dict(rule=__doc__), {}
    for q in ('S1b', 'S3a', 'N1', 'N2', 'N1r'):
        if not ((HERE / f'cache/whole_{q}.pt').exists() and (HERE / f'cache/phys_{q}.pt').exists()):
            continue
        fig, c, W = E.figures(q)
        X, cost = features(c, f1)
        good, base = fig['whole_flows_0.2'], (fig['whole_flows_0.2'] > 0) & (fig['base_slowest'] >= .1)
        Y = torch.stack((good.reshape(-1), base.float().reshape(-1), fig['ee'].reshape(-1), fig['whole'].reshape(-1)), 1)
        pool[q] = dict(X=X, Y=Y, cost=cost, quick=c['quick']['score'] if 'quick' in c else None, K=good.shape[0], n=good.shape[1])
    new = [q for q in pool if q[0] == 'N']
    XX, YY, st = torch.cat([pool[q]['X'] for q in new]), torch.cat([pool[q]['Y'] for q in new]), torch.cat([torch.arange(len(pool[q]['X'])) % pool[q]['n'] for q in new])
    P_, a = learned(XX, YY, st), 0
    for q in new:
        pool[q]['net'] = P_[a:a + len(pool[q]['X'])]
        a += len(pool[q]['X'])
    for q, z in pool.items():
        K, n = z['K'], z['n']
        if 'net' not in z:
            z['net'] = learned(z['X'], z['Y'], torch.arange(len(z['X'])) % n)
        ci = lambda v: [round(float(v.mean()), 4), round(float(1.96 * v.std() / len(v) ** .5), 4)]
        r = dict(candidates=K, starts=n, online=q[0] == 'N')
        for j, lab in enumerate(('good', 'good_base')):
            G = z['Y'][:, j].view(K, n)
            by = dict(cost_of_F1=-z['cost'], learned=z['net'][:, j], learned_grasp_x_whole=z['net'][:, 2] * z['net'][:, 3])
            if z['quick'] is not None:
                by['quick_cost'] = -z['quick'].float()
            t = {k: G.gather(0, v.view(K, n).argmax(0)[None])[0] for k, v in by.items()}
            some = G.amax(0) > 0
            r[lab] = dict(oracle_any=ci(G.amax(0)), chance=ci(G.mean(0)), top1={k: ci(v) for k, v in t.items()}, top1_where_a_good_one_exists={k: round(float(v[some].mean()), 4) for k, v in t.items()}, top3={k: round(float(G.gather(0, v.view(K, n).topk(min(3, K), 0).indices).amax(0).mean()), 4) for k, v in by.items()},
                          auc={k: round(auc(v, z['Y'][:, j] > 0), 3) for k, v in by.items()}, learned_minus_quick=ci(t['learned'] - t['quick_cost']) if 'quick_cost' in t else None)
        out[q] = r
        print('RANK', q, json.dumps(r), flush=True)
    out['learned_evaluator'] = dict(motions=len(XX), features=XX.shape[1], note='pilot: 2 layers of 64, trained on N1, N2 (and N1r) of four fifths of the starts')
    json.dump(out, open(HERE / 'results/rank.json', 'w'), indent=1)


def latency(rounds=30):
    """One start at a time: random actions -> plans within the limits -> checks and quick cost -> best. The first calls (compilation of kernels) are left out."""
    import candidates as C
    import motion as M
    from reach5 import F1Pitch
    f1, s, out = F1Pitch(), C.starts(), dict(note='measured with ONE start, GPU otherwise free, synchronised; ms, median and 90 % of 30 starts. Not divided from batches', device=torch.cuda.get_device_name())
    for m in (8, 32, 64, 256):
        T = []
        for r in range(rounds + 5):
            i = torch.full((m,), r % len(s['top']), device=DEV)
            torch.cuda.synchronize()
            t0 = time.time()
            q = C.tile(s, i)
            a, best, sec = 0, [], [0., 0.]
            for kind, k in ((0, max(1, round(.2 * m))), (1, max(1, round(.4 * m))), (2, m - max(1, round(.2 * m)) - max(1, round(.4 * m)))):
                z = {n: v[a:a + k] if torch.is_tensor(v) and v.dim() and len(v) == m else v for n, v in q.items()}
                torch.cuda.synchronize()
                t1 = time.time()
                p = C.plan(z, kind, 2 * torch.rand(k, M.SIZE, device=DEV) - 1, True)
                torch.cuda.synchronize()
                t2 = time.time()
                g = C.look(p, z, kind, f1)
                best.append(torch.where(g['ok'], g['score'], 99.))
                torch.cuda.synchronize()
                sec[0], sec[1] = sec[0] + t2 - t1, sec[1] + time.time() - t2
                a += k
            int(torch.cat(best).argmin())
            T.append([time.time() - t0, *sec])
        X = 1000 * torch.tensor(T[5:])
        out[m] = {n: [round(float(X[:, j].quantile(x)), 1) for x in (.5, .9)] for j, n in enumerate(('total', 'plans', 'checks_and_cost'))}
        print('LATENCY', m, out[m], flush=True)
    json.dump(out, open(HERE / 'results/latency.json', 'w'), indent=1)


if __name__ == '__main__':
    dict(rank=rank, latency=latency)[sys.argv[1]]()
