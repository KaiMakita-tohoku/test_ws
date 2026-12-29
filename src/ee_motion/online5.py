"""One decision online: random actions -> plans -> checks, quick cost, inputs of the evaluator, net -> best. The same numbers as candidates.look and evaluator5.describe, but the plans are sampled once, F1 is asked once and the three kinds of plans
(0, 1, 2 via states) go through the checks together. Transitions of chain5.py optionally, only for the best `few`.

  python online5.py same      -> are checks, cost and inputs those of the old way? (assert)          python online5.py latency   -> results/online_latency.json (one start, GPU otherwise free)"""
import json
import math
import sys
import time

import torch

import candidates as C
import evaluator5 as V
import motion as M
import pose as P
from pose import HERE

DEV, D = V.DEV, V.D
SHARE = ((0, .2), (1, .4), (2, .4))
parts = lambda m: (a := max(1, round(.2 * m)), b := max(1, round(.4 * m)), m - a - b)


class Pass:
    """describe asks F1 through this: the answer of the checks is handed on."""

    def __init__(self, f):
        self.f = f

    def __call__(self, *_, **__):
        return self.f.reshape(-1)


def sample(q, x):
    """Plans of all kinds -> poses, speeds [m, S, 5] every 0.05 s, numbers of a plan. q: scene of m rows, x [m, SIZE]."""
    m, a, out, L = len(x), 0, [], V.S
    row = lambda i: {k: v[i] if torch.is_tensor(v) and v.dim() and len(v) == m else v for k, v in q.items()}
    for (kind, _), k in zip(SHARE, parts(m)):
        i = slice(a, a + k)
        a += k
        z = row(i)
        p = C.plan(z, kind, x[i], False)
        tg = p.t[:, kind + 2]
        out.append((p, C.over(p, z, tg), tg, p.P[:, kind + 2, 2]))
    te = torch.cat([o[1] for o in out])
    S = min(int(math.ceil(float(te.clamp_max(17.).max()) / V.DT)), L)
    pv = [o[0].sample(V.DT * torch.arange(1, S + 1, device=DEV)[None].expand(len(o[1]), S))[:2] for o in out]
    J = [torch.cat(j) for j in zip(*[o[0].jerk2() for o in out])]
    return torch.cat([a[0] for a in pv]), torch.cat([a[1] for a in pv]), te, torch.cat([o[2] for o in out]), torch.cat([o[3] for o in out]), torch.cat([o[0].ok for o in out]), J


def judge(q, p, v, te, tg, zg, fine, J, f1):
    """candidates._look on the common samples. -> ok, score, F1 of every pose, number of poses."""
    import gripper as G
    from map_provider import OracleMap
    n, S = p.shape[:2]
    t = V.DT * torch.arange(1, S + 1, device=DEV)[None]
    on = t <= te[:, None]
    f = p.reshape(-1, 5)
    r = lambda x: x.repeat_interleave(S, 0)
    mp = OracleMap(q['centre'], q['tyaw'], q['half'], q['top'] + .003, q['thick'] + .003)
    # the points of the gripper matter only where it can touch the board or the object: within 0.35 m of them
    c, sn = torch.cos(q['tyaw'])[:, None], torch.sin(q['tyaw'])[:, None]
    e = p[..., :2] - q['centre'][:, None]
    l = torch.stack((c * e[..., 0] + sn * e[..., 1], -sn * e[..., 0] + c * e[..., 1]), -1)
    close = ((l.abs() - q['half'][:, None]).clamp_min(0).norm(dim=-1) < .35) & on
    board, inside = torch.zeros(n, dtype=torch.bool, device=DEV), torch.zeros(n, dtype=torch.bool, device=DEV)
    i, k = close.nonzero().T
    W = P.gripper_points(q['X'], p[i, k], torch.full((len(i), 2), G.TRAVEL, device=DEV))
    one = OracleMap(q['centre'][i], q['tyaw'][i], q['half'][i], q['top'][i] + .003, q['thick'][i] + .003)
    b = one.hits(W).view(len(i), -1).any(-1)
    d = W - q['obj'][i, None]
    o = ((d[..., :2].norm(dim=-1) < q['d'][i, None] / 2 + .001) & (d[..., 2].abs() < q['h'][i, None] / 2)).any(-1) & (t[0, k] < tg[i] - .02)
    board.index_put_((i,), b, accumulate=True), inside.index_put_((i,), o, accumulate=True)
    drag = ((t > tg[:, None]) & on & (p[..., 2] < zg[:, None] - .003)).any(1)
    top = ((p[..., 2] - q['top'][:, None] > .75) & on).any(1)
    F = f1(l.view(-1, 2), f[:, 3] - r(q['tyaw']), f[:, 2], r(2 * q['half']), r(q['top']), f[:, 4]).view(n, S)
    lack = ((.1 - F) / .1).clamp_min(0).square() * on
    near = (t > tg[:, None] - .5) & (t < tg[:, None] + .85)
    slow = torch.where(near, v[..., :2].norm(dim=-1), 9.).amin(1)
    ok = fine & ~board & ~inside & ~drag & ~top & (te < 16)
    score = 10 * lack.sum(1) * V.DT + .025 * J[0] + J[1] / (720 * D) ** 2 + J[2] / (720 * D) ** 2 + .1 * te - 8 * (slow / .5).clamp(0, 1)
    return ok, score, F


def inputs(q, p, te, F):
    """evaluator5.describe with the F1 already known. Poses behind the end count as the last one, as there."""
    n = ((te.clamp_max(17.) * 100).round().long() // 5).clamp(2, p.shape[1])
    x, a, on, g = V.describe(p, n, {k: q[k] for k in V.SCENE}, Pass(F))
    return x, a, on, g, n


def decide(q, x, f1, net=None, chain=None, few=32, clock=None):
    tick = clock or (lambda name: None)
    p, v, te, tg, zg, fine, J = sample(q, x)
    tick('plans')
    ok, score, F = judge(q, p, v, te, tg, zg, fine, J, f1)
    tick('checks')
    if net is None:
        return torch.where(ok, -score, -999.).argmax()
    a = inputs(q, p, te, F)
    tick('inputs')
    r = torch.where(ok, net(*a[:4])['rank']['joint'], -1.)
    tick('net')
    if chain is not None:                                                   # time only: the transitions for the best few
        i = r.topk(min(few, len(r))).indices
        chain(p[i], a[4][i], a[3][i], {k: q[k][i] for k in ('centre', 'tyaw', 'half', 'top')})
        tick('transitions')
    return r.argmax()


def same(m=256, starts=12):
    from reach5 import F1Pitch
    f1, s, w = F1Pitch(), C.starts('starts_T'), dict(ok=0, score=0., x=0., q=0., net=0.)
    net = V.Evaluator('E1')
    for k in range(starts):
        q, x = C.tile(s, torch.full((m,), k, device=DEV)), 2 * torch.rand(m, M.SIZE, device=DEV, generator=torch.Generator(device=DEV).manual_seed(k)) - 1
        p, v, te, tg, zg, fine, J = sample(q, x)
        ok, score, F = judge(q, p, v, te, tg, zg, fine, J, f1)
        a = inputs(q, p, te, F)
        e = net(*a[:4])['rank']['joint']
        b = 0
        for (kind, _), n in zip(SHARE, parts(m)):
            i = slice(b, b + n)
            b += n
            z = {h: u[i] if torch.is_tensor(u) and u.dim() and len(u) == m else u for h, u in q.items()}
            from stage1 import inputs as old_inputs, paths
            mo, cnt, _ = paths(z, kind, x[i])
            g = C.look(mo, z, kind, f1)
            o = old_inputs(mo, cnt, z, f1)
            j = g['ok']
            w['ok'] += int((g['ok'] != ok[i]).sum())
            if not j.any():
                continue
            w['score'] = max(w['score'], float((g['score'] - score[i])[j].abs().max())) if j.any() else w['score']
            w['x'], w['q'] = max(w['x'], float((o[0] - a[0][i])[j].abs().max())), max(w['q'], float((o[1][..., :a[1].shape[-1]] - a[1][i])[j].abs().max()))
            w['net'] = max(w['net'], float((net(*o)['rank']['joint'] - e[i])[j].abs().max()))
    print('SAME largest differences', w, 'of', m * starts, 'plans')
    return w


def latency(rounds=60):
    from chain5 import Chain
    from improve5 import CHAIN
    from reach5 import F1Pitch
    f1, s, ch = F1Pitch(), C.starts('starts_T'), Chain(**CHAIN)
    nets = dict(E0=None, E1=V.Evaluator('E1'), E2=V.Evaluator('E2'))
    out = dict(note='ONE start at a time, GPU otherwise free; ms, median and 90 % of 60 decisions after 8 to warm up. total without clocks in between; parts from a second run with synchronisation. transitions: for the best 32 only', device=torch.cuda.get_device_name())
    for m in (8, 32, 64, 256):
        for name, tr in (('E0', 0), ('E1', 0), ('E2', 0), ('E1', 1)):
            T, H = [], {}
            for r in range(rounds + 8):
                q = C.tile(s, torch.full((m,), r % len(s['top']), device=DEV))
                torch.cuda.synchronize()
                t0 = time.time()
                int(decide(q, 2 * torch.rand(m, M.SIZE, device=DEV) - 1, f1, nets[name], ch if tr else None))
                T.append(1000 * (time.time() - t0))
                last = [time.time()]

                def clock(n):
                    torch.cuda.synchronize()
                    H.setdefault(n, []).append(1000 * (time.time() - last[0]))
                    last[0] = time.time()
                if r >= 8:
                    decide(q, 2 * torch.rand(m, M.SIZE, device=DEV) - 1, f1, nets[name], ch if tr else None, clock=clock)
            f = lambda v: [round(float(torch.tensor(v).quantile(x)), 1) for x in (.5, .9)]
            k = name + (' + transitions' if tr else '') + f' {m}'
            out[k] = dict(total=f(T[8:]), **{n: f(v) for n, v in H.items()})
            print('ONLINE', k, out[k], flush=True)
    json.dump(out, open(HERE / 'results/online_latency.json', 'w'), indent=1)


if __name__ == '__main__':
    dict(same=same, latency=latency)[sys.argv[1]]()
