"""Stage 1: the evaluators (evaluator5.py) on 128 NEW starts (rules: knowledge/tasks/ee_learning_design.md, 9). Nothing here trains.

  python stage1.py starts      -> cache/starts_T.pt: new tables, objects and starts (PhysX only to draw them), results/stage1_starts.json: distance to every start of the data
  python stage1.py make        -> cand_T_N1.pt (8 of 4,096, as N1), cache/pool_T.pt: 256 random actions per start; cand_T_far.pt etc. come from `pick`
  python stage1.py pick        -> cand_T_E0.pt, cand_T_E1.pt, cand_T_E2.pt: ONE motion per start out of the 256 (only after `evaluator5.py fit`)
  python candidates.py phys T_N1 T_E0 T_E1 T_E2 ; python candidates.py solve T_N1 T_E0 T_E1 T_E2
  python stage1.py latency     -> results/stage1_latency.json: one start, real times of making, checking, judging, choosing
  python stage1.py report      -> results/stage1.json, figures/stage1.png"""
import json
import os
import sys
import time

import torch

import candidates as C
import evaluator5 as V
import motion as M
from pose import HERE

DEV, D = V.DEV, V.D
SEED, SIZES, ACTIONS, POOL = 240077, 47, 904, 256
KINDS = ((0, .2), (1, .4), (2, .4))


def starts(n=128):
    sys.path.insert(0, str(C.FAR))
    os.environ['EE_SIM_EVENTS'] = str(HERE / 'results/sim_events.jsonl')
    import far_d5 as D5
    import far_eighteen as E
    import far_eval as FE
    f = HERE / 'cache/starts_T.pt'
    assert not f.exists()
    env = E.env_of(D5.settings(n, 1, SIZES), FE.backend(D5.settings(n, 1, SIZES), tiles=1), 1, 'S1b', record=True)
    env.gen.manual_seed(SEED), torch.manual_seed(0)
    env.reset(torch.ones(n, dtype=torch.bool, device=DEV))
    s = {k: env.scene[k].clone().cpu() for k in ('centre', 'tyaw', 'half', 'top', 'thick', 'obj', 'region', 'edge_n', 'd', 'h', 'm', 'v_max')} | {q: x.clone().cpu() for q, x in zip(('p0', 'v0', 'a0'), env.ref)}
    torch.save(s, f)
    d = torch.load(HERE / 'data/motions_v2.pt', weights_only=False)
    near = {k: torch.cdist(s[k].float().view(n, -1), d[k].view(len(d['n']), -1)) for k in ('obj', 'half', 'region', 'centre')}
    first = torch.cdist(s['p0'][:, :3].float(), d['p'][:, 0, :3])
    same = (near['obj'] < .001) & (near['half'] < .001)
    o = dict(seed=SEED, sizes=SIZES, starts=n, starts_in_the_data=int(d['group'].unique().numel()), pairs_with_the_same_object_place_and_table=int(same.sum()), closest={k: round(float(v.min()), 5) for k, v in near.items()}, closest_first_pose=round(float(first.min()), 4),
             smallest_sum_of_all_differences=round(float((near['obj'] + near['half'] + near['region'] + near['centre'] + first).min()), 4), ranges={k: [round(float(s[k].min()), 3), round(float(s[k].max()), 3)] for k in ('top', 'half', 'd', 'h', 'v_max')})
    json.dump(o, open(HERE / 'results/stage1_starts.json', 'w'), indent=1)
    print('STARTS', json.dumps(o), flush=True)
    FE.leave()


def make():
    from reach5 import F1Pitch
    f1, s = F1Pitch(), C.starts('starts_T')
    n = len(s['top'])
    R, X, sec = C.raw(False, s, f1, ACTIONS)
    pick, some = -torch.ones(n, 8, dtype=torch.long), torch.zeros(n, dtype=torch.bool)
    for k in range(n):
        j = (R['ok'] & (R['start'] == k)).nonzero()[:, 0]
        got = j[C.differ(R['score'][j], R['heading'][j], R['kind'][j], 8)].tolist()
        pick[k, :len(got)] = torch.tensor(got, dtype=torch.long)
        pick[k] = torch.where(pick[k] < 0, pick[k, 0] if got else (R['start'] == k).nonzero()[0, 0], pick[k])
        some[k] = len(got) > 0                                              # none passes the checks: no motion is offered, counts as a failure of every method (report)
    C.keep('T_N1', pick.T.reshape(-1), R, X, s, False, dict(summary=sec, some=some))
    per = len(X) // n
    order = torch.stack([(R['start'] == k).nonzero()[:, 0][torch.randperm(per, generator=torch.Generator().manual_seed(700 + k))][:POOL] for k in range(n)])
    torch.save(dict(order=order, R={k: v[order.reshape(-1)] for k, v in R.items()}, X=X[order.reshape(-1)]), HERE / 'cache/pool_T.pt')
    print('MADE', json.dumps(sec), 'starts without a motion', (~some).nonzero()[:, 0].tolist(), 'pool: pass the checks', round(float(R['ok'][order].float().mean()), 3), flush=True)


def paths(q, kind, x):
    """Plans of one kind of via states -> Motion, poses every 0.05 s and their number (as evaluator5.rows), time."""
    m = C.plan(q, kind, x, False)
    te = C.over(m, q, m.t[:, kind + 2]).clamp_max(17.)
    n = ((te * 100).round().long() // 5).clamp(2, V.S)
    return m, n, te


def inputs(m, n, q, f1):
    t = V.DT * torch.arange(1, V.S + 1, device=DEV)[None].expand(len(n), V.S)
    return V.describe(m.sample(t)[0], n, {k: q[k] for k in V.SCENE}, f1)


def judge_pool(nets, s, f1):
    """All plans of the pool -> rank of each evaluator (failed checks: -1)."""
    z = torch.load(HERE / 'cache/pool_T.pt', weights_only=False)
    N = len(z['X'])
    out = {k: torch.full((N,), -1.) for k in nets}
    prob = {k: {} for k in nets}
    for kind, _ in KINDS:
        i = (z['R']['kind'] == kind).nonzero()[:, 0]
        for b in i.split(2048):
            q = C.tile(s, z['R']['start'][b].to(DEV))
            m, n, _ = paths(q, kind, z['X'][b].to(DEV))
            a = inputs(m, n, q, f1)
            for k, e in nets.items():
                r = e(*a)
                out[k][b] = r['rank'][e.choice[1]].cpu()
                for h in ('good', 'success', 'whole', 'spread'):
                    prob[k].setdefault(h, torch.zeros(N))[b] = r[h].cpu()
    for k in nets:
        out[k][~z['R']['ok']] = -1.
    return z, out, prob


def pick():
    from reach5 import F1Pitch
    f1, s = F1Pitch(), C.starts('starts_T')
    n, nets = len(s['top']), {k: V.Evaluator(k) for k in V.NETS}
    z, out, prob = judge_pool(nets, s, f1)
    out['E0'] = torch.where(z['R']['ok'], -z['R']['score'].float(), -999.)
    for k, v in out.items():
        a = torch.arange(n) * POOL + v.view(n, POOL).argmax(1)
        C.keep(f'T_{k}', a, z['R'], z['X'], s, False, dict(some=z['R']['ok'][a], said={h: p[a] for h, p in prob[k].items()} if k in prob else {}))
        out[k] = a
        print('PICK', k, 'start with none that passes', int((~z['R']['ok'][a]).sum()), {h: round(float(p[a].mean()), 3) for h, p in prob.get(k, {}).items()}, flush=True)
    print('same motion E1 = E2', int((out['E1'] == out['E2']).sum()), 'E0 = E2', int((out['E0'] == out['E2']).sum()), 'of', n)


def latency(rounds=40):
    from reach5 import F1Pitch
    f1, s = F1Pitch(), C.starts('starts_T')
    nets = {k: V.Evaluator(k) for k in V.NETS}
    out = dict(note='ONE start at a time, GPU otherwise free, synchronised; ms, median and 90 % of 40 starts after 5 to warm up. total = random actions, plans, checks and quick cost, inputs, net (mean of 5), choice', device=torch.cuda.get_device_name())
    sync = lambda: (torch.cuda.synchronize(), time.time())[1]
    for m in (8, 32, 64, 256):
        for name in ('E0', *V.NETS):
            T = []
            for r in range(rounds + 5):
                i = torch.full((m,), r % len(s['top']), device=DEV)
                q_, a, best, sec = C.tile(s, i), 0, [], [0.] * 4
                t0 = sync()
                for kind, k in zip((0, 1, 2), (max(1, round(.2 * m)), max(1, round(.4 * m)), m - max(1, round(.2 * m)) - max(1, round(.4 * m)))):
                    q = {n: v[a:a + k] if torch.is_tensor(v) and v.dim() and len(v) == m else v for n, v in q_.items()}
                    a, t1 = a + k, sync()
                    x = 2 * torch.rand(k, M.SIZE, device=DEV) - 1
                    p, n, _ = paths(q, kind, x)
                    t2 = sync()
                    g = C.look(p, q, kind, f1)
                    t3 = sync()
                    sec[0], sec[1] = sec[0] + t2 - t1, sec[1] + t3 - t2
                    if name == 'E0':
                        best.append(torch.where(g['ok'], -g['score'], -999.))
                    else:
                        z = inputs(p, n, q, f1)
                        t4 = sync()
                        e = nets[name](*z)
                        best.append(torch.where(g['ok'], e['rank'][nets[name].choice[1]], -1.))
                        t5 = sync()
                        sec[2], sec[3] = sec[2] + t4 - t3, sec[3] + t5 - t4
                int(torch.cat(best).argmax())
                T.append([time.time() - t0, *sec])
            X = 1000 * torch.tensor(T[5:])
            out[f'{name} {m}'] = {n: [round(float(X[:, j].quantile(x)), 1) for x in (.5, .9)] for j, n in enumerate(('total', 'plans', 'checks_and_quick_cost', 'inputs', 'net'))}
            print('LATENCY', name, m, out[f'{name} {m}'], flush=True)
    json.dump(out, open(HERE / 'results/stage1_latency.json', 'w'), indent=1)


if __name__ == '__main__':
    {k: globals()[k] for k in ('starts', 'make', 'pick', 'latency', 'report') if k in globals()}[sys.argv[1]]()
