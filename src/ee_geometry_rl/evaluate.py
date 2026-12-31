"""python -m ee_geometry_rl.evaluate stored    -> results/stored.json: do the simple costs fit what the whole-body search of the last line found? (stored motions, 128 development starts; no search, no simulator)
python -m ee_geometry_rl.evaluate times     -> results/times.json: one start -> one motion, real time; a batch of 4,096 (GPU otherwise free)
python -m ee_geometry_rl.evaluate cands RUN U, judge RUN U -> cand_G_<RUN>_<U>.pt; results/<RUN>/eval_<U>.json (between them candidates.py phys / solve)
python -m ee_geometry_rl.evaluate normals, ranks -> normals.json, ranks.json
python -m ee_geometry_rl.evaluate parallel N, leaving -> parallel.json, leaving.json
python -m ee_geometry_rl.evaluate figure    -> results/figures/{stored,check}.png"""
import json
import math
import sys
import time

import torch

from . import config as K
from . import geometry as G
from . import trajectory as T

import main5 as M5
import train5 as T5

DEV, D, SIDES = K.DEV, math.pi / 180, M5.SIDES
PARTS = dict(upper_arm=('upper_arm', 'shoulder'), elbow=('elbow',), forearm=('forearm', 'wrist'), base=('base', 'lidar', 'slides'), gripper=('gripper', 'camera'))
r4 = lambda v: round(float(v), 4)


def collect():
    """The 6,717 motions of reward5 / retreat5 (each once), their costs, what the search found and what touched."""
    X = torch.load(K.OLD_CACHE / 'signal_truth.pt', map_location='cpu', weights_only=False)
    key = lambda s, k, x: (int(s), int(k), x.numpy().round(4).tobytes())
    want, out = {(X['set'][i], *key(X['start'][i], X['kind'][i], X['action'][i])): i for i in range(len(X['start']))}, None
    for q in sorted(set(X['set'])):
        c, w = (torch.load(K.OLD_CACHE / f'{f}_{q}.pt', map_location='cpu', weights_only=False) for f in ('cand', 'whole'))
        kind, m = c['kind'] if 'kind' in c else c['quick']['kind'], w['measures']
        rows = [(n, want.pop((q, *key(n % 128, kind[n], c['action'][n])), None)) for n in range(len(kind))]
        i, at = (torch.tensor(v) for v in zip(*[r for r in rows if r[1] is not None]))
        s = {k: v[i].to(DEV).float() for k, v in c['scene'].items()}
        P = dict(R=[c['motion'][k][i].to(DEV) for k in ('pref', 'vref')], ticks=c['ticks'][i].to(DEV), tg=c['t_grasp'][i].to(DEV))
        o = G.costs(P, s) | {f'rear near {n}': G.costs(P, s, near=n)['rear'] for n in (.3, .8)} | {f'deep spare {d}': G.costs(P, s, spare=d)['deep'] for d in (0., .10)}
        o = {k: v.cpu() for k, v in o.items()} | {f'contact_{k}': torch.stack([m[f'contact_{p}'][i] for p in v]).amax(0) > 0 for k, v in PARTS.items()} | dict(row=i, clearance=m['clearance'][i])
        out = out or {k: torch.zeros(len(X['start']), dtype=v.dtype) for k, v in o.items()}
        for k, v in o.items():
            out[k][at] = v
    assert not want
    return X, out


def less(cost, good, group, m):
    """Pairs of the same start and kind, one good, one not: how often does the good one cost less (equal: half)? 95 %: starts drawn again."""
    cost, good, group = cost[m].to(DEV).double(), good[m].to(DEV), group[m].to(DEV)
    P = (group[:, None] == group[None]) & good[:, None] & ~good[None]
    a = (cost[:, None] < cost[None]).double() + .5 * (cost[:, None] == cost[None]).double()
    x = torch.zeros(128, 2, dtype=torch.double, device=DEV)
    x[:, 0].index_add_(0, group // 3, (a * P).sum(1)), x[:, 1].index_add_(0, group // 3, P.double().sum(1))
    f = x[torch.randint(128, (4000, 128), device=DEV, generator=torch.Generator(device=DEV).manual_seed(0))].sum(1)
    q = (f[:, 0] / f[:, 1]).nanquantile(torch.tensor([.025, .975], device=DEV, dtype=torch.double))
    v = float(x[:, 0].sum() / x[:, 1].sum())
    return dict(good_costs_less=round(100 * v, 1), interval=[round(100 * float(y), 1) for y in q], pairs=int(x[:, 1].sum()), says='supports' if q[0] > .5 else 'against' if q[1] < .5 else 'cannot tell')


def stored():
    K.RESULTS.mkdir(exist_ok=True), K.CACHE.mkdir(exist_ok=True)
    X, C = collect()
    torch.save(dict(C, set=X['set'], start=X['start'], kind=X['kind'], side=X['side'], whole=X['whole'], good=X['good'], got=X['got'], stage=X['stage']), K.CACHE / 'stored.pt')
    g, W, sat = X['start'] * 3 + X['kind'], K.W, lambda x, k: K.W[k] * x / (x + K.W[k + '_half'])
    C |= {'all three as in the reward': sum(sat(C[k], k) for k in ('rear', 'deep', 'back')), 'rear + deep as in the reward': sat(C['rear'], 'rear') + sat(C['deep'], 'deep')}
    C |= {'three, back only before the leaving': C['rear + deep as in the reward'] + sat(C['back_approach'] + C['back_grasp'], 'back')}
    names = ['rear', 'rear near 0.3', 'rear near 0.8', 'rear_approach', 'rear_grasp', 'rear_leaving', 'deep', 'deep spare 0.0', 'deep spare 0.1', 'deep_approach', 'deep_leaving', 'back', 'back_approach', 'back_grasp', 'back_leaving', 'rear + deep as in the reward', 'all three as in the reward', 'three, back only before the leaving']
    masks = dict(all=X['side'] >= 0, **{q: X['side'] == i for i, q in enumerate(SIDES)}, untrained=X['stage'] == 0)
    out = dict(note='pairs of the same start and kind. whole: found by the search of the last line, "not found" is not "impossible"', motions=len(g), near=K.NEAR, spare=K.SPARE, whole={a: {k: less(C[k], X['whole'], g, m) for k in names} for a, m in masks.items()},
               no_contact_of={p: {k: less(C[k], ~C[f'contact_{p}'], g, masks['all']) for k in ('rear', 'rear_approach', 'rear_leaving', 'deep', 'back', 'back_leaving', 'all three as in the reward')} for p in PARTS}, share_with_contact={p: r4(C[f'contact_{p}'].float().mean()) for p in PARTS})
    med = lambda v: [r4(x) for x in v.float().quantile(torch.tensor([.25, .5, .75, .95]))] if len(v) else None
    out['quartiles_and_95'] = {a: {k: dict(found=med(C[k][m & X['whole']]), not_found=med(C[k][m & ~X['whole']])) for k in ('rear', 'deep', 'back', 'back_approach', 'back_leaving', 'rear_leaving', 'depth')} for a, m in masks.items()}
    # starts behind: does what we want (around the board, whole body found) pay more than what we do not want?
    b = X['side'] == 2
    sets = {'behind: not across, whole body found': b & ~C['crossing'] & X['whole'], 'behind: not across, not found': b & ~C['crossing'] & ~X['whole'], 'behind: across the board, found': b & C['crossing'] & X['whole'], 'behind: across the board, not found': b & C['crossing'] & ~X['whole']}
    out['behind'] = {k: dict(motions=int(m.sum()), **{f'penalty_{c}': med(sat(C[c], c)[m]) for c in ('rear', 'deep', 'back')}, penalty_all=med(C['all three as in the reward'][m])) for k, m in sets.items()}
    out['crossing'] = {a: dict(share=r4(C['crossing'][m].float().mean()), whole_if_across=r4(X['whole'][m & C['crossing']].float().mean()), whole_if_not=r4(X['whole'][m & ~C['crossing']].float().mean())) for a, m in masks.items()}
    out['crossing_against_whole'] = {a: less(C['crossing'].float(), X['whole'], g, m) for a, m in masks.items()}
    # rear and back pull against each other behind the grasp?
    q = lambda a, b_: round(float(torch.corrcoef(torch.stack((a.argsort().argsort().double(), b_.argsort().argsort().double())))[0, 1]), 3)
    out['rank_correlation_of_rear_and_back'] = {s: q(C[f'rear_{s}'], C[f'back_{s}']) for s in ('approach', 'leaving')}
    out['leaving'] = {k: dict(motions=int(m.sum()), whole=r4(X['whole'][m].float().mean())) for k, m in {'backwards (> 0.1 m), rear not over the board (< 0.1 s)': (C['back_leaving'] > .1) & (C['rear_leaving'] < .1), 'backwards, rear over the board': (C['back_leaving'] > .1) & (C['rear_leaving'] >= .1), 'forwards, rear not over the board': (C['back_leaving'] <= .1) & (C['rear_leaving'] < .1), 'forwards, rear over the board': (C['back_leaving'] <= .1) & (C['rear_leaving'] >= .1)}.items()}
    json.dump(out, open(K.RESULTS / 'stored.json', 'w'), indent=1)
    for a in out['whole']:
        print('==', a), [print('  ', k, v) for k, v in out['whole'][a].items()]
    for k in ('no_contact_of', 'share_with_contact', 'behind', 'crossing', 'crossing_against_whole', 'rank_correlation_of_rear_and_back', 'leaving'):
        print(k, json.dumps(out[k]))
    print(json.dumps(out['quartiles_and_95']['all']))


def times(rounds=60):
    """One start -> observation, network, one motion at 0.01 s with its limits checked (what would run online). GPU otherwise free. And a batch of 4,096 with the costs."""
    import actor5 as A
    s, out = T5.ready(torch.load(K.OLD_CACHE / 'starts_T.pt', weights_only=False)), {}
    a = A.Actor(T.observe(s).shape[1], head='gaussian').to(DEV)
    sync = lambda: (torch.cuda.synchronize(), time.perf_counter())[1]
    with torch.no_grad():
        for h in (0, 1, 2):
            L = []
            for r in range(rounds + 10):
                q = T.C.tile(s, torch.tensor([r % 128], device=DEV))
                t0 = sync()
                _, _, x = a.most_likely(T.observe(q))
                T.plans(q, torch.tensor([h], device=DEV), x)
                L.append(1000 * (sync() - t0))
            v = torch.tensor(L[10:])
            out[f'one motion, {h} via'] = dict(median_ms=round(float(v.quantile(.5)), 1), ms_90=round(float(v.quantile(.9)), 1))
        q = T.C.tile(s, torch.arange(4096, device=DEV) % 128)
        for r in range(4):
            t0 = sync()
            k, _, x = a.draw(T.observe(q))
            P = T.plans(q, k, x)
            t1 = sync()
            G.costs(P, q)
            t2 = sync()
        out['4,096 motions'] = dict(plans_s=round(t1 - t0, 3), costs_s=round(t2 - t1, 3))
    print(out)
    json.dump(out, open(K.RESULTS / 'times.json', 'w'), indent=1)


def parallel(n):
    """Physics of n motions at once (those of the check, repeated): time, memory, load of the GPU. One process per n."""
    import subprocess
    n = int(n)
    c = torch.load(K.CACHE / 'cand_check_0.pt', weights_only=False)
    i = torch.arange(n) % len(c['ticks'])
    s = {k: v[i].to(DEV) for k, v in c['scene'].items()}
    R = [c['motion'][k][i].to(DEV) for k in ('pref', 'vref', 'aref', 'jref')]
    w = T5.World(s)
    p = subprocess.Popen(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used', '--format=csv,noheader,nounits', '-lms', '1000'], stdout=subprocess.PIPE, text=True)
    t0 = time.time()
    w.run(s, R, c['ticks'][i].to(DEV))
    torch.cuda.synchronize()
    sec = time.time() - t0
    p.terminate()
    v = [[float(x) for x in l.split(',')] for l in p.stdout.read().strip().splitlines()]
    f = K.RESULTS / 'parallel.json'
    old = json.load(open(f)) if f.exists() else {}
    old[str(n)] = dict(seconds=round(sec, 1), motions_per_second=round(n / sec, 1), gpu_load_percent=round(sum(x[0] for x in v) / len(v), 1), gpu_memory_used_mb=max(x[1] for x in v))
    json.dump(old, open(f, 'w'), indent=1)
    print('PARALLEL', n, old[str(n)], flush=True)
    sys.stdout.flush()
    import os
    os._exit(0)


def leaving():
    """The same draws of a new policy planned with both kinds of yaw behind the grasp, and the plans of the old representation (motion.py): costs only, no physics."""
    import actor5 as A
    out, S = {}, torch.load(K.OLD_CACHE / 'main_starts_1.pt', weights_only=False)[0]
    s = T5.ready(S)
    s = T.C.tile(s, torch.arange(512, device=DEV).repeat_interleave(8))
    a, sd = A.Actor(T.observe(s).shape[1], head='gaussian').to(DEV), M5.side_of(s)
    with torch.no_grad():
        k, _, x = a.draw(T.observe(s), torch.Generator(device=DEV).manual_seed(3))
        for name in ('relative', 'free', 'old representation'):
            if name[0] == 'o':
                R, ticks, fine = T5.plans(s, k, x)
                near = (R[0][..., :2] - s['obj'][:, None, :2]).norm(dim=-1)
                P = dict(R=R, ticks=ticks, fine=fine, tg=torch.where(torch.arange(near.shape[1], device=DEV)[None] < ticks[:, None], near, 99.).argmin(1) * .01 + .01)
            else:
                K.LEAVING = name
                P = T.plans(s, k, x)
            c, f = G.costs(P, s), P['fine']
            out[name] = dict(fine=r4(f.float().mean()), seconds=r4(P['ticks'][f].float().mean() * .01), **{q: r4(c[q][f].float().mean()) for q in ('rear', 'rear_approach', 'rear_leaving', 'deep', 'back', 'back_approach', 'back_leaving', 'crossing')}, crossing_behind=r4(c['crossing'][f & (sd == 2)].float().mean()))
            print(name, out[name])
    K.LEAVING = 'relative'
    json.dump(out, open(K.RESULTS / 'leaving.json', 'w'), indent=1)


def ranks():
    """The whole reward on the stored motions: same start, same kind, one with a whole-body motion (or `good`: grasp, no stop, whole body), one without: how often does the right one get more? physics: without any whole-body or geometric part; E2: the reward of the last line."""
    X, C = torch.load(K.OLD_CACHE / 'signal_truth.pt', map_location='cpu', weights_only=False), torch.load(K.CACHE / 'stored.pt', weights_only=False)
    g, sat = X['start'] * 3 + X['kind'], lambda x, k, f=1.: f * K.W[k] * x / (x + K.W[k + '_half'])
    base = X['r0'] - .5 * X['got'].float() * X['p']
    shape, early = sat(C['rear'], 'rear') + sat(C['deep'], 'deep'), sat(C['back_approach'] + C['back_grasp'], 'back')
    R = {'physics': base, 'physics + E2 (last line)': X['r0'], 'as proposed': base - shape - sat(C['back'], 'back'), 'as proposed, back not in the leaving': base - shape - early, 'the same, rear and depth twice': base - 2 * shape - early}
    out = {a: {y: {k: less(-r, X[y], g, m) for k, r in R.items()} for y in ('whole', 'good')} for a, m in dict(all=X['side'] >= 0, behind=X['side'] == 2, untrained=X['stage'] == 0).items()}
    for a in out:
        for y in out[a]:
            print(a, y, {k: (v['good_costs_less'], v['interval']) for k, v in out[a][y].items()})
    bad = X['got'] == 0
    out['largest_failure_and_least_grasp'] = {k: [r4(r[bad].max()), r4(r[~bad].min())] for k, r in R.items()}
    print(out['largest_failure_and_least_grasp'])
    json.dump(out, open(K.RESULTS / 'ranks.json', 'w'), indent=1)


def policy(run, u):
    """The model; config.py is set to the way ITS numbers are read (curve, leaving ..), so that everything planned afterwards belongs to it."""
    import actor5 as A
    z = torch.load(K.CACHE / f'{run}_u{u}.pt', map_location=DEV, weights_only=False)
    print('MODEL', run, u, json.dumps(K.restore(z, run)), flush=True)
    a = A.Actor(z['F'], head='gaussian').to(DEV)
    a.load_state_dict(z['net'])
    return a


def cands(run, u):
    """ONE motion per start of the 128 development starts: most probable number of via states, mean of its numbers. Written as the sets of the last line, so that candidates.py phys / solve run it: src/ee_motion/cache/cand_G_<run>_<u>.pt."""
    s = T5.ready(torch.load(K.OLD_CACHE / 'starts_T.pt', weights_only=False))
    with torch.no_grad():
        k, _, x = policy(run, u).most_likely(T.observe(s))
        P = T.plans(s, k, x)
        c = G.costs(P, s)
    f = K.OLD_CACHE / f'cand_G_{run}_{u}.pt'
    assert not f.exists(), f
    torch.save(dict(name=f'G_{run}_{u}', motion={h: v.cpu() for h, v in zip(('pref', 'vref', 'aref', 'jref'), P['R'])}, ticks=P['ticks'].cpu(), t_grasp=P['tg'].cpu(), scene={h: v.cpu() for h, v in s.items() if torch.is_tensor(v) and v.dim() and len(v) == 128}, action=x.cpu(), kind=k.cpu(), some=P['fine'].cpu(), starts=128, form=K.form(), geo={h: v.cpu() for h, v in c.items()}), f)
    print('CANDS', run, u, 'within the limits', r4(P['fine'].float().mean()), 'kinds', torch.bincount(k, minlength=3).tolist(), flush=True)


def pitch_of(c):
    """Pitch of a stored set (cand_*.pt) as planned [128 each]: deg, deg/s, deg/s2, deg/s3; share of the limits."""
    M = c['motion']
    if M['pref'].shape[-1] < 5:
        return {}
    t, n, tg = torch.arange(M['pref'].shape[1])[None] * K.DT, c['ticks'].cpu()[:, None] * K.DT, c['t_grasp'].cpu()[:, None]
    f = lambda q, w: torch.where(w & (t < n), M[q][..., 4].cpu().abs(), 0.).amax(1) / D
    on = torch.ones_like(t, dtype=torch.bool)
    g = (tg[:, 0] / K.DT).round().long().clamp(0, M['pref'].shape[1] - 1)
    return dict(pitch_grasp=M['pref'][torch.arange(len(g)), g, 4].cpu() / D, pitch_before=f('pref', t < tg - K.PITCH_HOLD[0]), pitch_behind=f('pref', t > tg + K.PITCH_HOLD[1]), pitch_rate=f('vref', on), pitch_acceleration=f('aref', on), pitch_jerk=f('jref', on),
                pitch_within_limits=(f('vref', on) <= T.M.V_LIM[3] / D * 1.001) & (f('aref', on) <= T.M.A_LIM[3] / D * 1.001) & (f('jref', on) <= T.M.J_LIM[3] / D * 1.001))


OLD_ONES = ('G_g1_25', 'M25_mode', 'M49_mode', 'M97_mode', 'F25_mode')


def measured(name):
    """[128] of everything for one set, geometry from the same formulas for all."""
    c, j, W = (torch.load(K.OLD_CACHE / f'{f}_{name}.pt', map_location='cpu', weights_only=False) for f in ('cand', 'phys', 'whole'))
    j, m, s = j['judged'], W['measures'], {k: v.to(DEV).float() for k, v in c['scene'].items()}
    fine = c['some'] if len(c.get('some', ())) == 128 else torch.ones(128, dtype=torch.bool)
    g = {k: v.cpu() for k, v in G.costs(dict(R=[c['motion'][k].to(DEV) for k in ('pref', 'vref')], ticks=c['ticks'].to(DEV), tg=c['t_grasp'].to(DEV)), s).items()}
    got, flow, whole = fine & (j['held_after'] > 0), (j['slowest'] >= .2) & (j['turn'] <= 90), fine & (m['ok'] > 0)
    roll = m['base_slowest_in_grasp'] >= .1
    a = c['motion']['aref'][..., :2].norm(dim=-1).amax(1)
    b = dict(strict_grasp=got, no_stop=got & flow, whole=whole, good=got & flow & whole, good_and_base_rolls=got & flow & whole & roll, whole_and_base_rolls=whole & roll, across=g['crossing'], around=got & ~g['crossing'], around_no_stop_whole=got & flow & whole & ~g['crossing'], stops=got & (j['slowest'] < .2), turns_back=got & (j['turn'] > 90))
    n = dict(v_hold=j['v_hold'], slowest=j['slowest'], seconds=c['ticks'] * .01, rear=g['rear'], rear_seconds=g['rear_seconds'], rear_leaving=g['rear_leaving'], deep=g['deep'], depth=g['depth'], back=g['back'], back_approach=g['back_approach'], back_leaving=g['back_leaving'], back_seconds=g['back_seconds'], back_peak=g['back_peak'], weak_normal=g['weak_normal'], jerk=j['jerk'], jerk_yaw=j['jerk_yaw'], largest_acceleration=a)
    n |= {f'contact_{k}': (torch.stack([m[f'contact_{p}'] for p in v]).amax(0) > 0).float() for k, v in PARTS.items()}
    return {k: v.float() for k, v in b.items()}, {k: v.float() for k, v in n.items()}, got, c['kind'], M5.side_of({k: v[:128] for k, v in c['scene'].items() if k in ('p0', 'obj', 'edge_n')})


def judge(run, u):
    """-> results/<run>/eval_<u>.json; exit code 3: a stop rule of section 10 (only after 25)."""
    import evaluator5 as V
    u = int(u)
    X = {q: measured(q) for q in (f'G_{run}_{u}', *OLD_ONES)}
    sd = X[f'G_{run}_{u}'][4]
    masks, ci = dict(all=sd >= 0, **{q: sd == i for i, q in enumerate(SIDES)}), lambda v: [round(100 * x, 1) for x in V.ci(v)]
    out = dict(update=u, motions=u * K.STARTS * K.GROUP, note='one motion per start, 128 development starts, 1 seed, per cent with 95 %. whole: found by the search of the last line, "not found" is not "impossible"', sets={}, minus={})
    for q, (b, n, got, k, _) in X.items():
        out['sets'][q] = {a: dict(share={h: ci(v[m]) for h, v in b.items()}, median={h: r4(v[m].median()) for h, v in n.items() if not h.startswith('contact')}, mean={h: r4(v[m].mean()) for h, v in n.items()}, of_the_grasps={h: r4(n[h][m & got].mean()) for h in ('v_hold', 'slowest', 'jerk', 'jerk_yaw', 'seconds')}, kinds=[r4((k[m] == i).float().mean()) for i in range(3)]) for a, m in masks.items()}
    me = X[f'G_{run}_{u}'][0]
    out['minus'] = {q: {a: {h: ci((me[h] - X[q][0][h])[m]) for h in me} for a, m in masks.items()} for q in OLD_ONES}
    s = out['sets'][f'G_{run}_{u}']['all']['share']
    out['stop'] = [t_ for t_, bad in (('strict grasp below 85 %', s['strict_grasp'][0] < 85), ('whole body below 45 %', s['whole'][0] < 45)) if bad and u == 25]
    json.dump(out, open(K.RESULTS / run / f'eval_{u}.json', 'w'), indent=1)
    for q in X:
        for a in ('all', 'behind'):
            z = out['sets'][q][a]
            print('EVAL', q, a, {h: v[0] for h, v in z['share'].items()}, {h: z['mean'][h] for h in ('rear_seconds', 'deep', 'back_approach', 'back_leaving')}, z['of_the_grasps'], z['kinds'], flush=True)
    print('MINUS M49', {h: v for h, v in out['minus']['M49_mode']['all'].items()}, 'behind', {h: out['minus']['M49_mode']['behind'][h] for h in ('whole', 'good', 'across', 'around', 'around_no_stop_whole')}), print('STOP', out['stop'], flush=True)
    sys.exit(3 if out['stop'] else 0)


def detail(run, u, *others):
    """Besides `judge` (changes no verdict): across the board among the motions that could be planned (one that could not stands still and counts as not across in `judge`), speed along the whole motion, jerk, and the paths of all starts behind. -> results/<run>/detail_<u>.json, figures/{speed,behind}_<run>_<u>.png"""
    import evaluator5 as V
    me, sets = f'G_{run}_{u}', [f'G_{run}_{u}', 'M49_mode', *others]
    ci, out, keep = lambda v: [round(100 * x, 1) for x in V.ci(v)] if len(v) > 1 else None, dict(note=detail.__doc__, sets={}), {}
    for q in sets:
        b, n, got, kind, sd = measured(q)
        c, j = (torch.load(K.OLD_CACHE / f'{f}_{q}.pt', map_location='cpu', weights_only=False) for f in ('cand', 'phys'))
        fine = c['some'].bool() if len(c.get('some', ())) == 128 else torch.ones(128, dtype=torch.bool)
        v, tick, tg = j['speed'], torch.arange(j['speed'].shape[1])[None], (c['t_grasp'] * 100).round().long()[:, None]
        on = tick < c['ticks'][:, None]
        sec = dict(approach=on & (tick < tg - 50), grasp=on & (tick >= tg - 50) & (tick <= tg + 80), leaving=on & (tick > tg + 80))
        S = {k: dict(mean=(v * m).sum(1) / m.sum(1).clamp_min(1), least=torch.where(m, v, 9.).amin(1), below_02=((v < .2) & m).sum(1) / m.sum(1).clamp_min(1)) for k, m in sec.items()}
        keep[q] = dict(c=c, v=v, on=on, tg=tg[:, 0], fine=fine, sd=sd, b=b, n=n, got=got, kind=kind)
        out['sets'][q] = {}
        for a, m in dict(all=sd >= 0, **{h: sd == i for i, h in enumerate(SIDES)}).items():
            f = m & fine
            out['sets'][q][a] = dict(starts=int(m.sum()), could_be_planned=int(f.sum()), across_of_all=ci(b['across'][m]), across_of_the_planned=ci(b['across'][f]), around_of_all=ci(b['around'][m]), around_of_the_planned=ci(b['around'][f]), whole_of_the_planned=ci(b['whole'][f]), around_no_stop_whole_of_the_planned=ci(b['around_no_stop_whole'][f]), across_or_no_plan_of_all=ci(((b['across'] > 0) | ~fine)[m].float()),
                                         around_by_via_states={k: dict(motions=int((f & (kind == k)).sum()), across=int(b['across'][f & (kind == k)].sum())) for k in range(3)},
                                         speed={k: {h: r4(x[f].median()) for h, x in s.items()} for k, s in S.items()}, median={h: r4(n[h][f].median()) for h in ('jerk', 'jerk_yaw', 'seconds', 'largest_acceleration', 'rear', 'rear_seconds', 'deep', 'weak_normal')}, mean={h: r4(n[h][f].mean()) for h in ('jerk', 'jerk_yaw', 'rear', 'rear_seconds', 'deep', 'weak_normal')})
            if a in ('all', 'behind'):
                print(q, a, json.dumps(out['sets'][q][a]), flush=True)
    A_, B_ = keep[me], keep['M49_mode']
    out['jerk_of_the_same_starts'] = {h: dict(new_minus_old_median=r4((A_['n'][h] - B_['n'][h])[A_['fine'] & B_['fine']].median()), new_is_less=ci((A_['n'][h] < B_['n'][h])[A_['fine'] & B_['fine']].float())) for h in ('jerk', 'jerk_yaw')}
    print(out['jerk_of_the_same_starts'])
    (K.RESULTS / run).mkdir(exist_ok=True)
    json.dump(out, open(K.RESULTS / run / f'detail_{u}.json', 'w'), indent=1)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    col = {me: '#2a78d6', 'M49_mode': '#6b7280'}
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.6), sharey=True)
    for z, a, m in zip(ax, ('all 128 starts', '29 starts behind'), (0, 1)):
        for q in (me, 'M49_mode'):
            k = keep[q]
            use = k['fine'] & (k['sd'] == 2 if m else k['sd'] >= 0)
            t_ = torch.arange(-500, 501)
            at = k['tg'][:, None] + t_[None]
            ok = (at >= 0) & (at < k['c']['ticks'][:, None]) & use[:, None]
            x = torch.where(ok, k['v'].gather(1, at.clamp(0, k['v'].shape[1] - 1)), torch.nan)
            s = ok.sum(0) >= .3 * use.sum()
            g = [torch.where(s, x.nanquantile(p_, 0), torch.nan) for p_ in (.25, .5, .75)]
            z.plot(t_ * .01, g[1], color=col[q], lw=2, label='geometry only' if q == me else 'mixture of the last line, 49 updates'), z.fill_between(t_ * .01, g[0], g[2], color=col[q], alpha=.18, lw=0)
        z.axvline(0, color='#1baf7a', lw=1), z.axhline(.2, color='#eb6834', lw=1, ls=':'), z.set_title(f'Speed of the gripper in the simulator, {a}: median, 25 .. 75 %'), z.set_xlabel('time from the planned grasp [s]'), z.spines[['top', 'right']].set_visible(False), z.grid(alpha=.25), z.set_ylim(0, None)
    ax[0].set_ylabel('m/s'), ax[0].legend(frameon=False)
    fig.tight_layout(), fig.savefig(K.RESULTS / f'figures/speed_{run}_{u}.png', dpi=130), plt.close(fig)
    i = (A_['sd'] == 2).nonzero()[:, 0].tolist()
    fig, ax = plt.subplots(5, 6, figsize=(20, 17))
    for z in ax.flat[len(i):]:
        z.axis('off')
    for z, r in zip(ax.flat, i):
        s = {k: x[r:r + 1].float() for k, x in A_['c']['scene'].items()}
        h, o = s['half'][0], G.local(s['obj'][:, None, :2], s)[0, 0]
        z.add_patch(plt.Rectangle((-h[0], -h[1]), 2 * h[0], 2 * h[1], fc='#e8dcc3', ec='#8a7a55'))
        for k, c_ in ((B_, '#9ca3af'), (A_, '#2a78d6')):
            if bool(k['fine'][r]):
                n, g = int(k['c']['ticks'][r]), int(k['tg'][r])
                l, yaw = G.local(k['c']['motion']['pref'][r:r + 1, :n, :2], s)[0], k['c']['motion']['pref'][r, :n, 3] - s['tyaw'][0]
                z.plot(l[:g, 0], l[:g, 1], color=c_, lw=2.2), z.plot(l[g:, 0], l[g:, 1], color=c_, lw=1, ls='--')
                if k is A_:
                    e = torch.arange(0, n, 50)
                    z.quiver(l[e, 0], l[e, 1], torch.cos(yaw[e]), torch.sin(yaw[e]), color='#1f3a5f', angles='xy', scale_units='xy', scale=4.5, width=.005)
        z.plot(*o, 'o', color='#1baf7a', ms=6)
        p0 = G.local(s['p0'][:, None, :2], s)[0, 0]
        z.plot(*p0, 's', color='#2a78d6', ms=6)
        w = lambda k: 'no plan' if not bool(k['fine'][r]) else ('across' if k['b']['across'][r] else 'around') + (', whole' if k['b']['whole'][r] else ', not whole') + ('' if k['b']['no_stop'][r] else ', stops' if k['got'][r] else ', no grasp')
        z.set_title(f"{r}: new {w(A_)} ({int(A_['kind'][r])} via)\nold {w(B_)}", fontsize=8), z.set_aspect('equal'), z.tick_params(labelsize=7), z.grid(alpha=.2)
    fig.tight_layout(), fig.savefig(K.RESULTS / f'figures/behind_{run}_{u}.png', dpi=95)


def why(run='g1', u='25'):
    """After the stop, stored results only: where do the motions fail, does the representation allow to go around, does the geometry still tell found from not found? -> results/<run>/why_<u>.json"""
    import evaluator5 as V
    names, out, X = {f'G_{run}_{u}': 'new', **({'G_g1_25': 'g1 after 25'} if run != 'g1' else {}), 'M25_mode': 'old after 25', 'M49_mode': 'old after 49'}, {}, {}
    ang = lambda a: torch.rad2deg(torch.atan2(torch.sin(a), torch.cos(a)))
    for q in names:
        b, n, got, kind, sd = measured(q)
        c, w = (torch.load(K.OLD_CACHE / f'{f}_{q}.pt', map_location='cpu', weights_only=False) for f in ('cand', 'whole'))
        m, s, r = w['measures'], c['scene'], torch.arange(128)
        fine = c['some'].bool() if len(c.get('some', ())) == 128 else torch.ones(128, dtype=torch.bool)
        g = {k: v.cpu() for k, v in G.costs(dict(R=[c['motion'][k].to(DEV) for k in ('pref', 'vref')], ticks=c['ticks'].to(DEV), tg=c['t_grasp'].to(DEV)), {k: v.to(DEV).float() for k, v in s.items()}).items()}
        i = (c['t_grasp'] * 100).round().long().clamp_min(1) - 1
        yaw = c['motion']['pref'][r, i, 3]
        line, edge = torch.atan2(*(s['obj'][:, :2] - s['p0'][:, :2]).flip(1).unbind(1)), torch.atan2(s['edge_n'][:, 1], s['edge_n'][:, 0])
        X[q] = dict(whole=b['whole'], fine=fine, sd=sd, g=g, dev=ang(yaw - line).abs(), edge=ang(yaw - edge - math.pi).abs(), kind=kind)
        out[names[q]] = {}
        for a, z in dict(all=sd >= 0, **{h: sd == k for k, h in enumerate(SIDES)}).items():
            bad = z & fine & (b['whole'] == 0)
            f = lambda v, y=z & fine: r4(v[y].float().mean())
            out[names[q]][a] = dict(not_found=int(bad.sum()), touches_of_all_that_could_be_planned={k: f(m[f'contact_{k}'] > 0) for k in ('approach', 'grasp', 'leave')}, by_part_of_all_that_could_be_planned={k: f(torch.stack([m[f'contact_{p}'] for p in v]).amax(0) > 0) for k, v in PARTS.items()}, of_these_touches={k: f(m[f'contact_{k}'] > 0, bad) for k in ('approach', 'grasp', 'leave')}, only_in_the_leaving=f((m['contact_leave'] > 0) & (m['contact_approach'] == 0) & (m['contact_grasp'] == 0), bad), by_part={k: f(torch.stack([m[f'contact_{p}'] for p in v]).amax(0) > 0, bad) for k, v in PARTS.items()},
                                            cost={k: f(g[k]) for k in ('rear_approach', 'rear_grasp', 'rear_leaving', 'deep_approach', 'deep_grasp', 'deep_leaving', 'back_leaving')}, grasp_heading_from_the_line_start_object_deg=[r4(x) for x in X[q]['dev'][z & fine].quantile(torch.tensor([.25, .5, .75, .95]))], from_straight_in_over_the_nearest_edge_deg=[r4(x) for x in X[q]['edge'][z & fine].quantile(torch.tensor([.25, .5, .75]))],
                                            share_with_more_than_90_deg_from_the_line=f(X[q]['dev'] > 90))
        if q == f'G_{run}_{u}':
            x = c['action'][:, T.G0 + 3]
            out['number of the grasp heading at its end (>= 0.95)'] = {a: r4((x[z].abs() >= .95).float().mean()) for a, z in dict(all=sd >= 0, **{h: sd == k for k, h in enumerate(SIDES)}).items()}
            need = ang(edge + math.pi - line).abs()
            out['turn needed to come straight in over the nearest edge, from the line start -> object [deg]'] = {h: [r4(v) for v in need[sd == k].quantile(torch.tensor([0., .5, 1.]))] for k, h in enumerate(SIDES)}
    # the same starts: found by the old one, not by the new one
    N, M_ = X[f'G_{run}_{u}'], X['M49_mode']
    z = N['fine'] & (N['whole'] == 0) & (M_['whole'] > 0)
    out['found by the old, not by the new'] = dict(starts=int(z.sum()), the_other_way=int((N['fine'] & (N['whole'] > 0) & (M_['whole'] == 0)).sum()), cost_new_old={k: [r4(N['g'][k][z].mean()), r4(M_['g'][k][z].mean())] for k in ('rear_approach', 'rear_grasp', 'rear_leaving', 'deep', 'back_leaving')}, new_costs_more_rear=r4((N['g']['rear'] > M_['g']['rear'])[z].float().mean()))
    f = N['fine']
    out['does the geometry still tell found from not found among the new motions (AUC over the starts)'] = {k: round(V.auc(-N['g'][k][f], N['whole'][f]), 3) for k in ('rear', 'rear_approach', 'rear_grasp', 'rear_leaving', 'deep')}
    out['the same, old after 49'] = {k: round(V.auc(-M_['g'][k], M_['whole']), 3) for k in ('rear', 'rear_approach', 'rear_grasp', 'rear_leaving', 'deep')}
    # reward: differences inside a start, last round (what the policy was asked for)
    L = [json.loads(l) for l in open(K.RESULTS / run / 'log.jsonl')]
    out['parts of the reward, first and last round'] = [L[0]['parts'], L[-1]['parts']]
    json.dump(out, open(K.RESULTS / run / f'why_{u}.json', 'w'), indent=1)
    for k, v in out.items():
        print(k), [print('   ', a, json.dumps(b)) for a, b in v.items()] if isinstance(v, dict) else print('   ', json.dumps(v))


def decide(run, u, base='G_g1_25'):
    """After 25, besides the stop rules of `judge` (rules: section 18 of the task file, fixed before): better than g1 and nothing much worse -> go on (0); else -> exit code 4, wait for a report."""
    import evaluator5 as V
    b, n, got, _, sd = measured(f'G_{run}_{u}')
    b0, n0, got0, _, _ = measured(base)
    leave = lambda q: (torch.load(K.OLD_CACHE / f'whole_{q}.pt', map_location='cpu', weights_only=False)['measures']['contact_leave'] > 0).float()
    l, l0, back = leave(f'G_{run}_{u}'), leave(base), sd == 2
    ci = lambda v: [round(100 * x, 1) for x in V.ci(v)]
    d = dict(whole=ci(b['whole'] - b0['whole']), touches_in_the_leaving=ci(l - l0), no_stop=ci(b['no_stop'] - b0['no_stop']), grasp_from_behind=ci((b['strict_grasp'] - b0['strict_grasp'])[back]))
    ok = dict(whole_better=d['whole'][0] > 0, touches_less_in_the_leaving=d['touches_in_the_leaving'][0] < 0, no_stop_not_much_worse=d['no_stop'][0] >= -10, grasp_from_behind_not_much_worse=d['grasp_from_behind'][0] >= -10.5)
    json.dump(dict(minus=d, rules=ok, go_on=all(ok.values()), base=base), open(K.RESULTS / run / f'decide_{u}.json', 'w'), indent=1)
    print('DECIDE', d, ok, flush=True)
    sys.exit(0 if all(ok.values()) else 4)


def normals():
    """Is there a place over the board where the rear costs nothing whatever the gripper does (the blended normal vanishes midway between two edges)? Both normals on the stored motions and on those of the check; and does the penalty for going backwards tell motions apart with the new half value?"""
    X, out = torch.load(K.OLD_CACHE / 'signal_truth.pt', map_location='cpu', weights_only=False), {}
    g, C, keep = X['start'] * 3 + X['kind'], {}, {}

    def both(P, s):
        o = {}
        for n in ('smooth', 'nearest'):
            K.NORMAL = n
            o[n] = G.costs(P, s)
        T_ = torch.arange(P['R'][0].shape[1], device=DEV)[None] < P['ticks'][:, None]
        K.NORMAL = 'smooth'
        d, n = G.board(P['R'][0][..., :2], s)
        o['weak'] = ((n.norm(dim=-1) < .9) & (d < 0) & T_).sum(1) * K.DT
        o['over'] = ((d < 0) & T_).sum(1) * K.DT
        return o
    key = lambda s, k, x: (int(s), int(k), x.numpy().round(4).tobytes())
    want = {(X['set'][i], *key(X['start'][i], X['kind'][i], X['action'][i])): i for i in range(len(X['start']))}
    for q in sorted(set(X['set'])):
        c = torch.load(K.OLD_CACHE / f'cand_{q}.pt', map_location='cpu', weights_only=False)
        kind = c['kind'] if 'kind' in c else c['quick']['kind']
        rows = [(n, want.pop((q, *key(n % 128, kind[n], c['action'][n])), None)) for n in range(len(kind))]
        i, at = (torch.tensor(v) for v in zip(*[r for r in rows if r[1] is not None]))
        o = both(dict(R=[c['motion'][k][i].to(DEV) for k in ('pref', 'vref')], ticks=c['ticks'][i].to(DEV), tg=c['t_grasp'][i].to(DEV)), {k: v[i].to(DEV).float() for k, v in c['scene'].items()})
        for k, v in {'smooth': o['smooth']['rear'], 'nearest': o['nearest']['rear'], 'weak': o['weak'], 'over': o['over'], 'deep': o['smooth']['deep'], 'back': o['smooth']['back_approach'] + o['smooth']['back_grasp']}.items():
            C.setdefault(k, torch.zeros(len(g)))[at] = v.float().cpu()
    sat = lambda x, k: K.W[k] * x / (x + K.W[k + '_half'])
    c = torch.load(K.CACHE / 'cand_check_1.pt', map_location='cpu', weights_only=False)
    o = both(dict(R=[c['motion'][k].to(DEV) for k in ('pref', 'vref')], ticks=c['ticks'].to(DEV), tg=c['t_grasp'].to(DEV)), {k: v.to(DEV) for k, v in c['scene'].items()})
    f = c['fine']
    for name, w, v, a, b in (('stored', C['weak'], C['over'], C['smooth'], C['nearest']), ('new policy (check)', o['weak'].cpu()[f], o['over'].cpu()[f], o['smooth']['rear'].cpu()[f], o['nearest']['rear'].cpu()[f])):
        out[name] = dict(share_of_the_time_over_the_board_with_a_weak_normal=r4(w.sum() / v.sum()), motions_with_more_than_01_s=r4((w > .1).float().mean()), mean_rear_smooth=r4(a.mean()), mean_rear_nearest=r4(b.mean()), motions_punished_by_02_s_less=r4((b - a > .2).float().mean()), rank_correlation=round(float(torch.corrcoef(torch.stack((a.argsort().argsort().double(), b.argsort().argsort().double())))[0, 1]), 4))
    out['whole body'] = {a: {n: less(C[n], X['whole'], g, m) for n in ('smooth', 'nearest')} | {f'{n} + deep in the reward': less(sat(C[n], 'rear') + sat(C['deep'], 'deep'), X['whole'], g, m) for n in ('smooth', 'nearest')} for a, m in dict(all=X['side'] >= 0, behind=X['side'] == 2).items()}
    b = C['back']
    out['penalty for going backwards (approach + grasp), 10 .. 90 % of the motions'] = {f'half {h} m': [r4(x) for x in (.1 * b / (b + h)).quantile(torch.tensor([.1, .25, .5, .75, .9]))] for h in (.1, .5)}
    base = X['r0'] - .5 * X['got'].float() * X['p'] + (K.W['grasp'] - 1) * X['got'].float()
    R = {n: base - sat(C[n], 'rear') - sat(C['deep'], 'deep') - sat(b, 'back') for n in ('smooth', 'nearest')}
    out['reward as it is now'] = {a: {f'{y}, {n}': less(-R[n], X[y], g, m) for y in ('whole', 'good') for n in R} for a, m in dict(all=X['side'] >= 0, behind=X['side'] == 2).items()}
    bad = X['got'] == 0
    out['largest_failure_least_grasp'] = {n: [r4(r[bad].max()), r4(r[~bad].min())] for n, r in R.items()}
    json.dump(out, open(K.RESULTS / 'normals.json', 'w'), indent=1)
    print(json.dumps(out, indent=1))


def signal():
    """The two rounds of the check: what do the differences of the reward inside a start consist of (covariance with the reward / its variance; adds up to 1)? And only among the plans that were run, and only among the grasps."""
    out = {}
    for u in (0, 1):
        c = torch.load(K.CACHE / f'cand_check_{u}.pt', map_location='cpu', weights_only=False)
        for name, m in {'all': torch.ones(4096, dtype=torch.bool), 'plans that were run': c['fine'], 'grasps': c['fine'] & c['judged']['held_after'].bool()}.items():
            g, one = torch.arange(4096) // 8, m.float()
            n = torch.zeros(512).index_add_(0, g, one).clamp_min(1)
            inside = lambda v: (v - (torch.zeros(512).index_add_(0, g, v * one) / n)[g]) * one
            R = inside(c['r'])
            out[f'update {u}, {name}'] = {k: round(float((inside(v) * R).sum() / R.square().sum()), 3) for k, v in c['part'].items()} | dict(spread=round(float(R.square().sum() / one.sum()) ** .5, 3))
            print(u, name, out[f'update {u}, {name}'])
    json.dump(out, open(K.RESULTS / 'signal.json', 'w'), indent=1)


def show(ax, P, i, s, title):
    """From above in the frame of the board: path (red where the rear costs), heading every 0.4 s, object, start, exit."""
    n, p, v = int(P['ticks'][i]), P['motion']['pref'][i], P['motion']['vref'][i]
    q = {k: x[i:i + 1].float() for k, x in s.items()}
    l = G.local(p[None, :n, :2], q)[0]
    d, nrm = G.board(p[None, :n, :2], q)
    a = p[:n, 3] - q['tyaw'][0]
    f = torch.stack((torch.cos(a), torch.sin(a)), -1)
    c = ((1 - d[0].clamp_min(0) / K.NEAR).clamp(0, 1) * (f * nrm[0]).sum(-1).clamp_min(0).square())
    import matplotlib.pyplot as plt
    h, o, e = q['half'][0], G.local(q['obj'][:, None, :2], q)[0, 0], G.local(q['region'][:, None], q)[0, 0]
    ax.add_patch(plt.Rectangle((-h[0], -h[1]), 2 * h[0], 2 * h[1], fc='#e8dcc3', ec='#8a7a55', lw=1))
    ax.scatter(l[:, 0], l[:, 1], c=c, cmap='coolwarm', vmin=-1, vmax=1, s=5, zorder=3)
    k = torch.arange(0, n, 40)
    ax.quiver(l[k, 0], l[k, 1], f[k, 0], f[k, 1], color='#374151', angles='xy', scale_units='xy', scale=5.5, width=.004, zorder=4)
    ax.plot(*o, 'o', color='#1baf7a', ms=7, zorder=5), ax.plot(*l[0], 's', color='#2a78d6', ms=7, zorder=5), ax.add_patch(plt.Circle(tuple(e.tolist()), .15, fill=False, ec='#6b7280', ls='--'))
    ax.set_aspect('equal'), ax.set_title(title, fontsize=9), ax.grid(alpha=.2), ax.spines[['top', 'right']].set_visible(False)


def figure():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    (K.RESULTS / 'figures').mkdir(parents=True, exist_ok=True)
    R = json.load(open(K.RESULTS / 'stored.json'))
    names = {'rear + deep as in the reward': 'rear + depth', 'rear': 'rear', 'rear_approach': 'rear, approach', 'rear_leaving': 'rear, leaving', 'deep': 'depth', 'back_approach': 'backwards, approach', 'back_leaving': 'backwards, leaving', 'back': 'backwards, all', 'all three as in the reward': 'all three as proposed'}
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.8), width_ratios=(1.5, 1))
    for j, (a, c) in enumerate((('all', '#2a78d6'), ('behind', '#eb6834'))):
        v = [R['whole'][a][k] for k in names]
        x = [i + (j - .5) * .36 for i in range(len(v))]
        ax[0].bar(x, [q['good_costs_less'] - 50 for q in v], .34, bottom=50, color=c, label=f'{a} starts'), ax[0].errorbar(x, [q['good_costs_less'] for q in v], [[q['good_costs_less'] - q['interval'][0] for q in v], [q['interval'][1] - q['good_costs_less'] for q in v]], fmt='none', ecolor='#374151', elinewidth=1)
    ax[0].axhline(50, color='#6b7280', lw=1), ax[0].set_xticks(range(len(names)), names.values(), rotation=25, ha='right', fontsize=9), ax[0].set_ylim(25, 90), ax[0].legend(frameon=False), ax[0].set_title('Pairs of the same start: the motion with a whole-body motion costs less [%]  (50 = says nothing)')
    L = R['leaving']
    ax[1].barh(range(len(L)), [100 * v['whole'] for v in L.values()], color=['#2a78d6', '#eb6834', '#2a78d6', '#eb6834'])
    for i, v in enumerate(L.values()):
        ax[1].text(100 * v['whole'] - 1, i, f"{100 * v['whole']:.0f} %  ({v['motions']})", va='center', ha='right', color='white', fontsize=9)
    ax[1].set_yticks(range(len(L)), [k.replace(' (> 0.1 m)', '').replace(' (< 0.1 s)', '').replace(', ', ',\n') for k in L], fontsize=9), ax[1].set_title('Leaving: whole body found [%]'), ax[1].invert_yaxis()
    for z in ax:
        z.spines[['top', 'right']].set_visible(False)
    fig.tight_layout(), fig.savefig(K.RESULTS / 'figures/stored.png', dpi=130), plt.close(fig)
    # paths: stored ones from behind, and the best of each side of the second round of the check
    X = torch.load(K.CACHE / 'stored.pt', weights_only=False)
    fig, ax = plt.subplots(2, 3, figsize=(16, 10.5))
    b, cost = X['side'] == 2, sum(K.W[k] * X[k] / (X[k] + K.W[k + '_half']) for k in ('rear', 'deep'))
    pick = []
    for text, m in (('stored, behind: around, whole body found', b & ~X['crossing'] & X['good']), ('stored, behind: around, found, the most punished', b & ~X['crossing'] & X['good']), ('stored, behind: across the board, not found', b & X['crossing'] & ~X['whole'] & X['got'])):
        i = m.nonzero()[:, 0]
        o = cost[i].argsort()
        pick.append((text, int(i[o[-1]] if 'most' in text else i[o[len(o) // 2]])))
    for z, (text, i) in zip(ax[0], pick):
        c = torch.load(K.OLD_CACHE / f"cand_{X['set'][i]}.pt", map_location='cpu', weights_only=False)
        show(z, c, int(X['row'][i]), c['scene'], f"{text}\n{X['set'][i]} {int(X['row'][i])}: rear {float(X['rear'][i]):.2f} s, depth cost {float(X['deep'][i]):.2f} s, back {float(X['back'][i]):.2f} m")
    c = torch.load(K.CACHE / 'cand_check_1.pt', map_location='cpu', weights_only=False)
    lanes = []
    for z, h, n in zip(ax[1], range(3), SIDES):
        m = (c['side'] == h) & c['fine'] & c['judged']['held_after'].bool()
        i = int(torch.where(m, c['r'], -9.).argmax())
        lanes.append(i)
        show(z, c, i, c['scene'], f"check, almost untrained, best of {int((c['side'] == h).sum())} from {n}: reward {float(c['r'][i]):.2f}\nrear {float(c['geo']['rear'][i]):.2f} s, depth cost {float(c['geo']['deep'][i]):.2f} s, back {float(c['geo']['back'][i]):.2f} m, {int(c['kind'][i])} via")
    fig.tight_layout(), fig.savefig(K.RESULTS / 'figures/check.png', dpi=120)
    print('stored', [(X['set'][i], int(X['row'][i])) for _, i in pick], 'check lanes', lanes)


def reach_of_the_actions(run='g1', u='25', draws=1024):
    """Plans only (no training, physics or search): CAN the representation do it, and how likely does the policy draw it? -> results/<run>/reach_<u>.json
    leaving: approach and grasp of the policy kept, only the numbers of the leaving drawn: evenly, or from the policy.   approach, starts behind: all numbers drawn, by number of via states and range of the grasp heading."""
    s = T5.ready(torch.load(K.OLD_CACHE / 'starts_T.pt', weights_only=False))
    a, sd, g, out = policy(run, u), M5.side_of(s), torch.Generator(device=DEV).manual_seed(0), dict(note=reach_of_the_actions.__doc__)
    old = measured('M49_mode')[1]
    with torch.no_grad():
        o = T.observe(s)
        k, _, x = a.most_likely(o)
        d = a.dist(o)
        std = d['log_std'][torch.arange(128, device=DEV), k, 0].exp()
        cols = [*range(2 * T.M.VIA, T.G0), *range(T.E0, T.M.SIZE)]
        for how in ('even', 'policy'):
            R = []
            for r in range(draws // 32):
                q, i = T.C.tile(s, torch.arange(128, device=DEV).repeat(32)), torch.arange(128, device=DEV).repeat(32)
                y = x[i].clone()
                new = 2 * torch.rand(len(i), T.M.SIZE, device=DEV, generator=g) - 1 if how == 'even' else x[i] + std[i] * torch.randn(len(i), T.M.SIZE, device=DEV, generator=g)
                y[:, cols] = new[:, cols]
                P = T.plans(q, k[i], y)
                c = G.costs(P, q)
                v = .40 * c['rear'] / (c['rear'] + 1) + .20 * c['deep'] / (c['deep'] + 1)
                R.append(torch.stack((P['fine'].float(), torch.where(P['fine'], c['rear_leaving'], 99.), torch.where(P['fine'], v, 9.), c['over_behind']), 1).view(32, 128, 4))
            R = torch.cat(R).cpu()
            m = old['rear_leaving'].median()
            f = lambda z: dict(starts=int(z.sum()), within_the_limits=r4(R[:, z, 0].mean()), median_rear_leaving_s=r4(R[:, z, 1][R[:, z, 0] > 0].median()), draws_with_less_than_01_s=r4((R[:, z, 1] < .1).float().mean()), starts_with_one_below_01_s=r4((R[:, z, 1].amin(0) < .1).float().mean()), starts_with_1_percent_of_the_draws_below=r4(((R[:, z, 1] < .1).float().mean(0) > .01).float().mean()))
            out[f'leaving, drawn {how}'] = {h: f(z) for h, z in dict(all=(sd >= 0).cpu(), front=(sd == 0).cpu(), side=(sd == 1).cpu(), behind=(sd == 2).cpu()).items()}
        b, was = (sd == 2).nonzero()[:, 0], K.GRASP
        for rng in (90., 180.):
            K.GRASP = rng
            for h in range(3):
                R = []
                for r in range(8):
                    i = b.repeat(128)
                    q, y = T.C.tile(s, i), 2 * torch.rand(len(i), T.M.SIZE, device=DEV, generator=g) - 1
                    P = T.plans(q, torch.full((len(i),), h, device=DEV), y)
                    c = G.costs(P, q)
                    good = P['fine'] & ~c['crossing'] & (c['rear_approach'] + c['rear_grasp'] < .1)
                    R.append(torch.stack((P['fine'].float(), (P['fine'] & ~c['crossing']).float(), good.float()), 1).view(128, len(b), 3))
                R = torch.cat(R).cpu()
                out.setdefault('approach from behind, drawn evenly', {})[f'grasp heading +-{rng:.0f} deg, {h} via'] = dict(within_the_limits=r4(R[..., 0].mean()), around=r4(R[..., 1].mean()), around_and_rear_outside=r4(R[..., 2].mean()), starts_with_one=r4((R[..., 2].amax(0) > 0).float().mean()))
        K.GRASP = was
    json.dump(out, open(K.RESULTS / run / f'reach_{u}.json', 'w'), indent=1)
    for k_, v in out.items():
        print(k_), [print('   ', p_, w) for p_, w in v.items()] if isinstance(v, dict) else None


def chosen(run='g1', u='25'):
    """The three motions from behind by the rule of section 10 (fixed before the evaluation)."""
    q = f'G_{run}_{u}'
    b, n, got, kind, sd = measured(q)
    back = (sd == 2).nonzero()[:, 0]
    mid = lambda i, v: int(i[v[i].argsort()[len(i) // 2]]) if len(i) else None
    return dict(success=mid(((sd == 2) & (b['around_no_stop_whole'] > 0)).nonzero()[:, 0], n['v_hold']), typical=mid(back, n['rear']), failure=int(((sd == 2) & ((b['across'] > 0) | (b['whole'] == 0))).nonzero()[0, 0]))


def film(how, *items):
    """how: ee (gripper alone, live PhysX) or whole (kinematic replay of what the search found, no controller, no dynamics). items: SET=LANE, sets of src/ee_motion/cache, or check_1=LANE of this directory -> results/videos/{ee,whole}/*.mp4 (not in git)."""
    import film5 as F
    F.OUT = K.RESULTS / 'videos'
    if items[0].startswith('check'):
        F.HERE = K.RESULTS.parent
    getattr(F, how)(F.pairs(items))


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
