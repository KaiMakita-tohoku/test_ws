"""Does the simple function (ee_geometry_rl/reach.py) tell which motions of g2 a robot can carry out that drives on and stays parallel to the table near the grasp? (rules: knowledge/tasks/ee_forward.md, 1.4)

  python -m ee_whole_body.labels choose          -> cache/labels.pt: 128 stored motions of g2, one per start of the training (never the 2,048 kept starts), sides 32 / 48 / 48, behind half around the table
  python -m ee_whole_body.labels choose_dev      -> cache/labels_dev.pt: the most likely motion of the finished g2 for the development starts
  python -m ee_whole_body.labels solve labels|labels_dev -> cache/<set>_BFP.pt: whole body with forward.py: the truth here (not found is not 'impossible')
  python -m ee_whole_body.labels tilt            -> cache/labels_tilt.pt: 32 of the second set with the pitch 0, 10, 20 deg at the grasp
  python -m ee_whole_body.labels compare         -> results/labels.json
  python -m ee_whole_body.labels why|where|across -> results/labels_why.json   diagnosis after the result"""
import json
import math
import sys
import time

import torch

from . import GEO, HERE, OLD
from . import forward as F

DEV, D, N = 'cuda:0', math.pi / 180, 128
ROUNDS = (4, 14, 24)


def motions(u):
    """All 4,096 motions of the round u of g2 as they were planned."""
    from ee_geometry_rl import config as K
    from ee_geometry_rl import train as R
    from ee_geometry_rl import trajectory as T
    import train5 as T5
    q = torch.load(GEO / f'cache/g2_rounds/{u}.pt', map_location=DEV, weights_only=False)
    K.restore(dict(form=q['form']), 'g2')
    f, i = q['starts']
    s = R.tiled(T5.ready(torch.load(OLD / f'cache/{f}', weights_only=False)[i]), K.STARTS)
    return q, s, T.plans(s, q['kind'], q['action'])


def choose():
    g, rows, parts = torch.Generator().manual_seed(7), [], []
    want = {(0, None): 32, (1, None): 48, (2, True): 24, (2, False): 24}         # side, across the board or not
    for u in ROUNDS:
        q, s, p = motions(u)
        assert bool((p['ticks'] == q['ticks']).all()), 'not the stored motions'
        j, across = q['judged'], q['geo']['crossing'].bool()
        ok = q['fine'] & j['held_after'].bool() & (j['slowest'] >= .2) & (j['turn'] <= 90) & (j['beam'] >= 0) & (j['hold'] > 0)
        used = set()
        for (sd, a), n in want.items():
            m = (ok & (q['side'] == sd) & (torch.ones_like(ok) if a is None else across == a)).cpu().nonzero()[:, 0]
            m = m[torch.randperm(len(m), generator=g)].tolist()
            n = n // 3 + (u == 24) * (n % 3)
            for k in m:
                if n and k // 8 not in used:
                    used.add(k // 8), rows.append((u, k)), parts.append(dict(pref=p['R'][0][k, :int(p['ticks'][k])].cpu(), v=p['R'][1][k, :int(p['ticks'][k])].cpu(), tg=float(p['tg'][k]), ticks=int(p['ticks'][k]), beam=int(j['beam'][k]), hold=int(j['hold'][k]), side=sd, across=bool(across[k]), v_hold=float(j['v_hold'][k]), rear=float(q['geo']['rear'][k]), deep=float(q['geo']['deep'][k]), scene={h: s[h][k].cpu() for h in ('centre', 'tyaw', 'half', 'top', 'thick', 'obj', 'd', 'h', 'v_max', 'p0')}))
                    n -= 1
    T = max(p['ticks'] for p in parts)
    f = lambda k: torch.stack([torch.cat((p[k], p[k][-1:].expand(T - p['ticks'], -1) * (k == 'pref'))) for p in parts])
    d = dict(rows=rows, pref=f('pref'), v=f('v'), scene={h: torch.stack([p['scene'][h] for p in parts]) for h in parts[0]['scene']}, **{k: torch.tensor([p[k] for p in parts]) for k in ('tg', 'ticks', 'beam', 'hold', 'side', 'across', 'v_hold', 'rear', 'deep')})
    torch.save(d, HERE / 'cache/labels.pt')
    print('CHOSEN', len(rows), 'sides', torch.bincount(d['side']).tolist(), 'across', int(d['across'].sum()), 'seconds', d['ticks'].float().quantile(torch.tensor([0., .5, 1.])).tolist())


def choose_dev():
    """Second set, added when only few of the first could be solved (before any score was looked at): the most likely motion of the finished g2 for the 128 development starts, those that grasp without a stop."""
    from ee_geometry_rl import geometry as G
    from ee_geometry_rl import evaluate as E
    c, j = (torch.load(OLD / f'cache/{f}_G_g2_25.pt', map_location='cpu', weights_only=False) for f in ('cand', 'phys'))
    j, sd = j['judged'], E.measured('G_g2_25')[4]
    s = {k: v.to(DEV).float() for k, v in c['scene'].items()}
    g = G.costs(dict(R=[c['motion'][k].to(DEV) for k in ('pref', 'vref')], ticks=c['ticks'].to(DEV), tg=c['t_grasp'].to(DEV)), s)
    i = ((j['held_after'] > 0) & (j['slowest'] >= .2) & (j['turn'] <= 90) & (j['beam'] >= 0) & (j['hold'] > 0)).cpu().nonzero()[:, 0]
    five = lambda z: torch.nn.functional.pad(z, (0, 5 - z.shape[-1]))
    n, T = c['ticks'][i], int(c['ticks'][i].max())
    k = torch.arange(T)[None].expand(len(i), T)
    pref = five(c['motion']['pref'][i]).gather(1, k.minimum(n[:, None] - 1)[..., None].expand(-1, -1, 5)).float()
    v = five(c['motion']['vref'][i])[:, :T].float() * (k < n[:, None])[..., None]
    d = dict(rows=[('G_g2_25', a) for a in i.tolist()], pref=pref, v=v, scene={h: c['scene'][h][i].float() for h in ('centre', 'tyaw', 'half', 'top', 'thick', 'obj', 'd', 'h', 'v_max', 'p0')}, tg=c['t_grasp'][i].float(), ticks=n.long(), beam=j['beam'][i].long().cpu(), hold=j['hold'][i].long().cpu(), side=sd[i].long().cpu(), across=g['crossing'][i.to(DEV)].bool().cpu(), v_hold=j['v_hold'][i].float().cpu(), rear=g['rear'][i.to(DEV)].cpu(), deep=g['deep'][i.to(DEV)].cpu())
    torch.save(d, HERE / 'cache/labels_dev.pt')
    print('CHOSEN dev', len(i), 'sides', torch.bincount(d['side']).tolist(), 'across', int(d['across'].sum()))


def data(name='labels'):
    d = torch.load(HERE / f'cache/{name}.pt', weights_only=False)
    return d, {k: v for k, v in d.items() if k in ('pref', 'ticks', 'beam', 'hold', 'scene')}


def tilted(d, i, deg):
    """Pitch deg around the grasp (from 0.3 s before the beam to 0.3 s after the hold), smoothly from and to 0 within 1 s, hand higher by what the lowest corner of the gripper needs."""
    import gripper as G
    from grasp import lowest
    e = {k: {h: z[i] for h, z in v.items()} if isinstance(v, dict) else v[i].clone() for k, v in d.items() if k != 'rows'}
    X = G.GripperPoints(DEV)
    up = float((lowest(X, torch.tensor([deg * D], device=DEV)) - lowest(X, torch.zeros(1, device=DEV)))[0].clamp_min(0))
    t = torch.arange(1, e['pref'].shape[1] + 1)[None].float()
    k = torch.minimum((t - (e['beam'][:, None] - 130)) / 100, ((e['hold'][:, None] + 130) - t) / 100).clamp(0, 1)
    k = 10 * k ** 3 - 15 * k ** 4 + 6 * k ** 5
    e['pref'][..., 4], e['pref'][..., 2] = deg * D * k, e['pref'][..., 2] + up * k
    dt = lambda z: torch.nn.functional.pad(z[:, 1:] - z[:, :-1], (1, 0)) / .01
    e['v'][..., 4], e['v'][..., 2] = dt(e['pref'][..., 4]), dt(e['pref'][..., 2])
    return e, up


def auc(x, y):
    """Chance that a motion that was found scores higher than one that was not."""
    a, b = x[y], x[~y]
    return float(((a[:, None] > b[None]).float() + .5 * (a[:, None] == b[None]).float()).mean()) if len(a) and len(b) else float('nan')


def interval(x, y, x2=None, n=2000):
    g, o = torch.Generator().manual_seed(0), []
    for _ in range(n):
        i = torch.randint(len(y), (len(y),), generator=g)
        o.append(auc(x[i], y[i]) - (auc(x2[i], y[i]) if x2 is not None else 0.))
    return [round(float(v), 3) for v in torch.tensor(o).nanquantile(torch.tensor([.025, .975]))]


def both():
    """Both sets as one: motions, labels of BFP."""
    A, L = [data(n)[0] for n in ('labels', 'labels_dev')], [torch.load(HERE / f'cache/{n}_BFP.pt', weights_only=False) for n in ('labels', 'labels_dev')]
    T = max(a['pref'].shape[1] for a in A)
    f = lambda z, hold: torch.cat((z, z[:, -1:].expand(-1, T - z.shape[1], -1) * hold), 1)
    d = {k: {h: torch.cat([a[k][h] for a in A]) for h in A[0][k]} if isinstance(A[0][k], dict) else A[0][k] + A[1][k] if isinstance(A[0][k], list) else torch.cat([f(a[k], float(k == 'pref')) if k in ('pref', 'v') else a[k] for a in A]) for k in A[0]}
    keep = [k for k in L[0] if k != 'x']
    return d, {k: torch.cat([l[k] for l in L]) for k in keep}, torch.cat([torch.full((len(a['ticks']),), i) for i, a in enumerate(A)])


def compare():
    from ee_geometry_rl import config as K
    from ee_geometry_rl.reach import Reach
    d, L, which = both()
    f, c = Reach(), lambda v: v.to(DEV)

    def score(e):
        pl, s = dict(R=[c(e['pref']), c(e['v'])], ticks=c(e['ticks']), tg=c(e['beam']) * .01), {k: c(v) for k, v in e['scene'].items()}
        a, b = f(pl, s), f(pl, s, window=(-.3, .7))
        return {k: -a[k].cpu() for k in ('M1', 'M2', 'M3', 'run', 'vel')} | {k + ', worst moment': a[k + '_worst'].cpu() for k in ('M1', 'M2', 'M3')} | {k + ', 0.3 s before to 0.7 s after the beam': -b[k].cpu() for k in ('M1', 'M2', 'M3')}, a
    S, a = score(d)
    W = K.W
    S = {'M0': -(W['rear'] * d['rear'] / (d['rear'] + 1) + W['deep'] * d['deep'] / (d['deep'] + 1))} | S
    out = dict(note=__doc__, motions=len(d['ticks']), looked_at_share_of_the_time=[round(float(v), 2) for v in a['looked_at'].cpu().quantile(torch.tensor([.1, .5, .9]))], truth={})
    r3 = lambda v: round(float(v), 3)
    for cond, sub in (('both sets', which >= 0), ('drawn in the training', which == 0), ('most likely ones of the finished g2', which == 1)):
        D_, S_, L_ = d, S, L
        d, S, L = {k: v[sub] for k, v in d.items() if torch.is_tensor(v) and k not in ('pref', 'v')}, {k: v[sub] for k, v in S.items()}, {k: v[sub] for k, v in L.items()}
        y, cost = L['ok'], L['cost']
        o = out['truth'][cond] = dict(found=int(y.sum()), not_found=int((~y).sum()), by_side={n: [int((y & (d['side'] == j)).sum()), int((d['side'] == j).sum())] for j, n in enumerate(('front', 'side', 'behind'))}, behind_around=[int((y & (d['side'] == 2) & ~d['across']).sum()), int(((d['side'] == 2) & ~d['across']).sum())], behind_across=[int((y & (d['side'] == 2) & d['across']).sum()), int(((d['side'] == 2) & d['across']).sum())],
                                      enough=bool(min(int(y.sum()), int((~y).sum())) >= 30), mean_base_speed_of_the_found=[r3(v) for v in L['mean_speed'][y].quantile(torch.tensor([.1, .5, .9]))] if bool(y.any()) else None, score={})
        rk = lambda v: v.argsort().argsort().float()
        for k, x in S.items():
            th = x[y].quantile(.1) if bool(y.any()) else 0.                   # 90 % of the found ones pass
            o['score'][k] = dict(auc=r3(auc(x, y)), interval=interval(x, y), minus_M0=interval(x, y, S['M0']), minus_M2=interval(x, y, S['M2']) if k == 'M3' else None, false_positives_when_90_per_cent_pass=r3((x[~y] >= th).float().mean()), rank_correlation_with_the_cost=r3(torch.corrcoef(torch.stack((rk(x), rk(-cost))))[0, 1]), auc_by_side=[r3(auc(x[d['side'] == j], y[d['side'] == j])) for j in range(3)])
        # is a found way around, or a fast one, judged worse than the other found ones?
        x, b = S['M3'], y & (d['side'] == 2)
        med = lambda m: [r3(x[m].median()), int(m.sum())] if bool(m.any()) else None
        fast = L['mean_speed'] > L['mean_speed'][y].median() if bool(y.any()) else y
        o['found ones, median M3 and number'] = dict(front=med(y & (d['side'] == 0)), side=med(y & (d['side'] == 1)), behind_around=med(b & ~d['across']), behind_across=med(b & d['across']), base_faster_than_the_median=med(y & fast), base_slower=med(y & ~fast), hand_fast_at_the_hold=med(y & (d['v_hold'] > d['v_hold'].median())), hand_slow_at_the_hold=med(y & (d['v_hold'] <= d['v_hold'].median())))
        d, S, L = D_, S_, L_
    p = HERE / 'cache/labels_tilt.pt'
    if p.exists():
        Z = torch.load(p, weights_only=False)
        o = out['tilt'] = {}
        for deg, z in Z['runs'].items():
            e, up = tilted(data('labels_dev')[0], Z['item'], deg)
            x, _ = score(e)
            y = z['ok']
            o[f'{deg} deg'] = dict(found=int(y.sum()), of=len(y), hand_higher_mm=round(1000 * up, 1), cost_median=r3(z['cost'].median()), M1_median=r3(x['M1'].median()), M3_median=r3(x['M3'].median()), auc_M3=r3(auc(x['M3'], y)), forearm_and_table_mm=[r3(1000 * v) for v in z['table'].quantile(torch.tensor([.1, .5, .9]))])
        ks = list(Z['runs'])
        o['pairs'] = {f'{ks[0]} | {k}': dict(both=int((Z['runs'][ks[0]]['ok'] & Z['runs'][k]['ok']).sum()), only_first=int((Z['runs'][ks[0]]['ok'] & ~Z['runs'][k]['ok']).sum()), only_second=int((~Z['runs'][ks[0]]['ok'] & Z['runs'][k]['ok']).sum())) for k in ks[1:]}
    # time for a batch of the learning
    q, s, pl = motions(24)
    pl = dict(R=pl['R'][:2], ticks=pl['ticks'], tg=pl['tg'])
    f(pl, s), torch.cuda.synchronize()
    t = time.time()
    f(pl, s), torch.cuda.synchronize()
    out['seconds_for_4096_motions'] = r3(time.time() - t)
    json.dump(out, open(HERE / 'results/labels.json', 'w'), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != 'note'}, indent=1))


def why():
    """Looked at AFTER the result of `compare`, decides nothing: does it help to let the base turn freely away from the grasp? Random drives (drive.py, which are no function for a learning) for the same motions: cost of the best drive that only goes forwards, with and without the parallel stretch at the grasp; and M0 and M1 together. -> results/labels_why.json"""
    import tables
    import whole as B
    from ee_geometry_rl import config as K
    from ee_geometry_rl.reach import Reach

    from .drive import Drives
    d, L, which = both()
    V, y, W, t0 = Drives(tables.Reach()), L['ok'], K.W, time.time()
    M = B.Given('why', d['pref'], d['ticks'], d['hold'], d['beam'], d['scene'])
    phis, use = F.both_edges(M.scene)
    still, gen, o = F.standing(d['pref'].to(DEV)), torch.Generator(device=DEV).manual_seed(8), []
    tn = (torch.arange(M.live.shape[1], device=DEV) * .1)[None]
    near = (tn >= d['beam'].to(DEV)[:, None] * .01 - .3) & (tn <= d['hold'].to(DEV)[:, None] * .01 + .3)
    for m in range(len(y)):
        tab, r = dict(centre=M.tab['centre'][m], tyaw=M.tab['tyaw'][m], half=M.tab['size'][m] / 2), []
        for ph in (phis[m][use[m]], None):
            _, c = V.sample(M.goal[m], M.live[m], tab, ph, near[m], bool(still[m]), runs=4, gen=gen)
            r.append(float(c.min()) / int(M.live[m].sum()))
        o.append(r)
    o = torch.tensor(o)
    c = lambda v: v.to(DEV)
    a = Reach()(dict(R=[c(d['pref']), c(d['v'])], ticks=c(d['ticks']), tg=c(d['beam']) * .01), {k: c(v) for k, v in d['scene'].items()})
    M0, M1, M3 = -(W['rear'] * d['rear'] / (d['rear'] + 1) + W['deep'] * d['deep'] / (d['deep'] + 1)), -a['M1'].cpu(), -a['M3'].cpu()
    z = lambda v: (v - v.mean()) / v.std()
    S = {'M0': M0, 'M1': M1, 'M3': M3, 'random drives, parallel at the grasp': -o[:, 0], 'random drives, free heading': -o[:, 1], 'M0 + M1, equal spread': z(M0) + z(M1), 'M0 + M3, equal spread': z(M0) + z(M3), 'M0 + random drives, equal spread': z(M0) - z(o[:, 0]), 'length of the motion': -d['ticks'].float(), 'height of the hand, largest': -(d['pref'][..., 2] - d['scene']['top'][:, None]).amax(1), 'speed at the hold': d['v_hold']}
    cost, rk = L['cost'], lambda v: v.argsort().argsort().float()
    out = dict(note=why.__doc__, motions=len(y), found=int(y.sum()), score={k: dict(auc=round(auc(x, y), 3), interval=interval(x, y), minus_M0=interval(x, y, M0), rank_correlation_with_the_cost=round(float(torch.corrcoef(torch.stack((rk(x), rk(-cost))))[0, 1]), 3)) for k, x in S.items()}, conditions_broken_by_the_not_found={k: int(v) for k, v in zip(F.KINDS, (~L['kinds'][~y]).sum(0))})
    json.dump(out, open(HERE / 'results/labels_why.json', 'w'), indent=1)
    print(json.dumps(out, indent=1), round(time.time() - t0), 's')


def where():
    """The best attempts of the motions that were not found: which part is in the table, and when? Time against the beam and the hold. Added to results/labels_why.json"""
    import tables
    import whole as B
    from collision import PARTS
    R, tot, n = tables.Reach(), {}, 0
    for name in ('labels', 'labels_dev'):
        d, L = data(name)[0], torch.load(HERE / f'cache/{name}_BFP.pt', weights_only=False)
        M = B.Given('w', d['pref'], d['ticks'], d['hold'], d['beam'], d['scene'])
        T, h = M.boxes(True)
        x = L['x'].to(DEV)
        for m in (~L['ok']).nonzero()[:, 0].tolist():
            k = int(M.live[m].sum())
            y = x[m, :k]
            W = R.r.stand(y[:, :3], y[:, 3:5].clamp(0, .252))
            q, _ = R.S.box_distance(W, y[:, 5:], y[:, 3:5].clamp(0, .252), (T[m:m + 1].expand(k, -1, -1, -1), h[m:m + 1].expand(k, -1, -1)), each=True)
            t, b, g = torch.arange(k, device=DEV) * .1, float(d['beam'][m]) * .01, float(d['hold'][m]) * .01
            e = (R.r.stand(y[:, :3], y[:, 3:5].clamp(0, .252)) @ R.r.arm(y[:, 5:]))[:, :3, 3] - M.goal[m, :k, :3]
            sec = {'approach': t < b - .3, 'grasp': (t >= b - .3) & (t <= g + .3), 'leaving': t > g + .3}
            n += 1
            for w, o in sec.items():
                for i, p in enumerate(PARTS):
                    tot[w, p] = tot.get((w, p), 0) + int(bool((q[o, i] < 0).any()))
                tot[w, 'any part'] = tot.get((w, 'any part'), 0) + int(bool((q[o] < 0).any()))
                tot[w, 'hand off by more than 1 cm'] = tot.get((w, 'hand off by more than 1 cm'), 0) + int(bool((e[o].norm(dim=1) > .01).any()))
    f = HERE / 'results/labels_why.json'
    out = json.load(open(f))
    out['where the not found ones break it'] = dict(motions=n, **{w: {p: v for (a, p), v in tot.items() if a == w and v} for w in ('approach', 'grasp', 'leaving')})
    json.dump(out, open(f, 'w'), indent=1)
    print(json.dumps(out['where the not found ones break it'], indent=0))


def across():
    """How far does the hand go over the board, and on which side does it leave? Added to results/labels_why.json (looked at after the result)"""
    from ee_geometry_rl import config as K
    d, L, _ = both()
    y, W = L['ok'], K.W
    s, T = d['scene'], torch.arange(d['pref'].shape[1])[None]
    c, n = torch.cos(s['tyaw'])[:, None], torch.sin(s['tyaw'])[:, None]
    e = d['pref'][..., :2] - s['centre'][:, None]
    l = torch.stack((c * e[..., 0] + n * e[..., 1], -n * e[..., 0] + c * e[..., 1]), -1)
    on, late = T < d['ticks'][:, None], T > d['beam'][:, None]
    depth = (s['half'][:, None] - l.abs()).amin(-1)                          # > 0: over the board
    step = d['v'][..., :2].norm(dim=-1) * .01
    a, b = ((((depth > 0) & on & o).float() * step).sum(1) for o in (~late, late))
    M0 = -(W['rear'] * d['rear'] / (d['rear'] + 1) + W['deep'] * d['deep'] / (d['deep'] + 1))
    end = l[torch.arange(len(y)), d['ticks'] - 1]
    first = l[torch.arange(len(y)), (depth > 0).float().argmax(1)]           # where the hand comes over the board
    ax = (s['half'] - first.abs()).argmin(1, keepdim=True)
    other = torch.sign(first.gather(1, ax))[:, 0] * end.gather(1, ax)[:, 0] < -s['half'].gather(1, ax)[:, 0]
    out = dict(note=across.__doc__, leaves_on_the_opposite_side=dict(motions=int(other.sum()), found=int((other & y).sum())), others=dict(motions=int((~other).sum()), found=int((~other & y).sum())), way_over_the_board_after_the_beam_m=dict(found=[round(float(v), 2) for v in b[y].quantile(torch.tensor([.1, .5, .9]))], not_found=[round(float(v), 2) for v in b[~y].quantile(torch.tensor([.1, .5, .9]))]),
               auc={k: [round(auc(x, y), 3), interval(x, y), interval(x, y, M0)] for k, x in {'way over the board after the beam': -b, 'way over the board, all': -(a + b), 'M0': M0}.items()})
    f = HERE / 'results/labels_why.json'
    r = json.load(open(f))
    r['over the board'] = out
    json.dump(r, open(f, 'w'), indent=1)
    print(json.dumps(out, indent=0))


if __name__ == '__main__':
    if sys.argv[1] == 'solve':
        torch.save(F.solve_set(data(sys.argv[2])[1], True, old=None, log=sys.argv[2]), HERE / f'cache/{sys.argv[2]}_BFP.pt')
    elif sys.argv[1] == 'tilt':
        d, _ = data('labels_dev')
        i = torch.cat([(d['side'] == j).nonzero()[:, 0][torch.randperm(int((d['side'] == j).sum()), generator=torch.Generator().manual_seed(1))[:n]] for j, n in enumerate((8, 12, 12))]).sort().values
        R = {}
        for deg in (0, 10, 20):
            e, _ = tilted(d, i, deg)
            R[deg] = F.solve_set({k: e[k] for k in ('pref', 'ticks', 'beam', 'hold', 'scene')}, True, old=None, pitch=True, log=f'pitch {deg}')
            torch.save(dict(item=i, runs=R), HERE / 'cache/labels_tilt.pt')
    else:
        globals()[sys.argv[1]]()
