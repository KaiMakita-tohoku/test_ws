"""Simulator and figures of forward.py (rules: knowledge/tasks/ee_forward.md, 1.1)."""
import json
import math

import torch

from . import HERE
from . import forward as F
from . import plans as PL
from . import resolve as Q
from .report import measure

SIDES, DEV, NAMES = PL.SIDES, 'cuda:0', ('B', 'BN', 'BF', 'BFP')
q3 = lambda z: [round(float(v), 3) for v in z.float().quantile(torch.tensor([.1, .5, .9]))] if len(z) else None


def plans():
    """{name: figures of on_curve and x, 64 rows}."""
    out = {'B': torch.load(HERE / 'cache/forward_old.pt', weights_only=False)['B']}
    out['B']['ok'] = out['B']['kinds'][:, :13].all(1)
    for c in NAMES[1:]:
        p = [torch.load(HERE / f'cache/forward_{c}_{k}.pt', weights_only=False) for k in ('pilot', 'rest')]
        i = torch.cat([z['item'] for z in p]).argsort()
        K = max(z['x'].shape[1] for z in p)
        f = lambda z: torch.nn.functional.pad(z, (0, 0, 0, K - z.shape[1]), mode='replicate') if z.dim() == 3 and z.shape[1] < K else z
        out[c] = {k: torch.cat([f(z[k]) for z in p])[i] for k in p[0] if k != 'item'}
    return out


def together():
    d, X = F.chosen(), plans()
    m, n, K = len(NAMES), 64, d['x'].shape[1]
    f = lambda z: torch.nn.functional.pad(z, (0, 0, 0, K - z.shape[1]), mode='replicate') if z.shape[1] < K else z[:, :K]
    rep = lambda v: v.repeat(m, *([1] * (v.dim() - 1)))
    return {k: rep(v) if torch.is_tensor(v) else {h: rep(z) for h, z in v.items()} if isinstance(v, dict) else v * m for k, v in d.items()} | dict(x=PL.smooth(torch.cat([f(X[c]['x']) for c in NAMES]), rep(d['last']))), X


def follow(shape):
    from . import robot as R
    from . import track as T
    R.SHAPE = shape
    T.run(data=together()[0], out=f'forward_followed_{shape}', hand=True), T.finish()


def rolling(X, d):
    """Signed speed of the base in the simulator, 0.1 s mean, over the whole motion."""
    v = torch.nn.functional.avg_pool1d(torch.nn.functional.pad(X['v'][:, None], (5, 5), mode='replicate'), 11, 1)[:, 0]
    t = torch.arange(1, v.shape[1] + 1)[None] * .01
    on = t <= d['last'][:, None] * PL.H
    st = F.standing(d['pref'])
    judge = on & ~(st[:, None] & (t < F.START))
    slowest = torch.where(judge, v, 9.).amin(1)
    turns = torch.tensor([float((z[1:] != z[:-1]).sum()) for z in (torch.sign(a[o & (a.abs() > .05)]) for a, o in zip(v, on))])
    return dict(slowest_all=slowest, rolls_on=slowest >= .1, turns=turns, mean=(v * on).sum(1) / on.sum(1))


def report():
    d, P = together()
    side = d['side'][:64]
    out = dict(note=F.__doc__, condition=dict(least_speed=F.SLOWEST, parallel_deg=F.TOL, extra_allowance_deg=0, friction=Q.LIMIT, least_load_N=Q.LEAST), plans={}, simulator={})
    pairs = lambda a, b: dict(both=int((a & b).sum()), only_first=int((a & ~b).sum()), only_second=int((~a & b).sum()))
    for c in NAMES:
        z = P[c]
        ok = z['ok']
        out['plans'][c] = dict(found=int(ok.sum()), of=64, by_side={s: [int((ok & (side == j)).sum()), int((side == j).sum())] for j, s in enumerate(SIDES)}, keeps_forward_too=int(z['kinds'][:, :14].all(1).sum()), conditions={k: int(v) for k, v in zip(F.KINDS, z['kinds'].sum(0))},
                                **{g: {k: q3(z[k][w]) for k in ('mean_speed', 'slowest', 'need', 'least', 'angle', 'wheel_speed', 'wheel_torque', 'table', 'position')} for g, w in (('all', torch.ones(64, dtype=torch.bool)), ('found ones', ok))})
    if (HERE / 'cache/forward_old.pt').exists():
        O = torch.load(HERE / 'cache/forward_old.pt', weights_only=False)
        out['old solutions on the curve'] = {c: dict(all_but_forward=int(O[c]['kinds'][:, :13].all(1).sum()), forward_too=int(O[c]['kinds'][:, :14].all(1).sum())) for c in O}
    rows = {}
    for shape in ('ball', 'cylinder'):
        f = HERE / f'cache/forward_followed_{shape}.pt'
        if not f.exists():
            continue
        X = torch.load(f, weights_only=False)
        m, _ = measure(X, d, X['item'])
        r = rolling(X, d)
        phi = P['BFP']['phi']
        h = X['base'][..., 2]
        t = torch.arange(1, h.shape[1] + 1)[None]
        near = (t >= d['beam'][:, None] - 30) & (t <= d['hold'][:, None] + 30)
        e = torch.where(near, F.half_turn(h - phi.repeat(len(NAMES))[:, None]).abs() / F.D, 0.).amax(1)
        S = out['simulator'][shape] = {}
        for c, a in enumerate(NAMES):
            i, ok = torch.arange(64) + 64 * c, P[a]['ok']
            rows[shape, a] = {k: v[i] for k, v in (m | r).items()}

            def some(w):
                j = i[w]
                if not len(j):
                    return dict(motions=0)
                return dict(motions=len(j), **{k: int(m[k][j].sum()) for k in ('success', 'upright', 'good_tcp', 'grasped', 'no_stop')}, success_and_rolls_on_all_the_way=int((m['success'] & r['rolls_on'])[j].sum()), rolls_on_all_the_way=int(r['rolls_on'][j].sum()), changes_of_direction=q3(r['turns'][j]), slowest_all_the_way=q3(r['slowest_all'][j]), mean_speed=q3(r['mean'][j]), tcp_grasp_mm=q3(1000 * m['tcp_grasp'][j]), yaw_grasp_deg=q3(m['yaw_grasp'][j]), tilt_grasp_deg=q3(m['tilt'][j]), base_grasp_mm=q3(1000 * m['base_grasp'][j]), angle_to_the_edge=q3(e[j]), touches_itself=int((m['itself'][j] < 0).sum()), touches_table=int((m['table'][j] < 0).sum()), touches_by_part={n: int(v) for n, v in zip(part_names(), (m['touches_part'][j] < 0).sum(0)) if v})
            S[a] = dict(all=some(torch.ones(64, dtype=torch.bool)), found=some(ok), not_found=some(~ok), **{s: some(side == j) for j, s in enumerate(SIDES)})
            why = {}
            for k in (ok & ~rows[shape, a]['success']).nonzero()[:, 0].tolist():
                z = {n: rows[shape, a][n][k] for n in ('upright', 'good_tcp', 'grasped')}
                why.setdefault(next((n for n, v in z.items() if not v), 'no_stop'), []).append(k)
            S[a]['found, first reason of the failures'] = why
        S['success, pairs'] = {f'{a} | {b}': pairs(rows[shape, a]['success'], rows[shape, b]['success']) for a, b in (('B', 'BN'), ('BN', 'BF'), ('B', 'BF'), ('BF', 'BFP'))}
    json.dump(out, open(HERE / 'results/forward.json', 'w'), indent=1)
    torch.save(dict(rows=rows), HERE / 'cache/forward_measured.pt')
    for a, o in out['plans'].items():
        print('PLAN', a, json.dumps(o))
    print(out.get('old solutions on the curve'))
    for s, S in out['simulator'].items():
        for a, o in S.items():
            print('SIM', s, a, json.dumps(o))


def part_names():
    from collision import PARTS
    return list(PARTS)
