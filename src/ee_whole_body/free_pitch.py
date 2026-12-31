"""Should the whole body choose the pitch? The same 128 motions (place, yaw, time), searched with a range of pitch instead of a planned one (rules: knowledge/tasks/ee_pitch.md, 10).

  python -m ee_whole_body.free_pitch time                 -> seconds for 16 motions of P1 and P2, nothing kept
  python -m ee_whole_body.free_pitch search P1|P2 NAME    -> cache/bf_<NAME>+<P>_own.pt
  python -m ee_whole_body.free_pitch merge NAME           -> cache/bf_<NAME>+<P>.pt: a solution of one way that keeps all conditions of another one counts there too
  python -m ee_whole_body.standard follow <NAME>+P1       -> the whole robot in the simulator
  python -m ee_whole_body.free_pitch report NAME          -> results/free_pitch.json, figures/free_pitch.png"""
import json
import math
import sys
import time

import torch

from . import HERE
from . import forward as F
from . import plans as PL
from . import standard as S

DEV, D = 'cuda:0', math.pi / 180
SPEC = dict(P1=((-5., 5.), (0., 5.)), P2=((-30., 30.), (0., 5.)))            # approach and leaving, grasp; roll +-5 deg in both
KEYS = ('pref', 'ticks', 'beam', 'hold', 'scene')


def given(name, rows=None):
    """The motions that could be searched, with the solution of P0 as the first beginning."""
    d, _, _ = S.motions(name)
    L = torch.load(HERE / f'cache/bf_{name}.pt', weights_only=False)
    i = L['item'] if rows is None else L['item'][rows]
    return S.some({k: d[k] for k in KEYS}, i) | dict(old=L['x'] if rows is None else L['x'][rows]), i


def solve(p, name, rows=None, log=''):
    e, i = given(name, rows)
    return F.solve_set(e, False, old='old', pitch='range', spec=SPEC[p], log=p + log) | dict(item=i)


def search(p, name):
    torch.save(solve(p, name), HERE / f'cache/bf_{name}+{p}_own.pt')


def judge(x, name, p):
    """Solutions x [n, K, 10] of the motions of `given` under the conditions of p."""
    import whole as B
    from .dynamics import Ground
    R = B.tables.Reach()
    P = F.make(Ground(R.r), R, 'range')
    P.ground = Ground(R.r)
    e, _ = given(name)
    out = []
    for a in range(0, len(x), 64):
        s = slice(a, a + 64)
        z = {k: ({h: v[s] for h, v in e[k].items()} if k == 'scene' else e[k][s].to(DEV)) for k in KEYS}
        M = B.Given('j', z['pref'], z['ticks'], z['hold'], z['beam'], z['scene'])
        last, tb, th = M.live.sum(1) - 1, z['beam'][:, None] * .01, z['hold'][:, None] * .01
        K = M.live.shape[1]
        out.append({k: v.cpu() for k, v in F.on_curve(P, x[s, :K].to(DEV), last, lambda t: F.path_at(z['pref'], z['ticks'], t), M.boxes(True), F.both_edges(M.scene)[0][:, 0], lambda t: (t >= tb - .3) & (t <= th + .3), F.standing(z['pref']), None, True, within=lambda t: F.bounds(SPEC[p], t, z['beam'], z['hold'])).items()})
    return {k: torch.cat([o[k] for o in out]) for k in out[0]}


def merge(name):
    X = dict(P0=torch.load(HERE / f'cache/bf_{name}.pt', weights_only=False), **{p: torch.load(HERE / f'cache/bf_{name}+{p}_own.pt', weights_only=False) for p in SPEC})
    for p in SPEC:
        o = {k: v.clone() for k, v in X[p].items()}
        o['taken_from'] = torch.full((len(o['ok']),), int(p[1]))
        n = [int(o['ok'].sum())]
        for q in (r for r in X if r != p):
            j = judge(X[q]['x'], name, p)
            n.append((q, 'keeps all of ' + p, int(j['ok'].sum())))
            w = j['ok'] & ~o['ok']
            for k in o:
                if k == 'x':
                    o[k][w] = X[q]['x'][w]
                elif k == 'taken_from':
                    o[k][w] = int(q[1])
                elif k in j:
                    o[k][w] = j[k][w].to(o[k].dtype)
        torch.save(o, HERE / f'cache/bf_{name}+{p}.pt')
        print(p, 'own', n, 'together', int(o['ok'].sum()))


def measure_time(name='G_g2_25'):
    for p in SPEC:
        t = time.time()
        r = solve(p, name, torch.arange(0, 122, 8), ' 16 motions')
        print('TIME', p, round(time.time() - t), 's; found', int(r['ok'].sum()), 'P0 there', int(torch.load(HERE / f'cache/bf_{name}.pt', weights_only=False)['ok'][torch.arange(0, 122, 8)].sum()), {k: [round(float(v), 1) for v in (r[k] / D).quantile(torch.tensor([.1, .5, .9]))] for k in ('pitch_over', 'roll_over', 'pitch_rate', 'pitch_acceleration', 'pitch_jerk')}, 'kept', r['pitch_kinds'].sum(0).tolist(), {k: int(v) for k, v in zip(F.KINDS, r['kinds'].sum(0))}, flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'report':
        from .free_pitch_report import report
        report(*sys.argv[2:])
    else:
        dict(time=measure_time, search=search, merge=merge)[sys.argv[1]](*sys.argv[2:])
