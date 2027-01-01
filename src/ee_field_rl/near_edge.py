"""The object at or near the edge of the board: definition for any outline, and a further look at the STORED results of V4, V7, V8. No training, no simulator, nothing of n2 / n3 is changed. Rules: knowledge/tasks/ee_field_edge.md, 2.

  python -m ee_field_rl.near_edge table     every measure by gap between object and edge, groups, pairs  -> results/edge_table.json
  python -m ee_field_rl.near_edge object    what happens to the object there, evaluation and last rounds of the training -> results/edge_object.json
  python -m ee_field_rl.near_edge alpha     why the gripper is turned 50 deg against the travel -> results/edge_alpha.json
  python -m ee_field_rl.near_edge sense     how much the planned grasp of V8 changes when the board is known less well (network and curve only) -> results/edge_sense.json
  python -m ee_field_rl.near_edge figure    -> results/figures/edge_*.png"""
import json
import math
import sys

import torch

from ee_geometry_rl import config as K

from . import config as F
from . import n3
from . import outline as O
from . import passage as A
from . import place as L
from . import trajectory as T
from .n2 import est
from .passage import DEV, q3

ZONES = dict(E1=(0., 0.), E2=(.005, .005), E3a=(.005, .010), E3b=(.010, .020))   # m between the outline of the object and that of the board
NEAR = ('E1', 'E2', 'E3')
LIMIT = 50.


# ------------------------------------------------------------------ definition, any outline
def gap(o, p, d):
    """Shortest level distance [N] between the outline of an upright cylinder at p [N, 2], diameter d, and the outline of the board. < 0: part of its bottom is not carried."""
    return -o.sdf(p[:, None])[:, 0] - d / 2


def put(o, p, d, room, out=None):
    """The object `room` [N] from the edge next to p (or along `out`): everywhere at least `room` from any edge, so corners and hollows cannot take the support away. -> place, normal of the edge, valid [N]"""
    x, n, _, moved = O.beside(o, p, d / 2 + room, torch.zeros_like(room), out)
    return x, n, torch.isfinite(moved) & ((gap(o, x, d) - room).abs() < 2e-4)


def zones(g, e=None):
    """Masks [N] of a stored place e by the real gap. E0 and E1, E2 stay as they are (checked), E3 is split."""
    near = lambda a: bool(((g - a).abs() < 2e-5).all())
    if e == 'E3':
        assert bool(((g > .005 - 1e-5) & (g < .020 + 1e-5)).all())
        return dict(E3a=g < .010, E3b=g >= .010)
    assert e == 'E0' or near(ZONES[e][0]), e
    return {e: torch.ones(len(g), dtype=torch.bool)}


def gaps(e):
    s = L.scene(e)
    return gap(O.rectangle(s), s['obj'][:, :2], s['d']).cpu()


# ------------------------------------------------------------------ table
SHARES = ('grasp', 'taken_in', 'to_the_exit_0.2', 'to_the_exit_0.5', 'to_the_exit_0.75', 'main', 'short_cut', 'short_cut_whole', 'table_contact', 'moved_before_the_beam', 'sunk_more_than_2_mm', 'thrown_or_dropped', 'fell', 'not_allowed')
NUMBERS = ('detour_until_the_grasp_m', 'detour_behind_the_grasp_m', 'v_beam', 'slowest', 'seconds', 'jerk', 'jerk_yaw', 'jerk_pitch')
OBJECT = ('pushed_mm', 'sunk')


def everything():
    """{version: {place: (shares, numbers)}}"""
    from . import n3_report as R
    X = {}
    for v in R.SETS:
        X[v] = {}
        for e in R.PLACES:
            o, n, f = R.one(v, e)
            Z = R.events_of(v, e)
            o |= dict(taken_in=Z['kind'] == 0, thrown_or_dropped=Z['kind'] == 3)
            ran = Z['ran']
            X[v][e] = (o, n | {k: torch.where(ran, Z[k].float(), torch.nan) for k in OBJECT})
    return X


def masked(x, m):
    """est of the starts in m, or only their number."""
    return est(x[m].float()) if int(m.sum()) >= 20 else None


def paired(a, b, m):
    d = (a - b)[m]
    d = d[torch.isfinite(d)]
    return [round(float(d.mean()), 3), round(1.96 * float(d.std()) / len(d) ** .5, 3), len(d)] if len(d) >= 20 else None


def groups():
    from .n2_report import classes
    d = 1000 * L.scene('E0')['d'].cpu()
    return {k: v for k, v in classes().items()} | {f'diameter_{a}_{b}_mm': (d >= a) & (d < b) for a, b in ((30, 35), (35, 40), (40, 45), (45, 51))}


def table():
    X, V = everything(), ('V4', 'V7', 'V8')
    G = {e: gaps(e) for e in n3.PLACES}
    Z = {z: (e, m) for e in n3.PLACES for z, m in zones(G[e], e).items()}
    out = dict(note=__doc__.split('\n')[0] + ' % of all starts of the group +- 95 %, unit: start; numbers: 10 50 90 % of the motions held to the exit (object: of those that were run)', zones={}, near_edge={}, groups={}, place_effect={}, by_zone_and_diameter={})
    kept = lambda v, e: X[v][e][0]['held_to_the_exit']
    for z, (e, m) in Z.items():
        q = out['zones'][z] = dict(starts=int(m.sum()), gap_mm=q3(1000 * G[e][m], 2))
        for v in V:
            o, n = X[v][e]
            q[v] = dict(shares={k: masked(o[k], m) for k in SHARES}, numbers={k: q3(n[k][m & kept(v, e)], 3) for k in NUMBERS} | {k: q3(n[k][m & torch.isfinite(n[k])], 2) for k in OBJECT})
        for a, b in (('V8', 'V4'), ('V8', 'V7')):
            both = m & kept(a, e) & kept(b, e)
            q[f'{a} - {b}'] = dict(shares={k: est((X[a][e][0][k].float() - X[b][e][0][k].float())[m]) for k in SHARES}, numbers={k: paired(X[a][e][1][k], X[b][e][1][k], both) for k in NUMBERS})
    mean = lambda v, k: torch.stack([X[v][e][0][k].float() for e in NEAR]).mean(0)      # [128]: E1, E2, E3 of the same start
    every = torch.ones(128, dtype=torch.bool)
    out['near_edge'] = dict(starts=128, places=NEAR, **{v: {k: est(mean(v, k)) for k in SHARES} for v in V}, **{f'V8 - {b}': {k: est(mean('V8', k) - mean(b, k)) for k in SHARES} for b in ('V4', 'V7')})
    for g, m in groups().items():
        out['groups'][g] = dict(starts=int(m.sum()), **{v: {k: masked(mean(v, k), m) for k in SHARES} for v in V}, **{f'V8 - {b}': {k: masked(mean('V8', k) - mean(b, k), m) for k in SHARES} for b in ('V4', 'V7')},
                                numbers={v: {k: q3(torch.cat([X[v][e][1][k][m & kept(v, e)] for e in NEAR]), 3) for k in NUMBERS} for v in V})
        if g.startswith('diameter'):
            out['by_zone_and_diameter'][g] = {z: dict(starts=int((m & w).sum()), **{v: {k: int(X[v][e][0][k][m & w].sum()) for k in ('grasp', 'taken_in', 'moved_before_the_beam', 'sunk_more_than_2_mm', 'thrown_or_dropped')} for v in V}) for z, (e, w) in Z.items()}
    for v in V:                                                              # the same start with the object moved to the edge
        out['place_effect'][v] = {f'{e} - E0': dict(shares={k: est(X[v][e][0][k].float() - X[v]['E0'][0][k].float()) for k in SHARES}, numbers={k: paired(X[v][e][1][k], X[v]['E0'][1][k], kept(v, e) & kept(v, 'E0')) for k in NUMBERS}) for e in NEAR}
    # spread over the starts: how exact 2,048 starts would be
    half = lambda x, n=2048: round(100 * 1.96 * float(x.float().std()) / n ** .5, 2)
    four = lambda v, k: torch.stack([X[v][e][0][k].float() for e in n3.PLACES]).mean(0)
    out['half_width_with_2048_starts'] = {n: {k: dict(V8=half(f('V8', k)), **{f'V8 - {b}': half(f('V8', k) - f(b, k)) for b in ('V4', 'V7')}) for k in ('main', 'grasp', 'taken_in', 'short_cut', 'sunk_more_than_2_mm', 'moved_before_the_beam')} for n, f in dict(E0_to_E3=four, near_edge=mean, only_E1=lambda v, k: X[v]['E1'][0][k].float()).items()}
    json.dump(out, open(F.RESULTS / 'edge_table.json', 'w'), indent=1)
    for k in SHARES:
        print(f'{k:24s}', {z: [out['zones'][z][v]['shares'][k][0] for v in V] for z in Z}, 'near', [out['near_edge'][v][k] for v in V], out['near_edge']['V8 - V4'][k], out['near_edge']['V8 - V7'][k], 'E1-E0', out['place_effect']['V8']['E1 - E0']['shares'][k])
    for k in (*NUMBERS, *OBJECT):
        print(f'{k:26s}', {z: [out['zones'][z][v]['numbers'][k] for v in V] for z in Z}, k in NUMBERS and out['place_effect']['V8']['E1 - E0']['numbers'][k])
    for g, q in out['groups'].items():
        print(g, q['starts'], {k: [q[v][k] and q[v][k][0] for v in V] for k in ('main', 'grasp', 'taken_in', 'to_the_exit_0.5', 'short_cut', 'sunk_more_than_2_mm')})
    print(json.dumps(out['by_zone_and_diameter'])), print(json.dumps(out['half_width_with_2048_starts']))


# ------------------------------------------------------------------ object
def angle_out(travel, n):
    """deg between the direction of travel and the outward normal: 0 leaves the board, 180 goes onto it."""
    return torch.acos((torch.cos(travel) * n[:, 0] + torch.sin(travel) * n[:, 1]).clamp(-1, 1)) / A.D


def support(v, e):
    """From the series, per start: does the board still carry the object when both fingers touch it?"""
    from . import n3_report as R
    r, w, u = R.SETS[v]
    s, c, p = A.load(r, u, w, e)
    Z, S, j, f = R.events_of(v, e), p['series'], p['judged'], c['some']
    o, X, P, V = O.rectangle(s), S['obj'].to(DEV).float(), S['p'].to(DEV).float(), S['v'].to(DEV).float()
    N, t = torch.arange(len(X), device=DEV), torch.arange(X.shape[1], device=DEV)[None]
    b = torch.where(f, j['beam'].long(), -1).to(DEV)
    both = torch.where(f, torch.where(j['both'] >= 0, j['both'], j['hold']).long(), -1).to(DEV)
    out = (o.sdf(X[..., :2]) > 0) & (t < c['ticks'].to(DEV)[:, None])        # middle of the object beyond the edge: nothing carries it but the gripper
    first = torch.where(out.any(1), out.float().argmax(1), 10 ** 6)
    ok = (b >= 0) & (both >= 0)
    lost = ok & (first < both)
    dt = ((both - first).clamp_min(0) * K.DT)
    z = lambda i: X[N, i.clamp(0, X.shape[1] - 1), 2]
    drop = z(first) - z(both)
    fall = torch.where(lost & (dt > .015), drop / (4.905 * dt.square()).clamp_min(1e-9), torch.nan)
    at = b.clamp_min(0)
    sp = V[N, at, :2].norm(dim=-1)
    travel = torch.atan2(V[N, at, 1], V[N, at, 0])
    d = X[N, first.clamp_max(X.shape[1] - 1)] - P[N, first.clamp_max(X.shape[1] - 1), :3]
    yaw = P[N, first.clamp_max(X.shape[1] - 1), 3]
    a, l = yaw.cos() * d[:, 0] + yaw.sin() * d[:, 1], -yaw.sin() * d[:, 0] + yaw.cos() * d[:, 1]
    g = lambda x: x.cpu()
    return Z | {k: g(x) for k, x in dict(off_before_the_beam=(b >= 0) & (first < b), off_before_both=lost, free_fall=fall, unsupported_s=torch.where(lost, dt, torch.nan), outwards_deg=torch.where(b >= 0, angle_out(travel, s['edge_n']), torch.nan), speed=torch.where(b >= 0, sp, torch.nan),
                                                     between_when_it_leaves=lost & (a.abs() < .0375) & (l.abs() < .036)).items()} | dict(touched_before=torch.nan_to_num(Z['pushed_mm']) > .2)


BINS = dict(outwards_deg=(0, 45, 75, 105, 135, 181), speed=(0, .75, 1., 1.25, 9), diameter=(0, 35, 40, 45, 99), alpha=(0, 15, 30, 40, 49, 91))


def rates(Z, m):
    n = lambda x: round(100 * float(x[m].float().mean()), 1)
    o = dict(motions=int(m.sum()), grasp=n(Z['grasp']), sunk=n(Z['sunk'] > 2), pushed=n(Z['pushed_mm'] > 2))
    return o | ({'off_before_both': n(Z['off_before_both'])} if 'off_before_both' in Z else {})


def rounds():
    """V8, rounds 21 .. 25 of the training, 4,096 drawn motions each: many more motions at the edge, without series."""
    import train5 as T5
    from .train import drawn
    o = []
    for u in range(20, 25):
        z = torch.load(F.CACHE / f'n3_rounds/{u}.pt', map_location='cpu', weights_only=False)['rounds']['V8']
        s = drawn(F.VARIANTS['V8'], T5.ready(torch.load(K.OLD_CACHE / z['starts'][0], weights_only=False)[z['starts'][1]]), u)
        rep = lambda x: x.cpu().repeat_interleave(K.GROUP, 0)
        j, al = z['judged'], z['alpha']
        o.append(dict(ran=z['fine'], grasp=z['fine'] & j['held_after'].bool(), pushed_mm=torch.nan_to_num(j['pushed_mm']), sunk=torch.nan_to_num(j['sunk_mm']), speed=j['v_beam'], diameter=1000 * rep(s['d']), alpha=al.abs() / A.D, gap=rep(gap(O.rectangle(s), s['obj'][:, :2], s['d'])),
                      outwards_deg=angle_out(z['grasp'][:, 3] + al, rep(s['edge_n'])), start=torch.arange(len(al)) // K.GROUP + 512 * (u - 20)) | {f'r_{k}': v for k, v in z['part'].items()} | dict(r=z['r']))
    return {k: torch.cat([q[k] for q in o]) for k in o[0]}


def logit(Z, m):
    """Which of speed, diameter, alpha, direction goes with sinking over 2 mm when the others are kept? Standardised coefficients, 95 % by drawing whole starts again (200 times)."""
    y = (Z['sunk'][m] > 2).double()
    X = torch.stack([Z['speed'][m], Z['diameter'][m], Z['alpha'][m], torch.cos(Z['outwards_deg'][m] * A.D)], 1).double()
    X = torch.cat(((X - X.mean(0)) / X.std(0), torch.ones(len(y), 1)), 1)
    g = Z['start'][m]

    def fit(w):
        b = torch.zeros(5, dtype=torch.double)
        for _ in range(12):
            p = torch.sigmoid(X @ b)
            H = (X * (w * p * (1 - p))[:, None]).T @ X + 1e-3 * torch.eye(5)
            b = b + torch.linalg.solve(H, X.T @ (w * (y - p)) - 1e-3 * b)
        return b[:4]
    u, i = g.unique(return_inverse=True)
    gen = torch.Generator().manual_seed(0)
    B = torch.stack([fit(torch.bincount(torch.randint(len(u), (len(u),), generator=gen), minlength=len(u)).double()[i]) for _ in range(200)])
    b = fit(torch.ones(len(y), dtype=torch.double))
    return {k: [round(float(x), 2) for x in (b[h], *B[:, h].quantile(torch.tensor([.025, .975], dtype=torch.double)))] for h, k in enumerate(('speed', 'diameter', 'alpha', 'outwards (cos)'))}


def object():
    from . import n3_report as R
    out = dict(note='% of the motions that were run', evaluation={}, training_V8={})
    for v in R.SETS:
        Q = {e: support(v, e) for e in R.PLACES}
        q = out['evaluation'][v] = {}
        Z = {z: {k: x[m] for k, x in Q[e].items()} for e in R.PLACES for z, m in zones(gaps(e), e).items()}
        Z['near'] = {k: torch.cat([Q[e][k] for e in NEAR]) for k in Q['E0']}
        for z, x in Z.items():
            m = x['ran']
            fin = lambda y, w: q3(y[w][torch.isfinite(y[w])], 3) if int(torch.isfinite(y[w]).sum()) > 2 else None
            lost, fell = m & x['off_before_both'], m & x['grasp'] & (x['sunk'] > 2)
            q[z] = dict(motions=int(m.sum()), **{R.KINDS[i]: int((x['kind'][m] == i).sum()) for i in range(5)}, touched_before_the_beam=int((m & x['touched_before']).sum()), off_the_board_before_the_beam=int((m & x['off_before_the_beam']).sum()), off_the_board_before_both_fingers=int(lost.sum()), of_these_between_the_fingers=int((lost & x['between_when_it_leaves']).sum()),
                        of_these_held=int((lost & x['grasp']).sum()), of_these_sunk=int((lost & (x['sunk'] > 2)).sum()), sunk_though_still_carried=int((m & (x['sunk'] > 2) & ~x['off_before_both']).sum()), unsupported_s=fin(x['unsupported_s'], m), free_fall_of_all_unsupported=fin(x['free_fall'], m), free_fall_of_those_that_sank=fin(x['free_fall'], fell), sunk_mm_of_those=fin(x['sunk'], fell), outwards_deg=fin(x['outwards_deg'], m),
                        first_touch_in_front_of_the_tips=int((m & (x['where'] == 0)).sum()), first_touch_at_the_root=int((m & (x['where'] == 2)).sum()), table=int((m & x['table']).sum()))
        q['near_by'] = {k: {f'{a} .. {b}': rates(Z['near'], w) for a, b in zip(e, e[1:]) if int((w := Z['near']['ran'] & (Z['near'][k] >= a) & (Z['near'][k] < b)).sum()) >= 10} for k, e in BINS.items()}
        print('==', v)
        for z in Z:
            print('  ', z, json.dumps(q[z]))
        print('  near by', json.dumps(q['near_by']))
    Z = rounds()
    for z, m in dict(E1=Z['gap'] < 1e-4, E2=(Z['gap'] - .005).abs() < 1e-5, E3a=(Z['gap'] > .00501) & (Z['gap'] < .010), E3b=(Z['gap'] >= .010) & (Z['gap'] < .02001)).items():      # includes the few starts drawn that near by themselves
        m = m & Z['ran']
        out['training_V8'][z] = rates(Z, m) | dict(starts=int(Z['start'][m].unique().numel()), by={k: {f'{a} .. {b}': rates(Z, w) for a, b in zip(e, e[1:]) if int((w := m & (Z[k] >= a) & (Z[k] < b)).sum()) >= 30} for k, e in BINS.items()}, sinking_goes_with=logit(Z, m))
        if z == 'E1':
            out['training_V8'][z]['speed_and_diameter'] = {f'{a} .. {b} m/s, {c} .. {d} mm': rates(Z, w) for a, b in zip(BINS['speed'], BINS['speed'][1:]) for c, d in zip(BINS['diameter'], BINS['diameter'][1:]) if int((w := m & (Z['speed'] >= a) & (Z['speed'] < b) & (Z['diameter'] >= c) & (Z['diameter'] < d)).sum()) >= 30}
        print('training V8', z, json.dumps(out['training_V8'][z]))
    json.dump(out, open(F.RESULTS / 'edge_object.json', 'w'), indent=1)


# ------------------------------------------------------------------ alpha
def alpha():
    """alpha = travel - yaw at the grasp. beta: travel against the inward normal, gamma: yaw against it (0: the gripper looks straight onto the board, its rear is outside)."""
    from . import n3_report as R
    out = dict(note=alpha.__doc__, evaluation={}, rounds={})
    for v, (r, w, u) in R.SETS.items():
        q = out['evaluation'][v] = {}
        for e in R.PLACES:
            s, c, p = A.load(r, u, w, e)
            f = c['some']
            tg = (c['t_grasp'] / K.DT).round().long().clamp(1, c['motion']['pref'].shape[1]) - 1
            i = torch.arange(128)
            yaw, al = c['motion']['pref'][i, tg, 3], c['alpha']
            inw = torch.atan2(-s['edge_n'][:, 1], -s['edge_n'][:, 0]).cpu()
            g, b = T.wrap(yaw - inw), T.wrap(yaw + al - inw)
            ex = (s['region'] - s['obj'][:, :2]).cpu()
            turn = T.wrap(torch.atan2(ex[:, 1], ex[:, 0]) - (yaw + al))      # still to turn from the travel at the grasp to the exit
            raw = c['action'][:, T.N_ALPHA]
            big = f & (al.abs() / A.D >= 49)
            m = f & (al.abs() / A.D > 15)
            q[e] = dict(alpha_size=q3(al.abs()[f] / A.D, 1), at_the_limit=int(big.sum()), of_these_the_network_asks_for_more=int((big & (raw.abs() > 1)).sum()), asked_deg=q3(raw.abs()[big] * LIMIT, 1) if int(big.sum()) > 3 else None, travel_against_inward_normal=q3(b.abs()[f] / A.D, 1), yaw_against_inward_normal=q3(g.abs()[f] / A.D, 1), at_the_limit_travel=q3(b.abs()[big] / A.D, 1) if int(big.sum()) > 3 else None, at_the_limit_yaw=q3(g.abs()[big] / A.D, 1) if int(big.sum()) > 3 else None,
                        yaw_nearer_to_the_normal_than_the_travel=[int((m & (g.abs() < b.abs())).sum()), int(m.sum())], alpha_turned_towards_the_exit=[int((m & (torch.sign(al) == torch.sign(turn))).sum()), int(m.sum())], rear_over_the_board_if_yaw_were_the_travel=round(100 * float((b.abs()[big] / A.D > 90).float().mean()), 1) if int(big.sum()) > 3 else None)
            print(v, e, json.dumps(q[e]))
    # the same start, eight drawn motions: what does the reward pay for more alpha?
    Z = rounds()
    m = Z['ran'] & Z['grasp']
    st, n = Z['start'], 512 * 5
    cnt = torch.bincount(st[m], minlength=n).double()
    use = m & (cnt[st] >= 4)
    def within(x):
        x = x.double()
        return (x - (torch.zeros(n, dtype=torch.double).index_add(0, st[use], x[use]) / cnt.clamp_min(1))[st])[use]
    a = within(Z['alpha'] / 10)
    for zone, w in dict(all=torch.ones_like(use), near_edge=Z['gap'] < .0201).items():
        k = w[use]
        sl = lambda y: float((a[k] * y[k]).sum() / a[k].square().sum())
        o = out['rounds'][zone] = dict(motions=int(k.sum()), starts=int(st[use][k].unique().numel()), reward_per_10_deg_more_alpha={})
        for c in ('r', *(x for x in Z if x.startswith('r_') and x not in ('r_grasp', 'r_not_allowed'))):
            y = within(Z[c])
            b = sl(y)
            e = a * (y - b * a)
            se = float(torch.zeros(n, dtype=torch.double).index_add(0, st[use][k], e[k]).square().sum() ** .5 / a[k].square().sum())
            o['reward_per_10_deg_more_alpha'][c] = [round(b, 5), round(1.96 * se, 5)]
        print(zone, json.dumps(o))
    json.dump(out, open(F.RESULTS / 'edge_alpha.json', 'w'), indent=1)


# ------------------------------------------------------------------ less exact knowledge of the board
def sense():
    """Only what the network is told is changed; the scene stays. Says how far the plan moves, not whether the grasp still works."""
    import train5 as T5
    from . import policy as PO
    from .train import observe
    z = torch.load(F.CACHE / 'n3_V8_u25.pt', map_location=DEV, weights_only=False)
    a, form = PO.load(z)
    C, s = F.VARIANTS['V8'], L.scene('E1')
    gen = torch.Generator(device=DEV).manual_seed(0)
    r = lambda *k: torch.randn(128, *k, generator=gen, device=DEV)
    told = {'truth': {}, 'edge 5 mm out': dict(half=s['half'] + .005), 'edge 10 mm out': dict(half=s['half'] + .010), 'edge 20 mm out': dict(half=s['half'] + .020), 'yaw of the board 2 deg': dict(tyaw=s['tyaw'] + 2 * A.D * torch.sign(r())), 'height of the board 5 mm': dict(top=s['top'] + .005), 'object 5 mm (standard deviation)': dict(obj=s['obj'] + torch.nn.functional.pad(.005 * r(2), (0, 1))), 'diameter +3 mm': dict(d=s['d'] + .003)}
    out, P0 = dict(note=sense.__doc__, place='E1', starts=128, told={}), None
    for n, k in told.items():
        with torch.no_grad():
            kind, _, x = a.most_likely(observe(C, s | k))
            P = T.plans(s, kind, x, form)                                    # drawn against the true scene: pure effect of the observation
        if P0 is None:
            P0, k0 = P, kind
            continue
        f = P['fine'] & P0['fine']
        i = torch.arange(128, device=DEV)
        at = lambda Q: Q['R'][0][i, (Q['tg'] / K.DT).round().long().clamp(1, Q['R'][0].shape[1]) - 1]
        g, g0 = at(P), at(P0)
        out['told'][n] = dict(allowed=int(P['fine'].sum()), other_number_of_vias=int((kind != k0).sum()), grasp_moved_mm=q3(1000 * (g - g0)[f, :2].norm(dim=-1), 2), yaw_deg=q3(T.wrap(g - g0)[f, 3].abs() / A.D, 2), alpha_deg=q3((P['alpha'] - P0['alpha'])[f].abs() / A.D, 2))
        print(n, json.dumps(out['told'][n]))
    json.dump(out, open(F.RESULTS / 'edge_sense.json', 'w'), indent=1)


def figure():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from .n3_report import COL, MARK
    J, B = json.load(open(F.RESULTS / 'edge_table.json')), json.load(open(F.RESULTS / 'edge_object.json'))
    bare = lambda a: (a.grid(alpha=.25), a.spines[['top', 'right']].set_visible(False), a.set_axisbelow(True))
    z = ('E1', 'E2', 'E3a', 'E3b', 'E0')
    fig, ax = plt.subplots(1, 4, figsize=(19, 4.3), layout='constrained')
    for a, (k, t) in zip(ax, dict(main='main measure', taken_in='normally taken in', sunk_more_than_2_mm='sank over 2 mm before both fingers', short_cut='short cut across the board').items()):
        for i, v in enumerate(COL):
            q = [J['zones'][e][v]['shares'][k] for e in z]
            a.errorbar([h + .2 * (i - 1) for h in range(5)], [x[0] for x in q], [x[1] for x in q], fmt=MARK[v], color=COL[v], ms=7, lw=1.5, label=v)
        a.set_xticks(range(5), [f'{e}\n{w}' for e, w in zip(z, ('0', '5', '5-10', '10-20', 'as drawn'))]), a.set_title(t, fontsize=11), a.set_ylim(-2, 103 if k in ('taken_in', 'main') else 50), a.set_xlabel('gap between object and edge [mm]'), bare(a)
    ax[0].set_ylabel('of the starts [%]'), ax[0].legend(frameon=False)
    fig.savefig(F.RESULTS / 'figures/edge_places.png', dpi=100), plt.close(fig)
    fig, ax = plt.subplots(1, 4, figsize=(19, 4.3), layout='constrained', sharey=True)
    hue = dict(sunk=('#2a78d6', 'o', 'sank over 2 mm'), pushed=('#eb6834', 's', 'moved over 2 mm before the beam'))
    names = dict(outwards_deg='travel against the outward normal [deg]\n0: off the board, 180: onto it', speed='speed at the beam [m/s]', diameter='diameter [mm]', alpha='size of alpha [deg]')
    for a, (k, t) in zip(ax, names.items()):
        g = B['training_V8']['E1']['by'][k]
        for s, (c, m, l) in hue.items():
            a.plot(range(len(g)), [x[s] for x in g.values()], color=c, marker=m, ms=8, lw=2, label=l)
        ends = lambda b: b.replace(' .. ', ' to ').replace('181', '180').replace('to 91', 'to 50').replace('to 99', 'and more').replace('to 9', 'and more') if k != 'outwards_deg' else b.replace(' .. ', ' to ').replace('181', '180')
        a.set_xticks(range(len(g)), [f"{ends(b)}\n({x['motions']})" for b, x in g.items()], fontsize=8), a.set_xlabel(t), a.set_ylim(0, 45), bare(a)
    ax[0].set_ylabel('E1, last 5 rounds of the training of V8 [%]'), ax[0].legend(frameon=False)
    fig.savefig(F.RESULTS / 'figures/edge_object.png', dpi=100), plt.close(fig)


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
