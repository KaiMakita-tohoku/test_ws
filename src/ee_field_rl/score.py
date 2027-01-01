"""One table for any trained variant and place: python -m ee_field_rl.score OUT RUN:V:U:E ..   e.g. score f1 f1:V0:25:E0 f1:V1:25:E1 -> results/score_<OUT>.json. From the stored plans and records (place.py, evaluate.py), no simulator.
Only what the gripper does; whether a whole robot could do it is another table (whole.py). Shares in % with 95 % interval, else 10, 50, 90 % of the grasps. Every start counts, plans that were not allowed too."""
import json
import sys
import time

import torch

from ee_geometry_rl import config as K
from ee_geometry_rl import geometry as GE

from . import config as F
from . import detour as DT
from . import leave as LV
from . import outline as O
from . import passage as A
from . import place as L
from . import policy as PO
from . import shortcut as SC
from . import trajectory as T
from .passage import DEV, ci, q3
from .passage_report import SIDES, diff

LEVELS = (.2, .3, .5, .75)


def rows(run, v, u, e, radius=DT.R):
    s, c, p = A.load(run, u, v, e)
    r, f, S, j = A.measured(s, c, p), c['some'], p['series'], p['judged']
    P = dict(R=[c['motion'][k].to(DEV) for k in ('pref', 'vref', 'aref', 'jref')], ticks=c['ticks'].to(DEV).long(), tg=c['t_grasp'].to(DEV))
    g, w = GE.costs(P, s), SC.measure(P, O.rectangle(s), s)
    sp = S['v'].to(DEV).float()[..., :2].norm(dim=-1)
    t = torch.arange(sp.shape[1], device=DEV)[None]
    b, h, cl, x = (r[k].to(DEV)[:, None] if k in r else j[k].long().to(DEV)[:, None] for k in ('beam', 'hold', 'clear', 'exit'))
    sec = dict(approach=t < b - 50, grasp=(t >= b - 50) & (t <= h), board=(t > h) & (t <= cl), way=(t > torch.maximum(h, cl)) & (t <= x))
    low = lambda m: torch.where(m.any(1), torch.where(m, sp, 99.).amin(1), torch.nan).cpu()
    mean = lambda m: torch.where(m.any(1), (sp * m).sum(1) / m.sum(1).clamp_min(1), torch.nan).cpu()
    good = r['grasp']
    held = S['held'].to(DEV)
    gap = LV.longest_gap(held, (t >= h) & (t <= x) & (h >= 0)).cpu()
    kept = good & r['reached'] & (gap <= LV.GAP)
    v0 = torch.nn.functional.pad(P['R'][1][..., :2].norm(dim=-1), (0, max(sp.shape[1] - P['R'][1].shape[1], 0)))[:, :sp.shape[1]]
    win = (t >= b - 50) & (t <= x) & (t < c['ticks'].to(DEV)[:, None]) & (b >= 0)
    lp, dip = torch.where(win.any(1), torch.where(win, v0, 99.).amin(1), torch.nan).cpu(), torch.where(win, v0 - sp, 0.).amax(1).cpu()
    o = dict(grasp=good, held_to_the_exit=kept, no_stop_as_before=r['no_stop'], **{f'to_the_exit_{q}': kept & (r['low_all'] >= q) for q in LEVELS}, slowed_only_by_the_physics=kept & (r['low_all'] < .5) & (lp >= .5), short_cut=(w['saved'].cpu() > SC.CUT) & f, crossing_as_before=g['crossing'].cpu() & f, table_contact=r['contact'], not_allowed=r['bad_plan'], fell_before_the_hold=r['fell_before_the_hold'], sunk_more_than_2_mm=(r['sunk_mm'] > 2) & f, moved_before_the_beam=(r['pushed_mm'] > 2) & f, closed_on_nothing=r['why'] == 3, lost_after_the_hold=r['why'] == 4, lost=f & ~good)
    for q in (.2, .5):
        o[f'around_and_to_the_exit_{q}'] = o[f'to_the_exit_{q}'] & ~o['short_cut']
    o['around_and_grasped'] = good & ~o['short_cut']
    d = DT.measure(P, s, y=DT.yardstick(s, r=radius))
    ex = d['excess'].cpu()
    fast = kept & (r['low_all'] >= .5)
    o['main'] = fast & (ex <= 1) & ~o['short_cut']                           # n2: held to the exit, never below 0.5 m/s, at most 1 m more way than the yardstick of detour.py, no short cut across the board
    for q in (.5, 1, 2):
        o[f'held_and_detour_up_to_{q}'], o[f'fast_and_detour_up_to_{q}'], o[f'fast_around_and_detour_up_to_{q}'] = kept & (ex <= q), fast & (ex <= q), fast & (ex <= q) & ~o['short_cut']
    n = dict(v_beam=r['v_beam'], slowest=r['low_all'], slowest_planned=lp, largest_dip_below_the_plan=dip, **{f'mean_speed_{k}': mean(m) for k, m in sec.items()}, **{f'slowest_{k}': low(m) for k, m in sec.items()}, jerk=j['jerk'], jerk_yaw=j['jerk_yaw'], jerk_pitch=j['jerk_pitch'], seconds=c['ticks'] * K.DT, saved_m=w['saved'].cpu(), needless_way_behind_m=w['behind'].cpu(), deep=g['deep'].cpu(), deeper_than_the_object_m=(g['depth'] - g['object_depth']).cpu(), rear=g['rear'].cpu(), rear_inwards_s=g['rear_seconds'].cpu(), taken_along_mm=r['taken_along_mm'], alpha_deg=c['alpha'].abs() / A.D, **{f'detour_{k}_m': d[q].cpu() for k, q in dict(whole='excess', until_the_grasp='excess_in', behind_the_grasp='excess_out').items()}, way_whole_m=d['way'].cpu(), way_until_the_grasp_m=d['into'].cpu(), way_behind_the_grasp_m=d['out'].cpu(), seconds_until_the_exit=d['seconds'].cpu(), turned_behind_the_grasp_deg=d['turned_out'].cpu() / A.D)
    return o, {k: x_.float() for k, x_ in n.items()}, f


def table(o, n, f, m):
    g = o['grasp'] & m
    return dict(starts=int(m.sum()), shares={k: ci(x[m]) for k, x in o.items()}, of_the_grasps={k: q3(x[g], 3) for k, x in n.items()}, of_all_that_were_run={k: q3(x[f & m], 3) for k, x in n.items()})


def pooled(R, sets, m):
    """Several places together: the same 128 starts come back in each, so the unit is the start (mean over its places), not the motion."""
    return {k: torch.stack([R[q][0][k].float() for q in sets]).mean(0)[m] for k in R[sets[0]][0]}


def cl(x):
    return [round(100 * float(x.mean()), 1), round(100 * 1.96 * float(x.std()) / len(x) ** .5, 1)]


def plan_time(run, v, u, times=30):
    """One start: observation, network, curve, 100 Hz samples [ms], median and slowest tenth."""
    from .train import observe
    a, form = PO.load(torch.load(F.CACHE / f'{run}_{v}_u{u}.pt', map_location=DEV, weights_only=False))
    s, X = L.scene('E0'), []
    for i in range(times + 5):
        q = {k: x[i:i + 1] if torch.is_tensor(x) and x.dim() and len(x) == 128 else x for k, x in s.items()}
        torch.cuda.synchronize()
        t = time.time()
        with torch.no_grad():
            k, _, x = a.most_likely(observe(F.VARIANTS[v], q))
            T.plans(q, k, x, form)
        torch.cuda.synchronize()
        X.append(1000 * (time.time() - t))
    X = torch.tensor(X[5:])
    return [round(float(X.median()), 1), round(float(X.quantile(.9)), 1)]


def main(out, *sets):
    side, R, res = A.sides(), {}, dict(note=__doc__, sets={}, pairs={})
    for q in sets:
        run, v, u, e = q.split(':')
        R[q] = rows(run, v, int(u), e)
        o, n, f = R[q]
        shape = 'rectangle'                                                  # the only one with a body in the simulator until now
        res['sets'][q] = dict(place=e, shape=shape) | table(o, n, f, torch.ones(128, dtype=torch.bool)) | dict(by_side={k: table(o, n, f, side == i) for i, k in enumerate(SIDES)})
    for a, b in ((a, b) for a in sets for b in sets if a != b and a.split(':')[3] == b.split(':')[3] and sets.index(a) < sets.index(b)):
        both = R[a][0]['grasp'] & R[b][0]['grasp']
        res['pairs'][f'{b} - {a}'] = {k: ci(R[b][0][k].float() - R[a][0][k].float()) for k in R[a][0]} | {k: diff(torch.where(both, R[b][1][k], torch.nan), torch.where(both, R[a][1][k], torch.nan)) for k in R[a][1]}
    P, A_ = {}, torch.ones(128, dtype=torch.bool)
    for q in sets:
        P.setdefault(':'.join(q.split(':')[:3]), []).append(q)
    P = {a: x for a, x in P.items() if len(x) == max(len(y) for y in P.values())}
    res['all_places'] = {a: dict(places=[q.split(':')[3] for q in x], shares={k: cl(y) for k, y in pooled(R, x, A_).items()}, by_side={n: {k: cl(y) for k, y in pooled(R, x, side == i).items()} for i, n in enumerate(SIDES)}) for a, x in P.items()}
    L_ = list(P)
    res['all_places_pairs'] = {f'{b} - {a}': {n: {k: cl(y - pooled(R, P[a], m)[k]) for k, y in pooled(R, P[b], m).items()} for n, m in dict(all=A_, **{n: side == i for i, n in enumerate(SIDES)}).items()} for i, a in enumerate(L_) for b in L_[i + 1:]}
    res['milliseconds_for_one_plan'] = {q: plan_time(*q.split(':')[:2], int(q.split(':')[2])) for q in {':'.join(q.split(':')[:3]): 0 for q in sets}}
    json.dump(res, open(F.RESULTS / f'score_{out}.json', 'w'), indent=1)
    for q, x in res['sets'].items():
        print(q, json.dumps(x['shares']))
    print('PLAN ms', res['milliseconds_for_one_plan'])


if __name__ == '__main__':
    main(*sys.argv[1:])
