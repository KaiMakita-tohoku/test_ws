"""Stage 19 A, length of the leaving plan. Rule: knowledge/tasks/ee_stage19_plan.md (fixed before the figures were seen).

  python stage19.py solve     # whole-body motion (C2) of the recordings of ee_trajectory_far/far_nineteen.py record
  python stage19.py judge     # -> ../ee_trajectory_far/results/stage19/length.json, figures/stage19_length.png"""
import json
import sys
import time

import torch

import stage18
from ahead import N, load, tied
from model import HERE
from stage18 import LIMIT, measure, outside

OUT = HERE.parent / 'ee_trajectory_far/results/stage19'
NAMES = ('0.73', '1.5', '2.0', 'free')
RUNS = [f'L_{n}_best' for n in NAMES] + ['L_2.0']                           # own leaving: only 2.0 s searched (recorded: all), time of the GPU


def solve(_):
    for r in RUNS:
        if not (HERE / f'cache/ahead_{r}.pt').exists():
            stage18.solve([r])


def figures(x):
    e, A, k, m, a = measure(x), x['A'], x['k'], x['m'], torch.arange(N)
    th, on = k['t_hold'], A['leaving'] & x['on']
    u = x['held'] & on.any(1)
    h = on.float().argmax(1)                                                # first step on the leaving plan with the object
    ref, v, T = m['motion']['pref'][x['i']], m['motion']['vref'][x['i']], m['ticks'][x['i']]
    L = ref.shape[1]
    nan = lambda z, w: torch.where(w, z.float(), torch.nan)
    # the hold is confirmed at some moment inside a step: what is left of the plan then
    c = torch.minimum(((th * 10).ceil().long() - 1).clamp_min(0), torch.full_like(h, A['end_T'].shape[1] - 1))
    left = A['end_T'][a, c] + .1 * (c + 1) - th
    te = .1 * (h + 1) + A['end_T'][a, h]                                    # end as told at the first step after the hold
    i = (te * 100).round().long() - 1
    real = ref[a, i.clamp(0, L - 1)]
    gap = outside(ref[..., :2], {q: w[x['i']] for q, w in m['scene'].items()})
    tick = (torch.arange(L)[None] + 1) * .01
    over = torch.where((gap < .35) & (tick <= T[:, None] * .01), tick, 0.).amax(1) - th
    s = ((th + 1.) * 100).round().long() - 1
    y, w = x['held'] & x['y'], x['when']
    J = A['jump'] * x['on'][..., None]
    d = {q[2:]: z for q, z in k.items() if q.startswith('d_') and q != 'd_ahead'}
    e.update(left_at_the_hold_s=nan(left, u & on[a, c]), end_distance_m=nan((A['end_p'][a, h] - real)[:, :2].norm(dim=-1), u & (i < T)), near_the_table_until_s=nan(over, u), speed_1_s_after_the_hold=nan(v[a, s.clamp(0, L - 1), :2].norm(dim=-1), u & (s < T)),
             contact_0_01=nan(y & (w <= .1), x['held']), contact_01_073=nan(y & (w > .1) & (w <= .73), x['held']), contact_later=nan(y & (w > .73), x['held']), whole_return=sum(d.values()), given_up=(((A['gave'] == 1) | (A['gave'] == 2)) & x['on']).any(1).float())
    return e, [float(f'{float(J[..., j].max()):.1e}') for j in range(6)]


def judge(_):
    X = {r: load(r, range(N)) for r in RUNS} | {'S3a': load('V_S3a1_S3a', range(N)), 'S1b': load('V_S1b', range(N))}
    E, J = {}, {}
    for r in RUNS:
        E[r], J[r] = figures(X[r])
    for r in ('S3a', 'S1b'):
        E[r] = measure(X[r])
        y, w = X[r]['held'] & X[r]['y'], X[r]['when']
        E[r].update(contact_0_01=(y & (w <= .1)).float(), contact_01_073=(y & (w > .1) & (w <= .73)).float(), contact_later=(y & (w > .73)).float())
    med = lambda z: [round(float(z[~z.isnan()].quantile(q)), 3) for q in (.1, .5, .9)]

    def diff(a, b, k):
        d = E[a][k] - E[b][k]
        d = d[~d.isnan()]
        return [round(float(d.mean()), 4), round(float(1.96 * d.std() / len(d) ** .5), 4)]
    out = dict(note='policy S3a (not trained with these lengths), 512 validation starts; best: leaving exchanged for the least cost over its whole length, diagnosis only', runs={}, differences={})
    for r, e in E.items():
        z = {k: round(float(v.nanmean()), 4) for k, v in e.items()}
        z['10_50_90'] = {k: med(e[k]) for k in ('distance_m', 'direction_deg', 'left_at_the_hold_s', 'end_distance_m', 'near_the_table_until_s') if k in e}
        q = ~e['planned'].isnan()
        z['rank_correlation_2_s'] = tied(e['planned'][q], e['paid'][q])
        if r in J:
            z['largest_jumps'] = J[r]
        out['runs'][r] = z
    keys = ('success', 'whole', 'contact_after_hold', 'contact_01_073', 'contact_later', 'whole_flows_02', 'time', 'jerk_whole', 'jerk_yaw_whole')
    for r in RUNS:
        for b in ('L_0.73_best' if r.endswith('best') else 'S3a', 'S1b'):
            if r != b:
                out['differences'][f'{r} - {b}'] = {k: diff(r, b, k) for k in keys}
    out['rule'] = {}
    for n in NAMES:
        r = f'L_{n}_best'
        z, q = out['runs'][r], out['runs'][r]['10_50_90']
        out['rule'][n] = {'1 length': n == 'free' or abs(q['left_at_the_hold_s'][1] - float(n)) <= .1, '2 smooth and kept': all(a <= b for a, b in zip(J[r], LIMIT.values())) and z['steps_beyond_a_limit'] == 0 and q['distance_m'][1] <= .10 and q['end_distance_m'][1] <= .15,
                          '3 fewer late contacts': n != '0.73' and sum(out['differences'][f'{r} - L_0.73_best']['contact_later']) < 0, '4 success': z['success'] >= .95}
    good = [n for n in NAMES if all(out['rule'][n].values())]
    w = {n: out['runs'][f'L_{n}_best']['whole'] for n in good}
    out['chosen'] = next((n for n in good if w[n] >= max(w.values()) - .02), None)
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT / 'length.json', 'w'), indent=1)
    show = [k for k in E[RUNS[0]]]
    print(' ' * 26, *[f'{r[-9:]:>9s}' for r in E])
    for k in show:
        print(f'{k:26s}', *[f"{out['runs'][r].get(k, float('nan')):9.3f}" for r in E])
    for r, z in out['runs'].items():
        print(r, z['10_50_90'], z['rank_correlation_2_s'], z.get('largest_jumps'))
    for r, z in out['differences'].items():
        print(r, z)
    print(json.dumps(out['rule'], indent=1), 'CHOSEN', out['chosen'])


if __name__ == '__main__':
    dict(solve=solve, judge=judge)[sys.argv[1]](sys.argv[2:])
