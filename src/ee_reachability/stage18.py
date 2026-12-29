"""Stage 18, structure S3a without any learning, against S1b on the 512 validation starts of stage 17. Rule: ee_trajectory_far/far_eighteen.py (fixed before the figures were seen).

  python stage18.py solve     # whole-body motion (C2) -> cache/ahead_<name>.pt; lane 312 of the common starts too
  python stage18.py solve V_S3a1best_S1b; python stage18.py cause      # structure or policy -> results/stage18/cause.json
  python stage18.py length    # is the leaving plan long enough -> results/stage18/length.json
  python stage18.py final     # the trained S3a against R3, S1, S1b on the 512 common starts -> results/stage18.json, figures/stage18_final.png
  python stage18.py after     # why -> results/stage18/after.json
  python stage18.py judge     # -> ../ee_trajectory_far/results/stage18/before.json, figures/stage18.png"""
import json
import sys
import time

import torch

from ahead import GAP, N, load, pr, tied
from evaluator import auc
from flowing import fluent
from model import HERE

OUT = HERE.parent / 'ee_trajectory_far/results/stage18'
NAMES = dict(S1b='V_S1b', S3a0='V_S3a0_S1b', S3a1='V_S3a1_S1b', R3='V_R3', S3a1_R3='V_S3a1_R3')
LIMIT = dict(place_m=1e-4, yaw_rad=1.75e-3, speed=1e-3, yaw_speed=1.75e-3, acceleration=1e-2, yaw_acceleration=1.75e-2)
H = 2.


def outside(p, s):
    """Distance of places [N, L, 2] to the outline of the table, negative over it."""
    d = p - s['centre'][:, None]
    c, q = torch.cos(s['tyaw'])[:, None], torch.sin(s['tyaw'])[:, None]
    o = torch.stack((c * d[..., 0] + q * d[..., 1], -q * d[..., 0] + c * d[..., 1]), -1).abs() - s['half'][:, None]
    return o.clamp_min(0).norm(dim=-1) + o.amax(-1).clamp_max(0)


def solve(a):
    import path as P_
    import tables
    from compare import Some
    from nine import cpu
    from stage15 import merge
    P = P_.Path(tables.Reach())
    for name, lanes in [(a[0], list(range(N)))] if a else (('E_S3a0_S1b', [312]), ('E_S3a1_S1b', [312]), ('V_S3a1_S1b', list(range(N))), ('V_S3a0_S1b', list(range(N))), ('V_S3a1_R3', list(range(N)))):
        t0, parts = time.time(), []
        for a in range(0, len(lanes), 128):
            torch.manual_seed(0)
            M = Some(name, lanes[a:a + 128])
            parts.append(cpu(dict(name=name, lanes=M.lanes, stats=M.stats, C2=P_.solve(P, M, 'C2'), hold=M.kh, live=M.live)))
            torch.cuda.empty_cache()
        D = merge(parts)
        torch.save(D, HERE / f'cache/ahead_{name}.pt')
        print('SOLVED', name, 'found', round(float(D['C2']['ok'].float().mean()), 4), round(time.time() - t0), 's', flush=True)


def measure(x):
    """Per episode, seen from the first plan through a candidate."""
    n, a = len(x['first']), torch.arange(len(x['first']))
    A, k, m = x['A'], x['k'], x['m']
    th, ti, s, t = k['t_hold'], k['t_ir'], x['first'].clamp_min(0), .1 * (x['first'].clamp_min(0) + 1)
    ref, jr, T = m['motion']['pref'][x['i']], m['motion']['jref'][x['i']], m['ticks'][x['i']]
    L = ref.shape[1]

    def plan(at):
        z = ((at - t) / .1 - 1).clamp(0, 18.999)
        q, w = z.floor().long(), (z - z.floor())[:, None]
        P = A['P'][a, s]
        return P[a, q] * (1 - w) + P[a, (q + 1).clamp_max(19)] * w
    real = lambda at: ref[a, ((at * 100).round().long() - 1).clamp(0, L - 1)]
    held = x['held'] & (x['first'] >= 0)
    fits = held & (A['on'][a, s].sum(1) * GAP >= th + .5 - t - .026) & ((th + .5) * 100 < T)
    nan = lambda v, u: torch.where(u, v.float(), torch.nan)
    dp, dr = (f(th + .5)[:, :2] - f(th)[:, :2] for f in (plan, real))
    e = plan(th + .5) - real(th + .5)
    tick = torch.arange(L)[None]
    on = tick < T[:, None]
    win = on & (tick >= ((ti - .3) * 100).round()[:, None]) & (tick <= ((th + .5) * 100).round()[:, None])
    j2 = jr[..., :3].square().sum(-1), jr[..., 3].square()
    dj = torch.nn.functional.pad((jr[:, 1:, :3] - jr[:, :-1, :3]).norm(dim=-1), (1, 0))
    near = lambda at, r: on & ((tick * .01 - at[:, None]).abs() <= r)
    o = dict(success=k['true_success'] > 0, whole=x['found'], contact_after_hold=nan(x['y'], x['held']), distance_m=nan(e[:, :2].norm(dim=-1), fits), height_m=nan(e[:, 2].abs(), fits), yaw_deg=nan(torch.rad2deg(torch.atan2(torch.sin(e[:, 3]), torch.cos(e[:, 3]))).abs(), fits),
             direction_deg=nan(torch.rad2deg(torch.acos(torch.nn.functional.cosine_similarity(dp, dr, dim=-1).clamp(-1, 1))), fits), planned=nan(x['plan'][H][a, s], held), paid=nan(x['true'][H][a, s], held), v_hold=nan(k['v_at_hold'], x['held']), ee_flows_01=fluent(k, .1), ee_flows_02=fluent(k, .2), whole_flows_01=x['found'] & fluent(k, .1), whole_flows_02=x['found'] & fluent(k, .2),
             jerk=nan((j2[0] * win).sum(1) * .01, x['held']), jerk_yaw=nan((j2[1] * win).sum(1) * .01, x['held']), jerk_step_beam=nan((dj * near(ti, .15)).amax(1), x['held']), jerk_step_hold=nan((dj * near(th, .15)).amax(1), x['held']), jerk_whole=k['jerk_int'], jerk_yaw_whole=k['jerk_yaw_int'], steps_beyond_a_limit=k['exec_viol'] / k['steps'].clamp_min(1), largest_ratio=k['exec_ratio'], kept_or_braked=(k['kept'] + k['braked']) > 0, depth=k['depth_max'], time=k['time'], passed=k.get('proxy_pass', k['true_success']) > 0)
    return {q: v.float() for q, v in o.items()}


def judge(_):
    S17 = json.load(open(HERE.parent / 'ee_trajectory_far/results/stage17/before.json'))
    th17 = S17['threshold_s']
    X = {n: load(f, range(N)) for n, f in NAMES.items()}
    E = {n: measure(x) for n, x in X.items()}
    base = dict(S3a0='S1b', S3a1='S1b', S3a1_R3='R3')
    out = dict(rule=(HERE.parent / 'ee_trajectory_far/far_eighteen.py').read_text().split('"""')[1].split('RULE')[1], note='no learning: policies S1b and R3 put into the new structure. whole body: kinematic and geometric search, no dynamics. 512 validation starts of stage 17; +-: 95 %, starts as units', structures={}, differences={})
    q3 = lambda v: [round(float(v[~v.isnan()].quantile(c)), 4) for c in (.1, .5, .9)]
    for n, e in E.items():
        u = ~e['planned'].isnan()
        y = X[n]['y'][u]
        r = {k: round(float(v.nanmean()), 4) for k, v in e.items()}
        r['spread_10_50_90'] = {k: q3(e[k]) for k in ('distance_m', 'direction_deg', 'height_m', 'yaw_deg', 'jerk_step_beam', 'jerk_step_hold')}
        r['compared_at_0_5_s'] = int((~e['distance_m'].isnan()).sum())
        r['rank_correlation'], r['auc_planned'], r['auc_paid'], r['at_the_threshold_of_stage_17'] = tied(e['planned'][u], e['paid'][u]), round(auc(e['planned'][u], y), 3), round(auc(e['paid'][u], y), 3), pr(e['planned'][u], y, th17)
        r['reasons'] = {int(c): int((X[n]['k']['reason'] == c).sum()) for c in X[n]['k']['reason'].unique()}
        out['structures'][n] = r
    for n, b in base.items():
        z = {}
        for k in E[n]:
            d = E[n][k] - E[b][k]
            d = d[~d.isnan()]
            z[k] = [round(float(d.mean()), 4), round(float(1.96 * d.std() / len(d) ** .5), 4)]
        out['differences'][f'{n} - {b}'] = z

    # what happens on and after the leaving plan
    out['leaving'] = {}
    for n in base:
        x, e, b = X[n], E[n], E[base[n]]
        A, k = x['A'], x['k']
        on, t = A['leaving'] & x['on'], A['t']
        some, th = on.any(1), k['t_hold']
        end = torch.where(on, t, 0.).amax(1)                                # the 10 Hz head plans anew from here
        first = torch.where(on.any(1), on.float().argmax(1), 0)
        gave = {w: int(((A['gave'] == i) & x['on']).any(1).sum()) for i, w in ((1, 'object or drive'), (2, 'limits'), (3, 'end of the plan'))}
        seen = {'before the plan ends': x['held'] & x['y'] & (x['when'] <= end - th), 'after it': x['held'] & x['y'] & (x['when'] > end - th)}
        bad, new = x['held'] & x['y'], x['held'] & x['y'] & (b['contact_after_hold'] == 0)
        fail = (k['true_success'] == 0) & (b['success'] > 0)
        v = e['planned']
        J = A['jump'] * x['on'][..., None]
        out['leaving'][n] = dict(held=int(x['held'].sum()), with_the_plan=int(some[x['held']].sum()), plan_lasts_after_the_hold_s=q3((end - th)[x['held'] & some]), given_up=gave, steps_with_a_correction_solved=round(float((A['small'] & on).sum() / on.sum().clamp_min(1)), 3), first_contact={w: int(z.sum()) for w, z in seen.items()},
                                 contacts=int(bad.sum()), of_these_already_told_by_the_first_plan=int((bad & (v >= th17)).sum()), new_against_the_old_structure=int(new.sum()), new_told_by_the_first_plan=int((new & (v >= th17)).sum()), new_before_the_plan_ends=int((new & seen['before the plan ends']).sum()), gone_against_the_old_structure=int(((b['contact_after_hold'] == 1) & x['held'] & ~x['y']).sum()),
                                 failures_that_were_successes=int(fail.sum()), these_by_reason={int(c): int((k['reason'][fail] == c).sum()) for c in k['reason'][fail].unique()}, these_on_the_plan=int((fail & some & (k['time'] <= end + .11)).sum()), largest_jumps={q: float(f'{float(J[..., i].max()):.2e}') for i, q in enumerate([*LIMIT, 'jerk', 'yaw_jerk'])}, first_leaving_step=round(float(first[some].float().mean()), 1))

    # examples: lane 312 (common starts) and the validation starts whose leaving differed most
    out['lane_312'] = {}
    for n, f in dict(S1='E_S1', S1b='E_S1b', S3a0='E_S3a0_S1b', S3a1='E_S3a1_S1b').items():
        x = load(f, [312])
        e = measure(x)
        out['lane_312'][n] = {k: round(float(e[k][0]), 4) for k in ('success', 'whole', 'contact_after_hold', 'distance_m', 'direction_deg', 'planned', 'paid', 'v_hold')}
    d = torch.nan_to_num(E['S1b']['distance_m'], 0.)
    far = d >= d.quantile(.9)
    out['tenth_that_differed_most_in_S1b'] = dict(starts=int(far.sum()), **{n: {k: round(float(E[n][k][far].nanmean()), 4) for k in ('distance_m', 'direction_deg', 'success', 'whole', 'contact_after_hold')} for n in ('S1b', 'S3a0', 'S3a1')}, lanes={n: [dict(lane=int(i), **{k: round(float(E[n][k][i]), 3) for k in ('distance_m', 'direction_deg', 'whole', 'contact_after_hold', 'planned', 'paid')}) for i in d.topk(6).indices] for n in ('S1b', 'S3a1')})
    a, b, z, w = out['structures']['S3a1'], out['structures']['S1b'], out['differences']['S3a1 - S1b'], out['leaving']['S3a1']['largest_jumps']
    out['verdict'] = {'1 distance at most 10 cm': a['spread_10_50_90']['distance_m'][1] <= .10, '2 rank correlation at least 0.7': a['rank_correlation'] >= .7, '3 direction': a['spread_10_50_90']['direction_deg'][1] <= .5 * b['spread_10_50_90']['direction_deg'][1] and sum(z['direction_deg']) < 0,
                      '4 C2 and jerk': all(w[q] <= v for q, v in LIMIT.items()) and a['jerk'] <= 1.1 * b['jerk'] and a['jerk_yaw'] <= 1.1 * b['jerk_yaw'], '5 limits': a['steps_beyond_a_limit'] <= b['steps_beyond_a_limit']}
    out['passed'] = all(out['verdict'].values())
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT / 'before.json', 'w'), indent=1)
    keys = [k for k in E['S1b']]
    for k in keys:
        print(f'{k:24s}', *[f"{out['structures'][n][k]:9.4f}" for n in NAMES], *[(n, *v[k]) for n, v in out['differences'].items()])
    for n in NAMES:
        print(n, {k: out['structures'][n][k] for k in ('spread_10_50_90', 'compared_at_0_5_s', 'rank_correlation', 'auc_planned', 'auc_paid', 'at_the_threshold_of_stage_17', 'reasons')})
    print(json.dumps({k: out[k] for k in ('leaving', 'lane_312', 'tenth_that_differed_most_in_S1b', 'verdict', 'passed')}, indent=1))
    figure(E, out)


def cause(_):
    """Diagnosis after the verdict: the same grasps, the leaving exchanged. Paired with S1b and S3a-1."""
    X = {n: load(f, range(N)) for n, f in {**{q: NAMES[q] for q in ('S1b', 'S3a1')}, 'best': 'V_S3a1best_S1b'}.items()}
    E = {n: measure(x) for n, x in X.items()}
    A, s, i = X['best']['A'], X['best']['first'].clamp_min(0), torch.arange(N)
    least, own = A['least'][i, s], A['own_cost'][i, s]
    u = X['best']['held'] & (X['best']['first'] >= 0)
    out = dict(note='diagnosis, decides nothing; best: leaving exchanged for the one with the least cost of F1, grasps of the policy S1b. No policy, teacher or target', cost_of_the_leaving_s=dict(own=round(float(own[u].mean()), 4), least=round(float(least[u].mean()), 4), own_below_0_02=round(float((own[u] < .02).float().mean()), 3), least_below_0_02=round(float((least[u] < .02).float().mean()), 3)))
    keys = ('success', 'whole', 'contact_after_hold', 'distance_m', 'direction_deg', 'v_hold', 'ee_flows_01', 'ee_flows_02', 'whole_flows_01', 'whole_flows_02', 'jerk', 'paid', 'depth', 'time')
    turn = {n: x['k']['turn_grasp'] for n, x in X.items()}
    out['policies'] = {n: {k: round(float(E[n][k].nanmean()), 4) for k in keys} | dict(turn_of_the_motion_deg=round(float(turn[n].nanmedian()), 1), turns_by_more_than_90=round(float((turn[n] > 90).float().mean()), 3)) for n in E}
    out['differences'] = {}
    for b in ('S1b', 'S3a1'):
        z = {}
        for k in keys:
            d = E['best'][k] - E[b][k]
            d = d[~d.isnan()]
            z[k] = [round(float(d.mean()), 4), round(float(1.96 * d.std() / len(d) ** .5), 4)]
        out['differences'][f'best - {b}'] = z
    # the whole body in S1b: how much of it comes from turning round after the hold
    w, t = E['S1b']['whole'] > 0, turn['S1b']
    cut = lambda m: dict(starts=int(m.sum()), **{n: round(float(E[n]['whole'][m].mean()), 3) for n in E})
    out['whole_body_by_what_S1b_does_after_the_hold'] = {'keeps on (turn below 45 deg)': cut(t < 45), 'turns (45 - 90 deg)': cut((t >= 45) & (t < 90)), 'turns back (above 90 deg)': cut(t >= 90)}
    x = X['best']
    end = torch.where(x['A']['leaving'] & x['on'], x['A']['t'], 0.).amax(1) - x['k']['t_hold']
    y = x['held'] & x['y']
    before = X['S1b']['k']['t_hold']
    out['contacts_of_best'] = dict(all=int(y.sum()), begin_within_0_1_s_of_the_hold=int((y & (x['when'] <= .1)).sum()), later_on_the_plan=int((y & (x['when'] > .1) & (x['when'] <= end)).sum()), after_the_plan=int((y & (x['when'] > end)).sum()), on_the_plan_although_least_cost_below_0_02=int((y & (x['when'] <= end) & (least < .02)).sum()))
    json.dump(out, open(OUT / 'cause.json', 'w'), indent=1)
    print(json.dumps(out, indent=1))


def length(names):
    """State at the end of the leaving plan, risk behind it, change of the direction there, time until the table is left."""
    out = dict(note='no learning; whole body: contact or F1 of the motion that followed. near: TCP less than 0.35 m (level) outside of the outline, over the table counts as near; free: cost of F1 stays 0 from then on')
    for n, f in ({q: q for q in names} or dict(S3a1='V_S3a1_S1b', S3a1_R3='V_S3a1_R3', best='V_S3a1best_S1b')).items():
        x = load(f, range(N))
        A, k, m, a = x['A'], x['k'], x['m'], torch.arange(N)
        th, on = k['t_hold'], A['leaving'] & x['on']
        u = x['held'] & on.any(1)
        end = torch.where(on, A['t'], 0.).amax(1)
        ref, v, T = m['motion']['pref'][x['i']], m['motion']['vref'][x['i']], m['ticks'][x['i']]
        L = ref.shape[1]
        g = lambda z, t: z[a, ((t * 100).round().long() - 1).clamp(0, L - 1)]
        gap = outside(ref[..., :2], {q: w[x['i']] for q, w in m['scene'].items()})                 # [N, L], < 0 over the table
        tick = (torch.arange(L)[None] + 1) * .01
        live = tick <= T[:, None] * .01
        near = (gap < .35) & live
        left = torch.where(near, tick, 0.).amax(1) - th                     # last moment near the table, seconds after the hold
        over = torch.where((gap < 0) & live, tick, 0.).amax(1) - th
        c = x['c']
        paid = torch.where(c > 1e-4, torch.arange(c.shape[1])[None] * .05, 0.).amax(1) - th
        at = c[a, (end * 20).round().long().clamp_max(c.shape[1] - 1)]
        later = x['y'] & (x['when'] > end - th)
        h = lambda t0, t1: g(ref, t1)[:, :2] - g(ref, t0)[:, :2]
        ang = lambda p, q: torch.rad2deg(torch.acos(torch.nn.functional.cosine_similarity(p, q, dim=-1).clamp(-1, 1)))
        fits = u & ((end + 1.) * 100 < T)
        q = lambda z, w=u: [round(float(z[w].quantile(i)), 3) for i in (.1, .5, .9)]
        share = lambda z, w=u: round(float(z[w].float().mean()), 3)
        first = x['y'] & u
        out[n] = dict(episodes=int(u.sum()), plan_lasts_after_the_hold_s=q(end - th), at_its_end=dict(distance_to_the_outline_m=q(g(gap[..., None], end)[:, 0]), over_the_table=share(g(gap[..., None], end)[:, 0] < 0), near_the_table=share(g(gap[..., None], end)[:, 0] < .35), speed=q(g(v, end)[:, :2].norm(dim=-1)), speed_at_the_hold=q(g(v, th)[:, :2].norm(dim=-1)), cost_of_f1_not_0=share(at > 1e-4)),
                      behind_it=dict(cost_of_f1_still_to_come=share(paid > end - th + .05), contact_begins_later=share(later), of_all_contacts=round(float((later & u).sum() / first.sum().clamp_min(1)), 3)), direction_change_deg={'0.5 s before - 0.5 s after the end': q(ang(h(end - .5, end), h(end, end + .5)), fits), 'last 0.2 s - 0.5 .. 1.0 s after the end': q(ang(h(end - .2, end), h(end + .5, end + 1.)), fits)},
                      seconds_after_the_hold=dict(over_the_table_until=q(over), near_the_table_until=q(left), last_cost_of_f1=q(paid, u & (paid > 0)), first_contact=q(x['when'], first)),
                      covered_by_a_plan_of={f'{s} s after the hold': dict(table_left=share(left <= s), no_cost_behind=share(paid <= s), first_contacts=round(float((x['when'][first] <= s).float().mean()), 3)) for s in (.73, 1., 1.5, 2., 2.5, 3.)})
    json.dump(out, open(OUT / 'length.json', 'w'), indent=1)
    import re
    print(re.sub(r'\n\s+(-?[\d.]+),?(?=\n\s+[-\d\]])', r' \1', json.dumps(out, indent=1)))


def after(_):
    """Why does the trained S3a not reach the whole-body share: not learned, traded against other rewards, or behind the plan? Same starts, leaving of the policy against that with the least cost of F1, in whole returns.
    -> results/stage18/after.json"""
    F = {'S1b in S3a-1': 'V_S3a1_S1b', 'S1b, best leaving': 'V_S3a1best_S1b', 'S3a': 'V_S3a1_S3a', 'S3a, best leaving': 'V_S3a1best_S3a'}
    X = {n: load(f, range(N)) for n, f in F.items()}
    E = {n: measure(x) for n, x in X.items()}
    old = load('V_S1b', range(N))
    E['S1b (old structure)'], X['S1b (old structure)'] = measure(old), old
    G = {}
    for n, x in X.items():
        k = x['k']
        d = {q[2:]: v for q, v in k.items() if q.startswith('d_') and q != 'd_ahead'}      # discounted, S1b reward; `ahead` sums to 0
        z = lambda *q: sum(d.get(i, 0. * k['time']) for i in q)
        th = k['t_hold']
        after_ = 10 * x['after']
        G[n] = dict(whole_return=sum(d.values()), F1=z('reach'), momentum=z('flow', 'early'), way_to_the_exit=z('exit', 'lift', 'pass'), jerk=z('jerk', 'jerk_yaw'), end=z('success', 'fail'), approach_and_grasp=z('progress', 'grasp', 'empty'), time=z('time'), F1_after_the_hold_points=-after_)
    out = dict(note='diagnosis; validation starts, no noise; best: direction and speed of the leaving exchanged for the least cost of F1. Points, discounted', policies={}, differences={})
    for n in X:
        x, y = X[n], X[n]['held'] & X[n]['y']
        r = {k: round(float(E[n][k].nanmean()), 4) for k in ('success', 'whole', 'contact_after_hold', 'whole_flows_02', 'v_hold', 'planned', 'paid', 'time')} | {k: round(float(v.mean()), 3) for k, v in G[n].items()} | dict(v_flow=round(float(x['k']['v_flow'].mean()), 3))
        r['contacts_by_time_after_the_hold'] = {w: int((y & (x['when'] > lo) & (x['when'] <= hi)).sum()) for w, lo, hi in (('0 - 0.1 s', -9., .1), ('0.1 - 0.73 s', .1, .73), ('later', .73, 99.))}
        if 'least' in x['A']:
            s, i = x['first'].clamp_min(0), torch.arange(N)
            r['cost_of_the_leaving_at_the_first_plan_points'] = dict(own=round(10 * float(x['A']['own_cost'][i, s].mean()), 2), least=round(10 * float(x['A']['least'][i, s].mean()), 2))
        out['policies'][n] = r
    for a, b in (('S1b, best leaving', 'S1b in S3a-1'), ('S3a, best leaving', 'S3a'), ('S3a', 'S1b in S3a-1'), ('S3a', 'S1b (old structure)')):
        both = (E[a]['success'] > 0) & (E[b]['success'] > 0)
        f = lambda d: [round(float(d.mean()), 3), round(float(1.96 * d.std() / len(d) ** .5), 3)]
        out['differences'][f'{a} - {b}'] = {k: f((G[a][k] - G[b][k])[both]) for k in G[a]} | {k: f((E[a][k] - E[b][k])) for k in ('success', 'whole', 'whole_flows_02')} | dict(v_flow=f(X[a]['k']['v_flow'] - X[b]['k']['v_flow']), returns_of='starts in which both succeed', n=int(both.sum()))
    json.dump(out, open(OUT / 'after.json', 'w'), indent=1)
    for n, r in out['policies'].items():
        print('POLICY', n, json.dumps(r))
    for n, r in out['differences'].items():
        print('DIFF', n, json.dumps(r))


def final(_):
    """Targets fixed before the training: knowledge/tasks/ee_stage18_plan.md."""
    import stage16
    from stage15 import FROM, episodes, load15
    names = ('R3', 'S1', 'S1_1', 'S1_2', 'S1b', 'S3a')
    E = episodes(list(names))
    assert all(torch.equal(E['R3']['key'], e['key']) for e in E.values()), 'other starts'
    a = E['R3']['side']
    ways = dict(all=a > -1, front=a < 45, side=(a >= 45) & (a < 135), behind=a >= 135)
    C, P, X = {}, {}, {}
    for q in names:
        C[q], E[q]['closing_time'], E[q]['slowest_from_beam_to_0.3_s_after'] = stage16.course(q)
    lanes = range(FROM, FROM + N)
    for q, f in dict(S1b='E_S1b', S3a='S3a').items():                       # plan against motion; labels: those of the same starts (S1b was recorded again with its plans: 98 % of the lanes within 1 mm)
        D = load15(q)
        torch.save(dict(name=f, lanes=D['lanes'], stats=D['stats'], C2=D['C2'], hold=D['hold'], live=D['live']), HERE / f'cache/ahead_{f}.pt.tmp')
        keep, old = HERE / f'cache/ahead_{f}.pt', None
        if keep.exists():
            old = keep.read_bytes()                                         # lane 312 of stage 17 lives there
        (HERE / f'cache/ahead_{f}.pt.tmp').replace(keep)
        try:
            X[q] = load(f, lanes)
        finally:
            if old is not None:
                keep.write_bytes(old)
        P[q] = measure(X[q])
        for k in ('distance_m', 'direction_deg', 'planned', 'paid', 'jerk', 'jerk_yaw', 'jerk_step_hold', 'steps_beyond_a_limit'):
            E[q]['plan_' + k if k in ('distance_m', 'direction_deg') else 'grasp_' + k] = P[q][k]
    keys = [k for k in E['S3a'] if k not in ('key', 'side')]
    f = lambda z: round(float(z.nanmean()), 4)

    def diff(x, y, m):
        d = (x - y)[m]
        d = d[~d.isnan()]
        return [round(float(d.mean()), 4), round(float(1.96 * d.std() / len(d) ** .5), 4)]
    out = dict(starts=[FROM, FROM + N - 1], note='whole body: kinematic and geometric search, no dynamics; S3a one seed; the starts were seen before', policies={q: {w: {k: f(E[q][k][m]) for k in keys if k in E[q]} for w, m in ways.items()} for q in names}, differences={f'S3a - {q}': {w: {k: diff(E['S3a'][k], E[q][k], m) for k in keys if k in E[q]} for w, m in ways.items()} for q in names[:-1]})
    out['plan_against_motion'] = {}
    for q in P:
        u, y = ~P[q]['planned'].isnan(), X[q]['y']
        med = lambda k: [round(float(P[q][k][~P[q][k].isnan()].quantile(i)), 4) for i in (.1, .5, .9)]
        out['plan_against_motion'][q] = dict(distance_m=med('distance_m'), direction_deg=med('direction_deg'), compared=int((~P[q]['distance_m'].isnan()).sum()), rank_correlation=tied(P[q]['planned'][u], P[q]['paid'][u]), auc_planned=round(auc(P[q]['planned'][u], y[u]), 3), planned_points=round(10 * float(P[q]['planned'][u].mean()), 2), paid_points=round(10 * float(P[q]['paid'][u].mean()), 2))
    x = X['S3a']
    A, k = x['A'], x['k']
    on = A['leaving'] & x['on']
    end, u = torch.where(on, A['t'], 0.).amax(1) - k['t_hold'], x['held'] & on.any(1)
    y = x['held'] & x['y']
    J = A['jump'] * x['on'][..., None]
    out['leaving'] = dict(held=int(x['held'].sum()), with_the_plan=int(u.sum()), lasts_after_the_hold_s=[round(float(end[u].quantile(i)), 2) for i in (.1, .5, .9)], given_up={w: int(((A['gave'] == i) & x['on']).any(1).sum()) for i, w in ((1, 'object or drive'), (2, 'limits'), (3, 'end of the plan'))}, contacts=int(y.sum()), begin_within_0_1_s_of_the_hold=int((y & (x['when'] <= .1)).sum()), later_on_the_plan=int((y & (x['when'] > .1) & (x['when'] <= end)).sum()), behind_the_plan=int((y & (x['when'] > end)).sum()),
                          behind_the_plan_share_of_all=round(float((y & (x['when'] > end))[x['held']].float().mean()), 4), largest_jumps_up_to_the_acceleration=[float(f'{float(J[..., i].max()):.1e}') for i in range(6)])
    b = X['S1b']
    yb = b['held'] & b['y']
    out['contacts_of_S1b_by_time_after_the_hold'], out['contacts_of_S3a_by_time_after_the_hold'] = ({w: int((v & (z['when'] > lo) & (z['when'] <= hi)).sum()) for w, lo, hi in (('0 - 0.1 s', -9., .1), ('0.1 - 0.73 s', .1, .73), ('later', .73, 99.))} for v, z in ((yb, b), (y, x)))
    s3, s1 = out['policies']['S3a']['all'], out['policies']['S1b']['all']
    out['targets'] = {'whole body >= 76 %': s3['whole'] >= .76, 'contact after the hold <= 19 %': s3['contact_after_hold'] <= .19, 'whole body and non-stop 0.2 m/s > 41 %': s3['whole_flows_0.2'] > .41, 'speed at the hold >= 0.31': s3['v_hold'] >= .31, 'EE success >= 95 %': s3['ee'] >= .95, 'plan against motion, median <= 10 cm': out['plan_against_motion']['S3a']['distance_m'][1] <= .10}
    lost, won = (E['S1b']['whole'] > 0) & (E['S3a']['whole'] == 0), (E['S1b']['whole'] == 0) & (E['S3a']['whole'] > 0)
    out['against_S1b'] = dict(lost=int(lost.sum()), gained=int(won.sum()), cost_change_of_the_lost=f((E['S3a']['cost'] - E['S1b']['cost'])[lost]), lane_312=dict(S1b=bool(E['S1b']['whole'][312 - FROM]), S3a=bool(E['S3a']['whole'][312 - FROM])), lost_examples=[int(i) + FROM for i in torch.where(lost, E['S3a']['cost'] - E['S1b']['cost'], -99.).topk(4).indices], gained_examples=[int(i) + FROM for i in torch.where(won, E['S1b']['cost'] - E['S3a']['cost'], -99.).topk(4).indices])
    out['course'] = {q: {w: [round(float(v), 3) for v in C[q][m].nanmean(0)] for w, m in ways.items()} for q in names}
    json.dump(out, open(HERE / 'results/stage18.json', 'w'), indent=1)
    torch.save(E, HERE / 'cache/stage18_episodes.pt')
    for w in ways:
        print(w)
        for q in keys:
            print(f'  {q:32s}', *[f"{out['policies'][n][w].get(q, float('nan')):8.3f}" for n in names], out['differences']['S3a - S1b'][w].get(q), out['differences']['S3a - R3'][w].get(q))
    print(json.dumps({q: out[q] for q in ('plan_against_motion', 'leaving', 'contacts_of_S1b_by_time_after_the_hold', 'contacts_of_S3a_by_time_after_the_hold', 'against_S1b', 'targets')}, indent=1))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    col, fig, ax = dict(R3='#6b7280', S1b='#eb6834', S3a='#2a78d6'), *plt.subplots(1, 3, figsize=(15, 4.6))
    tx = [-.5 + .05 * i for i in range(10)] + [.24 * j / 10 for j in range(11)] + [.24 + .05 * j for j in range(1, 21)]
    for q, c in col.items():
        ax[0].plot(tx, out['course'][q]['all'], color=c, lw=2, label=q)
    ax[0].axvspan(0, .24, color='#e5e7eb', zorder=0)
    ax[0].set(xlabel='time from the beam [s] (closing drawn as 0.24 s)', ylabel='horizontal speed of the TCP [m/s]', ylim=(0, None))
    K = dict(whole='whole body', contact_after_hold='contact\nafter hold', **{'whole_flows_0.1': 'whole +\nnon-stop 0.1', 'whole_flows_0.2': 'whole +\nnon-stop 0.2', 'whole_flows_base_rolls_0.05': 'base\nrolls too'})
    for i, (q, c) in enumerate(col.items()):
        z = ax[1].bar([j + .27 * (i - 1) for j in range(len(K))], [100 * out['policies'][q]['all'][n] for n in K], .25, color=c, label=q)
        ax[1].bar_label(z, fmt='%.0f', fontsize=8)
    ax[1].set_xticks(range(len(K)), K.values(), fontsize=8)
    ax[1].set(ylabel='share of 512 starts [%]', ylim=(0, 100))
    for q in P:
        v = 100 * P[q]['distance_m'][~P[q]['distance_m'].isnan()].sort().values
        ax[2].plot(v, 100 * torch.arange(1, len(v) + 1) / len(v), color=col[q], lw=2, label=f'{q}, median {float(v.median()):.0f} cm')
    ax[2].axvline(10, color='#9ca3af', lw=1, ls=':')
    ax[2].set(xlabel='distance plan - motion 0.5 s after the hold [cm]', ylabel='share of the episodes below [%]', xlim=(0, None), ylim=(0, 100))
    for z in ax:
        z.legend(frameon=False)
        z.spines[['top', 'right']].set_visible(False)
    fig.tight_layout(), fig.savefig(HERE / 'figures/stage18_final.png', dpi=130)


def figure(E, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    col, fig, ax = dict(S1b='#6b7280', S3a0='#eb6834', S3a1='#2a78d6'), *plt.subplots(1, 3, figsize=(15, 4.6))
    for z, k, f, x in ((ax[0], 'distance_m', 100, 'distance plan - motion 0.5 s after the hold [cm]'), (ax[1], 'direction_deg', 1, 'direction of the leaving, plan - motion [deg]')):
        for n, c in col.items():
            v = E[n][k]
            v = (v[~v.isnan()] * f).sort().values
            z.plot(v, 100 * torch.arange(1, len(v) + 1) / len(v), color=c, lw=2, label=f'{n}, median {float(v.median()):.0f}')
        z.set(xlabel=x, ylabel='share of the episodes below [%]', xlim=(0, None), ylim=(0, 100))
        z.legend(frameon=False, loc='lower right')
    ax[0].axvline(10, color='#9ca3af', lw=1, ls=':')
    K = dict(success='grasp\nsuccess', whole='whole\nbody', contact_after_hold='contact\nafter hold', whole_flows_01='whole +\nnon-stop 0.1', whole_flows_02='whole +\nnon-stop 0.2')
    for i, (n, c) in enumerate(col.items()):
        b = ax[2].bar([j + .27 * (i - 1) for j in range(len(K))], [100 * out['structures'][n][k] for k in K], .25, color=c, label=n)
        ax[2].bar_label(b, fmt='%.0f', fontsize=8)
    ax[2].set_xticks(range(len(K)), K.values(), fontsize=8)
    ax[2].set(ylabel='share of 512 starts [%], not trained with S3a', ylim=(0, 112))
    ax[2].legend(frameon=False, ncols=3, loc='upper right')
    for z in ax:
        z.spines[['top', 'right']].set_visible(False)
    fig.tight_layout(), fig.savefig(HERE / 'figures/stage18.png', dpi=130)


if __name__ == '__main__':
    dict(solve=solve, judge=judge, cause=cause, length=length, final=final, after=after)[sys.argv[1]](sys.argv[2:])
