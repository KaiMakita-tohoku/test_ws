"""Run n2: V6 (V4 without the slowness of the leaving) and V7 (besides without the via state of the leaving) against V4 of n1. Rules fixed before any result: knowledge/tasks/ee_field_n2.md.

  python -m ee_field_rl.n2 base            stored motions: main measure of V0, V1, V3, V4, other radii of the yardstick, planned against measured way -> results/n2_base.json
  python -m ee_field_rl.n2 reach SOURCE    40 draws per start from SOURCE (policy: V4 of n1 | new: the actor the training begins with | even | trained_V7: V7 of n2, after the training), plans only -> results/n2_reach_SOURCE.json
  python -m ee_field_rl.n2 cands           most likely actions of V4 (n1) read as V6 and V7, E0 .. E3 -> cache/cand_n2pre_*.pt; how far the gripper turns while the fingers close -> results/n2_closing.json
  python -m ee_field_rl.place phys n2pre 0 V6,V7 E0,E1,E2,E3       1,024 trials, once
  python -m ee_field_rl.n2 gate            may V6 and V7 be trained? -> results/n2_gate.json"""
import json
import sys

import torch

from ee_geometry_rl import config as K

from . import config as F
from . import detour as DT
from . import outline as O
from . import passage as A
from . import place as L
from . import policy as PO
from . import score as SE
from . import shortcut as SC
from . import trajectory as T
from .passage import DEV, q3, wrap

PLACES, NEW = ('E0', 'E1', 'E2', 'E3'), ('V6', 'V7')
OLD = dict(V0=('f1', 25), V1=('f1', 25), V3=('n1', 25), V4=('n1', 25))
# points of 128 x 4 motions, mean difference to V4; a variant that breaks one is not trained
GATE = dict(grasp=-2., held_to_the_exit=-3., lost_after_the_hold=2., table_contact=2., sunk_more_than_2_mm=2., moved_before_the_beam=2., fell_before_the_hold=2.)
GATE_ONE_PLACE = -5.                                                         # strict grasp at any single place


def est(x):
    return SE.cl(x.float())


def mean(R, k):
    """[128] mean over the places."""
    return torch.stack([R[e][0][k].float() for e in PLACES]).mean(0)


def base():
    out = dict(note='main: held to the exit, measured speed never below 0.5 m/s from 0.5 s before the beam to the exit, at most 1 m more way than the yardstick, no short cut (> 0.2 m saved across the board). % of all starts, mean of E0 .. E3, 95 % over the 128 starts', sets={}, radius={}, way_planned_against_measured={})
    for v, (r, u) in OLD.items():
        for rad in (.15, .3, .5, .75):
            R = {e: SE.rows(r, v, u, e, rad) for e in PLACES}
            o = {k: est(mean(R, k)) for k in ('main', *(f'{a}_{q}' for a in ('fast_around_and_detour_up_to', 'fast_and_detour_up_to', 'held_and_detour_up_to') for q in (.5, 1, 2)))}
            ex = torch.cat([R[e][1]['detour_whole_m'][R[e][0]['held_to_the_exit']] for e in PLACES])
            out['radius'].setdefault(str(rad), {})[v] = dict(main=o['main'], up_to={q: o[f'fast_around_and_detour_up_to_{q}'] for q in (.5, 1, 2)}, detour_m=q3(ex, 2))
            if rad == DT.R:
                out['sets'][v] = o | {k: est(mean(R, k)) for k in ('grasp', 'held_to_the_exit', 'to_the_exit_0.5', 'short_cut')} | dict(by_place={e: {k: SE.ci(R[e][0][k]) for k in ('main', 'grasp', 'short_cut', 'to_the_exit_0.5')} for e in PLACES})
        d = []
        for e in PLACES:                                                     # the yardstick is compared with the plan: is the way really driven as long?
            s, c, p = A.load(r, u, v, e)
            n, m = c['ticks'].to(DEV), A.measured(s, c, p)
            on = lambda x: torch.arange(x.shape[1], device=DEV)[None] < n[:, None]
            a, b = c['motion']['vref'].to(DEV)[..., :2].norm(dim=-1), p['series']['v'].to(DEV).float()[..., :2].norm(dim=-1)
            d.append((((b * on(b)).sum(1) - (a * on(a)).sum(1)) * K.DT).cpu()[m['grasp']])
        out['way_planned_against_measured'][v] = q3(torch.cat(d), 4)
    json.dump(out, open(F.RESULTS / 'n2_base.json', 'w'), indent=1)
    for v, o in out['sets'].items():
        print(v, {k: x for k, x in o.items() if k != 'by_place'})
    for k, o in out['radius'].items():
        print('radius', k, o)
    print(out['way_planned_against_measured'])


def reach(source, draws=40):
    from . import leaving_study as LS
    from .after_n1 import nominal
    from .train import observe
    forms = dict(V4=('V4', False), V6=('V6', False), V7=('V7', False), V7_straight_exit=('V7', True))
    if source == 'trained_V7':                                               # after n2: draws of its own policy
        forms = dict(V7=('V7', False))
    a = PO.load(torch.load(F.CACHE / ('n2_V7_u25.pt' if source == 'trained_V7' else 'n1_V4_u25.pt'), map_location=DEV, weights_only=False))[0]
    got = {n: [] for n in forms}
    for e in ('E0', 'E1'):
        s = L.scene(e)
        o, y, gen, one = O.rectangle(s), DT.yardstick(s), torch.Generator(device=DEV).manual_seed(5), {n: [] for n in forms}
        obs = observe(F.VARIANTS['V4'], s)
        if source == 'new':
            a = PO.actor(F.VARIANTS['V7']['form'], obs.shape[1], K.SEED)     # the same first weights in all variants
        with torch.no_grad():
            d = a.dist(obs)
        for _ in range(draws):
            with torch.no_grad():
                k, _, x = a.head.draw(d, gen)
            if source == 'even':
                q = torch.rand(x.shape, generator=gen, device=DEV) * 2 - 1
                x[:, T.G0 + 3:], x[:, 2 * T.VIA:3 * T.VIA] = q[:, T.G0 + 3:], q[:, 2 * T.VIA:3 * T.VIA]
            for n, (v, straight) in forms.items():
                z = x.clone()
                if straight:
                    z[:, T.E0 + 1] = 0.
                P = T.plans(s, k, z, F.VARIANTS[v]['form'])
                P['tg'] = torch.where(P['fine'], P['tg'], 1.)                 # plans that are not allowed may be longer than the samples
                R, tk, tg = P['R'], P['ticks'], P['tg']
                h = DT.measure(P, s, y=y)
                sp = R[1][..., :2].norm(dim=-1)
                t, b = torch.arange(sp.shape[1], device=DEV)[None], (tg * 100).long()[:, None]
                there = ((R[0][..., :2] - s['region'][:, None]).norm(dim=-1) <= .15) & (t > b)
                end = torch.where(there.any(1), there.float().argmax(1), tk - 1)[:, None]
                low = torch.where((t >= b - 50) & (t <= end), sp, 99.).amin(1)
                ok = LS.checked(s, dict(ticks=tk, t_grasp=tg), nominal(s, P, tg), R, tk, there.any(1), P['fine'])[0]
                one[n].append(torch.stack(((P['fine'] & torch.stack(list(ok.values())).all(0)).float(), low, h['excess'], SC.measure(P, o, s)['saved']), 1))
        for n in forms:
            got[n].append(torch.stack(one[n], 1))
    out = dict(source=source, draws=draws, note='E0 and E1, 256 conditions; the same draws for every form; limits, no jump at the grasp, gripper and object clear of the board, exit reached, work space; a nominal grasp is assumed, no physics. share: % of all draws; starts: % of the conditions with at least one among the draws. V7: direction at the exit as the policy may choose it; V7_straight_exit: fixed', table={})
    for n, x in got.items():
        f, low, ex, sv = torch.cat(x).unbind(-1)
        f = f > 0
        fast, no = low >= .5, sv < SC.CUT
        M_ = dict(allowed=f, never_below_05=fast, detour_below_05=ex < .5, detour_up_to_1=ex <= 1, no_short_cut=no, fast_and_detour_below_05=fast & (ex < .5), fast_and_detour_up_to_1=fast & (ex <= 1), main_05=fast & no & (ex < .5), main=fast & no & (ex <= 1))
        out['table'][n] = {k: dict(share=round(100 * float((m & f).float().mean()), 1), starts=round(100 * float((m & f).any(1).float().mean()), 1)) for k, m in M_.items()}
        if source == 'trained_V7':                                           # the same for the conditions in which the most likely motion cuts across the board
            o = torch.cat([SE.rows('n2', 'V7', 25, e)[0]['short_cut'] for e in ('E0', 'E1')]).to(f.device)
            out['where_the_most_likely_motion_cuts'] = dict(conditions=int(o.sum()), **{k: int((m & f).any(1)[o].sum()) for k, m in M_.items()})
            print(out['where_the_most_likely_motion_cuts'])
        print(source, n, {k: (v['share'], v['starts']) for k, v in out['table'][n].items()})
    json.dump(out, open(F.RESULTS / f'n2_reach_{source}.json', 'w'), indent=1)


def closing(P, s, span=(0., .1, .2, .3)):
    """What the plan does while the fingers close (behind the planned grasp): turn of the direction of travel, distance from going straight on, acceleration; the pitch stands still."""
    p, v, a = (q[..., :5] for q in P['R'][:3])
    i, g = torch.arange(len(p), device=DEV), (P['tg'] * 100).round().long() - 1
    at = lambda x, k: x[i, (g + k).clamp(0, x.shape[1] - 1)]
    o, v0, p0 = {}, at(v, 0), at(p, 0)
    for t in span[1:]:
        n = round(t * 100)
        o[f'turned_deg_{t}'] = wrap(T.angle(at(v, n)[:, :2]) - T.angle(v0[:, :2])).abs() / A.D
        o[f'beside_straight_on_mm_{t}'] = 1000 * (at(p, n)[:, :2] - p0[:, :2] - v0[:, :2] * t).norm(dim=-1)
        o[f'acceleration_{t}'] = torch.stack([at(a, k)[:, :2].norm(dim=-1) for k in range(n + 1)]).amax(0)
        o[f'speed_{t}'] = at(v, n)[:, :2].norm(dim=-1)
        o[f'yaw_turned_deg_{t}'] = (at(p, n)[:, 3] - p0[:, 3]).abs() / A.D
        o[f'risen_mm_{t}'] = 1000 * (at(p, n)[:, 2] - p0[:, 2])
    return o


def cands():
    out = dict(note=closing.__doc__, motions='most likely motions of V4 (n1) at E0 .. E3, leaving read as V4, V6, V7', table={})
    got = {v: [] for v in ('V4', *NEW)}
    for e in PLACES:
        s, c, _ = A.load('n1', 25, 'V4', e, False)
        k, x = c['kind'].to(DEV), c['action'].to(DEV)
        for v in got:
            form = F.VARIANTS[v]['form']
            P = T.plans(s, k, x, form)
            if v == 'V4':
                old = P
                assert torch.equal(P['R'][0].cpu(), c['motion']['pref']) and torch.equal(P['ticks'].cpu(), c['ticks']), 'V4 is not what it was'
            else:
                n = min(P['R'][0].shape[1], old['R'][0].shape[1])
                before = (torch.arange(1, n + 1, device=DEV)[None] * K.DT <= P['tg'][:, None]) & P['fine'][:, None] & old['fine'][:, None]
                assert max(float(((a[:, :n] - b[:, :n]).abs().amax(-1) * before).max()) for a, b in zip(P['R'], old['R'])) < 1e-4, 'the approach has changed'
                f = F.CACHE / f'cand_n2pre_{v}_0_{e}.pt'
                assert not f.exists(), f
                torch.save(dict(motion={h: q.cpu() for h, q in zip(('pref', 'vref', 'aref', 'jref'), P['R'])}, ticks=P['ticks'].cpu(), t_grasp=P['tg'].cpu(), scene={h: q.cpu() for h, q in s.items() if torch.is_tensor(q) and q.dim() and len(q) == 128}, action=x.cpu(), kind=k.cpu(), some=P['fine'].cpu(), form=form, alpha=P['alpha'].cpu()), f)
            got[v].append({q: torch.where(P['fine'], y, torch.nan) for q, y in closing(P, s).items()} | dict(fine=P['fine'].float()))
    for v, x in got.items():
        x = {q: torch.cat([y[q] for y in x]) for q in x[0]}
        out['table'][v] = dict(allowed=int(x['fine'].sum()), **{q: q3(y, 2) for q, y in x.items() if q != 'fine'}, turned_by_more_than_20_deg_in_02_s=int((x['turned_deg_0.2'] > 20).sum()))
        print(v, out['table'][v])
    json.dump(out, open(F.RESULTS / 'n2_closing.json', 'w'), indent=1)


def just_after(run, v, u, e):
    """Measured: level speed and acceleration in the 0.3 s behind the hold, turn of the travel between beam and hold."""
    s, c, p = A.load(run, u, v, e)
    V, j = p['series']['v'].to(DEV).float()[..., :2], p['judged']
    b, h = (j[k].long().to(DEV) for k in ('beam', 'hold'))
    ok = c['some'].to(DEV) & (b >= 0) & (h >= 0)
    i, t = torch.arange(128, device=DEV), torch.arange(V.shape[1], device=DEV)[None]
    sm = torch.nn.functional.avg_pool1d(V.transpose(1, 2), 5, 1, 2, count_include_pad=False).transpose(1, 2)      # 50 ms
    a = torch.nn.functional.pad((sm[:, 2:] - sm[:, :-2]) / (2 * K.DT), (0, 0, 1, 1)).norm(dim=-1)
    w = (t >= h[:, None]) & (t <= h[:, None] + 30)
    at = lambda k: sm[i, k.clamp(0, V.shape[1] - 1)]
    o = dict(speed_at_the_hold=at(h).norm(dim=-1), speed_03_s_later=at(h + 30).norm(dim=-1), largest_acceleration_03_s=torch.where(w, a, 0.).amax(1), turned_from_beam_to_hold_deg=wrap(T.angle(at(h)) - T.angle(at(b))).abs() / A.D, seconds_from_beam_to_hold=(h - b) * K.DT)
    return {k: torch.where(ok, x, torch.nan).cpu() for k, x in o.items()}


def gate():
    keys = ('grasp', 'held_to_the_exit', 'lost_after_the_hold', 'closed_on_nothing', 'table_contact', 'sunk_more_than_2_mm', 'moved_before_the_beam', 'fell_before_the_hold', 'not_allowed', 'to_the_exit_0.5', 'short_cut', 'main')
    sets = dict(V4=('n1', 25), V6=('n2pre', 0), V7=('n2pre', 0))
    R = {v: {e: SE.rows(r, v, u, e) for e in PLACES} for v, (r, u) in sets.items()}
    out = dict(rules=dict(GATE, strict_grasp_at_one_place=GATE_ONE_PLACE), all={}, by_place={}, difference={}, failures={}, just_after={}, may_be_trained={})
    for v in sets:
        out['all'][v] = {k: est(mean(R[v], k)) for k in keys}
        out['by_place'][v] = {e: {k: int(R[v][e][0][k].sum()) for k in keys} | dict(slowest=q3(R[v][e][1]['slowest'][R[v][e][0]['grasp']], 3)) for e in PLACES}
        y = [just_after(sets[v][0], v, sets[v][1], e) for e in PLACES]
        out['just_after'][v] = {k: q3(torch.cat([q[k] for q in y]), 3) for k in y[0]}
        if v == 'V4':
            continue
        d = out['difference'][v] = {k: est(mean(R[v], k) - mean(R['V4'], k)) for k in keys}
        one = {e: round(100 * float((R[v][e][0]['grasp'].float() - R['V4'][e][0]['grasp'].float()).mean()), 1) for e in PLACES}
        bad = [k for k, g in GATE.items() if (d[k][0] < g if g < 0 else d[k][0] > g)] + [f'grasp at {e}' for e, x in one.items() if x < GATE_ONE_PLACE]
        out['difference'][v]['grasp_by_place'] = one
        out['failures'][v] = [dict(place=e, start=int(i), held_by_V4=bool(R['V4'][e][0]['grasp'][i]), why=next((k for k in ('not_allowed', 'table_contact', 'closed_on_nothing', 'lost_after_the_hold', 'fell_before_the_hold') if R[v][e][0][k][i]), 'other')) for e in PLACES for i in (~R[v][e][0]['grasp']).nonzero()[:, 0]]
        out['may_be_trained'][v] = dict(yes=not bad, broken=bad)
    json.dump(out, open(F.RESULTS / 'n2_gate.json', 'w'), indent=1)
    for k in ('all', 'difference', 'just_after', 'may_be_trained'):
        for v, x in out[k].items():
            print(k, v, x)
    for v, x in out['by_place'].items():
        for e, y in x.items():
            print(v, e, y)
    for v, x in out['failures'].items():
        print('no strict grasp', v, [(q['place'], q['start'], q['why'], 'V4 held it' if q['held_by_V4'] else '') for q in x])


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
