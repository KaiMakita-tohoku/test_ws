"""Run n3: V8 = V7 with the cost of ways in the place of `deep`. Rules fixed before any number: knowledge/tasks/ee_field_n3.md.

  python -m ee_field_rl.n3 cases      made-up paths: what `deep` and both versions of shortcut.cost ask for them -> results/n3_cases.json
  python -m ee_field_rl.n3 rewards    R0 .. R3 on the eight motions of the same start from the rounds of V7, and may V8 be trained? -> results/n3_rewards.json
  python -m ee_field_rl.n3 terms      are saved and before the same thing paid twice, is half .3 m right; rules in chapter 8 -> results/n3_terms.json
  python -m ee_field_rl.n3 agree      stored results of V4 and V7 come out as before; the reward of the training = R2 of this file -> results/n3_agree.json
  python -m ee_field_rl.n3 objects    what V4 and V7 do to the object, by alpha, pitch, speed, diameter, place -> results/n3_objects.json
No training and no simulator in this file."""
import json
import sys

import torch

from ee_geometry_rl import config as K
from ee_geometry_rl import geometry as GE

from . import config as F
from . import leave as LV
from . import outline as O
from . import passage as A
from . import place as L
from . import shortcut as SC
from .passage import DEV, q3

PLACES = ('E0', 'E1', 'E2', 'E3')
ROUNDS = tuple(range(0, 25, 2))
W, H = .6, .4                                                                # half sizes of the board of the cases


def path(points, grasp, v=1.):
    """Plan along straight pieces at v m/s; the grasp is the end of piece number `grasp`."""
    p = torch.tensor(points, device=DEV)
    n = [max(int(float((b - a).norm()) / v / .01), 1) for a, b in zip(p, p[1:])]
    q = torch.cat([a + (b - a) * (torch.arange(k, device=DEV)[:, None] + 1) / k for a, b, k in zip(p, p[1:], n)])
    w = torch.cat([((b - a) / k / .01).expand(k, 2) for a, b, k in zip(p, p[1:], n)])
    return dict(R=[torch.nn.functional.pad(x, (0, 3))[None] for x in (q, w)], ticks=torch.tensor([len(q)], device=DEV), tg=torch.tensor([sum(n[:grasp]) * .01], device=DEV))


def asked(points, grasp, obj, v=1.):
    """Costs of a path on the board W x H with the object at obj (their weights included)."""
    P = path(points, grasp, v)
    t = lambda *x: torch.tensor([x], device=DEV)
    s = dict(centre=t(0., 0.), tyaw=torch.zeros(1, device=DEV), half=t(W, H), obj=t(*obj, 0.))
    o = O.rectangle(s)
    a, b, d = SC.measure(P, o, s), SC.measure(P, o, s, whole=True), GE.costs(P, s)['deep']
    f = lambda x: round(float(x), 3)
    return dict(deep=f(.2 * d / (d + 1)), first=f(.4 * SC.cost(a)), whole=f(.4 * SC.cost(b)), saved_first=f(a['saved']), saved_whole=f(b['saved']), before=f(b['before']), behind=f(b['behind']), stretches=int(b['stretches']))


def paths():
    """name -> (points, piece that ends with the grasp, object)."""
    y = -H + .10                                                             # object 10 cm from the lower edge
    z = -H + .02                                                             # object of 40 mm that touches the edge
    wave = [[.5, -H - .05], [.45, -H + .03], [.4, -H - .05], [.35, -H + .03], [.3, -H - .05], [.25, -H + .03], [.2, -H - .05], [.15, -H + .03], [.1, -H - .05]]
    return {
        'straight in over the edge, straight out': ([[0., -1.5], [0., y], [0., -1.5]], 1, (0., y)),
        'straight in, slides out along the edge': ([[-.9, -1.], [0., y], [.9, y]], 1, (0., y)),
        'round the board, then in': ([[0., 1.5], [.8, .6], [.8, -.6], [0., y], [0., -1.5]], 3, (0., y)),
        'along inside of the edge': ([[-1.5, y], [0., y], [0., -1.5]], 1, (0., y)),
        'through the middle': ([[0., 1.5], [0., y], [0., -1.5]], 1, (0., y)),
        'through the middle, 2 m/s': ([[0., 1.5], [0., y], [0., -1.5]], 1, (0., y), 2.),
        'over a corner, 6 cm deep': ([[.9, .2], [.5, -H - .1], [.2, -H - .2], [0., y], [0., -1.5]], 3, (0., y)),
        'touches a corner, then round to the object from outside (object at the edge)': ([[.75, -.1], [.45, -.6], [0., -.6], [0., -H - .003], [0., -1.5]], 3, (0., z)),
        'deep in and back to the object from the same side': ([[-.2, -1.5], [-.2, .1], [.0, .1], [0., y], [0., -1.5]], 3, (0., y)),
        'deep in after the grasp, out on the same side': ([[0., -1.5], [0., y], [.0, .1], [.2, .1], [.2, -1.5]], 1, (0., y)),
        'through the middle, then 5 times in and out at the edge': ([[0., 1.5], [0., -.6], [.55, -.6], *wave, [0., y], [0., -1.5]], len(wave) + 3, (0., y)),
        'object at the edge: straight to it and out': ([[0., -1.5], [0., -H + .01], [0., -1.5]], 1, (0., z)),
        'object at the edge: along the edge': ([[-1.5, -H + .01], [0., -H + .01], [1.5, -H + .01]], 1, (0., z)),
        'object at the edge: through the middle': ([[0., 1.5], [0., -H + .01], [0., -1.5]], 1, (0., z)),
    }


def cases():
    out = {k: asked(*(v[:3]), *(v[3:])) for k, v in paths().items()}
    json.dump(dict(note='costs with their weights: deep .2 (V4 .. V7), first: shortcut.cost as designed for V5 .4, whole: with the gaps closed .4; [m] besides', cases=out), open(F.RESULTS / 'n3_cases.json', 'w'), indent=1)
    for k, v in out.items():
        print(f'{k:80s}', v)


# ------------------------------------------------------------------ R0 .. R3
def stored_round(u):
    from .after_n1 import round_of
    from . import detour as DT
    z, s, P, y = round_of(u, 'n2', 'V7')
    o = O.rectangle(s)
    a, b, g, d = SC.measure(P, o, s), SC.measure(P, o, s, whole=True), GE.costs(P, s), DT.measure(P, s, y=y)
    j = {k: v.to(DEV) for k, v in z['judged'].items()}
    pt, f = {k: v.to(DEV) for k, v in z['part'].items()}, P['fine']
    on = lambda x: torch.where(f, x, 0.)
    rest = sum(v for k, v in pt.items() if k != 'deep')
    r = {'R0': rest + pt['deep'], 'R1': rest + 2 * pt['deep'], **{f'{n}{t}': rest - on(w * SC.cost(m)) for n, w in (('R2', .2), ('R3', .4)) for t, m in (('', b), (' first', a))}}
    k = L.places(K.STARTS, F.EDGE, u)[0].repeat_interleave(K.GROUP).to(DEV)
    return dict(r=r, good=f & j['held_after'].bool(), fine=f, low=LV.slowest(j), saved=a['saved'], saved_whole=b['saved'], excess=d['excess'], beyond=(g['depth'] - g['object_depth']).clamp_min(0), over=g['over_before'] + g['over_behind'], before=b['before'], behind=b['behind'], same=b['before_while_saving'], need=b['need'], rest=rest, cost=on(.4 * SC.cost(b)), cost_first=on(.4 * SC.cost(a)), stretches=b['stretches'], sunk=j['sunk_mm'], pushed=j['pushed_mm'], alpha=z['alpha'].to(DEV).abs() / A.D, v=j['v_beam'], place=k, side=z['side'].to(DEV), deep=-pt['deep'])


def rewards():
    X = [stored_round(u) for u in ROUNDS]
    R = {k: torch.cat([q['r'][k] for q in X]).view(-1, K.GROUP) for k in X[0]['r']}
    Y = {k: torch.cat([q[k] for q in X]).view(-1, K.GROUP) for k in X[0] if k != 'r'}
    fast, cut, far = Y['good'] & (Y['low'] >= .5), Y['saved'] > SC.CUT, Y['excess'] > 1
    C = {'good: fast, no short cut': fast & ~cut, 'of these detour up to 1 m (main measure)': fast & ~cut & ~far, 'of these detour over 1 m': fast & ~cut & far, 'fast with a short cut': fast & cut, 'held, slower than 0.5 m/s': Y['good'] & ~fast, 'run, not held': Y['fine'] & ~Y['good'], 'deeper than the object + 15 cm': Y['fine'] & (Y['beyond'] > .15), 'object sunk or pushed over 2 mm': Y['fine'] & ((Y['sunk'] > 2) | (Y['pushed'] > 2))}
    i, k = torch.triu_indices(K.GROUP, K.GROUP, 1, device=DEV)

    def above(r, a, b, m):
        """% of the pairs (a, b) of one start in which a is paid more."""
        d = r[:, i] - r[:, k]
        p, q = a[:, i] & b[:, k] & m[:, None], b[:, i] & a[:, k] & m[:, None]
        n = int(p.sum() + q.sum())
        return [round(100 * float(((d > 0) & p).sum() + ((d < 0) & q).sum()) / max(n, 1), 2), n]
    good, short, n_ = C['good: fast, no short cut'], C['fast with a short cut'], ['all', *PLACES, 'start_front', 'start_side', 'start_behind']
    G = [torch.ones(len(fast), dtype=torch.bool, device=DEV), *(Y['place'][:, 0] == h for h in range(4)), *(Y['side'][:, 0] == h for h in range(3))]
    out = dict(note=rewards.__doc__, rounds=ROUNDS, groups=len(fast), rewards={})
    for n, r in R.items():
        adv = (r - r.mean(1, keepdim=True)) * K.GROUP / (K.GROUP - 1)
        adv = adv / adv.std()
        o = out['rewards'][n] = {}
        for h, m in zip(n_, G):
            b = r.argmax(1, keepdim=True)
            g = lambda x: x.gather(1, b)[:, 0][m].float()
            at = g(Y['good']) > 0
            o[h] = dict(good_above_short_cut=above(r, good, short, m), near_above_far_detour=above(r, good & ~far, good & far, m), far_detour_above_short_cut=above(r, good & far, short, m), failure_above_held=above(r, Y['fine'] & ~Y['good'], Y['good'], m), slow_above_good=above(r, Y['good'] & ~fast, good, m),
                        best_of_eight=dict(grasp=round(100 * float(g(Y['good']).mean()), 2), fast=round(100 * float(g(fast).mean()), 2), short_cut=round(100 * float(g(cut & Y['fine']).mean()), 2), main=round(100 * float(g(good & ~far).mean()), 2), beyond_the_object_m=round(float(g(Y['beyond'])[at].mean()), 4), detour_m=round(float(g(Y['excess'])[at].mean()), 3), over_the_board_m=round(float(g(Y['over'])[at].mean()), 3), sunk_or_pushed=round(100 * float(g(C['object sunk or pushed over 2 mm']).mean()), 2), alpha_deg=round(float(g(Y['alpha'])[at].mean()), 1)),
                        mean_advantage={c: round(float(adv[q & m[:, None]].mean()), 3) for c, q in C.items() if bool((q & m[:, None]).any())})
    legit = good & (Y['before'] + Y['behind'] <= 0)
    q = lambda x, m: [round(float(v), 3) for v in x[m].quantile(torch.tensor([.5, .9, .95, .99], device=DEV))]
    corner = Y['fine'] & (Y['saved'] - Y['saved_whole'] > .05)
    out['costs'] = dict(motions={c: int(m.sum()) for c, m in C.items()}, quantiles='50, 90, 95, 99 %', legitimate=dict(motions=int(legit.sum()), whole=q(Y['cost'], legit), first=q(Y['cost_first'], legit), deep=q(Y['deep'], legit)), short_cuts=dict(whole=q(Y['cost'], short), first=q(Y['cost_first'], short), deep=q(Y['deep'], short)),
                        stretches_over_4=int((Y['fine'] & (Y['stretches'] > 4)).sum()), most_stretches=int(Y['stretches'].max()), charged_too_much_by_the_first_version_over_5_cm=int(corner.sum()), depth_before_the_grasp_free_in_the_first_version=int((Y['fine'] & (Y['before'] > .05) & (Y['saved'] <= .05)).sum()), label_differs=int((Y['fine'] & (cut != (Y['saved_whole'] > SC.CUT))).sum()), fine=int(Y['fine'].sum()))
    a, b, c, d = (out['rewards'][x] for x in ('R0', 'R1', 'R2', 'R3'))
    p = lambda o, h='all': o[h]['good_above_short_cut'][0]
    e = lambda o, x, h='all': o[h]['best_of_eight'][x]
    rule = {'1 effect': p(d) - p(a) >= 10 and p(d) >= p(c) and p(d) >= p(b), '2 grasp and speed': e(d, 'grasp') - e(a, 'grasp') >= -1 and e(d, 'fast') - e(a, 'fast') >= -2, '3 failures': d['all']['failure_above_held'][0] - a['all']['failure_above_held'][0] <= .5, '4 depth': e(d, 'beyond_the_object_m') - e(a, 'beyond_the_object_m') < .01, '5 legitimate motions': out['costs']['legitimate']['whole'][2] <= .10, '6 object at the edge': p(d, 'E1') > p(a, 'E1') and e(d, 'grasp', 'E1') - e(a, 'grasp', 'E1') >= -2}
    out['rules'], out['may_be_trained'] = rule, all(rule.values())
    json.dump(out, open(F.RESULTS / 'n3_rewards.json', 'w'), indent=1)
    sweep(R['R0'] + Y['deep'], Y, good, short, fast, cut, far, legit, above)
    for n, o in out['rewards'].items():
        print(n, json.dumps(o['all']))
    for h in n_[1:]:
        print(h, {n: (o[h]['good_above_short_cut'], o[h]['best_of_eight']['short_cut'], o[h]['best_of_eight']['grasp'], o[h]['best_of_eight']['main']) for n, o in out['rewards'].items()})
    print(json.dumps(out['costs'])), print(rule, 'MAY BE TRAINED', out['may_be_trained'])


def sweep(rest, Y, good, short, fast, cut, far, legit, above):
    """Added AFTER the verdict, to explain it: the cost of ways (whole) with other weights, and what the best of eight becomes in the starts in which R0 takes a fast short cut. Stored motions only."""
    ok, m = torch.ones(len(rest), dtype=torch.bool, device=DEV), (rest - Y['deep']).argmax(1, keepdim=True)
    was = short.gather(1, m)[:, 0]
    out = dict(note=sweep.__doc__, weights={})
    for w in (0., .1, .15, .2, .25, .3, .4):
        r = rest - w / .4 * Y['cost'] if w else rest - Y['deep']
        b = r.argmax(1, keepdim=True)
        g = lambda x: x.gather(1, b)[:, 0]
        p = lambda x: round(100 * float(x.float().mean()), 2)
        out['weights'][f'{w}' if w else 'R0'] = dict(good_above_short_cut=above(r, good, short, ok)[0], slow_above_good=above(r, Y['good'] & ~fast, good, ok)[0], grasp=p(g(Y['good'])), fast=p(g(fast)), good=p(g(good)), main=p(g(good & ~far)), short_cut=p(g(cut & Y['fine'])), legitimate_95=round(float((w / .4 * Y['cost'])[legit].quantile(.95)), 3) if w else 0.,
                                                 where_R0_takes_a_fast_short_cut=dict(starts=int(was.sum()), still=p(g(short)[was]), good_instead=p(g(good)[was]), slow_instead=p(g(Y['good'] & ~fast)[was]), a_good_one_among_the_eight=p(good.any(1)[was])))
    json.dump(out, open(F.RESULTS / 'n3_weights.json', 'w'), indent=1)
    for k, v in out['weights'].items():
        print('WEIGHT', k, v)


# ------------------------------------------------------------------ double counting and saturation (weight .2)
WEIGHT, HALF, HALVES = .2, .3, (.15, .3, .6, 1.)


def terms():
    X = [stored_round(u) for u in ROUNDS]
    Y = {k: torch.cat([q[k] for q in X]).view(-1, K.GROUP) for k in X[0] if k != 'r'}
    f, sv, be, bh = Y['fine'], Y['saved_whole'], Y['before'], Y['behind']
    fast, cut, far = Y['good'] & (Y['low'] >= .5), Y['saved'] > SC.CUT, Y['excess'] > 1
    good, short = fast & ~cut, fast & cut
    legit = good & (be + bh <= 0)
    slight = good & (be + bh > 0) & (Y['beyond'] < .10)
    qs = lambda x, m: dict(mean=round(float(x[m].mean()), 4), q50_90_95_99=[round(float(v), 3) for v in x[m].quantile(torch.tensor([.5, .9, .95, .99], device=DEV))]) if bool(m.any()) else None
    pc = lambda x, m: round(100 * float(x[m].float().mean()), 2)
    C = {'all that were run': f, 'good': good, 'legitimate (good, never deeper than the object + 5 cm)': legit, 'fast with a short cut': short}
    inner = lambda x: x - x.mean(1, keepdim=True)
    full = Y['good'].all(1)
    rank = lambda a, b, m: round(float(torch.corrcoef(torch.stack((a[m], b[m])))[0, 1]), 3)
    out = dict(note='stored rounds of V7, weight .2; eight motions of one start side by side', parts={n: dict(motions=int(m.sum()), saved=qs(sv, m), before=qs(be, m), behind=qs(bh, m), saved_over_5_cm=pc(sv > .05, m), before_over_5_cm=pc(be > .05, m), behind_over_5_cm=pc(bh > .05, m), saved_and_before=pc((sv > .05) & (be > .05), m), before_without_saved=pc((sv <= .05) & (be > .05), m), saved_without_before=pc((sv > .05) & (be <= .05), m), cost=qs(WEIGHT * (sv + be + bh) / (sv + be + bh + HALF), m)) for n, m in C.items()})
    out['correlation'] = {f'{a} ~ {b}': dict(all=rank(x, y, f), within_a_start=rank(inner(x), inner(y), full[:, None].expand_as(f))) for a, b, x, y in (('saved', 'before', sv, be), ('saved', 'behind', sv, bh), ('before', 'behind', be, bh))}
    out['share_of_before_on_stretches_that_save_over_5_cm'] = round(100 * float(Y['same'][f].sum() / be[f].sum()), 1)
    m = f & (be > .05)
    out['same_stretch'] = dict(motions_with_before=int(m.sum()), mostly_on_saving_stretches=pc(Y['same'] > .5 * be, m))
    i, k = torch.triu_indices(K.GROUP, K.GROUP, 1, device=DEV)

    def above(r, a, b):
        d = r[:, i] - r[:, k]
        p, q = a[:, i] & b[:, k], b[:, i] & a[:, k]
        return round(100 * float(((d > 0) & p).sum() + ((d < 0) & q).sum()) / max(int(p.sum() + q.sum()), 1), 2)

    def judged(c, n=None):
        """c: cost [starts, 8], positive, weight included."""
        r = Y['rest'] - c
        b = r.argmax(1, keepdim=True)
        g = lambda x: x.gather(1, b)[:, 0].float()
        at = g(Y['good']) > 0
        return dict(good_above_short_cut=above(r, good, short), slow_above_good=above(r, Y['good'] & ~fast, good), failure_above_held=above(r, f & ~Y['good'], Y['good']), deep_above_shallow=above(r, good & (Y['beyond'] > .15), good & (Y['beyond'] < .05)), best=dict(grasp=round(100 * float(g(Y['good']).mean()), 2), fast=round(100 * float(g(fast).mean()), 2), good=round(100 * float(g(good).mean()), 2), main=round(100 * float(g(good & ~far).mean()), 2), short_cut=round(100 * float(g(cut & f).mean()), 2), held_but_slow=round(100 * float(g(Y['good'] & ~fast).mean()), 2), beyond_the_object_m=round(float(g(Y['beyond'])[at].mean()), 4), detour_m=round(float(g(Y['excess'])[at].mean()), 3)),
                    cost=dict(legitimate=qs(c, legit), slightly_deep=qs(c, slight), short_cut=qs(c, short), short_cut_over_1_m=qs(c, short & (sv > 1))),
                    spread_within_a_start=dict(cost=round(float(c[full].var(1).mean().sqrt()), 4), reward=round(float(r[full].var(1).mean().sqrt()), 4), all_starts_cost=round(float(c.var(1).mean().sqrt()), 4), all_starts_reward=round(float(r.var(1).mean().sqrt()), 4)))
    on = lambda x, h=HALF: torch.where(f, WEIGHT * x / (x + h), 0.)
    forms = dict(C0=sv + be + bh, C1=torch.maximum(sv, be) + bh, C2=sv + bh, C3=be + bh)
    out['R0'] = judged(Y['deep'])
    out['forms'], out['halves'] = {n: judged(on(x)) for n, x in forms.items()}, {str(h): judged(on(forms['C0'], h)) for h in HALVES}
    a, b, c = out['R0']['best'], out['forms']['C0'], out['forms']['C1']
    w = out['halves'][str(HALF)]
    rule = {'1 both parts on legitimate motions up to 5 %': out['parts']['legitimate (good, never deeper than the object + 5 cm)']['saved_and_before'] <= 5, '1 C0 not over 1 point behind C1': b['best']['fast'] >= c['best']['fast'] - 1 and b['best']['main'] >= c['best']['main'] - 1, '2 fast motions': w['best']['fast'] >= a['fast'] - 2, '2 legitimate motions': w['cost']['legitimate']['q50_90_95_99'][2] <= .10, '2 fewer short cuts': w['best']['short_cut'] <= a['short_cut'] - 3, '2 signal': w['spread_within_a_start']['cost'] >= .05 * w['spread_within_a_start']['reward']}
    out['rules'], out['passed'] = rule, all(rule.values())
    json.dump(out, open(F.RESULTS / 'n3_terms.json', 'w'), indent=1)
    for n in ('parts', 'correlation', 'same_stretch', 'forms', 'halves'):
        for q, v in out[n].items():
            print(n, q, json.dumps(v))
    print('share of before on saving stretches', out['share_of_before_on_stretches_that_save_over_5_cm'], 'R0', json.dumps(out['R0'])), print(rule, 'PASSED', out['passed'])


def agree():
    """Stored evaluation of n2 again, number by number, and the reward the training would give V8 on a stored round against R2 of `rewards`."""
    from . import score as SE
    from .after_n1 import round_of
    from .n2 import est
    from .reward import reward
    was, c = json.load(open(F.RESULTS / 'n2_result.json')), F.VARIANTS['V8']
    out = dict(evaluation={}, reward={})
    for v, r in dict(V4='n1', V7='n2').items():
        R = [SE.rows(r, v, 25, e) for e in PLACES]
        now = {k: est(torch.stack([q[0][k].float() for q in R]).mean(0)) for k in was['shares'][v]}
        num = {k: q3(torch.cat([q[1][k][q[0]['held_to_the_exit']] for q in R]), 3) for k in was['motions'][v]}
        out['evaluation'][v] = dict(shares_equal=now == was['shares'][v], numbers_equal=num == was['motions'][v], compared=len(now) + len(num))
    for u in (0, 12, 24):
        z, s, P, _ = round_of(u, 'n2', 'V7')
        j, x = {k: v.to(DEV) for k, v in z['judged'].items()}, stored_round(u)
        r, part = reward(j, P, GE.costs(P, s), 0., None, c['flow'], SC.measure(P, O.rectangle(s), s, whole=c['whole']), c['short'])
        out['reward'][u] = dict(largest_difference_to_R2=float((r - x['r']['R2']).abs().max()), parts=sorted(part), not_allowed_unchanged=bool(torch.equal(r[~P['fine']].cpu(), z['r'][~z['fine']])), least_reward_of_a_grasp=round(float(r[x['good']].min()), 3), most_of_a_failure=round(float(r[P['fine'] & ~x['good']].max()), 3))
    out['passed'] = all(q['shares_equal'] and q['numbers_equal'] for q in out['evaluation'].values()) and all(q['largest_difference_to_R2'] < 1e-6 and q['not_allowed_unchanged'] for q in out['reward'].values())
    json.dump(out, open(F.RESULTS / 'n3_agree.json', 'w'), indent=1)
    print(json.dumps(out, indent=1))


# ------------------------------------------------------------------ the object
def handled(run, v, u, e):
    """From the records of one evaluation, per start: displacement before the beam, beam .. both fingers, deepest sinking until the hold, slip in the hand after the hold, falls."""
    s, c, p = A.load(run, u, v, e)
    r, S, j, f = A.measured(s, c, p), p['series'], p['judged'], c['some']
    P, X = S['p'].to(DEV).float(), S['obj'].to(DEV).float()
    t = torch.arange(P.shape[1], device=DEV)[None]
    b, h, x = (torch.where(f, k.long().cpu(), -1).to(DEV)[:, None] for k in (j['beam'], j['hold'], r['exit']))
    until = (t >= b) & (t <= torch.where(h >= 0, h, 0)) & (b >= 0)
    top = lambda y, m: torch.where(m.any(1), torch.where(m, y, -9e9).amax(1), torch.nan).cpu()
    d, cy, sy, cp, sp = X - P[..., :3], P[..., 3].cos(), P[..., 3].sin(), P[..., 4].cos(), P[..., 4].sin()
    a, l = cy * d[..., 0] + sy * d[..., 1], -sy * d[..., 0] + cy * d[..., 1]
    q = torch.stack((cp * a - sp * d[..., 2], l, sp * a + cp * d[..., 2]), -1)                    # place of the object in the frame of the gripper (pitch > 0: finger tips down)
    at = q.gather(1, h.clamp_min(0)[..., None].expand(-1, -1, 3))
    held = (t >= h) & (t <= x) & (h >= 0) & (x >= 0)
    both = torch.where(f, torch.where(j['both'] >= 0, j['both'], j['hold']).long(), -1)
    return dict(ran=f, grasp=r['grasp'], alpha=c['alpha'].abs() / A.D, pitch=j['pitch_beam'] / A.D, v=j['v_beam'], diameter=1000 * s['d'].cpu(), pushed_mm=torch.where(f, r['pushed_mm'], torch.nan), taken_along_mm=torch.where(f, r['taken_along_mm'], torch.nan), sunk_until_hold_mm=top(1000 * (s['obj'][:, None, 2] - X[..., 2]), until), slip_after_hold_mm=top(1000 * (q - at).norm(dim=-1), held), beam_to_both_s=torch.where(f & (both >= 0), (both - j['beam'].long()) * .01, torch.nan), fell_before=r['fell_before_the_hold'], lost_after=r['why'] == 4, closed_on_nothing=r['why'] == 3, touched_before_beam=f & (r['pushed_mm'] > .2), table=r['contact'])


BINS = dict(alpha=(0, 15, 30, 40, 49, 91), pitch=(-1, 10, 15, 20, 31), v=(0, .75, 1., 1.25, 9), diameter=(0, 35, 40, 45, 99))


def table(Z, m):
    n = lambda x: round(100 * float(x[m].float().mean()), 2)
    o = dict(motions=int(m.sum()), **{k: n(Z[k]) for k in ('grasp', 'fell_before', 'lost_after', 'closed_on_nothing', 'touched_before_beam', 'table') if k in Z}, pushed_over_2_mm=n(Z['pushed_mm'] > 2), sunk_over_2_mm=n(Z['sunk'] > 2))
    for k in ('pushed_mm', 'taken_along_mm', 'sunk_until_hold_mm', 'slip_after_hold_mm', 'beam_to_both_s'):
        if k in Z:
            x = Z[k][m]
            o[k] = q3(x[torch.isfinite(x)], 2)
    return o


def grouped(Z):
    o = {}
    for k, e in BINS.items():
        o[k] = {f'{a} .. {b}': table(Z, m) for a, b in zip(e, e[1:]) if int((m := Z['ran'] & (Z[k] >= a) & (Z[k] < b)).sum()) >= 20}
    o['place'] = {p: table(Z, Z['ran'] & (Z['place'] == h)) for h, p in enumerate(PLACES)}
    return o


def evaluated(run, v, u):
    Q = [handled(run, v, u, e) for e in PLACES]
    Z = {k: torch.cat([q[k] for q in Q]) for k in Q[0]} | dict(place=torch.arange(4).repeat_interleave(128))
    return Z | dict(sunk=torch.nan_to_num(torch.cat([torch.where(q['ran'], A.measured(*A.load(run, u, v, e))['sunk_mm'], 0.) for q, e in zip(Q, PLACES)])))


def rounds_of(run, v, R=range(20, 25)):
    """The same from training rounds (actions drawn, 4,096 motions each): no series, so without the slip and with the sinking until both fingers touch."""
    import train5 as T5
    o = []
    for u in R:
        z = torch.load(F.CACHE / f'{run}_rounds/{u}.pt', map_location='cpu', weights_only=False)['rounds'][v]
        s, j, f = T5.ready(torch.load(K.OLD_CACHE / z['starts'][0], weights_only=False)[z['starts'][1]]), z['judged'], z['fine']
        o.append(dict(ran=f, grasp=f & j['held_after'].bool(), alpha=z['alpha'].abs() / A.D, pitch=z['grasp'][:, 4] / A.D, v=j['v_beam'], diameter=1000 * s['d'].cpu().repeat_interleave(K.GROUP), pushed_mm=j['pushed_mm'], taken_along_mm=j['taken_along_mm'], sunk=j['sunk_mm'], lost_after=f & (j['why'] == 4), closed_on_nothing=f & (j['why'] == 3), touched_before_beam=f & (j['pushed_mm'] > .2), table=f & (j['contact'] > 2), place=L.places(K.STARTS, F.EDGE, u)[0].repeat_interleave(K.GROUP)))
    return {k: torch.cat([q[k] for q in o]) for k in o[0]}


def objects(*more):
    out = dict(note='% of the motions that were run, 10 50 90 %; alpha: travel against yaw; pitch at the beam (rounds: planned)', evaluation={}, training={})
    for n, r in {'V4': ('n1', 'V4', 25), 'V7': ('n2', 'V7', 25), **{x: ('n3', x, 25) for x in more}}.items():
        for w, Z in (('evaluation', evaluated(*r)), ('training', rounds_of(r[0], r[1]))):
            m = Z['ran']
            hard = (Z['sunk'] > 2) | (Z['pushed_mm'] > 2)
            out[w][n] = dict(all=table(Z, m), alpha_at_the_limit=round(100 * float((Z['alpha'][m] >= 49).float().mean()), 1), **grouped(Z), sunk_or_pushed_at_alpha_over_40=dict(slow_below_1=table(Z, m & (Z['alpha'] >= 40) & (Z['v'] < 1)), fast=table(Z, m & (Z['alpha'] >= 40) & (Z['v'] >= 1))), grasp_of_those_sunk_or_pushed=round(100 * float(Z['grasp'][m & hard].float().mean()), 1))
    json.dump(out, open(F.RESULTS / ('n3_objects_after.json' if more else 'n3_objects.json'), 'w'), indent=1)
    for w in ('evaluation', 'training'):
        for n, o in out[w].items():
            print('==', w, n, 'alpha at the limit', o['alpha_at_the_limit'], 'held of those sunk or pushed', o['grasp_of_those_sunk_or_pushed'], json.dumps(o['all']))
            for k in (*BINS, 'place'):
                print('  ', k, {b: (q['motions'], 'grasp', q['grasp'], 'pushed', q['pushed_over_2_mm'], 'sunk', q['sunk_over_2_mm'], 'along', q['taken_along_mm'] and q['taken_along_mm'][1]) for b, q in o[k].items()})


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
