"""Studies after n1, from stored plans, records and rounds: no training, no simulator. python -m ee_field_rl.after_n1 NAME -> results/after_NAME.json
  ways     what is a needed way and what is a detour (detour.py), V0 V1 V3 V4, approach / until the object is off the board / leaving
  reach    what each way of drawing the leaving could do if the policy chose well: many draws of V4 for the same start, plans only  (reach policy, reach even)
  rewards  R0 .. R3 on the eight motions of the same start from the rounds of V4
  starts   starts 26, 65, 84, 113 (no plan) and 23 (out of the work space)
  memory   GPU memory: lengths of the rounds of n1 played again with empty tensors of the same size
  lead     the same starts with the first piece drawn otherwise
  loop     the real training loop without physics: who keeps the memory (loop 7 0, then loop 7 1)
  views    concave boards: what each observation keeps of the shape"""
import json
import math
import sys
import time

import torch

from ee_geometry_rl import config as K
from ee_geometry_rl import geometry as GE

from . import config as F
from . import detour as DT
from . import leave as LV
from . import leaving_study as LS
from . import outline as O
from . import passage as A
from . import place as L
from . import policy as PO
from . import shortcut as SC
from . import trajectory as T
from .passage import DEV, M, ci, q3

PLACES, RUNS = LS.PLACES, LS.RUNS


def save(name, out, show=True):
    json.dump(out, open(F.RESULTS / f'after_{name}.json', 'w'), indent=1)
    if show:
        print(json.dumps(out, indent=None)[:9000])


def est(x):
    """x [starts, ..] one value per start -> mean and 95 % interval."""
    return [round(float(x.mean()), 3), round(1.96 * float(x.std()) / len(x) ** .5, 3)]


def ways():
    out, per = dict(note=DT.__doc__, sets={}, pairs={}), {}
    for v, (r, u) in RUNS.items():
        rows = []
        for e in PLACES:
            s, c, p = A.load(r, u, v, e)
            P = dict(R=[c['motion'][k].to(DEV) for k in ('pref', 'vref', 'aref', 'jref')], ticks=c['ticks'].to(DEV).long(), tg=c['t_grasp'].to(DEV))
            o, y = O.rectangle(s), DT.yardstick(s)
            m, g, w = DT.measure(P, s, y=y), A.measured(s, c, p), SC.measure(P, o, s)
            x, V = P['R'][0][..., :2], P['R'][1][..., :2]
            N, n = x.shape[:2]
            i, t = torch.arange(N, device=DEV), torch.arange(n, device=DEV)[None]
            sp, k = V.norm(dim=-1), lambda q: q.to(DEV).long().clamp(0, n - 1)
            b, cl, ex = k((c['t_grasp'] * 100).round() - 1), k(g['clear']), k(torch.where(g['exit'] >= 0, g['exit'], c['ticks'].long() - 1))
            deep = (-o.sdf(s['obj'][:, None, :2])[:, 0]).clamp_min(0) + DT.SPARE
            need = lambda a_, b_: DT.around(o, x[i, a_], x[i, b_], deep)[0]
            cu = (O.cross(V, P['R'][2][..., :2]) / sp.clamp_min(.1) ** 3).abs()
            sec = {}
            for q, (a_, b_) in dict(approach=(0 * b, b), until_off_the_board=(b, cl), leaving=(cl, ex)).items():
                w_ = (t > a_[:, None]) & (t <= b_[:, None])
                sec[q] = dict(way=(sp * w_).sum(1) * K.DT, straight=(x[i, a_] - x[i, b_]).norm(dim=-1), around=need(a_, b_), seconds=w_.sum(1) * K.DT, turned_deg=(cu * sp * w_).sum(1) * K.DT / A.D, tightest_radius_m=1 / torch.where(w_, cu, 0.).amax(1).clamp_min(1e-2))
                sec[q]['beyond_around'] = sec[q]['way'] - sec[q]['around']
            good = (g['grasp'] & (g['exit'] >= 0)).to(DEV)
            rows.append(dict(start=i, good=good, low=g['low_all'].to(DEV), saved=w['saved'], side=A.sides().to(DEV), **{k_: m[k_] for k_ in ('way', 'excess', 'excess_in', 'excess_out', 'yardstick', 'seconds')}, yardstick_around_only=y['around'], yardstick_straight=y['direct'], **{f'{a_}_{b_}': z for a_, q in sec.items() for b_, z in q.items()}))
        X = {k_: torch.cat([q[k_] for q in rows]) for k_ in rows[0]}
        h = X['good']
        per[v] = X
        out['sets'][v] = dict(motions=int(h.sum()), **{k_: q3(z[h].float(), 3) for k_, z in X.items() if k_ not in ('start', 'good', 'side')}, detour_over_05_m=round(float((X['excess'][h] > .5).float().mean()), 3), detour_over_1_m=round(float((X['excess'][h] > 1).float().mean()), 3), fast_05=round(float((X['low'][h] >= .5).float().mean()), 3), fast_and_detour_over_1_m=round(float(((X['low'] >= .5) & (X['excess'] > 1))[h].float().mean()), 3), fast_detour_below_05_m_and_no_short_cut=round(float(((X['low'] >= .5) & (X['excess'] < .5) & (X['saved'] < SC.CUT))[h].float().mean()), 3), excess_by_side={n_: q3(X['excess'][h & (X['side'] == j)], 3) for j, n_ in enumerate(('front', 'side', 'behind'))}, mean_speed=q3((X['way'] / X['seconds'])[h], 3))
    for b, a in (('V4', 'V3'), ('V4', 'V1'), ('V4', 'V0')):
        h = per[a]['good'] & per[b]['good']
        st = per[a]['start'][h]
        mean = lambda z: (torch.zeros(128, device=DEV).index_add(0, st, z[h].float()) / torch.zeros(128, device=DEV).index_add(0, st, torch.ones(len(st), device=DEV)).clamp_min(1))[st.unique()]
        out['pairs'][f'{b} - {a}'] = {k_: est(mean(per[b][k_] - per[a][k_])) for k_ in ('way', 'excess', 'excess_in', 'excess_out', 'seconds', 'approach_way', 'until_off_the_board_way', 'leaving_way', 'leaving_turned_deg', 'until_off_the_board_turned_deg')}
    save('ways', out)


def nominal(s, P, tg):
    """Record of a grasp that went as planned, for checks without physics: fingers open until the grasp, closed on the object 70 ms later; the object upright where it stood."""
    import pose as PS
    R, N = P['R'], len(s['top'])
    i, h = torch.arange(N, device=DEV), (tg * 100).round().long() + 7
    T_ = R[0].shape[1]
    t, n = torch.arange(T_, device=DEV)[None], h.clamp_max(T_ - 1)
    q = torch.where(t < h[:, None], .0344, s['d'][:, None] / 2)[..., None].expand(-1, -1, 2)
    at = R[0][:, :, :]
    ax = PS.matrix(at[i, n][:, 3], at[i, n][:, 4]).transpose(1, 2)[..., 2]
    return dict(series=dict(q=q, p=at, obj=s['obj'][:, None].expand(-1, T_, -1), ax=ax[:, None].expand(-1, T_, -1)), judged=dict(hold=n))


def reach(how='policy', draws=40):
    """Every form gets the SAME draws (places E0 and E1). Allowed = limits, no jump at the grasp, gripper and object clear of the board, exit reached, work space; a nominal grasp is assumed, NO physics. how: policy (drawn from V4, as trained) | even (leaving and direction of the grasp evenly from -1 .. 1)."""
    r, u = RUNS['V4']
    a, form = PO.load(torch.load(F.CACHE / f'{r}_V4_u{u}.pt', map_location=DEV, weights_only=False))
    from .train import observe
    names = ('A as planned', 'B0 wish of the policy taken away', 'B0 + D2', 'B0 + D2, any exit speed', 'knot at most half way, B0')
    out = dict(note=reach.__doc__, draws=draws, tables={})
    for how in (how,):
        best = {n: {} for n in names}
        for e in ('E0', 'E1'):
            s = L.scene(e)
            y = DT.yardstick(s)
            gen = torch.Generator(device=DEV).manual_seed(5)
            with torch.no_grad():
                d = a.dist(observe(F.VARIANTS['V4'], s))
            got = {n: [] for n in names}
            for z in range(draws):
                with torch.no_grad():
                    k, _, x = a.head.draw(d, gen)
                    if how == 'even':
                        q = torch.rand(x.shape, generator=gen, device=DEV) * 2 - 1
                        x[:, T.G0 + 3:] = q[:, T.G0 + 3:]
                        x[:, 2 * T.VIA:3 * T.VIA] = q[:, 2 * T.VIA:3 * T.VIA]
                    P = T.plans(s, k, x, form)
                lim, tg = M.limits(s['v_max']), P['tg']
                c = dict(motion=dict(zip(('pref', 'vref', 'aref', 'jref'), P['R'])), ticks=P['ticks'], action=x, kind=k, form=form, some=P['fine'])
                kn = knots_of(s, k, x, form)
                w = SC.measure(P, O.rectangle(s), s)['saved']
                g = GE.costs(P, s)
                for n in names:
                    if n == names[0]:
                        m, R, tk, into = None, P['R'], P['ticks'], torch.ones(128, dtype=torch.bool, device=DEV)
                    else:
                        m = leaving_form(n, kn, lim, s)
                        R, tk, into = LS.whole(c, m, None, tg, s['region'], None)
                    Q = dict(R=R, ticks=tk, tg=tg)
                    h = DT.measure(Q, s, y=y)
                    sp = R[1][..., :2].norm(dim=-1)
                    t = torch.arange(sp.shape[1], device=DEV)[None]
                    b = (tg * 100).long()[:, None]
                    there = ((R[0][..., :2] - s['region'][:, None]).norm(dim=-1) <= .15) & (t > b)
                    end = torch.where(there.any(1), there.float().argmax(1), tk - 1)[:, None]
                    low = torch.where((t >= b - 50) & (t <= end), sp, 99.).amin(1)
                    c['t_grasp'] = tg
                    ck = LS.checked(s, c, nominal(s, Q, tg), R, tk, into if m is not None else there.any(1), P['fine'] if m is None else m.ok)[0]
                    fine = P['fine'] & torch.stack(list(ck.values())).all(0)
                    got[n].append(torch.stack((fine.float(), low, h['excess'], w, h['seconds'], g['rear'] if m is None else GE.costs(Q, s)['rear']), 1))
            for n in names:
                best[n][e] = torch.stack(got[n], 1)                          # [128, draws, 6]
        tab = {}
        for n in names:
            X = torch.cat([best[n][e] for e in best[n]])
            f, low, ex, sv, sec, rear = X.unbind(-1)
            f = f > 0
            some = lambda m: round(100 * float((m & f).any(1).float().mean()), 1)
            share = lambda m: round(100 * float((m & f).float().mean()), 2)
            tab[n] = dict(allowed=share(f), **{f'share_of_the_draws_{a_}': share(q) for a_, q in dict(never_below_05=low >= .5, and_detour_below_05=(low >= .5) & (ex < .5), and_no_short_cut=(low >= .5) & (ex < .5) & (sv < SC.CUT)).items()}, **{f'starts_with_one_{a_}': some(q) for a_, q in dict(never_below_05=low >= .5, never_below_075=low >= .75, and_detour_below_05=(low >= .5) & (ex < .5), and_no_short_cut=(low >= .5) & (ex < .5) & (sv < SC.CUT), and_075=(low >= .75) & (ex < .5) & (sv < SC.CUT)).items()})
        out['tables'][how] = tab
    save('reach_' + how, out, False)
    for h, t in out['tables'].items():
        for n, v in t.items():
            print(h, n, v)


def knots_of(s, kind, x, f):
    """Knots of the leaving for any actions: P, V [N, 3, 5], S."""
    N, y = len(x), T.T.to_plan(x)
    still = s['v0'][:, :2].norm(dim=-1) < K.STILL
    o = dict(P=torch.zeros(N, 3, 5, device=DEV), V=torch.zeros(N, 3, 5, device=DEV), S=torch.ones(N, 2, device=DEV))
    for k in range(3):
        for st in (False, True):
            i = ((kind == k) & (still == st)).nonzero()[:, 0]
            if len(i):
                q = A.C.tile(s, i)
                m, g, _, _, pg = T.curve(k, y[i], q, st, f)
                S = T.level(k, y[i], q, st, pg, f)[2]
                o['P'][i], o['V'][i], o['S'][i] = m.P[:, g:], m.V[:, g:], S[:, g:]
    return o


def leaving_form(name, k, lim, s):
    P, V, S = k['P'], k['V'], k['S']
    z, n_ = torch.zeros_like(P[:, 0]), LS._n
    if name == 'B0 wish of the policy taken away':
        return M.build(P, V, z, lim, torch.ones_like(S))
    if name.startswith('knot at most'):                                      # the same direction from the object, never farther than half of the way to the exit
        Q, W = P.clone(), V.clone()
        d, far = P[:, 1, :2] - P[:, 0, :2], .5 * (P[:, 2, :2] - P[:, 0, :2]).norm(dim=-1)
        Q[:, 1, :2] = P[:, 0, :2] + d * (far / d.norm(dim=-1).clamp_min(1e-6)).clamp_max(1.)[:, None]
        W[:, 1, :2] = V[:, 1, :2].norm(dim=-1, keepdim=True) * LS.half_way(Q)[0]
        return M.build(Q, W, z, lim, torch.ones_like(S))
    Q, W = P[:, [0, 2]], V[:, [0, 2]].clone()
    sp = W[:, 1, :2].norm(dim=-1, keepdim=True)
    if 'any exit speed' in name:
        sp = sp.clamp_min(.8) * 0 + torch.minimum(torch.full_like(sp, 1.), .9 * s['v_max'][:, None])
    W[:, 1, :2] = sp * n_(Q[:, 1, :2] - Q[:, 0, :2])
    return M.build(Q, W, z, lim, torch.ones_like(S[:, 1:]))


# ------------------------------------------------------------------ rewards
def round_of(u, run='n1', v='V4'):
    """Round u again: scenes and plans from the stored numbers, rewards and judgements as stored."""
    import train5 as T5
    from ee_geometry_rl import train as TR
    from .train import drawn
    z = torch.load(F.CACHE / f'{run}_rounds/{u}.pt', map_location='cpu', weights_only=False)['rounds'][v]
    s = drawn(F.VARIANTS[v], T5.ready(torch.load(K.OLD_CACHE / z['starts'][0], weights_only=False)[z['starts'][1]]), u)
    y = DT.yardstick(s)
    s = TR.tiled(s, K.STARTS)
    form = F.load_form(z)
    P = T.plans(s, z['kind'].to(DEV), z['action'].to(DEV), form)
    assert torch.equal(P['ticks'].cpu(), z['ticks']) and torch.equal(P['fine'].cpu(), z['fine'])
    return z, s, P, {k: q.repeat_interleave(K.GROUP) for k, q in y.items()}


def rewards(rounds=(2, 6, 10, 14, 18, 20, 22, 24)):
    """Pairs of two motions of the SAME start. What a reward prefers among them says nothing yet about what a policy learns from it."""
    W, X = K.W, []
    for u in rounds:
        z, s, P, y = round_of(u)
        d, w, pt = DT.measure(P, s, y=y), SC.measure(P, O.rectangle(s), s), {k: v.to(DEV) for k, v in z['part'].items()}
        j = {k: v.to(DEV) for k, v in z['judged'].items()}
        f = P['fine']
        on = lambda x: torch.where(f, x, 0.)
        sec = P['ticks'] * K.DT
        late = (d['seconds'] - y['total'] / 1.).clamp_min(0)                 # s beyond the yardstick at 1 m/s
        t_ = {}
        base = sum(v for k, v in pt.items() if k != 'time')
        for a in (.1, .2, .3):
            t_[f'R1 way {a}'] = base - on(a * DT.cost(d['excess'])) - on(0 * sec)
            t_[f'R2 time {a}'] = base - on(a * late / (late + 2.))
        t_['R0 V4'] = sum(pt.values())
        t_['R3 short cut 0.4'] = sum(v for k, v in pt.items() if k != 'deep') - on(.4 * SC.cost(w))
        t_['R1 + R2, 0.2 each'] = base - on(.2 * DT.cost(d['excess'])) - on(.2 * late / (late + 2.))
        t_['R1 way 0.2 + R3'] = sum(v for k, v in pt.items() if k not in ('time', 'deep')) - on(.2 * DT.cost(d['excess'])) - on(.4 * SC.cost(w))
        t_['R1 in place of deep, 0.2'] = sum(v for k, v in pt.items() if k not in ('time', 'deep')) - on(.2 * DT.cost(d['excess']))
        low = LV.slowest(j)
        good = f & j['held_after'].bool()
        cr = (O.cross(P['R'][1][..., :2], P['R'][2][..., :2]) / P['R'][1][..., :2].norm(dim=-1).clamp_min(.05) ** 2).abs()
        t = torch.arange(cr.shape[1], device=DEV)[None]
        tick = (P['tg'] * 100).long()[:, None]
        soon = (cr * ((t > tick) & (t < tick + 150))).sum(1) * K.DT / A.D
        q = dict(r=t_, good=good, fine=f, low=low, excess=d['excess'], seconds=sec, late=late, saved=w['saved'], turned=d['turned_out'] / A.D, turned_soon=soon, behind=w['behind'], v=j['v_hold'], round=torch.full_like(low, u))
        X.append(q)
    R = {k: torch.cat([q['r'][k] for q in X]).view(-1, 8) for k in X[0]['r']}
    Y = {k: torch.cat([q[k] for q in X]).view(-1, 8) for k in X[0] if k != 'r'}
    out = dict(note=rewards.__doc__, rounds=list(rounds), groups=len(Y['low']), rewards={}, signal={})
    i, k = torch.triu_indices(8, 8, 1, device=DEV)
    both = Y['good'][:, i] & Y['good'][:, k]
    one = Y['good'][:, i] != Y['good'][:, k]
    a_, b_ = (lambda x: x[:, i]), (lambda x: x[:, k])
    alike = both & ((a_(Y['low']) - b_(Y['low'])).abs() < .1)                # as fast: only the way differs
    bad = dict(longer_by_1_m_but_as_fast=(alike, Y['excess'], 1.), longer_by_2_s_but_as_fast=(alike, Y['seconds'], 2.), longer_by_1_m_and_faster=(both & ((a_(Y['low']) > b_(Y['low']) + .1) == (a_(Y['excess']) > b_(Y['excess']))) & ((a_(Y['low']) - b_(Y['low'])).abs() > .1), Y['excess'], 1.), short_cut_against_none=(both & ((a_(Y['saved']) > SC.CUT) != (b_(Y['saved']) > SC.CUT)), Y['saved'], 0.), turned_by_180_deg_more_within_15_s=(both, Y['turned_soon'], 180.), slower_by_02=(both, -Y['low'], .2))
    for n, r in R.items():
        d = a_(r) - b_(r)
        o = out['rewards'][n] = {}
        for q, (m, x, cut) in bad.items():
            e = a_(x) - b_(x)
            h = m & (e.abs() > cut)
            o[f'prefers_the_one_{q}'] = [round(100 * float(((d > 0) == (e > 0))[h].float().mean()), 1), int(h.sum())]
        o['prefers_a_failure_to_a_grasp'] = [round(100 * float(((d > 0) != a_(Y['good']))[one].float().mean()), 2), int(one.sum())]
        m = r.argmax(1, keepdim=True)
        g = lambda x: x.gather(1, m)[:, 0]
        h = g(Y['good'])
        o['best_of_eight'] = dict(grasp=round(float(h.float().mean()), 4), **{q: round(float(g(Y[q])[h].mean()), 3) for q in ('low', 'excess', 'seconds', 'saved', 'turned', 'v')}, fast_05=round(float((g(Y['low'])[h] >= .5).float().mean()), 3), short_cut=round(float((g(Y['saved'])[h] > SC.CUT).float().mean()), 3))
        adv = r - r.mean(1, keepdim=True)
        o['spread_within_a_start'] = round(float(adv.std()), 4)
        gg = Y['good'].all(1)
        o['spread_within_a_start_all_grasped'] = round(float(adv[gg].std()), 4)
    i_ = Y['good'].all(1)
    rank = lambda x: (x - x.mean(1, keepdim=True))[i_].flatten()
    corr = lambda x, y: round(float(torch.corrcoef(torch.stack((rank(x), rank(y))))[0, 1]), 2)
    out['within_a_start_correlation'] = {f'{p} ~ {q}': corr(Y[p], Y[q]) for p, q in (('excess', 'late'), ('excess', 'seconds'), ('low', 'excess'), ('low', 'seconds'), ('saved', 'excess'))}
    out['learning'] = {int(u): dict(excess=q3(Y['excess'][Y['good'] & (Y['round'] == u)], 2), seconds=q3(Y['seconds'][Y['good'] & (Y['round'] == u)], 2), low=q3(Y['low'][Y['good'] & (Y['round'] == u)], 2)) for u in rounds}
    save('rewards', out, False)
    for n, v in out['rewards'].items():
        print(n, v)
    print(out['within_a_start_correlation'], out['learning'])


# ------------------------------------------------------------------ starts that fail
def starts(draws=1024):
    which, out = (26, 65, 84, 113, 23), dict(note='share of random and of drawn actions that give an allowed plan, and what breaks', starts={})
    s = L.scene('E0')
    from .train import observe
    gen = torch.Generator(device=DEV).manual_seed(3)
    form = F.VARIANTS['V4']['form']
    acc = torch.zeros(128, 2, 3, device=DEV)
    a = {v: PO.load(torch.load(F.CACHE / f'{RUNS[v][0]}_{v}_u25.pt', map_location=DEV, weights_only=False))[0] for v in ('V4',)}
    with torch.no_grad():
        d = a['V4'].dist(observe(F.VARIANTS['V4'], s))
        for n in range(draws // 2):
            k, _, x = a['V4'].head.draw(d, gen)
            for h, y in enumerate((x, torch.rand(x.shape, generator=gen, device=DEV) * 2 - 1)):
                P = T.plans(s, k, y, form)
                z = P['R'][0][..., 2] - s['top'][:, None]
                on = torch.arange(z.shape[1], device=DEV)[None] < P['ticks'][:, None]
                inside = torch.where(on, z, 9.).amin(1) > -.1
                acc[:, h] += torch.stack((P['fine'], P['fine'] & inside, P['fine'] & ~inside), 1)
    acc = acc / (draws // 2)
    o = out['allowed_share_all_starts'] = {n: q3(acc[:, h, 0].cpu(), 3) for h, n in enumerate(('policy', 'random'))}
    out['starts_below_5_percent'] = {n: (acc[:, h, 0] < .05).nonzero()[:, 0].tolist() for h, n in enumerate(('policy', 'random'))}
    out['starts_where_the_policy_leaves_the_work_space_in_a_tenth'] = {int(i): round(float(acc[i, 0, 2]), 3) for i in (acc[:, 0, 2] > .1).nonzero()[:, 0]}
    lim = M.limits(s['v_max'])
    c = A.load('n1', 25, 'V4', 'E0', False)[1]
    x, kind = T.T.to_plan(c['action'].to(DEV)), c['kind'].to(DEV)
    for i in which:
        q = {k: (v[i:i + 1] if torch.is_tensor(v) and v.dim() and len(v) == 128 else v) for k, v in s.items()}
        st = bool(q['v0'][0, :2].norm() < K.STILL)
        m, g, *_ = T.curve(int(kind[i]), x[i:i + 1], q, st, form)
        u = torch.linspace(0, 1, 24, device=DEV)
        r = [(M.groups(y) / lim[i, h].clamp_min(1e-9)).amax(-2)[0] for h, y in enumerate(M.poly(m.c, m.T[..., None] * u)[1:])]      # [pieces, groups]
        now = lambda k, h: [round(float(t_), 2) for t_ in M.groups(torch.nn.functional.pad(q[k], (0, 1)))[0] / lim[i, h].clamp_min(1e-9)]
        # braking the vertical speed alone: how far down does the gripper have to go?
        vz = float(q['v0'][0, 2])
        o = dict(distance_to_the_object=round(float((q['p0'][0, :2] - q['obj'][0, :2]).norm()), 2), height_above_the_top=round(float(q['p0'][0, 2] - q['top'][0]), 3), v0=[round(float(t_), 3) for t_ in q['v0'][0]], a0=[round(float(t_), 3) for t_ in q['a0'][0]], limit_of_the_level_speed=round(float(q['v_max'][0]), 2), starts_from_rest=st, share_of_the_limits_at_the_start=dict(speed=now('v0', 0), acceleration=now('a0', 1)),
                 allowed_share=dict(policy=round(float(acc[i, 0, 0]), 3), random=round(float(acc[i, 1, 0]), 3), policy_and_in_the_work_space=round(float(acc[i, 0, 1]), 3), random_and_in_the_work_space=round(float(acc[i, 1, 1]), 3)),
                 pieces_of_the_usual_plan=dict(seconds=[round(float(t_), 2) for t_ in m.T[0]], grasp_knot=g, largest_share=[dict(speed=[round(float(t_), 3) for t_ in r[0][k_]], acceleration=[round(float(t_), 3) for t_ in r[1][k_]], jerk=[round(float(t_), 3) for t_ in r[2][k_]]) for k_ in range(m.T.shape[1])]))
        out['starts'][i] = o
    save('starts', out, False)
    print(json.dumps({k: v for k, v in out.items() if k != 'starts'}))
    for i, o in out['starts'].items():
        print(i, json.dumps(o))


def lead(draws=64):
    """The four starts without a plan and start 23: is it the start or the way the first piece is drawn? The first piece is ONE quintic from the present state, acceleration included, to the first knot, up to 10 s long. Plans only, random numbers for the actions.
    as_it_is | no_acceleration: a0 = 0 | no_sinking: vertical speed 0 | lead_in: 0.3 .. 0.8 s in which acceleration, vertical speed and yaw rate come to rest and the level speed goes on (within the limits), then the same knots. The last one starts from the TRUE state and asks for nothing special of these starts"""
    s, form, gen = L.scene('E0'), F.VARIANTS['V4']['form'], torch.Generator(device=DEV).manual_seed(3)
    lim = M.limits(s['v_max'])
    pad = lambda q: torch.nn.functional.pad(q, (0, 1))
    p0, v0, a0 = pad(s['p0']), pad(s['v0']), pad(s['a0'])
    best = None
    for t_ in (.3, .4, .5, .6, .8, 1.):
        t = torch.full_like(s['v_max'], t_)
        w = torch.zeros_like(v0)
        w[:, :2] = v0[:, :2] + a0[:, :2] * .3
        n = w[:, :2].norm(dim=-1, keepdim=True)
        w[:, :2] *= (n.clamp_min(.25) / n.clamp_min(1e-6)).clamp_max(50) * (.9 * s['v_max'][:, None] / n.clamp_min(.25)).clamp_max(1.)
        q = p0 + (v0 + w) / 2 * t_ + a0 * t_ ** 2 / 12
        r = M.ratio(M.quintic(p0, v0, a0, q, w, 0 * w, t), t, lim).amax(-1)
        best = (q, w, r, t) if best is None else tuple(torch.where(((best[2] > .98) & (r < best[2])).view(-1, *([1] * (b.dim() - 1))), n_, b) for n_, b in zip((q, w, r, t), best))
    Q, W, r0, t0 = best
    z = dict(as_it_is=s, no_acceleration=s | dict(a0=0 * s['a0']), no_sinking=s | dict(v0=s['v0'] * torch.tensor([1., 1, 0, 1], device=DEV)), lead_in=s | dict(p0=Q[:, :4], v0=W[:, :4], a0=0 * s['a0']))
    got = {n: torch.zeros(128, 3, device=DEV) for n in z}
    for _ in range(draws):
        x, k = torch.rand((128, M.SIZE), generator=gen, device=DEV) * 2 - 1, torch.randint(0, 3, (128,), generator=gen, device=DEV)
        for n, q in z.items():
            P = T.plans(q, k, x, form)
            h = P['R'][0][..., 2] - s['top'][:, None]
            on = torch.arange(h.shape[1], device=DEV)[None] < P['ticks'][:, None]
            ok = P['fine'] & ((r0 <= 1.) if n == 'lead_in' else True)
            got[n] += torch.stack((ok, ok & (torch.where(on, h, 9.).amin(1) > -.1), torch.where(ok, P['ticks'] * K.DT + (t0 if n == 'lead_in' else 0), 0.)), 1)
    out = dict(note=lead.__doc__, draws=draws, lead_in_within_the_limits=int((r0 <= 1.).sum()), table={})
    for n, g in got.items():
        g = g / draws
        out['table'][n] = dict(all_starts=dict(allowed=q3(g[:, 0], 3), mean_allowed=round(float(g[:, 0].mean()), 4), mean_allowed_and_in_the_work_space=round(float(g[:, 1].mean()), 4), starts_below_5_percent=(g[:, 1] < .05).nonzero()[:, 0].tolist(), seconds=round(float(g[:, 2].sum() / g[:, 0].sum()), 2)), **{str(i): [round(float(q), 3) for q in g[i, :2]] for i in (26, 65, 84, 113, 23)})
    save('lead', out, False)
    for n, v in out['table'].items():
        print(n, v)
    print('lead in within the limits', out['lead_in_within_the_limits'], 'seconds', q3(t0, 2))


# ------------------------------------------------------------------ memory
def memory(run='n1'):
    """Every round records 15 series of 8,192 lanes tick by tick and stacks them; the longest plan of a round sets their length, so every round asks for blocks of another size. Played again: the same sizes, no physics."""
    import gc
    n, L_ = 8192, []
    real = [json.loads(x) for x in open(F.CACHE / f'{run}_rounds/seconds.jsonl')]
    for u in range(25):
        z = torch.load(F.CACHE / f'{run}_rounds/{u}.pt', map_location='cpu', weights_only=False)['rounds']
        L_.append(max(int(z[v]['ticks'].max()) for v in z))
    f = [(5, torch.float32), (5, torch.float32), (2, torch.float32), (0, torch.bool), (0, torch.uint8), (3, torch.float32), (0, torch.bool), (0, torch.float32)]
    seen = [(0, torch.bool), (0, torch.bool), (0, torch.bool), (3, torch.float32), (2, torch.float32)]
    gb = lambda x: round(x / 2 ** 30, 2)

    def play(tidy):
        gc.collect(), torch.cuda.empty_cache(), torch.cuda.reset_peak_memory_stats()
        rows = []
        for T_ in L_:
            torch.cuda.reset_peak_memory_stats()
            new = lambda k, d: torch.zeros((n, k) if k else (n,), dtype=d, device=DEV)
            R = [torch.zeros(n, T_, 5, device=DEV) for _ in range(4)]        # both variants woven
            P = [torch.zeros(n // 2, T_, 5, device=DEV) for _ in range(8)]
            R = [torch.nn.functional.pad(x, (0, 0, 0, 100)) for x in R]
            S, H = [], []
            for _ in range(T_ + 100):
                S.append([new(*x) for x in f]), H.append([new(*x) for x in seen])
            A_ = [torch.stack([x[i] for x in S], 1) for i in range(len(f))]
            B_ = [torch.stack([x[i] for x in H], 1) for i in range(len(seen))]
            H.clear()
            y = torch.zeros(n, T_ + 100, 5, device=DEV)
            peak = torch.cuda.max_memory_allocated()
            del R, P, S, H, A_, B_, y
            held = torch.cuda.memory_allocated()
            if tidy:
                torch.cuda.empty_cache()
            rows.append(dict(ticks=T_, in_use_after=gb(held), peak_in_use=gb(peak), reserved_after=gb(torch.cuda.memory_reserved()), peak_reserved=gb(torch.cuda.max_memory_reserved())))
        return rows
    t0 = time.time()
    a = play(False)
    t1 = time.time()
    b = play(True)
    t2 = time.time()
    out = dict(note=memory.__doc__, measured_by_nvidia_smi_gb=[x['gpu_memory_gb'] for x in real], played_as_it_is=a, played_with_empty_cache_after_each_round=b, seconds=dict(as_it_is=round(t1 - t0, 1), with_empty_cache=round(t2 - t1, 1)))
    # does an update keep anything? the stored rounds through the real update, no physics
    from .train import Learner, observe, drawn
    import train5 as T5
    from ee_geometry_rl import train as TR
    import tempfile, pathlib
    was = F.CACHE, F.RESULTS
    rows, W_ = [], {}
    for tidy in (False, True):
        with tempfile.TemporaryDirectory() as d:
            F.CACHE = F.RESULTS = pathlib.Path(d)
            l = Learner('again', 'V4', 52)
            pool = torch.load(K.OLD_CACHE / 'main_starts_0.pt', weights_only=False)

            class No:
                def __call__(self, *_):
                    pass
            for u in range(4):
                z = torch.load(was[0] / f'{run}_rounds/{u}.pt', map_location='cpu', weights_only=False)['rounds']['V4']
                o = observe(l.conf, TR.tiled(drawn(l.conf, T5.ready(pool[u]), u), K.STARTS))
                l.learn(o, z, No())
                del o
                if tidy:
                    torch.cuda.empty_cache()
                rows.append(dict(update=u, empty_cache=tidy, in_use_mb=round(torch.cuda.memory_allocated() / 2 ** 20, 1), reserved_mb=round(torch.cuda.memory_reserved() / 2 ** 20, 1), graph_kept=any(p.grad_fn is not None for p in l.actor.parameters())))
            W_[tidy] = torch.cat([p.detach().flatten().cpu() for p in l.actor.parameters()])
            F.CACHE, F.RESULTS = was
    out['updates'] = rows
    out['same_weights_with_empty_cache'] = bool(torch.equal(W_[False], W_[True]))
    save('memory', out, False)
    for x, y, r in zip(a, b, real):
        print(x, y, r['gpu_memory_gb'])
    print(out['seconds'], rows, out['same_weights_with_empty_cache'])


class Still:
    """The simulator without physics: the gripper is where the plan wants it, the object stays. Same lanes, same tensors."""
    obj_axis = None

    def __init__(self, n, obj):
        z = torch.zeros(n, device=DEV)
        self.n, self.obj_p, self.q, self.contact_max, self.obj_axis = n, obj.clone(), torch.zeros(n, 2, device=DEV), z, torch.stack((z, z, z + 1), 1)
        self.p = self.v = torch.zeros(n, 5, device=DEV)
        self.touch_body, self.F, self.pressed = torch.zeros(n, 3, device=DEV), torch.zeros(n, 3, 2, device=DEV), torch.zeros(n, device=DEV)

    def reset(self, m, p, v, s):
        self.p, self.v, self.obj_p = p.clone(), v.clone(), s['obj'].clone()

    def advance(self, p, v, a, q):
        self.p, self.v = p.clone(), v.clone()

    def held(self):
        return self.pressed > 1


def loop(rounds=7, tidy='0'):
    """The real training loop (drawing, plans, costs, recording, judging, rewards, saving, PPO) of V3 and V4 with 2 x 4,096 lanes in a folder of its own; only the step of the simulator is replaced. Memory of PyTorch round by round. tidy 1: train.TIDY on."""
    import pathlib
    import tempfile
    from . import physics as PH
    from . import train as TR
    was_tidy = TR.TIDY
    rounds, was = int(rounds), (F.CACHE, F.RESULTS, PH.between, TR.World.__init__, TR.S.leave, TR.Learner.propose, TR.store)
    gb = lambda x: round(x / 2 ** 30, 2)
    rows, mark = [], {}

    def make(self, s, *a, **k):
        from far_config import LEVELS, make as conf
        self.N, self.grip, self.series, self.record, self.fast, self.leaving = len(s['top']), F.GRIP, None, False, True, False
        self.cfg = conf(**{**LEVELS['L4'], 'num_envs': self.N, 'seed': 0})
        self.back = Still(self.N, s['obj'])

    def between(b):
        return b.pressed > 1, b.obj_p, b.pressed, b.obj_axis

    def store(x, f):
        was[6](x, f)
        if f.name.endswith('_state.pt') and 'V4' in f.name and x.get('update', 0) > len(rows):
            rows.append(dict(round=len(rows), in_use=gb(torch.cuda.memory_allocated()), largest_in_use=gb(torch.cuda.max_memory_allocated()), reserved=gb(torch.cuda.memory_reserved()), blocks_free_inside=gb(torch.cuda.memory_reserved() - torch.cuda.memory_allocated()), everything_on_the_card=gb(torch.cuda.mem_get_info()[1] - torch.cuda.mem_get_info()[0])))
            print(rows[-1], flush=True)
            torch.cuda.reset_peak_memory_stats()
    with tempfile.TemporaryDirectory() as d:
        try:
            import far_config  # noqa: F401
        except ModuleNotFoundError:
            sys.path.append(str(A.C.FAR))
        F.CACHE = F.RESULTS = pathlib.Path(d)
        TR.World.__init__, PH.between, TR.S.leave, TR.store = make, between, lambda: None, store
        TR.TIDY = tidy == '1'
        try:
            t0 = time.time()
            TR.learn('mem', ['V3', 'V4'], rounds)
            secs = round(time.time() - t0, 1)
            W_ = [torch.load(F.CACHE / f'mem_{v}_state.pt', map_location='cpu', weights_only=False) for v in ('V3', 'V4')]
        finally:
            F.CACHE, F.RESULTS, PH.between, TR.World.__init__, TR.S.leave, _, TR.store = was
            TR.TIDY = was_tidy
    import hashlib
    h = hashlib.sha256()

    def eat(x):
        if torch.is_tensor(x):
            h.update(x.cpu().numpy().tobytes())
        elif isinstance(x, dict):
            [eat(v) for _, v in sorted(x.items(), key=lambda q: str(q[0]))]
        elif isinstance(x, (list, tuple)):
            [eat(v) for v in x]
    eat(W_)
    f = F.RESULTS / 'after_loop.json'
    o = json.load(open(f)) if f.exists() else dict(note=loop.__doc__)
    o['empty_cache' if tidy == '1' else 'as_in_n1'] = dict(rows=rows, seconds=secs, fingerprint_of_all_weights_and_optimisers=h.hexdigest()[:16])
    json.dump(o, open(f, 'w'), indent=1)
    print(secs, 's', h.hexdigest()[:16])


def views(n=96):
    """Concave boards: object at the edge (5 mm). Each observation is turned back into a shape; overlap (intersection / union) within 1.2 m of the object, and the largest miss of the signed distance within 0.4 m. True outline, nothing hidden; `seen_from_one_side`: share of the outline that one place 3 m away sees."""
    gen, out = torch.Generator(device=DEV).manual_seed(1), dict(note=views.__doc__, table={}, numbers={}, milliseconds={})
    g = torch.linspace(-1.2, 1.2, 97, device=DEV)
    q0 = torch.stack(torch.meshgrid(g, g, indexing='ij'), -1).view(1, -1, 2)

    def rays(o, p, r, most):
        a = 2 * math.pi * torch.arange(r, device=DEV) / r
        t, _, _ = o.rays(p, a[None].expand(len(p), -1), most)
        return t

    def from_rays(t, x):
        R_, k = x.norm(dim=-1), torch.remainder((torch.atan2(x[..., 1], x[..., 0]) / (2 * math.pi) * t.shape[1]).round().long(), t.shape[1])
        c = t.gather(1, k[..., None].expand(-1, -1, t.shape[2]))
        return (c < R_[..., None]).sum(-1) % 2 == 0

    def raster(o, p, m, cell, sign):
        u = (torch.arange(m, device=DEV) - (m - 1) / 2) * cell
        x = p[:, None] + torch.stack(torch.meshgrid(u, u, indexing='ij'), -1).view(1, -1, 2)
        d = o.sdf(x)
        return (d if sign else torch.where(d < 0, -1., 1.)).view(len(p), 1, m, m)

    def read(G_, x, cell):
        m = G_.shape[-1]
        w = x / (cell * (m - 1) / 2)
        return torch.nn.functional.grid_sample(G_, w[:, None].flip(-1), align_corners=True, padding_mode='border')[:, 0, 0]

    def points(o, p, m):
        at = o.at[:, -1:] * torch.arange(m, device=DEV)[None] / m + o.nearest(p[:, None])['along']
        at = torch.remainder(at, o.at[:, -1:])
        k = (torch.searchsorted(o.at[:, 1:].contiguous(), at.contiguous(), right=True)).clamp_max(o.a.shape[1] - 1)
        i = torch.arange(len(p), device=DEV)[:, None]
        return o.a[i, k] + ((at - o.at[i, k]) / o.len[i, k].clamp_min(1e-9))[..., None] * o.e[i, k] - p[:, None]
    forms_ = dict(rays_32_first=(64, lambda o, p: rays(o, p, 32, 1), lambda z, x: from_rays(z, x)), rays_32_four_crossings=(32 * 4 * 2, lambda o, p: rays(o, p, 32, 4), lambda z, x: from_rays(z, x)), rays_64_four_crossings=(64 * 4 * 2, lambda o, p: rays(o, p, 64, 4), lambda z, x: from_rays(z, x)),
                  occupancy_24_10_cm=(24 * 24 * 2, lambda o, p: raster(o, p, 24, .10, False), lambda z, x: read(z, x, .10) < 0), signed_distance_16_15_cm=(16 * 16 * 2, lambda o, p: raster(o, p, 16, .15, True), lambda z, x: read(z, x, .15) < 0), signed_distance_24_10_cm=(24 * 24 * 2, lambda o, p: raster(o, p, 24, .10, True), lambda z, x: read(z, x, .10) < 0), outline_32_points=(32 * 3, lambda o, p: points(o, p, 32), lambda z, x: O.Outline(z).inside(x)), outline_64_points=(64 * 3, lambda o, p: points(o, p, 64), lambda z, x: O.Outline(z).inside(x)))
    for kind in ('rectangle', 'convex', 'free', 'L', 'U'):
        o = O.shapes(kind, n, gen, DEV)
        r = torch.full((n,), .02, device=DEV)
        p, _, room, _ = O.beside(o, o.a.mean(1) + .05 * torch.randn(n, 2, generator=gen, device=DEV), r, r * 0 + .005)
        fine = torch.isfinite(p).all(1) & (room > 0)
        o, p = o.pick(fine), p[fine]
        true = o.inside(p[:, None] + q0)
        x = q0.expand(len(p), -1, -1)
        near = (q0[0].norm(dim=-1) < .4)
        row = out['table'][kind] = dict(boards=int(fine.sum()))
        for name, (size, make, back) in forms_.items():
            z = make(o, p)
            say = back(z, x)
            row[name] = dict(overlap=q3(((say & true).sum(1) / (say | true).sum(1)), 3), wrong_within_40_cm_percent=q3(100 * ((say != true) & near).sum(1) / near.sum(), 2))
            out['numbers'][name] = size
        eye = p + 3 * torch.nn.functional.normalize(torch.randn(len(p), 2, generator=gen, device=DEV), dim=1)
        m_ = (o.a + o.b) / 2
        w = m_ - eye[:, None]
        t, _, _ = o.rays(eye, torch.atan2(w[..., 1], w[..., 0]), 1)
        seen = o.real & (t[..., 0] >= w.norm(dim=-1) - 1e-3)
        row['seen_from_one_side'] = q3((seen * o.len).sum(1) / o.len.sum(1), 2)
    o = O.shapes('free', 4096, gen, DEV)
    p = o.a.mean(1)
    for name, (_, make, _) in forms_.items():
        torch.cuda.synchronize()
        t0 = time.time()
        for i in torch.arange(4096, device=DEV).split(512):
            make(o.pick(i), p[i])
        torch.cuda.synchronize()
        out['milliseconds'][name] = round(1000 * (time.time() - t0), 1)
    save('views', out, False)
    for k, v in out['table'].items():
        print(k, v)
    print(out['numbers'], out['milliseconds'])


def figure():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    J = lambda n: json.load(open(F.RESULTS / f'after_{n}.json'))
    w, l, r = J('ways')['sets'], J('loop'), {h: J('reach_' + h)['tables'][h] for h in ('policy', 'even')}
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    c = ('#2a78d6', '#eb6834')
    a = ax[0]
    for j, (k, n) in enumerate((('excess_in', 'up to the grasp'), ('excess_out', 'after the grasp'))):
        for i, v in enumerate(w):
            q = w[v][k]
            x = i + (j - .5) * .3
            a.plot([x, x], [q[0], q[2]], color=c[j], lw=2, label=n if i == 0 else None)
            a.plot(x, q[1], 'o', color=c[j], ms=8)
            a.annotate(f'{q[1]:.1f}', (x, q[1]), xytext=(7, -3), textcoords='offset points', fontsize=8, color='#444')
    a.set_xticks(range(len(w)), list(w)), a.set_ylabel('way beyond the yardstick [m]'), a.set_title('Detour: median, 10 to 90 %', fontsize=10), a.legend(frameon=False, fontsize=8, loc='upper left')
    a = ax[1]
    F_ = (('A as planned', 'as it is'), ('B0 wish of the policy taken away', 'no slowness'), ('B0 + D2', 'no slowness,\nno knot'))
    for j, h in enumerate(r):
        for i, (f, _) in enumerate(F_):
            y = r[h][f]['starts_with_one_and_detour_below_05']
            x = i + (j - .5) * .34
            a.bar(x, y, .32, color=c[j], label=dict(policy='drawn from the policy of V4', even='leaving drawn evenly')[h] if i == 0 else None)
            a.annotate(f'{y:.0f}', (x, y), xytext=(0, 3), textcoords='offset points', ha='center', fontsize=8, color='#444')
    a.set_xticks(range(3), [n for _, n in F_]), a.set_ylim(0, 100), a.set_ylabel('starts [%]'), a.set_title('One of 40 plans is never below 0.5 m/s and has < 0.5 m detour\n(E0 and E1, plans only, no physics)', fontsize=10), a.legend(frameon=False, fontsize=8, loc='upper left')
    a = ax[2]
    for j, (k, n) in enumerate((('as_in_n1', 'reserved, as in n1'), ('empty_cache', 'reserved, given back every round'))):
        y = [q['reserved'] for q in l[k]['rows']]
        a.plot(range(1, len(y) + 1), y, color=c[j], lw=2, marker='o', ms=5, label=n)
    a.plot(range(1, len(y) + 1), [q['largest_in_use'] for q in l['as_in_n1']['rows']], color='#888', lw=1.5, ls='--', label='largest in use within a round')
    a.set_ylim(0, 15), a.set_xlabel('round'), a.set_ylabel('GB'), a.set_title('Memory of PyTorch, training loop without physics', fontsize=10), a.legend(frameon=False, fontsize=8, loc='upper left')
    for a in ax:
        a.spines[['top', 'right']].set_visible(False), a.grid(axis='y', color='#ddd', lw=.6), a.set_axisbelow(True)
    fig.tight_layout(), fig.savefig(F.RESULTS / 'figures/after_n1.png', dpi=110)


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
