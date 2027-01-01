"""python -m ee_field_rl.tests.test_edge        gap between object and edge for any outline, the further analysis, the prepared final evaluation on OLD starts; no simulator, the reserved starts stay closed"""
import math
import os

import torch

from ee_field_rl import config as F
from ee_field_rl import final as FI
from ee_field_rl import n3_report as R
from ee_field_rl import near_edge as NE
from ee_field_rl import outline as O
from ee_field_rl import passage as A
from ee_field_rl import place as L

DEV = F.DEV


def test_gap():
    """Touching: the middle lies D / 2 from the edge, and every shape keeps the whole bottom on the board with the asked room to EVERY edge."""
    gen = torch.Generator().manual_seed(1)
    for kind in O.KINDS:
        o = O.shapes(kind, 24, gen)
        d, c = .03 + .02 * torch.rand(24, generator=gen), (o.a * o.real[..., None]).sum(1) / o.real.sum(1, keepdim=True)
        w = 2 * math.pi * torch.rand(24, generator=gen)
        p = c + .1 * torch.stack((torch.cos(w), torch.sin(w)), -1)
        for lo, hi in NE.ZONES.values():
            room = lo + (hi - lo) * torch.rand(24, generator=gen)
            x, n, ok = NE.put(o, p, d, room)
            assert ok.all(), (kind, lo)
            assert o.carries(x, d / 2, 2e-4).all() and ((NE.gap(o, x, d) - room).abs() < 2e-4).all() and ((n.norm(dim=-1) - 1).abs() < 1e-4).all(), kind
            a = 2 * math.pi * torch.arange(72) / 72                          # the rim itself, point by point
            rim = x[:, None] + d[:, None, None] / 2 * torch.stack((torch.cos(a), torch.sin(a)), -1)[None]
            assert (o.sdf(rim) < 3e-4).all() and ((-o.sdf(rim)).amin(1) - room).abs().max() < 6e-4, kind
    q = torch.tensor([[[0., 0.], [.05, 0.], [.05, .05], [0., .05]]])         # a board smaller than the object
    assert not NE.put(O.Outline(q), torch.tensor([[.02, .02]]), torch.tensor([.06]), torch.tensor([0.]))[2].any()


def test_corner():
    """Near a corner and in the notch of an L: the second edge counts too."""
    o = O.Outline(torch.tensor([[[0., 0.], [1., 0.], [1., .4], [.4, .4], [.4, 1.], [0., 1.]]]).expand(3, -1, -1))
    p, d = torch.tensor([[.999, .05], [.39, .97], [.41, .39]]), torch.full((3,), .04)
    for room in (0., .005, .015):
        x, _, ok = NE.put(o, p, d, torch.full((3,), room))
        assert ok.all() and ((NE.gap(o, x, d) - room).abs() < 2e-4).all()


def test_zones():
    for e in R.PLACES:
        z = NE.zones(NE.gaps(e), e)
        assert sum(int(m.sum()) for m in z.values()) == 128 and list(z) == (['E3a', 'E3b'] if e == 'E3' else [e])
    s = L.scene('E0')
    for e, r in (('E1', 0.), ('E2', .005)):                                  # the same places as those of n1 .. n3
        q, ok = FI.placed(s, torch.full((128,), r))
        assert ok.all() and (q['obj'] - L.scene(e)['obj']).abs().max() < 1e-5
    g = NE.gaps('E3').to(DEV)
    assert (FI.placed(s, g)[0]['obj'] - L.scene('E3')['obj']).abs().max() < 2e-5


def test_direction():
    n = torch.tensor([[1., 0.]] * 3)
    assert torch.allclose(NE.angle_out(torch.tensor([0., math.pi / 2, math.pi]), n), torch.tensor([0., 90., 180.]), atol=.1)


def test_final_design():
    """Five gaps per start, E3 of set A even over 5 .. 20 mm without a trial of its own, the unit is the start, rules in both directions."""
    r, c = FI.rooms(2048)
    assert r['E1'].abs().max() == 0 and (r['E2'] == .005).all() and r['E3a'].min() >= .005 and r['E3a'].max() <= .010 and r['E3b'].min() >= .010 and r['E3b'].max() <= .020
    x = torch.where(c, r['E3a'], r['E3b'])
    assert abs(float(x.mean()) - .0125) < .0004 and abs(float(c.float().mean()) - 1 / 3) < .03 and torch.equal(r['E3b'], FI.rooms(2048)[0]['E3b'])
    gen = torch.Generator().manual_seed(0)
    X = {(v, e): torch.rand(2048, generator=gen) < .5 for v in FI.MODELS for e in FI.PLACES}
    S = FI.sets(X, c)
    assert all(len(y) == 2048 for q in S.values() for y in q.values())
    i = int(c.nonzero()[0])
    assert abs(float(S['V8']['A'][i]) - sum(float(X['V8', e][i]) for e in ('E0', 'E1', 'E2', 'E3a')) / 4) < 1e-6
    level = dict(main=dict(V4=.02, V7=.44, V8=.45), grasp=dict(V4=.96, V7=.94, V8=.945), short_cut=dict(V4=.19, V7=.27, V8=.19), taken_in=dict(V4=.94, V7=.84, V8=.86), sunk_more_than_2_mm=dict(V4=.01, V7=.07, V8=.05), moved_before_the_beam=dict(V4=0., V7=.02, V8=.02), fell=dict(V4=0., V7=.005, V8=.005), off_before_the_beam=dict(V4=0., V7=0., V8=0.), thrown_or_dropped=dict(V4=.01, V7=.02, V8=.03))
    u = torch.rand(2048, generator=gen)
    good = {k: {v: {q: (u < p).float() for q in ('A', 'B', *FI.PLACES)} for v, p in x.items()} for k, x in level.items()}
    D = FI.decide(good)
    assert all(D['A_rules'].values()) and all(D['B_rules'].values()), D
    bad = {k: dict(x) for k, x in good.items()}
    bad['grasp']['V8'] = {q: (u < .88).float() for q in ('A', 'B', *FI.PLACES)}
    D = FI.decide(bad)
    assert not D['A_rules']['grasp not 3 below V4'] and not D['B_rules']['grasp at the edge at least 90, and touching']


def test_wilson():
    """0 of n, all of n, known values, and not the 0 .. 0 of the mean."""
    w = lambda k, n: FI.wilson(torch.arange(n) < k)
    a = w(0, 2048)
    assert a[:2] == [0., 0.] and abs(a[2] - 100 * 1.96 ** 2 / (2048 + 1.96 ** 2)) < 1e-9 and .18 < a[2] < .19
    b = w(2048, 2048)
    assert b[0] == 100 and b[2] == 100 and abs(b[1] - (100 - a[2])) < 1e-9
    c = w(10, 100)                                                           # 5.52 .. 17.44 in the tables
    assert abs(c[1] - 5.52) < .01 and abs(c[2] - 17.44) < .01
    assert FI.est(torch.zeros(2048))[1] == 0
    try:
        FI.wilson(torch.tensor([.5, 1.]))
    except AssertionError:
        return
    raise AssertionError('a mean of places is not a yes / no event')


def made(n=2048, **one):
    """Per start numbers that keep all rules with room; `one`: {measure: {version: how many of n}} replaced in every set."""
    k = dict(main=dict(V4=40, V7=900, V8=920), grasp=dict(V4=1960, V7=1930, V8=1935), short_cut=dict(V4=400, V7=550, V8=400), taken_in=dict(V4=1930, V7=1730, V8=1750), sunk_more_than_2_mm=dict(V4=20, V7=140, V8=110), moved_before_the_beam=dict(V4=0, V7=40, V8=40), fell=dict(V4=0, V7=10, V8=10), off_before_the_beam=dict(V4=0, V7=0, V8=0), thrown_or_dropped=dict(V4=20, V7=40, V8=60))
    for a, b in one.items():
        k[a] = k[a] | b
    return {a: {v: {q: (torch.arange(n) < m).float() for q in ('A', 'B', *FI.PLACES)} for v, m in b.items()} for a, b in k.items()}


def test_limits():
    """One start more or less on both sides of each limit; nothing is rounded before it is judged."""
    def turns(rule, side, measure, ks, **more):
        y = [FI.decide(made(**{measure: dict(V8=k)}, **more))[side][rule] for k in ks]
        assert y[0] != y[-1] and sum(a != b for a, b in zip(y, y[1:])) == 1, (rule, y)
        return ks[[a != b for a, b in zip(y, y[1:])].index(True)], y
    r = 'touching: pushed off the board before the beam at most 1'
    k, y = turns(r, 'B_rules', 'off_before_the_beam', range(0, 40))
    assert y[0] and FI.wilson(torch.arange(2048) < k)[2] <= 1 < FI.wilson(torch.arange(2048) < k + 1)[2]
    k, y = turns('touching: thrown or dropped at most 6', 'B_rules', 'thrown_or_dropped', range(60, 160))
    assert y[0] and FI.wilson(torch.arange(2048) < k)[2] <= 6 < FI.wilson(torch.arange(2048) < k + 1)[2]
    k, y = turns('grasp at the edge at least 90, and touching', 'B_rules', 'grasp', range(1800, 1935))
    assert not y[0] and FI.wilson(torch.arange(2048) < k)[1] < 90
    turns('main measure at least 10 above V4', 'A_rules', 'main', range(200, 400))
    turns('short cuts not 5 above V4', 'A_rules', 'short_cut', range(400, 560))
    x = made()                                                               # an upper end of 5.003 is not 5.00
    u = torch.zeros(2048, dtype=torch.double)
    for d, want in ((5.003, False), (4.997, True)):
        x['short_cut']['V8'] = dict(x['short_cut']['V8'], A=x['short_cut']['V4']['A'].double() + u + d / 100)
        assert FI.decide(x)['A_rules']['short cuts not 5 above V4'] is want
    assert FI.shown({'a': [5.003, (1.23456,)]}) == {'a': [5.0, [1.23]]}


def test_used_before_and_valid():
    s = {k: v.cpu() for k, v in L.scene('E0').items() if torch.is_tensor(v) and v.dim() and len(v) == 128}
    t = {k: v.clone() for k, v in s.items()}
    t['obj'][3, 0] += .0004
    t['p0'][5, 1] += .02
    t['region'][7:] += 1.
    d = FI.used_before(t, [s])
    assert int((d < FI.SAME).sum()) == 6 and d[3] < FI.SAME and FI.SAME < d[5] < FI.NEARLY and (d[7:] > .05).all()
    yes, no = torch.ones(128, dtype=torch.bool), torch.arange(128) != 9
    ok, why = FI.valid(dict(apart=d), {('V8', e): dict(valid=no if e == 'E3b' else yes) for e in FI.PLACES})
    assert int((~ok).sum()) == 7 and not ok[9] and why['no_valid_place']['E3b'] == 1 and why['used_before'] == 6
    e = dict(half=torch.tensor([[.02, .02]]), centre=torch.zeros(1, 2), tyaw=torch.zeros(1), obj=torch.tensor([[.0, .0, .8]]), d=torch.tensor([.05]), edge_n=torch.tensor([[1., 0.]]))
    assert not FI.placed(e, torch.zeros(1))[1].any() and not FI.placed(e, None)[1].any()


def test_diagnosis():
    """A made-up motion: the middle leaves 20 ms, the whole bottom 40 ms after the beam, both fingers touch after 60 ms, hold after 80 ms; a second one never meets both fingers; a third one stays over the board."""
    n, T_ = 3, 60
    s = dict(half=torch.full((n, 2), .5), centre=torch.zeros(n, 2), tyaw=torch.zeros(n), d=torch.full((n,), .04), obj=torch.zeros(n, 3))
    s = {k: v.to(DEV) for k, v in s.items()}
    x = torch.zeros(n, T_, 3)
    x[:2, :, 0] = .48 + (torch.arange(T_) - 20).clamp_min(0) * .0101          # middle at .5 in tick 22, bottom off (.52) in tick 24
    p = torch.zeros(n, T_, 5)
    p[..., :3] = x
    pr = torch.zeros(n, T_)
    pr[0, 26:] = 1.
    c = dict(some=torch.ones(n, dtype=torch.bool), ticks=torch.full((n,), T_))
    D = FI.diagnosis(s, c, dict(series=dict(obj=x, p=p, pressed=pr), judged=dict(beam=torch.tensor([20, 20, 20]), both=torch.tensor([26, -1, 26]), hold=torch.tensor([28, -1, 28]))))
    assert abs(float(D['beam_to_both_ms'][0]) - 60) < 1e-3 and abs(float(D['middle_out_to_both_ms'][0]) - 40) < 1e-3 and abs(float(D['bottom_off_to_both_ms'][0]) - 20) < 1e-3 and abs(float(D['both_to_hold_ms'][0]) - 20) < 1e-3 and abs(float(D['level_way_until_both_mm'][0]) - 60.6) < .1
    assert D['middle_out_before_both'].tolist() == [True, False, False] and D['bottom_off_before_both'].tolist() == [True, False, False] and D['never_touched_by_both'].tolist() == [False, True, False] and D['between_when_the_middle_leaves'][0] and not D['both_press_when_the_middle_leaves'].any()
    assert torch.isnan(D['beam_to_both_ms'][1]) and torch.isnan(D['middle_out_to_both_ms'][2])


def test_groups():
    s = L.scene('E0')
    G = FI.groups(s)
    from ee_field_rl.n2_report import classes
    c = classes()
    for n, q in G.items():
        assert int(torch.stack(list(q.values())).sum(0).min()) == 1 == int(torch.stack(list(q.values())).sum(0).max()), n
    assert torch.equal(G['start']['behind'], c['start_behind']) and torch.equal(G['exit_against_the_outward_normal_deg']['0 .. 60'], c['exit_from_edge_normal_0_60_deg'])
    m = torch.arange(2048) < 400                                             # a group that is worse is found, a good one is not
    S = made()
    S |= {k: {v: {q: torch.ones(2048) for q in ('B', 'E1')} for v in FI.MODELS} for k in ('to_the_exit_0.5', 'grasp', 'taken_in', 'main', 'short_cut')}
    S['grasp']['V8'] = {q: 1 - (torch.arange(2048) < 60).float() for q in ('B', 'E1')}
    g, bad = FI.by_group(S, dict(x=dict(a=m, b=~m, small=torch.arange(2048) < 50)))
    assert {(b['group'], b['measure']) for b in bad} == {('x a', 'grasp')} and 'E1' not in g['x']['small']


def test_final_is_the_old_measurement():
    """Plans of the prepared evaluation = the stored ones of n1 .. n3 for the old starts, and its table gives the stored numbers."""
    s = L.scene('E0')
    C = FI.planned(s)
    for v, (r, w, u) in FI.MODELS.items():
        for e in ('E0', 'E1'):
            _, c, p = A.load(r, u, w, e)
            q = C[v, e]
            assert torch.equal(q['some'], c['some']) and (q['motion']['pref'] - c['motion']['pref']).abs().max() < 2e-3, (v, e, float((q['motion']['pref'] - c['motion']['pref']).abs().max()))
            o, n = FI.judged(c, p)
            o2, n2, _ = R.one(v, e)
            assert all(torch.equal(o[k], o2[k]) for k in o2) and all(torch.equal(torch.nan_to_num(n[k]), torch.nan_to_num(n2[k])) for k in n2)
            assert torch.equal(o['taken_in'], R.events_of(v, e)['kind'] == 0)
            twice = lambda x: {k: twice(y) if isinstance(y, dict) and k != 'form' else torch.cat((y, y)) if torch.is_tensor(y) else y for k, y in x.items()}
            o3, n3_ = FI.judged(twice(c), twice(p))                          # any number of starts
            assert all(torch.equal(o3[k][128:], o[k]) and torch.equal(o3[k][:128], o[k]) for k in o) and all(torch.allclose(n3_[k][128:], n[k], atol=1e-4, rtol=1e-4, equal_nan=True) for k in n)
            FI.carried(o, n, o['ran'])
    S, M, t = FI.joined([C['V4', 'E1'], C['V8', 'E1']])
    assert len(t) == 256 and len(M[0]) == 256 and torch.equal(S['obj'][:128], S['obj'][128:])


def test_locked():
    os.environ.pop('OPEN_RESERVED', None)
    for f in (FI.starts, FI.plans, lambda: FI.phys(0), FI.table, FI.result, FI.figures):
        try:
            f()
        except PermissionError:
            continue
        raise AssertionError('opened')


if __name__ == '__main__':
    for k, f in list(globals().items()):
        if k.startswith('test_'):
            f(), print('ok', k, flush=True)
