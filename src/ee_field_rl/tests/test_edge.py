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
    S, M, t = FI.joined([C['V4', 'E1'], C['V8', 'E1']])
    assert len(t) == 256 and len(M[0]) == 256 and torch.equal(S['obj'][:128], S['obj'][128:])


def test_locked():
    os.environ.pop('OPEN_RESERVED', None)
    for f in (FI.starts, FI.plans, lambda: FI.phys(0), FI.table):
        try:
            f()
        except PermissionError:
            continue
        raise AssertionError('opened')
    assert not (F.CACHE / 'final_starts.pt').exists() and not (F.RESULTS / 'final_opened.json').exists()


if __name__ == '__main__':
    for k, f in list(globals().items()):
        if k.startswith('test_'):
            f(), print('ok', k, flush=True)
