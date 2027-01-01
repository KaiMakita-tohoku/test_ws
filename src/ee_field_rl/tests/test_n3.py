"""python -m ee_field_rl.tests.test_n3        V8: the cost of ways without gaps, only `deep` is replaced, V7 unchanged, learning with made-up physics; no simulator"""
import json
import pathlib
import tempfile

import torch

from ee_geometry_rl import config as K
from ee_geometry_rl import geometry as GE
from ee_geometry_rl import train as TR
from ee_field_rl import config as F
from ee_field_rl import n3
from ee_field_rl import outline as O
from ee_field_rl import shortcut as SC
from ee_field_rl import trajectory as T
from ee_field_rl.reward import reward
from ee_field_rl.tests import test_all as TA
from ee_field_rl.tests import test_n2 as T2
from ee_field_rl.tests import test_next as TN

import train5 as T5

DEV = F.DEV


def test_paths():
    """What may cost nothing, what must cost, and the three gaps of the first version."""
    c = {k: n3.asked(*v[:3], *v[3:]) for k, v in n3.paths().items()}
    w = lambda a: next(v for k, v in c.items() if k.startswith(a))
    for k in ('straight in over the edge', 'touches a corner', 'object at the edge: straight', 'object at the edge: along'):
        assert w(k)['whole'] < .03, k
    for k in ('straight in, slides', 'round the board', 'over a corner'):
        assert w(k)['whole'] < .10, k
    a, b = w('through the middle'), w('through the middle, 2')
    assert a['whole'] > .3 and abs(a['whole'] - b['whole']) < .01 and a['deep'] > 1.3 * b['deep'] and w('object at the edge: through')['whole'] > .3
    d = w('deep in and back')
    assert d['first'] == 0 and d['deep'] > .1 and d['whole'] > d['deep']     # gap 1
    m = w('through the middle, then 5')
    assert m['stretches'] > 4 and m['first'] < .15 and m['whole'] > .3       # gap 2
    t = w('touches a corner')
    assert t['stretches'] >= 1 and t['first'] > .1                           # gap 3
    assert w('deep in after')['whole'] == w('deep in after')['first'] > .2


def test_turned_board():
    """The same path and board turned and moved together: the same cost."""
    for p, n, obj, *v in n3.paths().values():
        P, a = n3.path(p, n, *v), torch.tensor([.7], device=DEV)
        R = torch.stack((torch.stack((a.cos(), -a.sin()), -1), torch.stack((a.sin(), a.cos()), -1)), -2)[0]
        m, half = torch.tensor([[3., -2.]], device=DEV), torch.tensor([[n3.W, n3.H]], device=DEV)
        s = [dict(centre=x, tyaw=y, half=half, obj=torch.cat((torch.tensor([obj], device=DEV) @ q.T + x, torch.zeros(1, 1, device=DEV)), 1)) for x, y, q in ((0 * m, 0 * a, torch.eye(2, device=DEV)), (m, a, R))]
        Q = P | dict(R=[torch.cat((x[..., :2] @ R.T + y, x[..., 2:]), -1) for x, y in zip(P['R'], (m, 0 * m))])
        x, y = (SC.measure(q, O.rectangle(z), z, whole=True)['paid_m'] for q, z in zip((P, Q), s))
        assert abs(float(x - y)) < .03, (p, float(x), float(y))


def test_only_deep_is_replaced():
    """Same round of V7 stored: every other part of the reward equal to the last bit, a failure pays the same as a success, plans outside of the limits unchanged."""
    c7, c8 = (dict(F.VARIANTS[v]) for v in ('V7', 'V8'))
    assert {k: v for k, v in c8.items() if k not in ('short', 'whole', 'ready')} == c7
    from ee_field_rl.after_n1 import round_of
    z, s, P, _ = round_of(24, 'n2', 'V7')
    j, g = {k: v.to(DEV) for k, v in z['judged'].items()}, GE.costs(P, s)
    way = SC.measure(P, O.rectangle(s), s, whole=True)
    (ra, a), (rb, b) = reward(j, P, g, flow='exit'), reward(j, P, g, flow='exit', short=way, weight=c8['short'])
    assert torch.equal(ra.cpu(), z['r']) and set(a) == set(b) and all(torch.equal(a[k], b[k]) for k in a if k != 'deep')
    assert torch.equal(b['deep'], torch.where(P['fine'], -.2 * SC.cost(way), 0.).float()) and (b['deep'] <= 0).all() and (b['deep'] >= -.2).all() and c8['short'] == .2 and c8['whole'] is True and torch.equal(ra[~P['fine']], rb[~P['fine']])
    lost = {k: torch.zeros_like(v) if k in ('held_after', 'success') else v for k, v in j.items()}      # the same motions, all lost: the cost stays
    _, c = reward(lost, P, g, flow='exit', short=way, weight=c8['short'])
    assert torch.equal(c['deep'], b['deep']) and float((c['grasp'] + c['flow']).abs().max()) == 0
    first = SC.measure(P, O.rectangle(s), s)
    from ee_field_rl.train import ways_of
    w = ways_of(way, b, z['action'].to(DEV), j, z['alpha'].to(DEV), SC.measure(P, O.rectangle(s), s))
    json.dumps(w)
    assert abs(w['saved']['mean'] + w['before']['mean'] + w['behind']['mean'] - w['paid_m']['mean']) < 1e-3 and 0 < w['short_cut'] < 1 and w['spread_within_a_start']['deep'] > 0 and .1 < w['alpha_at_the_limit'] < .3
    again, other = (SC.measure(P, O.rectangle(s), s, whole=True, **q) for q in ({}, dict(part=300)))      # running sums on the GPU round otherwise with another number of lanes at once: 1e-7 m
    assert all(torch.equal(way[k], again[k]) and float((way[k] - other[k]).abs().max()) < 1e-5 for k in way) and (way['before_while_saving'] <= way['before'] + 1e-4).all()
    assert 'paid_m' not in first and (way['paid_m'] >= 0).all() and torch.equal(first['behind'], way['behind'])


def test_policy_is_that_of_V7():
    """Same mask, log pi, entropy, KL and first weights."""
    from ee_field_rl import policy as PO
    s, k, x = T2.some(512 * 8)
    from ee_field_rl.train import observe
    o = {v: observe(F.VARIANTS[v], s) for v in ('V7', 'V8')}
    a, b = (PO.actor(F.VARIANTS[v]['form'], o[v].shape[1], K.SEED) for v in ('V7', 'V8'))
    assert torch.equal(o['V7'], o['V8']) and torch.equal(a.use, b.use) and all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))
    with torch.no_grad():
        d, e, c = a.dist(o['V7']), b.dist(o['V8']), torch.zeros_like(k)
        f = {q: v + .01 * torch.sin(torch.arange(v.numel(), device=DEV).view(v.shape)) if q == 'mean' else v for q, v in d.items()}
        assert torch.equal(a.log_prob(d, k, c, x), b.log_prob(e, k, c, x)) and all(torch.equal(p, q) for p, q in zip(a.head.entropies(d), b.head.entropies(e))) and all(torch.equal(p, q) for p, q in zip(a.kl(d, f, (k, c, x)), b.kl(e, f, (k, c, x))))
    P, Q = (T.plans(s, k, x, F.VARIANTS[v]['form']) for v in ('V7', 'V8'))
    assert all(torch.equal(p, q) for p, q in zip(P['R'], Q['R']))


def test_V7_learns_the_same():
    """All 25 updates of V7 in n2 again from its stored rounds: the stored weights, to the last bit."""
    from ee_field_rl import train as TT
    was = F.CACHE, F.RESULTS
    with tempfile.TemporaryDirectory() as d:
        F.CACHE = F.RESULTS = pathlib.Path(d)
        try:
            l, pool = TT.Learner('again', 'V7', 52), torch.load(K.OLD_CACHE / 'main_starts_0.pt', weights_only=False)
            for u in range(25):
                z = torch.load(was[0] / f'n2_rounds/{u}.pt', map_location='cpu', weights_only=False)['rounds']['V7']
                l.learn(TT.observe(l.conf, TR.tiled(TT.drawn(l.conf, T5.ready(pool[u]), u), K.STARTS)), z, lambda *_: None)
        finally:
            F.CACHE, F.RESULTS = was
    w = torch.load(F.CACHE / 'n2_V7_u25.pt', map_location=DEV, weights_only=False)['net']
    assert all(torch.equal(v, w[k]) for k, v in l.actor.state_dict().items())


class Fake(TN.Fake):
    def run(self, s, R, ticks, field=None, tg=None):
        j = super().run(s, R, ticks, field, tg)
        return dict(v_beam=j['v_hold']) | j


def test_learning():
    """V8 begins with the starts and draws of V7, a stop changes nothing, the cost reaches the stored reward, memory is given back."""
    was = F.VARIANTS['V8']
    F.VARIANTS['V8'] = was | dict(ready=True)
    try:
        with TA.Loop() as l:
            l.TR.World = Fake
            l.TR.learn('a', ('V8',), 2), l.TR.learn('b', ('V8',), 1), l.TR.learn('b', ('V8',), 2), l.TR.learn('c', ('V7',), 1)
            assert l.same(l.net('a', 'V8'), l.net('b', 'V8'))
            a, c = (torch.load(l.d / f'{r}_rounds/0.pt', weights_only=False)['rounds'][v] for r, v in (('a', 'V8'), ('c', 'V7')))
            assert torch.equal(a['action'], c['action']) and a['starts'] == c['starts'] and all(torch.equal(a['part'][k], c['part'][k]) for k in a['part'] if k != 'deep') and not torch.equal(a['part']['deep'], c['part']['deep'])
            m = [json.loads(q)['memory_gb'] for q in open(l.d / 'a_rounds/seconds.jsonl')]
            assert all(q['after_reserved'] < .5 for q in m)
            w = json.loads(open(l.d / 'a_V8/log.jsonl').readline())['ways']
            assert {'saved', 'before', 'behind', 'cost', 'short_cut', 'spread_within_a_start', 'alpha_at_the_limit', 'held_to_the_exit'} <= set(w) and 'ways' not in json.loads(open(l.d / 'c_V7/log.jsonl').readline())
    finally:
        F.VARIANTS['V8'] = was


if __name__ == '__main__':
    for k, f in list(globals().items()):
        if k.startswith('test_'):
            f(), print('ok', k, flush=True)
