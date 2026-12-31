"""python -m ee_field_rl.tests.test_next        V3, V4, V5, the new observation; made-up physics, no simulator"""
import json
import math

import torch

from ee_geometry_rl import config as K
from ee_geometry_rl import geometry as GE
from ee_field_rl import config as F
from ee_field_rl import leave as LV
from ee_field_rl import outline as O
from ee_field_rl import place as PL
from ee_field_rl import sense as SE
from ee_field_rl import shortcut as SC
from ee_field_rl import trajectory as T
from ee_field_rl.reward import reward
from ee_field_rl.tests import test_all as TA

import train5 as T5

DEV = F.DEV


def ride(speed, exit_=2., stop_at=None, end=None):
    """Straight out of a board that ends at x = 0: beam at x = -.1, hold 0.2 s later. speed: function of the time after the beam."""
    t = (torch.arange(900, device=DEV) - 100) * .01
    v = speed(t)
    x = -.1 + torch.cumsum(v, 0) * .01 - (v[:101].sum() * .01)
    P = torch.stack((x, 0 * x), -1)[None]
    V = torch.stack((v, 0 * v), -1)[None]
    n = end or 800
    j = LV.sections(V, P, torch.full((1, 900), .02, device=DEV), torch.tensor([100], device=DEV), torch.tensor([120], device=DEV), torch.tensor([n], device=DEV), lambda p, r: p[..., 0] > r, torch.tensor([[exit_, 0.]], device=DEV))
    return j | dict(held_after=j['exit'] >= 0, turn=torch.zeros(1, device=DEV))


def test_leave_sections():
    """Where the sections begin and end, what is missing, nothing more from 0.5 m/s on."""
    one = lambda t: torch.ones_like(t)
    a = ride(lambda t: .8 * one(t))
    assert int(a['clear']) in range(114, 122) and abs(float(a['seconds_grasp']) - .71) < 1e-5 and abs(float(LV.short(a))) < 1e-6
    f = lambda s: float(LV.flow(ride(s)))
    assert f(lambda t: .5 * one(t)) == 1. == f(lambda t: 1.4 * one(t))       # not paid for more
    slow = lambda lo, a, b: lambda t: torch.where((t >= a) & (t < b), lo, .8)
    assert f(slow(.0, 1., 2.)) == 0 < f(slow(.1, 1., 2.)) < f(slow(.25, 1., 2.)) < 1 and abs(f(slow(.25, 1., 1.2)) - .5) < 1e-6
    w = lambda s: float(LV.flow_short(ride(s)))
    assert 0 < w(slow(.0, 1., 2.)) < w(slow(.25, 1., 2.)) < w(slow(.25, 1., 1.5)) < 1 and abs(w(slow(.0, 1., 1.25)) - .5) < 1e-3
    assert f(slow(.1, -.9, -.6)) == 1. and f(slow(.1, -.4, -.2)) < 1         # begins 0.5 s before the beam


def test_leave_has_no_back_door():
    """A long way at full speed does not dilute a stop; an exit never reached, a grasp lost, a plan not allowed: nothing; no failure beats the same motion with success; the end of the plan is not a stop."""
    dip = lambda b: lambda t: torch.where((t >= 1.) & (t < 1.5), 0., torch.where(t < b, .9, .9))
    a, b = ride(dip(2), exit_=1.5), ride(dip(2), exit_=4.)
    assert abs(float(LV.flow(a)) - float(LV.flow(b))) < 1e-6
    assert float(LV.OTHERS['mean_over_time'](b)) > float(LV.OTHERS['mean_over_time'](a)) + .05      # the mean over the time could be talked up: not used
    never = ride(lambda t: torch.where(t < 1., .9, 0.), exit_=4.)
    assert int(never['exit']) == -1 and float(LV.flow(never)) == 0
    early = ride(lambda t: .9 + 0 * t, exit_=4., end=150)
    assert int(early['exit']) == -1 and float(LV.flow(early | dict(held_after=torch.tensor([True], device=DEV)))) == 0
    # the reward: only `flow` differs from V1, a failure never gains
    s = T5.ready(torch.load(K.OLD_CACHE / 'main_starts_1.pt', weights_only=False)[2])
    g = torch.Generator(DEV).manual_seed(4)
    x = .5 * torch.randn(512, 37, generator=g, device=DEV)
    P = T.plans(s, torch.zeros(512, dtype=torch.long, device=DEV), x, F.FREE)
    geo, u = GE.costs(P, s), lambda: torch.rand(512, generator=g, device=DEV)
    j = dict(held_after=u() > .3, slowest=u(), turn=180 * u(), jerk=50 * u(), jerk_yaw=20 * u(), jerk_pitch=u(), why=torch.zeros(512, device=DEV), contact=0 * u(), exit=torch.where(u() > .2, 500, -1), **{f'low_{k}': u() for k in ('grasp', 'board', 'way')}, **{f'short_{k}': .3 * u() for k in ('grasp', 'board', 'way')})
    r1, p1 = reward(j, P, geo)
    r4, p4 = reward(j, P, geo, flow='exit')
    assert set(p1) == set(p4) and all(torch.equal(p1[k], p4[k]) for k in p1 if k != 'flow')
    assert (p4['flow'] >= 0).all() and (p4['flow'] <= K.W['flow'] + 1e-6).all() and (p4['flow'][~j['held_after'] | (j['exit'] < 0) | ~P['fine']] == 0).all()
    way = dict(saved=u(), behind=u())
    r5, p5 = reward(j, P, geo, flow='exit', short=way, weight=.4)
    assert set(p5) == set(p1) and all(torch.equal(p4[k], p5[k]) for k in p4 if k != 'deep') and torch.allclose(p5['deep'], -.4 * SC.cost(way) * P['fine'])
    lost = reward(j | dict(held_after=torch.zeros_like(j['held_after'])), P, geo, flow='exit')[0]
    assert (r4 >= lost - 1e-6).all() and (r4[j['held_after'] & P['fine']] > lost[j['held_after'] & P['fine']] + 1.).all()
    # knots: no plan asks for a stop at the leaving place or at the exit
    x = 3 * torch.randn(512, 37, generator=g, device=DEV).clamp(-1, 1)
    _, v, _ = T.knots(0, T.T.to_plan(x), torch.nn.functional.pad(s['p0'], (0, 1)), torch.nn.functional.pad(s['v0'], (0, 1)), s, T.pitch_asked(x, F.FREE), F.FREE)
    assert (v[:, 1:, :2].norm(dim=-1).amin() > .13)                          # 0.15 of the speed limit at least: slow is possible, a stop is not


def test_hold_and_plan():
    """A hold that breaks for more than 100 ms on the way is not paid, a flicker is; a slow moment that only the measured speed has is told from a planned one."""
    n = 700
    t = torch.arange(n, device=DEV)[None].expand(4, -1)
    x = -.1 + (t - 100) * .008
    held = t >= 118
    held[1, 200:209], held[2, 200:212] = False, False
    v = torch.stack((torch.full_like(x, .8), 0 * x), -1)
    v[3, 300, 0] = .3                                                        # one tick, not in the plan
    P = torch.stack((x, 0 * x, 0 * x, 0 * x, 0 * x), -1)
    one = lambda a: torch.full((4,), a, device=DEV)
    s = dict(centre=torch.tensor([[-1., 0.]], device=DEV).expand(4, 2), tyaw=one(0.), half=torch.ones(4, 2, device=DEV), top=one(.8), thick=one(.03), d=one(.04), h=one(.08), region=torch.tensor([[2., 0.]], device=DEV).expand(4, 2))
    j = LV.of_run(dict(v=v, obj=P[..., :3], held=held, pref=P, end=one(600).long()), torch.tensor([0., 0., 1.], device=DEV).expand(4, n, 3), s, one(100).long(), one(120).long())
    f = LV.flow(j | dict(held_after=torch.ones(4, dtype=torch.bool, device=DEV), turn=one(0.)))
    assert j['gap'].tolist() == [0, 9, 12, 0] and torch.allclose(f, torch.tensor([1., 1., 0., .6], device=DEV))
    assert torch.allclose(j['low_plan'], one(.8), atol=1e-3) and abs(float(j['dip'][3]) - .5) < 1e-3 and float(j['dip'][:3].max()) < 1e-3


def test_leave_from_records():
    """The sections from the stored states of f1 say the same as passage.json (slowest speed until the exit)."""
    from ee_field_rl import passage as A
    for v, e in (('V0', 'E0'), ('V1', 'E1')):
        s, c, p = A.load('f1', 25, v, e)
        S, j, m = p['series'], p['judged'], A.measured(s, c, p)
        O_ = dict(v=S['v'].to(DEV), obj=S['obj'].to(DEV), end=c['ticks'].to(DEV))
        O_ |= dict(held=S['held'].to(DEV), pref=S['pref'].to(DEV))
        q = LV.of_run(O_, S['ax'].to(DEV), s, j['beam'].cpu(), j['hold'].cpu())      # as judge5 hands them over
        g = m['grasp'] & m['reached']
        w = LV.slowest(q | dict(held_after=j['held_after'], turn=j['turn'])).cpu()
        assert ((w - m['low_all']).abs()[g] < .02).float().mean() > .99 and torch.equal(q['exit'].cpu()[g], m['exit'][g]) and g.sum() > 110
        lo, pl = q['low_real'].cpu()[g], q['low_plan'].cpu()[g]
        assert (lo - m['low_all'][g]).abs().max() < 2e-3 and (lo - pl).abs().median() < .005 and (q['gap'].cpu()[g] <= LV.GAP).all()


def test_shortcut():
    """Along the edge of the object: no short cut, however long. Through the middle: saves the way round. Speed does not matter. Any outline."""
    def go(points, corners, obj, v=1.):
        p = torch.tensor(points, device=DEV)
        n = [max(int(float((b - a).norm()) / v / .01), 1) for a, b in zip(p, p[1:])]
        q = torch.cat([a + (b - a) * (torch.arange(k, device=DEV)[:, None] + 1) / k for a, b, k in zip(p, p[1:], n)])
        w = torch.cat([((b - a) / k / .01).expand(k, 2) for a, b, k in zip(p, p[1:], n)])
        P = dict(R=[torch.nn.functional.pad(q, (0, 3))[None], torch.nn.functional.pad(w, (0, 3))[None]], ticks=torch.tensor([len(q)], device=DEV), tg=torch.tensor([len(q) * .01], device=DEV))
        return {k: float(x) for k, x in SC.measure(P, O.Outline(torch.tensor([corners], device=DEV)), dict(obj=torch.tensor([[*obj, 0.]], device=DEV))).items()}
    B = [[-.6, -.4], [.6, -.4], [.6, .4], [-.6, .4]]
    out = go([[.0, -1.], [0., -.3]], B, (0., -.3))
    side = go([[-1., -.35], [.3, -.35]], B, (.3, -.35))
    cut = go([[0., 1.], [0., -.3]], B, (0., -.3))
    fast = go([[0., 1.], [0., -.3]], B, (0., -.3), 2.)
    assert out['saved'] < .02 and out['before'] == 0 and abs(out['way'] - .1) < .02
    assert side['saved'] < .12 and side['before'] == 0 and side['way'] > .85      # 0.9 m over the board, but beside its edge
    assert abs(cut['saved'] - 1.4) < .05 and cut['before'] > .35 and abs(fast['saved'] - cut['saved']) < .03
    rim = go([[0., 1.], [0., -.405]], B, (0., -.38))                         # grasp a little behind the edge line (object at the edge): still a cut
    assert rim['saved'] > 1.1
    twice = go([[0., 1.], [0., -.6], [.1, -.6], [.1, -.38]], B, (.1, -.38))  # across, out, and in again beside the object: does not hide it
    assert twice['saved'] > 1. and twice['stretches'] == 2
    U = [[-1., -1.], [1., -1.], [1., 1.], [.4, 1.], [.4, -.4], [-.4, -.4], [-.4, 1.], [-1., 1.]]
    assert go([[0., 1.5], [0., -.45]], U, (0., -.45))['saved'] < .02         # into the opening of a U: nothing to complain about
    assert go([[0., -1.5], [0., -.45]], U, (0., -.45))['saved'] > 2.         # through the bridge from the other side
    assert float(SC.cost({k: torch.tensor(v) for k, v in out.items()})) < .06


def test_observation():
    """On rectangles the shared part and 16 rays are those of trajectory.observe; the frame does not matter; unseen pieces are 0 and marked; nothing in reach is not `unknown`; sizes."""
    s = T5.ready(torch.load(K.OLD_CACHE / 'main_starts_1.pt', weights_only=False)[2])
    k, old = SE.truth(s), T.observe(s)
    x = SE.observe(k, 16)
    assert x.shape == (512, SE.size(16)) and torch.isfinite(x).all() and torch.allclose(x[:, :20], old[:, :20], atol=1e-5)
    assert (x[:, 20:36] - old[:, 20:36]).abs().max() < 1e-4 and (x[:, 36:52] - old[:, 36:52]).abs().max() < 1e-4
    known = lambda y, r: dict(obj=y[:, 20 + 2 * r:20 + 3 * r], grip=y[:, 20 + 4 * r:20 + 5 * r], grip_d=y[:, 21 + 5 * r], edge=y[:, -1])
    assert all((v == 1).all() for v in known(x, 16).values())
    r = lambda v: O.turn(torch.full((512,), 1.1, device=DEV), v)
    f = lambda v: torch.cat((r(v[:, :2]), v[:, 2:]), 1)
    p1 = f(s['p0'])
    p1[:, 3] += 1.1
    q = s | dict(p0=p1, v0=f(s['v0']), a0=f(s['a0']), obj=f(s['obj']), region=r(s['region']), centre=r(s['centre']), tyaw=s['tyaw'] + 1.1)
    e = (SE.observe(SE.truth(q), 32) - SE.observe(k, 32)).abs()
    assert float(e.quantile(.999)) < 2e-3, float(e.max())
    z = SE.one_view(k, s['p0'][:, :2])
    y = SE.observe(z, 32)
    m = known(y, 32)
    share = [float(v.mean()) for v in m.values()]
    assert .2 < share[0] < .95 and share[1] > .99 and share[2] > .99         # from the gripper the near side is what is seen
    assert (y[:, 20:52][m['obj'] == 0] == 0).all() and (y[:, 52:84][m['obj'] == 0] == 0).all()
    full = SE.observe(k, 32)
    assert torch.allclose(y[:, 52:84][m['obj'] == 1], full[:, 52:84][m['obj'] == 1], atol=1e-5)
    blind = SE.observe(SE.measured(k, k.outline.a, torch.zeros_like(k.outline.seen), k.top), 32)
    b = known(blind, 32)
    assert float(b['obj'].sum() + b['edge'].sum() + b['grip_d'].sum()) == 0 and float(b['grip'].mean()) > .3      # rays that miss the board as a whole stay known
    for kind in O.KINDS:
        o = O.shapes(kind, 512, torch.Generator(DEV).manual_seed(3), DEV)
        at, *_ = O.beside(o, o.a.mean(1), s['d'] / 2, 0 * s['d'])
        w = SE.observe(SE.truth(s | dict(obj=torch.cat((at, s['obj'][:, 2:]), 1)), o), 32)
        assert w.shape == (512, SE.size(32)) and torch.isfinite(w).all()


def test_mixture():
    """Shares, reproducible, other rounds other draws, everything on the board, only the object moves, touching is allowed."""
    s = {k: v.to(DEV) for k, v in torch.load(K.OLD_CACHE / 'main_starts_0.pt', weights_only=False)[3].items()}
    a, b, c = PL.mixed(s, F.EDGE, 3), PL.mixed(s, F.EDGE, 3), PL.mixed(s, F.EDGE, 4)
    assert torch.equal(a['obj'], b['obj']) and not torch.equal(a['obj'], c['obj']) and all(torch.equal(a[k], s[k]) for k in s if k != 'obj')
    moved = (a['obj'] != s['obj']).any(1)
    gap = -GE.board(a['obj'][:, None, :2], s)[0][:, 0] - s['d'] / 2
    assert .42 < moved.float().mean() < .58 and (gap[moved] <= .02 + 1e-5).all() and (gap > -1e-6).all()
    n = torch.stack([torch.bincount(PL.places(512, F.EDGE, u)[0], minlength=4) for u in range(25)]).sum(0) / 12800
    assert (n - torch.tensor([.5, .1, .1, .3])).abs().max() < .015
    k = PL.places(512, F.EDGE, 3)[0].to(DEV)
    assert (gap[k == 1].abs() < 2e-6).all() and ((gap[k == 2] - .005).abs() < 2e-6).all() and torch.equal(k > 0, moved)
    e = PL.mixed(s, dict(E1=1.), 0)
    assert (GE.board(e['obj'][:, None, :2], s)[0][:, 0] + s['d'] / 2).abs().max() < 2e-6
    assert torch.equal(PL.mixed(s, dict(E0=1.), 0)['obj'], s['obj'])


class Fake(TA.Fake):
    leaving = False
    places = []

    def run(self, s, R, ticks, field=None, tg=None):
        j = super().run(s, R, ticks, field, tg)
        Fake.places.append(s['obj'].clone())
        n = torch.arange(self.N, device=DEV)
        x = R[0][n, ticks - 1]
        assert self.leaving
        return j | dict(exit=ticks - 1, clear=ticks - 1, **{f'low_{k}': torch.sin(x[:, i]).abs() for i, k in enumerate(('grasp', 'board', 'way'))}, sunk_mm=x[:, 0].abs(), pushed_mm=0 * x[:, 0], gap=0 * ticks, dip=x[:, 0].abs(), low_real=x[:, 0], low_plan=x[:, 0], **{f'short_{k}': torch.cos(3 * x[:, i]).abs() * .3 for i, k in enumerate(('grasp', 'board', 'way'))})


def test_learning_of_V3_and_V4():
    """Both begin alike and see the same starts; the reward tells them apart; alone = together; a stop changes nothing; V5 cannot be trained."""
    with TA.Loop() as l:
        l.TR.World = Fake
        l.TR.learn('a', ('V3', 'V4'), 2)
        z = [torch.load(l.d / f'a_rounds/{u}.pt', weights_only=False)['rounds'] for u in (0, 1)]
        assert torch.equal(z[0]['V3']['action'], z[0]['V4']['action']) and not torch.equal(z[1]['V3']['action'], z[1]['V4']['action'])
        assert not torch.equal(z[0]['V3']['part']['flow'], z[0]['V4']['part']['flow']) and all(torch.equal(z[0]['V3']['part'][k], z[0]['V4']['part'][k]) for k in z[0]['V3']['part'] if k != 'flow')
        p = Fake.places[0]
        assert torch.equal(p[0::2], p[1::2])
        lines = [json.loads(x) for x in open(l.d / 'a_V4/log.jsonl')]
        assert sum(q['motions'] for q in lines[0]['places'].values()) == 4096 and set(lines[0]['places']) == {'E0', 'E1', 'E2', 'E3'}
        assert 'until_the_exit' in lines[0]['distribution'] and l.net('a', 'V4')['conf']['flow'] == 'exit'
        l.TR.learn('b', ('V4',), 2)
        assert l.same(l.net('a', 'V4'), l.net('b', 'V4'))
        l.TR.learn('c', ('V3', 'V4'), 1), l.TR.learn('c', ('V3', 'V4'), 2)
        assert all(l.same(l.net('a', v), l.net('c', v)) for v in ('V3', 'V4'))
        try:
            l.TR.learn('d', ('V5',), 1)
        except AssertionError as e:
            assert 'not to be trained' in str(e)
        else:
            raise AssertionError('V5 was trained')
        # another observation is a setting of its own
        F.VARIANTS['X'] = F.VARIANTS['V4'] | dict(sense=32)
        try:
            l.TR.learn('e', ('X',), 1)
            assert l.net('e', 'X')['F'] == SE.size(32)
        finally:
            del F.VARIANTS['X']


if __name__ == '__main__':
    for k, f in list(globals().items()):
        if k.startswith('test_'):
            f(), print('ok', k, flush=True)
