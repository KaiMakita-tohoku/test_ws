"""python -m ee_field_rl.tests.test_all      (from src/; GPU, no simulator)"""
import json
import math

import torch

from .. import config as F
from .. import field as Q
from .. import policy as PO
from .. import trajectory as T
from ..reward import reward
import ee_geometry_rl.reward as R0
import ee_geometry_rl.trajectory as T0
from ee_geometry_rl import config as K
from ee_geometry_rl import geometry as G
from ee_geometry_rl.train import tiled

import actor5 as A
import motion as M
import train5 as T5

DEV, D = F.DEV, math.pi / 180
V0, V1 = F.LEVEL, F.FREE
near = lambda a, b, tol=1e-5: float((a - b).abs().max()) <= tol


def starts(g=0, n=0):
    return tiled(T5.ready(torch.load(K.OLD_CACHE / f'main_starts_{g}.pt', weights_only=False)[n]), K.STARTS)


def draws(n, seed, std=.6):
    g = torch.Generator(device=DEV).manual_seed(seed)
    return torch.randint(3, (n,), device=DEV, generator=g), std * torch.randn(n, M.SIZE, device=DEV, generator=g)


def test_v0_is_g2():
    """The code of the variants with the form V0 against T.plans (bit by bit) and against the stored motions, rewards of g2."""
    for u in (0, 24):
        q = torch.load(K.CACHE / f'g2_rounds/{u}.pt', map_location=DEV, weights_only=False)
        s = tiled(T5.ready(torch.load(K.OLD_CACHE / q['starts'][0], weights_only=False)[q['starts'][1]]), K.STARTS)
        a, b = T.plans(s, q['kind'], q['action'], V0), T0.plans(s, q['kind'], q['action'])
        assert all(torch.equal(x, y) for x, y in zip(a['R'], b['R'])) and torch.equal(a['ticks'], q['ticks']) and torch.equal(a['fine'], q['fine']) and near(a['tg'], q['tg'])
        r, _ = reward(q['judged'], a, G.costs(a, s))
        assert near(r, q['r'], 2e-5), float((r - q['r']).abs().max())


def test_alpha_0_is_g2():
    """V1 with alpha = 0 and pitch, speed, height, correction set to what g2 had: the motion of g2. So alpha = 0 is `travel = yaw`."""
    s = starts()
    k, x = draws(len(s['top']), 1)
    a = T0.plans(s, k, x)
    f, y = dict(V1, ACROSS=None, FAST=V0['FAST'], CLEAR=None, PITCH=(0., 30.)), x.clone()
    y[:, T.N_ALPHA], y[:, T.N_PITCH] = 0., -1.
    b = T.plans(s, k, y, f)
    m = a['fine'] & b['fine']
    assert float(m.float().mean()) > .6 and torch.equal(a['ticks'], b['ticks']) and near(a['R'][0][m], b['R'][0][m], 1e-4), float((a['R'][0][m] - b['R'][0][m]).abs().max())
    # with V1 itself: at the grasp travel - yaw = 50 deg * number, place = object + along + (42 mm sin + 10 mm number) across
    k, x = draws(len(s['top']), 2)
    p = T.plans(s, k, x, V1)
    m, z = p['fine'], T0.to_plan(x)
    al, yaw = 50 * D * z[:, T.N_ALPHA], p['grasp'][:, 3]
    d = p['grasp'][:, :2] - s['obj'][:, :2]
    c, n = torch.cos(yaw + al), torch.sin(yaw + al)
    assert near((d[:, 0] * c + d[:, 1] * n)[m], .015 * z[m, T.G0]) and near((-d[:, 0] * n + d[:, 1] * c)[m], (.042 * torch.sin(al) + .010 * z[:, T.G0 + 1])[m])
    i = ((p['tg'] / F.DT).round().long() - 1).clamp(0, p['R'][0].shape[1] - 1)
    v = p['R'][1][torch.arange(len(i)), i]
    assert float(T.wrap(torch.atan2(v[:, 1], v[:, 0]) - yaw - al)[m].abs().max()) < 6 * D, 'travel at the grasp'
    sp = p['R'][1][torch.arange(len(i)), i, :2].norm(dim=-1)[m]
    print('speed at the grasp', [round(float(q), 2) for q in sp.quantile(torch.tensor([0., .5, 1.], device=DEV))], 'share of motions within the limits V0', round(float(a['fine'].float().mean()), 3), 'V1', round(float(m.float().mean()), 3))


def straight(n=300, seed=4):
    """Straight passes of the search (worker.way) with their numbers."""
    from ee_grasp_field.explore import worker as W
    f, g = Q.Field(), torch.Generator().manual_seed(seed)
    u = lambda a, b: (a + (b - a) * torch.rand(n, generator=g)).to(DEV)
    x = dict(pitch=u(0, 30), al=u(-50, 50), v=u(.2, 1.5), vz=torch.zeros(n, device=DEV), clear=u(.003, .02), side=u(-.04, .04), yaw=u(-math.pi, math.pi))
    s = dict(obj=torch.stack((u(-1, 1), u(-1, 1), u(.8, .9)), 1), top=u(.75, .8), d=u(.03, .05), h=u(.06, .10))
    at, _ = W.way(s, x)
    tg = torch.full((n,), 1.0, device=DEV)
    S = [at(torch.full((n,), .01 * (i + 1) - 1., device=DEV)) for i in range(160)]
    return f, s, x, torch.stack([q[0] for q in S], 1), torch.stack([q[1] for q in S], 1), tg


def test_field_sees_what_the_search_had():
    f, s, x, p, v, tg = straight()
    q, ok, _ = f.local(p, v, tg, s)
    tol = dict(pitch=.02, al=.02, v=1e-3, vz=1e-3, clear=1e-3, side=2e-4)
    for k, t in tol.items():
        assert near(q[k], x[k], t), (k, float((q[k] - x[k]).abs().max()))
    assert bool(ok.all())
    want = f.m(f.inputs(dict({k: x[k] for k in tol}, d=s['d'], h=s['h'])))
    assert near(f.m(f.inputs(q)), want, .05)


def test_signs():
    """The usual aim has the side of the search; turning or mirroring everything turns or mirrors the place; the field likes the usual aim and not its mirror image."""
    from ee_grasp_field.explore import worker as W
    n = 200
    g = torch.Generator(device=DEV).manual_seed(0)
    u = lambda a, b: a + (b - a) * torch.rand(n, device=DEV, generator=g)
    o, yaw, al = torch.stack((u(-1, 1), u(-1, 1)), 1), u(-3, 3), u(-50, 50) * D
    z = torch.zeros(n, device=DEV)
    p, head = T.grasp_place(o, yaw, al, z, .042 * torch.sin(al))
    s = dict(obj=torch.cat((o, z[:, None]), 1), top=z)
    w = W.way(s, dict(al=al / D, pitch=z, v=z + 1, vz=z, clear=z, side=.042 * torch.sin(al), yaw=yaw))[0](z)[0]
    assert near(p, w[:, :2])
    # in the frame of the gripper: object towards -y for alpha > 0 (the gripper has moved to the left of the way) and `ahead` of the TCP
    d, c, sn = o - p, torch.cos(yaw), torch.sin(yaw)
    x_, y_ = c * d[:, 0] + sn * d[:, 1], -sn * d[:, 0] + c * d[:, 1]
    assert near(x_, .042 * torch.sin(al) ** 2) and near(y_, -.042 * torch.sin(al) * torch.cos(al))
    q, _ = T.grasp_place(o * torch.tensor([1., -1.], device=DEV), -yaw, -al, z, .042 * torch.sin(-al))
    assert near(q, p * torch.tensor([1., -1.], device=DEV))
    f = Q.Field()
    P = lambda side: float(f.m(f.inputs(dict(pitch=z + 15, al=z + 40, v=z + 1, vz=z, clear=z + .01, side=z + side, d=z + .04, h=z + .08))).mean())
    assert P(.042 * math.sin(40 * D)) > .9 > .2 > P(-.042 * math.sin(40 * D))


def test_turned_world():
    """A turned scene gives the turned motion."""
    s = starts()
    k, x = draws(len(s['top']), 3)
    a, t = T.plans(s, k, x, V1), 1.1
    r = torch.tensor([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]], device=DEV)
    q = {h: v.clone() if torch.is_tensor(v) else v for h, v in s.items()}
    q['p0'][:, :2], q['p0'][:, 3], q['v0'][:, :2], q['a0'][:, :2], q['obj'][:, :2], q['region'], q['centre'], q['tyaw'] = s['p0'][:, :2] @ r.T, s['p0'][:, 3] + t, s['v0'][:, :2] @ r.T, s['a0'][:, :2] @ r.T, s['obj'][:, :2] @ r.T, s['region'] @ r.T, s['centre'] @ r.T, s['tyaw'] + t
    b = T.plans(q, k, x, V1)
    m = a['fine'] & b['fine'] & (a['ticks'] == b['ticks'])
    L = min(a['R'][0].shape[1], b['R'][0].shape[1])
    e = (a['R'][0][m, :L, :2] @ r.T - b['R'][0][m, :L, :2]).norm(dim=-1).amax(1)
    assert float((a['ticks'] == b['ticks']).float().mean()) > .97 and float(e.quantile(.98)) < 2e-3, (float((a['ticks'] == b['ticks']).float().mean()), float(e.quantile(.98)))


def test_curves():
    """Limits, no jump of place, speed, acceleration at the knots; pitch still around the grasp, level elsewhere; gripper above the board, beam below the top of the object."""
    s = starts()
    s['v0'][:200], s['a0'][:200] = 0., 0.
    k, x = draws(len(s['top']), 7, .9)
    lim = M.limits(s['v_max'])
    for name, f in dict(V0=V0, V1=V1, flat=dict(V1, FLAT=1), up=dict(V1, VZ=.05)).items():
        p = T.plans(s, k, x, f)
        m = p['fine']
        share = [round(float(((M.groups(z).amax(1) / lim[:, i]).amax(1) * m).max()), 3) for i, z in enumerate(p['R'][1:])]
        assert max(share) < 1.02, (name, share)
        on = (torch.arange(p['R'][0].shape[1], device=DEV)[None] < p['ticks'][:, None] - 1)[..., None] & m[:, None, None]
        P, V, Ac = p['R'][:3]
        assert float((((P[:, 1:] - P[:, :-1]) / F.DT - (V[:, 1:] + V[:, :-1]) / 2) * on[:, 1:]).abs().max()) < .02, name
        jump = lambda y, j: float(((y[:, 1:] - y[:, :-1]).abs() * on[:, 1:]).flatten(0, 1).amax(0).div(torch.tensor(j, device=DEV) * F.DT).max())
        assert jump(V, [3., 3., 1.5, 180 * D, 180 * D]) < 1.05 and jump(Ac, [20., 20., 10., 720 * D, 720 * D]) < 1.05, (name, jump(V, [3., 3., 1.5, 180 * D, 180 * D]), jump(Ac, [20., 20., 10., 720 * D, 720 * D]))
        a, b = T.windows(p['R'][1][torch.arange(len(m)), ((p['tg'] / F.DT).round().long() - 1).clamp(0, P.shape[1] - 1), :2].norm(dim=-1).clamp_min(.15))
        t = Q.K_T(P.shape[1], DEV)
        w = (t > (p['tg'] - a + .01)[:, None]) & (t < (p['tg'] + b - .01)[:, None]) & on[..., 0]
        assert float(((P[..., 4] - p['grasp'][:, 4:5]).abs() * w).max()) < 1e-3, name
        assert float(P[m][:, 0, 4].abs().max()) < 1e-2 and float((P[..., 4] * on[..., 0]).min()) > -1e-5
        pg, z = p['grasp'][m, 4], p['grasp'][m, 2] - s['top'][m]
        low = z - Q.lowest(pg)
        if f['CLEAR']:
            assert float(low.min()) > f['CLEAR'][0] - 6e-4 and float(low.max()) < f['CLEAR'][1] + .005, (name, float(low.min()), float(low.max()))
        else:
            assert float(low.min()) > .0105
        print(name, 'share of the limits', share, 'within', round(float(m.float().mean()), 3), 'height that moves in the window [mm]', [round(1000 * float(q), 1) for q in ((torch.where(w, P[..., 2], -9.).amax(1) - torch.where(w, P[..., 2], 9.).amin(1))[m]).quantile(torch.tensor([.5, .95], device=DEV))])


def test_numbers_and_mask():
    """Exactly the numbers of the mask change the motion; the others change neither motion nor log pi, KL, entropy, gradient."""
    s = starts()
    k, x = draws(len(s['top']), 6, .3)
    for f in (V0, V1):
        use = T.used(f)
        for h in range(3):
            k[:] = h
            a = T.plans(s, k, x, f)
            z = torch.where(use[h], x, torch.randn_like(x))
            assert torch.equal(T.plans(s, k, z, f)['R'][0], a['R'][0]), 'a number that is not used changes the motion'
            for i in (T.N_PITCH, T.N_ALPHA):
                y = x.clone()
                y[:, i] += .5
                b = T.plans(s, k, y, f)
                L = min(a['R'][0].shape[1], b['R'][0].shape[1])
                d = (a['R'][0][:, :L] - b['R'][0][:, :L])[a['fine'] & b['fine']].abs().flatten(1).amax(1)
                assert (float((d > 1e-3).float().mean()) > .5) == bool(use[h, i])
    o = T.observe(s)
    p = {n: PO.actor(f, o.shape[1]) for n, f in dict(V0=V0, V1=V1).items()}
    assert all(torch.equal(a, b) for a, b in zip(p['V0'].parameters(), p['V1'].parameters())), 'the same first weights'
    for n, f in dict(V0=V0, V1=V1).items():
        a, use = p[n], T.used(f)
        with torch.no_grad():
            k, c, x = a.draw(o, torch.Generator(device=DEV).manual_seed(1))
            d, i = a.dist(o), torch.arange(len(k), device=DEV)
            N = torch.distributions.Normal(d['mean'][i, k, 0], d['log_std'][i, k, 0].exp())
            assert near(a.log_prob(d, k, c, x), d['kind'][i, k] + (N.log_prob(x) * use[k]).sum(1), 1e-3)
            y = torch.where(use[k], x, x + 3)
            assert torch.equal(a.log_prob(d, k, c, x), a.log_prob(d, k, c, y))
            e = {q: v.clone() for q, v in d.items()}
            e['mean'] = torch.where(use[None, :, None], e['mean'], e['mean'] + 1)
            e['log_std'] = torch.where(use[None, :, None], e['log_std'], e['log_std'] - 1)
            assert float(a.kl(d, e)[0].abs().max()) < 1e-6 and near(a.head.entropies(d)[1], a.head.entropies(e)[1], 1e-4)
        a.zero_grad()
        a.log_prob(a.dist(o), k, c, x).sum().backward()
        dead = ~use.any(0)
        assert float(a.head.mean.weight.grad[dead].abs().max()) == 0. and float(a.head.log_std.grad[0, dead].abs().max()) == 0. and float(a.head.mean.weight.grad[T.N_ALPHA].abs().max() > 0) == float(n == 'V1')


def test_update_learns_alpha():
    """Made-up reward, no physics: PPO moves alpha and pitch to where they are paid."""
    o = T.observe(starts())
    a, g = PO.actor(V1, o.shape[1]), torch.Generator(device=DEV).manual_seed(0)
    opt = torch.optim.Adam(a.parameters(), 1e-3)
    want = lambda x: -((x[:, [T.N_PITCH, T.N_ALPHA]] - torch.tensor([.3, -.4], device=DEV)) ** 2).sum(1)
    with torch.no_grad():
        k, c, x = a.draw(o, g)
        before = float(want(a.most_likely(o)[2]).mean())
    for _ in range(3):
        u = A.update(a, opt, o, k, c, x, A.advantage(want(x).view(-1, 8)).reshape(-1), gen=g, **{h: v for h, v in K.PPO.items() if h != 'lr'})
        with torch.no_grad():
            k, c, x = a.draw(o, g)
    assert u['log_prob_error_before'] < 1e-4 and float(want(a.most_likely(o)[2]).mean()) > before + .03


def test_v1_and_v2():
    """The same but for the cost of the field; it never touches a grasp, a plan that was not run or a motion the field cannot judge, and is at most 0.05."""
    assert F.VARIANTS['V1']['form'] == F.VARIANTS['V2']['form'] and F.VARIANTS['V1']['field'] == 0.
    s = starts()
    k, x = draws(len(s['top']), 9)
    p = T.plans(s, k, x, V1)
    n, g = len(k), torch.Generator(device=DEV).manual_seed(2)
    u = lambda: torch.rand(n, device=DEV, generator=g)
    j = dict(held_after=u() < .6, slowest=u(), turn=100 * u(), jerk=50 * u(), jerk_yaw=30 * u(), jerk_pitch=30 * u(), why=(u() < .1).long(), contact=3 * u())
    geo, f = G.costs(p, s), Q.Field()
    said = f(p, s)[:2]
    r1, a = reward(j, p, geo)
    r2, b = reward(j, p, geo, .05, said)
    assert torch.equal(r1, R0.reward(j, p, geo)[0]) and all(torch.equal(a[q], b[q]) for q in a) and near(r2 - r1, b['field'], 1e-6)
    c = b['field']
    assert float(c.max()) <= 0 and float(c.min()) >= -.05 - 1e-6 and float(c[j['held_after'] | ~p['fine'] | ~said[1]].abs().max()) == 0. and int((c < 0).sum()) > 50
    # the same motion grasped is always worth more than failed, whatever the field says
    y = reward(j | dict(held_after=j['held_after'] | True), p, geo, .05, said)[0] - reward(j | dict(held_after=j['held_after'] & False), p, geo, .05, said)[0]
    assert float(y[p['fine']].min()) >= K.W['grasp'] - 1e-5
    assert float(Q.cost(torch.tensor([.9, .95, 0.])).sub(torch.tensor([0., 0., 1.])).abs().max()) < 1e-6
    print('share of the motions that the field judges', round(float(said[1][p['fine']].float().mean()), 3))


def test_saved_models():
    """A model knows its form; g1, g2, g3 are read as before, and reading them does not change the variants."""
    o = T.observe(starts())
    a = PO.actor(V1, o.shape[1])
    z = PO.save(a, torch.optim.Adam(a.parameters()), torch.Generator(device=DEV), 0, 'V1')
    b, f = PO.load(z | dict(form=json.loads(json.dumps(z['form']))))
    assert f == V1 and torch.equal(a.most_likely(o)[2], b.most_likely(o)[2])
    was = K.form()
    for run in ('g1', 'g2', 'g3'):
        z = torch.load(K.CACHE / f'{run}_u25.pt', map_location=DEV, weights_only=False)
        q = K.restore(z, run)
        assert q['PITCH'] == (run == 'g3')
        A.Actor(z['F'], pitch=bool(q['PITCH']), head='gaussian').to(DEV).load_state_dict(z['net'])
    K.__dict__.update(was)
    F.setup()


def test_bridged_hold():
    from ..train import bridged
    h = torch.tensor([[0, 0, 1, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0]], device=DEV).bool()
    assert torch.equal(bridged(h, 0), h) and bridged(h, 3).int().tolist() == [[0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 0, 0]]


class Fake:
    """Made-up physics: every answer comes from the plan of the lane itself, so a mix-up of lanes would show."""
    kept, seconds, series, stop = None, dict(physics=0., judgement=0.), None, None

    def __init__(self, s, *a):
        self.N, self.d = len(s['top']), s['d']

    def run(self, s, R, ticks, field=None, tg=None):
        assert torch.equal(s['d'], self.d), 'sizes of the lanes have changed'
        z, n = torch.zeros(self.N, device=DEV), torch.arange(self.N, device=DEV)
        end = R[0][n, ticks - 1]
        good = torch.sin(7 * end[:, 0] + 3 * end[:, 3]) > -.2
        return dict(held_after=good, held_after_also=good, held_once=good, success=good, slowest=.2 + .3 * torch.sin(end[:, 1]).abs(), turn=z, jerk=R[1][n, ticks - 1].square().sum(1) * 20, jerk_yaw=z + 5, jerk_pitch=z, why=torch.where(good, 0, 3), contact=z, v_hold=end[:, 0], beam=z.long() + 100, hold=z.long() + 110, both=z.long() + 106)


class Loop:
    """The learning loop with Fake, two rounds a part, everything in a folder of its own."""

    def __enter__(self):
        import shutil
        from pathlib import Path
        from .. import evaluate as EV
        from .. import train as TR
        self.TR, self.EV, self.d = TR, EV, Path(F.CACHE) / 'test_loop'
        self.old = (TR.World, TR.S.leave, F.CACHE, F.RESULTS, EV.OUT, TR.reward)
        shutil.rmtree(self.d, ignore_errors=True), self.d.mkdir(parents=True)
        TR.World, TR.S.leave, F.CACHE, F.RESULTS, EV.OUT = Fake, lambda: None, self.d, self.d, self.d
        return self

    def __exit__(self, *_):
        import shutil
        self.TR.World, self.TR.S.leave, F.CACHE, F.RESULTS, self.EV.OUT, self.TR.reward = self.old
        shutil.rmtree(self.d, ignore_errors=True)

    def net(self, run, v):
        return torch.load(self.d / f'{run}_{v}_state.pt', weights_only=False, map_location='cpu')

    @staticmethod
    def same(a, b):
        eq = lambda x, y: torch.equal(x, y) if torch.is_tensor(x) else all(eq(x[k], y[k]) for k in x) if isinstance(x, dict) else all(eq(p, q) for p, q in zip(x, y)) if isinstance(x, (list, tuple)) else x == y
        return all(eq(a[k], b[k]) for k in ('net', 'opt', 'gen', 'update'))


def test_together_as_alone():
    """V0 and V1 in one simulator end with the weights, optimiser and random state of V0 alone and V1 alone, bit by bit: no lane, group, gradient or random number is shared. Every stored result belongs to the motion beside it."""
    with Loop() as l:
        l.TR.learn('both', ('V0', 'V1'), 3), l.TR.learn('oneV0', ('V0',), 3), l.TR.learn('oneV1', ('V1',), 3)
        for v in ('V0', 'V1'):
            assert l.same(l.net('both', v), l.net(f'one{v}', v)), v
        assert not torch.equal(l.net('both', 'V0')['net']['head.mean.weight'], l.net('both', 'V1')['net']['head.mean.weight'])
        for u in range(3):
            Z = torch.load(l.d / f'both_rounds/{u}.pt', weights_only=False)['rounds']
            s = starts(0, u)
            assert set(Z) == {'V0', 'V1'} and torch.equal(Z['V0']['side'], Z['V1']['side']) and Z['V0']['starts'] == ('main_starts_0.pt', u)
            for v, z in Z.items():
                p = T.plans(s, z['kind'].to(DEV), z['action'].to(DEV), F.load_form(z))
                assert torch.equal(p['ticks'].cpu(), z['ticks']) and near(p['R'][0][torch.arange(4096), p['ticks'] - 1, 0].cpu(), z['judged']['v_hold']), 'results of another motion'
                j = {q: x.to(DEV) for q, x in z['judged'].items()}
                r, _ = reward(j, p, G.costs(p, s))
                assert near(r.cpu(), z['r'], 1e-5) and 'field' not in z['part']
                a = A.advantage(z['r'].view(-1, 8))
                assert near(a[5, 2], z['r'][42] - (z['r'][40:48].sum() - z['r'][42]) / 7) and all(torch.equal(q[40:48], q[40:41].expand_as(q[40:48])) for q in (s['p0'], s['obj'], s['d'], s['region']))
        L = [json.loads(x) for x in open(l.d / 'both_V1/log.jsonl')]
        assert [x['update'] for x in L] == [0, 1, 2]
        assert abs(L[0]['distribution']['judgements']['strict'] - L[0]['all']['strict_grasp']) < 1e-3
        for v in ('V0', 'V1'):
            z = l.net('both', v)
            torch.save(z, l.d / f'both_{v}_u3.pt')
        l.TR.finished('both', ('V0', 'V1'), 3)
        torch.save(z | dict(update=2), l.d / 'both_V1_state.pt')             # one variant behind: not finished
        try:
            l.TR.finished('both', ('V0', 'V1'), 3)
        except AssertionError:
            pass
        else:
            raise AssertionError('called finished with a variant behind')


def test_stop_and_go_on():
    """Stopped in the middle of the updates (V0 done, V1 not), in the middle of a round, and between rounds: the end is the same as without a stop, nothing is run or logged twice."""
    with Loop() as l:
        l.TR.learn('a', ('V0', 'V1'), 3)

        class Stop(Exception):
            pass
        real, count = l.TR.Learner.learn, []

        def breaks(self, *a):
            count.append(self.variant)
            if len(count) == 4:                                              # second round, V1
                raise Stop
            return real(self, *a)
        l.TR.Learner.learn = breaks
        try:
            l.TR.learn('b', ('V0', 'V1'), 3)
        except Stop:
            pass
        finally:
            l.TR.Learner.learn = real
        assert (l.net('b', 'V0')['update'], l.net('b', 'V1')['update']) == (2, 1)
        run, ran = Fake.run, []
        Fake.run = lambda self, *a, **k: (ran.append(1), run(self, *a, **k))[1]
        store = l.TR.store
        l.TR.store = lambda x, f: (_ for _ in ()).throw(Stop()) if f.name == '2.pt' else store(x, f)      # and once more while the third round is written
        try:
            l.TR.learn('b', ('V0', 'V1'), 3)
        except Stop:
            pass
        finally:
            l.TR.store = store
        assert len(ran) == 1 and l.net('b', 'V1')['update'] == 2, 'the round of the unfinished update was run again'
        l.TR.learn('b', ('V0', 'V1'), 3)
        Fake.run = run
        for v in ('V0', 'V1'):
            assert l.same(l.net('a', v), l.net('b', v)), v
            assert [json.loads(x) for x in open(l.d / f'a_{v}/log.jsonl')] == [json.loads(x) for x in open(l.d / f'b_{v}/log.jsonl')]
        n = len(ran)
        l.TR.learn('b', ('V0', 'V1'), 3)
        assert len(ran) == n, 'finished: nothing is run'
        was = F.SPACING
        F.SPACING = 2.
        try:
            l.TR.learn('b', ('V0', 'V1'), 4)
        except AssertionError as e:
            assert 'other settings' in str(e)
        else:
            raise AssertionError('went on with other settings')
        finally:
            F.SPACING = was
        import shutil
        shutil.copy(l.d / 'b_V1_u0.pt', l.d / 'b_V1_u25.pt')
        l.EV.cands('b_V1', 25)
        c, old = torch.load(l.d / 'cand_G_b_V1_25.pt', weights_only=False), torch.load(K.OLD_CACHE / 'cand_G_g2_25.pt', weights_only=False)
        assert set(old) <= set(c) and all(c['motion'][q].shape[::2] == old['motion'][q].shape[::2] for q in old['motion']) and set(old['scene']) == set(c['scene'])


def test_judgement():
    """What bridges a break of the force does not bridge a drop, nor a grasp that comes back."""
    from ..train import held
    n = 40
    ok, on = torch.ones(3, n, dtype=torch.bool, device=DEV), torch.ones(3, n, dtype=torch.bool, device=DEV)
    on[0, 20:22] = False                                                     # force away for 20 ms, object where it was
    ok[1, 20:], on[1, 20:] = False, False                                    # dropped
    ok[2, 20:22], on[2, 20:22] = False, False                                # out of the hand and back within 20 ms
    h = dict(ok=ok, last=on, mean=on[..., None].float().expand(-1, -1, 2), pressed=on.float())
    for p in ('last', 'mean', 0, .5):
        a, b = held(h, dict(press=p, gap_ms=0)), held(h, dict(press=p, gap_ms=30))
        assert not a[0].all() and b[0].all() and not b[1, 20:].any() and not b[2, 20:22].any() and torch.equal(a[1:], b[1:])
    assert held(dict(h, pressed=on * .4), dict(press=.5, gap_ms=0)).sum() == 0 and held(dict(h, pressed=on * .4), dict(press=0, gap_ms=0))[0].sum() == n - 2


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_'):
            v(), print('ok', k, flush=True)
