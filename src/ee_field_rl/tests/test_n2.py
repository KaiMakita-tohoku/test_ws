"""python -m ee_field_rl.tests.test_n2        V6, V7: plans, mask, learning with made-up physics, V4 and the older models unchanged; no simulator"""
import json

import torch

from ee_geometry_rl import config as K
from ee_geometry_rl import train as TR
from ee_field_rl import config as F
from ee_field_rl import passage as A
from ee_field_rl import policy as PO
from ee_field_rl import trajectory as T
from ee_field_rl.tests import test_all as TA
from ee_field_rl.tests import test_next as TN

import motion as M
import train5 as T5

DEV, FORM = F.DEV, {v: F.VARIANTS[v]['form'] for v in ('V4', 'V6', 'V7')}


def some(n=4096, seed=3, std=.7):
    """Starts of the training, actions as wide as at the beginning of a training."""
    s = TR.tiled(T5.ready(torch.load(K.OLD_CACHE / 'main_starts_0.pt', weights_only=False)[2]), K.STARTS)
    g = torch.Generator(DEV).manual_seed(seed)
    return s, torch.randint(0, 3, (n,), generator=g, device=DEV), std * torch.randn(n, 37, generator=g, device=DEV)


def test_old_models_unchanged():
    """The stored motions of V0, V1, V3, V4 come out of their stored numbers to the last bit, and the old models can be loaded."""
    for v, (r, u) in dict(V0=('f1', 25), V1=('f1', 25), V3=('n1', 25), V4=('n1', 25)).items():
        a, f = PO.load(torch.load(F.CACHE / f'{r}_{v}_u{u}.pt', map_location=DEV, weights_only=False))
        for e in ('E0', 'E1'):
            s, c, _ = A.load(r, u, v, e, False)
            P = T.plans(s, c['kind'].to(DEV), c['action'].to(DEV), f)
            assert all(torch.equal(x.cpu(), c['motion'][k]) for x, k in zip(P['R'], ('pref', 'vref', 'aref', 'jref'))) and torch.equal(P['ticks'].cpu(), c['ticks'])


def test_V4_learns_the_same():
    """All 25 updates of V4 in n1 again from its stored rounds: the stored weights, to the last bit."""
    import pathlib
    import tempfile
    from ee_field_rl import train as TT
    was = F.CACHE, F.RESULTS
    with tempfile.TemporaryDirectory() as d:
        F.CACHE = F.RESULTS = pathlib.Path(d)
        try:
            l, pool = TT.Learner('again', 'V4', 52), torch.load(K.OLD_CACHE / 'main_starts_0.pt', weights_only=False)
            for u in range(25):
                z = torch.load(was[0] / f'n1_rounds/{u}.pt', map_location='cpu', weights_only=False)['rounds']['V4']
                l.learn(TT.observe(l.conf, TR.tiled(TT.drawn(l.conf, T5.ready(pool[u]), u), K.STARTS)), z, lambda *_: None)
        finally:
            F.CACHE, F.RESULTS = was
    w = torch.load(F.CACHE / 'n1_V4_u25.pt', map_location=DEV, weights_only=False)['net']
    assert all(torch.equal(v, w[k]) for k, v in l.actor.state_dict().items())


def test_numbers_left_out():
    """What V6 and V7 do not use reaches neither the motion nor log pi, entropy, KL or a gradient; what they use does."""
    s, k, x = some(512 * 8)
    n = {v: T.used(f) for v, f in FORM.items()}
    off = lambda v: (n['V4'][0] & ~n[v][0]).nonzero()[:, 0].tolist()
    assert off('V6') == [2 * T.VIA + 7, T.E0 + 5] and off('V7') == [*(i for i in range(2 * T.VIA, 3 * T.VIA) if i != 2 * T.VIA + 6), T.E0 + 5]      # the pitch of the via state was never used
    assert all(bool(n['V7'][:, T.E0 + i].all()) for i in (0, 1, 2, 4)) and bool((n['V4'] | ~n['V7']).all())
    for v in ('V6', 'V7'):
        u, f = n[v][k], FORM[v]
        y = torch.where(u, x, 5 * torch.randn_like(x))
        P, Q = T.plans(s, k, x, f), T.plans(s, k, y, f)
        assert torch.equal(P['ticks'], Q['ticks']) and all(torch.equal(a, b) for a, b in zip(P['R'], Q['R']))
        a = PO.actor(f, 52)
        o = torch.randn(len(k), 52, generator=torch.Generator(DEV).manual_seed(1), device=DEV)
        d, c = a.dist(o), torch.zeros_like(k)
        assert torch.equal(a.log_prob(d, k, c, x), a.log_prob(d, k, c, y))
        b = {q: w.clone() for q, w in d.items()}
        dead = ~n[v].any(0)
        b['mean'][..., dead] += 3.
        b['log_std'][..., dead] += .4
        assert float(a.kl(d, b)[0].abs().max()) == 0 and torch.equal(a.entropy(d), a.entropy(b))
        (a.log_prob(d, k, c, x).mean() + a.entropy(d).mean()).backward()
        g = a.head.mean.weight.grad.abs().sum(1)
        assert (g[dead] == 0).all() and (g[~dead] > 0).all() and (a.head.log_std.grad.reshape(-1, 37)[:, dead] == 0).all()
        m = d['mean'][torch.arange(len(k)), k, 0]                            # log pi is that of the numbers in use alone
        sd = d['log_std'][torch.arange(len(k)), k, 0].exp()
        want = d['kind'].gather(1, k[:, None])[:, 0] + (torch.distributions.Normal(m, sd).log_prob(x) * u).sum(1)
        assert torch.allclose(a.log_prob(d, k, c, x), want, atol=1e-4)
    w = [PO.actor(f, 52).state_dict() for f in FORM.values()]
    assert all(torch.equal(w[0][q], w[i][q]) for i in (1, 2) for q in w[0] if q != 'head.use')


def test_plans():
    """Continuous place, speed, acceleration; limits; nothing changes until the planned grasp; the pitch stands still in its window; the exit is reached at the speed, direction, yaw and height asked for."""
    s, k, x = some()
    L, P = M.limits(s['v_max']), {v: T.plans(s, k, x, f) for v, f in FORM.items()}
    y = T.T.to_plan(x)
    for v, p in P.items():
        R, f, tg = p['R'], p['fine'], p['tg']
        assert float(f.float().mean()) > .6, v
        t = torch.arange(1, R[0].shape[1] + 1, device=DEV)[None] * K.DT
        on = (t <= p['ticks'][:, None] * K.DT) & f[:, None]
        for i in (1, 2, 3):
            r = (M.groups(R[i]) * on[..., None]).amax(1) / L[:, i - 1]
            assert float(r.max()) < 1.05, (v, i, r.amax(0))
        both = on[:, 1:]
        for i, most in ((0, (2e-3, 2e-3)), (1, (.06, .1)), (2, (1.1, 2.5))):   # x(t + dt) - x(t) against the mean of its rate: no jump anywhere (the jerk may jump: the last line allows one step of it)
            d = (R[i][:, 1:] - R[i][:, :-1]) - (R[i + 1][:, 1:] + R[i + 1][:, :-1]) / 2 * K.DT
            g = (M.groups(d) * both[..., None]).amax((0, 1))
            assert float(g[:2].max()) < most[0] * (1 if i == 0 else K.DT * 20) and float(g[2:].max()) < most[1] * (1 if i == 0 else K.DT * 50), (v, i, g)
        # the same approach
        if v != 'V4':
            q = P['V4']
            n = min(R[0].shape[1], q['R'][0].shape[1])
            w = (t[:, :n] <= tg[:, None]) & f[:, None] & q['fine'][:, None]
            assert torch.allclose(tg[f & q['fine']], q['tg'][f & q['fine']], atol=1e-5)
            assert max(float(((a[:, :n] - b[:, :n]).abs().amax(-1) * w).max()) for a, b in zip(R[:3], q['R'][:3])) < 2e-3, v
        # pitch
        at = ((tg * 100).round().long() - 1).clamp(0, R[0].shape[1] - 1)
        vg = R[1][torch.arange(len(k)), at, :2].norm(dim=-1)
        a, b = T.windows(vg)
        still = (t > tg[:, None] - a[:, None] + .011) & (t < tg[:, None] + b[:, None] - .011) & on
        assert float((((R[0][..., 4] - p['grasp'][:, None, 4]).abs()) * still).max()) < 1e-3 and float((R[1][..., 4].abs() * still).max()) < 2e-2, v
        # exit
        near = ((R[0][..., :2] - s['region'][:, None]).norm(dim=-1) <= .131) & (t > tg[:, None]) & on
        assert bool(near.any(1)[f].all()), v
    # knots of V7: three numbers fewer places, the exit as asked
    for kd in range(3):
        i = (k == kd).nonzero()[:, 0]
        q = {a: (b[i] if torch.is_tensor(b) and b.dim() and len(b) == len(k) else T.C.tile(s, i)[a]) for a, b in s.items()}
        pad = lambda z: torch.nn.functional.pad(z, (0, 1))
        A_ = {v: T.knots(kd, y[i], pad(q['p0']), pad(q['v0']), q, T.pitch_asked(y[i], f), f) for v, f in FORM.items()}
        (p4, v4, s4), (p6, v6, s6), (p7, v7, s7) = A_.values()
        assert torch.equal(p4, p6) and torch.equal(v4, v6) and torch.equal(s4[:, :-2], s6[:, :-2]) and (s6[:, -2:] == 1).all()
        assert p7.shape[1] == p4.shape[1] - 1 and torch.equal(p7[:, :-1], p4[:, :-2]) and torch.equal(v7[:, :-1], v4[:, :-2]) and torch.equal(p7[:, -1, :3], p4[:, -1, :3]) and (s7[:, -1] == 1).all()
        assert torch.allclose(v7[:, -1].norm(dim=-1), v4[:, -1].norm(dim=-1), atol=1e-5)
        dev = T.wrap(T.angle(v7[:, -1, :2]) - T.angle(p7[:, -1, :2] - p7[:, -2, :2]))
        assert torch.allclose(dev, T.PI / 2 * y[i, T.E0 + 1], atol=2e-3)
        assert torch.allclose(T.wrap(p7[:, -1, 3] - p7[:, -2, 3] - T.PI * y[i, T.E0 + 2]).abs(), 0 * dev, atol=2e-3)


def test_learning():
    """V6 and V7 together as alone, a stop changes nothing, the same starts and the same first draw as V4; models keep their form; memory is given back and written down."""
    with TA.Loop() as l:
        l.TR.World = TN.Fake
        l.TR.learn('a', ('V6', 'V7'), 2), l.TR.learn('b', ('V7',), 2)
        l.TR.learn('c', ('V6', 'V7'), 1), l.TR.learn('c', ('V6', 'V7'), 2), l.TR.learn('d', ('V4',), 1)
        assert l.same(l.net('a', 'V7'), l.net('b', 'V7')) and all(l.same(l.net('a', v), l.net('c', v)) for v in ('V6', 'V7'))
        z = torch.load(l.d / 'a_rounds/0.pt', weights_only=False)['rounds'] | torch.load(l.d / 'd_rounds/0.pt', weights_only=False)['rounds']
        assert torch.equal(z['V6']['action'], z['V4']['action']) and torch.equal(z['V7']['action'], z['V4']['action']) and z['V6']['starts'] == z['V4']['starts']
        for v in ('V6', 'V7'):
            a, f = PO.load(torch.load(l.d / f'a_{v}_state.pt', map_location=DEV, weights_only=False))
            assert f['LEAVE'] == FORM[v]['LEAVE'] and torch.equal(a.head.use, T.used(FORM[v]))
        m = [json.loads(q)['memory_gb'] for q in open(l.d / 'a_rounds/seconds.jsonl')]
        assert all(q['after_reserved'] < .5 and q['outside'] >= 0 and q['largest_in_use'] > 1 for q in m)


if __name__ == '__main__':
    for k, f in list(globals().items()):
        if k.startswith('test_'):
            f(), print('ok', k, flush=True)
