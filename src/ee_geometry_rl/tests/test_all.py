"""python -m ee_geometry_rl.tests.test_all        (from src/; GPU, no simulator)"""
import math

import torch

from .. import config as K
from .. import geometry as G
from .. import reward as R
from .. import trajectory as T

import actor5 as A
import motion as M
import train5 as T5

DEV, D = K.DEV, math.pi / 180


def scene(n, yaw=0., obj=(.35, 0.)):
    c, s = math.cos(yaw), math.sin(yaw)
    o = torch.tensor([[c * obj[0] - s * obj[1], s * obj[0] + c * obj[1], .85]], device=DEV).expand(n, 3)
    return dict(centre=torch.zeros(n, 2, device=DEV), tyaw=torch.full((n,), yaw, device=DEV), half=torch.tensor([[.4, .3]], device=DEV).expand(n, 2), top=torch.full((n,), .8, device=DEV), obj=o)


def at(x, y, yaw, v=(0., 0.), n=200, tyaw=0., tg=1.):
    """Stays (as seen by the costs) at one place with one speed."""
    c, s = math.cos(tyaw), math.sin(tyaw)
    p, w = torch.zeros(1, n, 5, device=DEV), torch.zeros(1, n, 5, device=DEV)
    p[..., 0], p[..., 1], p[..., 3] = c * x - s * y, s * x + c * y, yaw + tyaw
    w[..., 0], w[..., 1] = c * v[0] - s * v[1], s * v[0] + c * v[1]
    return dict(R=[p, w], ticks=torch.tensor([n], device=DEV), fine=torch.ones(1, dtype=torch.bool, device=DEV), tg=torch.tensor([tg], device=DEV))


def test_rear():
    f = lambda *a, **k: float(G.costs(at(*a, **k), scene(1, k.get('tyaw', 0.)))['rear'])
    x = .45                                                                  # 5 cm outside of the edge +x: outwards is +x
    assert f(x, 0., math.pi) < 1e-9, 'fingers inwards, rear outside'
    assert f(x, 0., math.pi / 2) < 1e-9 and f(x, 0., -math.pi / 2) < 1e-9, 'parallel to the edge'
    full = f(x, 0., 0.)
    assert abs(full - 2 * (1 - .05 / K.NEAR)) < 1e-3, full                   # 2 s
    last = 0.
    for a in (80, 60, 40, 20, 0):
        v = f(x, 0., a * D)
        assert v > last
        last = v
    assert f(.4 + K.NEAR + .01, 0., 0.) == 0., 'far from the board'
    for a in (.3, 1.2, -2.5, 3.1):
        for p in ((.45, 0., .4), (.2, .28, 1.2), (.5, .4, .7), (.39, .29, .6), (-.1, -.35, -1.)):
            assert abs(f(*p) - f(*p, tyaw=a)) < 1e-4, 'the turned board'
    print('rear: full', round(full, 3))


def test_board_is_smooth():
    s = scene(1)
    t = torch.linspace(-.8, .8, 4001, device=DEV)
    for y in (0., .1, .25, .2999, .3, .301, .5):
        q = torch.stack((t, torch.full_like(t, y)), 1)[None]
        d, n = G.board(q, s)
        assert torch.isfinite(d).all() and torch.isfinite(n).all() and float(n.norm(dim=-1).max()) <= 1 + 1e-5
        assert float((d[:, 1:] - d[:, :-1]).abs().max()) < 5e-4
        for a in (0., .7, 2.):
            c = (n * torch.tensor([math.cos(a), math.sin(a)], device=DEV)).sum(-1).clamp_min(0).square()
            assert float((c[:, 1:] - c[:, :-1]).abs().max()) < .3, (y, a, float((c[:, 1:] - c[:, :-1]).abs().max()))
    d, n = G.board(torch.zeros(1, 1, 2, device=DEV), s)
    assert float(n.norm()) < 1e-3, 'no outside in the middle'


def test_nearest_normal():
    """Over the whole board the gripper that points outwards pays, also in the middle; the smooth normal lets it go there."""
    s, old = scene(1), K.NORMAL
    u, v = torch.meshgrid(torch.linspace(-.39, .39, 79, device=DEV), torch.linspace(-.29, .29, 59, device=DEV), indexing='ij')
    q = torch.stack((u.flatten(), v.flatten()), 1)[None]
    free = {}
    for K.NORMAL in ('smooth', 'nearest'):
        d, n = G.board(q, s)
        assert torch.isfinite(n).all() and bool((d < 0).all())
        a = torch.linspace(0, 2 * math.pi, 73, device=DEV)[:-1]
        worst = (n[0] @ torch.stack((torch.cos(a), torch.sin(a)))).clamp_min(0).square().amax(1)      # cost of the worst heading at each place
        free[K.NORMAL] = float((worst < .5).float().mean())
    print('share of the board where even the worst heading pays less than half', free)
    assert free['nearest'] == 0.
    K.NORMAL = 'nearest'
    d, n = G.board(torch.tensor([[[0., 0.], [.1, 0.], [.45, .35], [.4, .1], [.2, .29], [.35, .25]]], device=DEV), s)
    assert float((n[0].norm(dim=-1) - 1).abs().max()) < 1e-5
    assert n[0, 0].tolist() == [0., 1.] and n[0, 1].tolist() == [1., 0.] and n[0, 4].tolist() == [0., 1.] and n[0, 3].tolist() == [1., 0.] and n[0, 5].tolist() == [1., 0.] and abs(float(n[0, 2, 0] - n[0, 2, 1])) < 1e-5      # (.1, 0) and (.35, .25): equal distances, x first
    K.NORMAL = old
    test_rear()


def test_deep_and_back():
    s = scene(1)                                                             # object 5 cm inside
    f = lambda *a, **k: G.costs(at(*a, **k), s)
    assert float(f(.36, 0., math.pi)['deep']) == 0. and float(f(.31, 0., math.pi)['deep']) == 0.
    assert abs(float(f(.2, 0., math.pi)['deep']) - 2 * ((.2 - .05 - K.SPARE) / .1) ** 2) < 1e-3
    g = f(1.5, 0., 0., (-.3, .4))
    assert abs(float(g['back']) - .6) < 1e-4 and abs(float(g['back_approach']) + float(g['back_grasp']) + float(g['back_leaving']) - .6) < 1e-4 and abs(float(g['back_peak']) - .3) < 1e-5
    assert float(f(1.5, 0., 0., (.3, .4))['back']) == 0. and float(f(1.5, 0., 0., (0., .4))['back']) < 1e-6 and float(f(1.5, 0., 0.)['back']) == 0.
    p = at(1.5, 0., 0., (-.3, 0.), n=300)
    p['ticks'] = torch.tensor([100], device=DEV)
    assert abs(float(G.costs(p, s)['back']) - .3) < 1e-4, 'nothing behind the end counts'


def starts(rows=512):
    s = T5.ready(torch.load(K.OLD_CACHE / 'main_starts_0.pt', weights_only=False)[0])
    return s


def test_curves():
    s, kept = starts(), (K.LEAVING, K.EXIT, K.SPLINE)
    n, g = len(s['top']), torch.Generator(device=DEV).manual_seed(0)
    s['v0'], s['a0'], s['p0'] = s['v0'].clone(), s['a0'].clone(), s['p0'].clone()
    s['v0'][:40], s['a0'][:40] = 0., 0.                                      # some stand still
    for leaving, ex, spline in (('relative', 'task', 'one'), ('free', 'task', 'one'), ('relative', 'free', 'one'), ('free', 'task', 'cut'), ('free', 'free', 'cut')):
        K.LEAVING, K.EXIT, K.SPLINE = leaving, ex, spline
        k, x = torch.randint(3, (n,), device=DEV, generator=g), .7 * torch.randn(n, M.SIZE, device=DEV, generator=g)
        for h in range(3):
            for st in (False, True):
                i = ((k == h) & ((s['v0'][:, :2].norm(dim=-1) < K.STILL) == st)).nonzero()[:, 0]
                q = T.C.tile(s, i)
                m, a, e, _ = T.curve(h, T.to_plan(x[i]), q, st)
                assert a == h + 1 + st and m.P.shape[1] == h + 4 + st
                p, v, c, j = m.sample(torch.zeros(len(i), 1, device=DEV))
                for got, want in ((p, q['p0']), (v, q['v0']), (c, q['a0'])):
                    assert float((got[:, 0, :4] - want).abs().max()) < 2e-3, 'state at the start'
                for z in range(1, m.P.shape[1] - 1):                         # C2 at every knot
                    b, f = m.sample(m.t[:, z:z + 1] - 1e-5), m.sample(m.t[:, z:z + 1] + 1e-5)
                    ok = m.ok
                    assert max(float((b[o] - f[o])[ok].abs().max()) for o in range(3)) < 1e-2, 'C2'
                pg = m.P[:, a]
                assert float(m.V[:, a, :2].norm(dim=1).min()) > .15, 'it does not stop at the grasp'
                if spline == 'cut':
                    assert float(m.A[:, a].abs().max()) == 0.
                assert float((pg[:, :2] - q['obj'][:, :2]).norm(dim=1).max()) < .05, 'the knot of the grasp is at the object'
                way = m.V[:, a, :2] / m.V[:, a, :2].norm(dim=1, keepdim=True)
                assert float((way * T.unit(pg[:, 3])).sum(1).min()) > .9999, 'at the grasp travel = yaw'
                for z in range(1 + st, m.P.shape[1]):
                    if z < a or leaving == 'relative':
                        assert float((m.V[:, z, :2] * T.unit(m.P[:, z, 3])).sum(1).min()) > -1e-4, 'backwards at a via state'
                if m.ok.any():
                    t = torch.linspace(0, 1, 1500, device=DEV)[None] * m.t[:, -1:]
                    p, v, c, j = m.sample(t)
                    for o, u in enumerate((v, c, j)):
                        r = (M.groups(u) / m.L[:, o][:, None].clamp_min(1e-9)).amax((1, 2))
                        assert float(r[m.ok].max()) < 1.05, (o, float(r[m.ok].max()))
        P = T.plans(s, k, x)
        f, r = P['fine'], torch.arange(n, device=DEV)
        i = (P['tg'] * 100).round().long().clamp(1, P['R'][0].shape[1]) - 1
        assert float((P['R'][0][r, i, :2] - P['grasp'][:, :2]).norm(dim=1)[f].max()) < .02, 'time of the grasp'
        far = (P['R'][0][..., :2] - s['obj'][:, None, :2]).norm(dim=-1)
        c = G.costs(P, s)
        assert all(torch.isfinite(v).all() for v in c.values())
        print(leaving, ex, spline, 'kept within the limits', round(float(f.float().mean()), 3), 'seconds', round(float(P['ticks'][f].float().mean()) / 100, 2), 'back m', round(float(c['back'][f].median()), 3))
        if ex == 'free':
            d, _ = G.board(P['exit'][:, None], s)
            assert float(d[:, 0].min()) > K.OUT - 1e-3
            assert (T.observe(s)[:, 13:16] == 0).all()
    K.LEAVING, K.EXIT, K.SPLINE = kept


def test_cut():
    """With the curve cut at the grasp only the leaving moves when only its numbers change, for moving and for still starts, with 0, 1, 2 via states."""
    s, kept, g = starts(), K.SPLINE, torch.Generator(device=DEV).manual_seed(3)
    s['v0'], s['a0'] = s['v0'].clone(), s['a0'].clone()
    s['v0'][:200], s['a0'][:200] = 0., 0.
    n, still = len(s['top']), s['v0'][:, :2].norm(dim=-1) < K.STILL
    leave = [*range(2 * M.VIA, T.G0), *range(T.E0, M.SIZE)]
    x = .6 * torch.randn(n, M.SIZE, device=DEV, generator=g)
    y = x.clone()
    y[:, leave] = (.6 * torch.randn(n, M.SIZE, device=DEV, generator=g))[:, leave]
    for K.SPLINE in ('one', 'cut'):
        for h in range(3):
            k = torch.full((n,), h, device=DEV)
            P, Q = T.plans(s, k, x), T.plans(s, k, y)
            for name, m in (('moving', ~still), ('still', still)):
                f = P['fine'] & Q['fine'] & m
                T_ = min(P['R'][0].shape[1], Q['R'][0].shape[1])
                on = torch.arange(1, T_ + 1, device=DEV)[None] * K.DT <= P['tg'][:, None] + 1e-6
                d = [float((((a[:, :T_] - b[:, :T_]) * on[..., None])[f]).abs().max()) for a, b in zip(P['R'][:3], Q['R'][:3])]
                assert float((P['tg'] - Q['tg'])[f].abs().max()) < 1e-5 or K.SPLINE == 'one'
                assert int(f.sum()) > 30
                if K.SPLINE == 'cut':
                    assert max(d) < 1e-4, (h, name, d)
                print(K.SPLINE, h, 'via', name, int(f.sum()), 'largest change before the grasp: place, speed, acceleration', [round(v, 6) for v in d])
    K.SPLINE = kept


def test_numbers():
    """Which numbers wrap, which do nothing."""
    x = torch.full((1, M.SIZE), 1.3, device=DEV)
    y, full = T.to_plan(x)[0], [*T.ANGLES, *([T.E0 + 2] if K.LEAVING == 'free' else [])]
    assert all(abs(float(y[i]) + .7) < 1e-6 for i in full) and all(float(y[i]) == 1. for i in range(M.SIZE) if i not in full)
    s, use = starts(), A.used(False)
    n, g = len(s['top']), torch.Generator(device=DEV).manual_seed(1)
    x = .5 * torch.randn(n, M.SIZE, device=DEV, generator=g)
    for h in range(3):
        k = torch.full((n,), h, device=DEV)
        z = torch.where(use[h], x, torch.randn_like(x))
        a, b = T.plans(s, k, x), T.plans(s, k, z)
        assert torch.equal(a['fine'], b['fine']) and torch.equal(a['R'][0], b['R'][0]), 'a number that is not used changes the motion'


def test_policy():
    s = starts()
    o = T.observe(s).repeat_interleave(8, 0)
    a, g = A.Actor(o.shape[1], head='gaussian').to(DEV), torch.Generator(device=DEV).manual_seed(0)
    with torch.no_grad():
        k, c, x = a.draw(o, g)
        d = a.dist(o)
        i = torch.arange(len(k), device=DEV)
        n = torch.distributions.Normal(d['mean'][i, k, 0], d['log_std'][i, k, 0].exp()).log_prob(x)
        want = d['kind'][i, k] + (n * a.use[k]).sum(1)
        assert float((a.log_prob(d, k, c, x) - want).abs().max()) < 1e-3 and int(c.max()) == 0 and a.head.parts == 1
        y = torch.where(a.use[k], x, torch.randn_like(x))
        assert float((a.log_prob(d, k, c, y) - a.log_prob(d, k, c, x)).abs().max()) == 0.
        q = -((x - .3).square() * a.use[k]).sum(1) / a.use[k].sum(1)
    opt = torch.optim.Adam(a.parameters(), K.PPO['lr'])
    u = A.update(a, opt, o, k, c, x, A.advantage(q.view(-1, 8)).reshape(-1), clip=.2, kl_stop=.1, gen=g)
    assert u['log_prob_error_before'] < 1e-4 and u['kl'] < .2 and u['steps'] > 0
    with torch.no_grad():
        x2 = a.dist(o)['mean'][i, k, 0]
        assert float(((x2 - .3).square() * a.use[k]).sum()) < float(((d['mean'][i, k, 0] - .3).square() * a.use[k]).sum()), 'learns'
    print('update', {h: round(v, 4) for h, v in u.items()})


def test_reward():
    """A success is worth more than any failure, whatever it costs; standing still is not possible, missing is not a way out."""
    n = 4
    big = torch.full((n,), 1e6, device=DEV)
    z = torch.zeros(n, device=DEV)
    j = dict(held_after=torch.tensor([1, 0, 0, 1], device=DEV).bool(), slowest=torch.tensor([0., 0, 0, .6], device=DEV), turn=z, jerk=torch.tensor([1e6, 0, 1e6, 0], device=DEV), jerk_yaw=torch.tensor([1e6, 0, 1e6, 0], device=DEV), why=torch.tensor([0, 3, 2, 0], device=DEV), contact=torch.tensor([0., 0, 9, 0], device=DEV))
    geo = {q: torch.tensor([1e6, 0, 1e6, 0], device=DEV) for q in ('rear', 'deep', 'back_approach', 'back_grasp')}
    far = geo | dict(back_leaving=torch.full((n,), 1e6, device=DEV), back=torch.full((n,), 1e6, device=DEV))
    plan = dict(ticks=torch.tensor([1600, 1, 1600, 700], device=DEV), fine=torch.ones(n, dtype=torch.bool, device=DEV))
    r, part = R.reward(j, plan, geo)
    assert torch.equal(r, R.reward(j, plan, far)[0]), 'going backwards in the leaving is no part of the reward'
    assert abs(K.WORST + sum(K.W[k] for k in ('rear', 'deep', 'back', 'jerk', 'yaw', 'table', 'pushed')) + K.W['time'] * K.LONGEST) < 1e-9
    assert float(r[0]) > float(r[1]) + .05, 'worst success against best failure'
    assert abs(float(r[2]) - K.WORST) < 1e-3, (float(r[2]), K.WORST)
    assert abs(float(R.reward(j, plan | dict(fine=~plan['fine']), geo)[0][0]) - K.WORST) < 1e-6
    print('worst success', round(float(r[0]), 3), 'best failure', round(float(r[1]), 3), 'worst', round(float(r[2]), 3), 'best', round(float(r[3]), 3))


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_'):
            v(), print('ok', k, flush=True)
