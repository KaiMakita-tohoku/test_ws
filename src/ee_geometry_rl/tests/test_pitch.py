"""python -m ee_geometry_rl.tests.test_pitch     (from src/; GPU, no simulator): the pitch of g3"""
import json
import math

import torch

from .. import config as K
from .. import reward as R
from .. import trajectory as T
from .test_all import starts

import actor5 as A
import motion as M
import pose

DEV, D = K.DEV, math.pi / 180
PITCHES = list(A.PITCHES)


def settings(pitch):
    K.SPLINE, K.LEAVING, K.EXIT, K.PITCH = 'cut', 'free', 'task', pitch


def draws(n, seed, std=.6):
    g = torch.Generator(device=DEV).manual_seed(seed)
    return torch.randint(3, (n,), device=DEV, generator=g), std * torch.randn(n, M.SIZE, device=DEV, generator=g)


def some_still(s):
    s['v0'], s['a0'] = s['v0'].clone(), s['a0'].clone()
    s['v0'][:200], s['a0'][:200] = 0., 0.
    return s


def test_g2_as_before():
    """The stored motions of g2 come out again, with their rewards; its model is read with the pitch switched off."""
    from .. import train as TR
    import train5 as T5
    for u in (0, 24):
        q = torch.load(K.CACHE / f'g2_rounds/{u}.pt', map_location=DEV, weights_only=False)
        settings(1)
        f = K.restore(dict(form=q['form']), 'g2')
        assert f['PITCH'] == 0 and K.PITCH == 0
        s = TR.tiled(T5.ready(torch.load(K.OLD_CACHE / q['starts'][0], weights_only=False)[q['starts'][1]]), K.STARTS)
        P = T.plans(s, q['kind'], q['action'])
        assert torch.equal(P['ticks'], q['ticks']) and torch.equal(P['fine'], q['fine']) and float((P['tg'] - q['tg']).abs().max()) < 1e-5
        assert all(float(x[..., 4].abs().max()) == 0. for x in P['R'])
        r, part = R.reward(q['judged'], P, q['geo'])
        assert float((r - q['r']).abs().max()) < 1e-5 and all(float((part[k] - v).abs().max()) < 1e-5 for k, v in q['part'].items())
    for run in ('g1', 'g2'):
        z = torch.load(K.CACHE / f'{run}_u25.pt', map_location=DEV, weights_only=False)
        assert K.restore(z, run)['PITCH'] == 0
        A.Actor(z['F'], head='gaussian').to(DEV).load_state_dict(z['net'])


def test_only_the_pitch_changes():
    """With pitch: the same numbers give the same place (level), yaw and times; height differs only by what the lower fingers need at the grasp. A grasp pitch of 0 deg gives the heights of g2 as well."""
    s = some_still(starts())
    n = len(s['top'])
    k, x = draws(n, 5)
    x[:, T.G0 + 4] = -1.                                                     # 0 deg at the grasp
    settings(0)
    a = T.plans(s, k, x)
    settings(1)
    b = T.plans(s, k, x)
    assert torch.equal(a['ticks'], b['ticks']) and torch.equal(a['fine'], b['fine'])
    assert all(torch.equal(p[..., :4], q[..., :4]) for p, q in zip(a['R'], b['R']))
    assert float(b['R'][0][..., 4].abs().max()) > 20 * D


def test_numbers_reach_the_motion():
    s = starts()
    n = len(s['top'])
    settings(1)
    use = A.used(True)
    k, x = draws(n, 6, .3)
    for h in range(3):
        k[:] = h
        a = T.plans(s, k, x)
        for i in PITCHES:
            y = x.clone()
            y[:, i] = -.9
            b = T.plans(s, k, y)
            m = a['fine'] & b['fine']
            t = min(a['R'][0].shape[1], b['R'][0].shape[1])
            d = (a['R'][0][m, :t, 4] - b['R'][0][m, :t, 4]).abs().amax(1)
            assert (float((d > 1e-3).float().mean()) > .5) == bool(use[h, i]) and (bool(use[h, i]) or float(d.max()) == 0.), (h, i)
        z = torch.where(use[h], x, torch.randn_like(x))
        assert torch.equal(T.plans(s, k, z)['R'][0], a['R'][0]), 'a number that is not used changes the motion'


def test_curves():
    """C2, limits, stillness around the grasp, all kinds, moving and still."""
    settings(1)
    s = some_still(starts())
    n, still = len(s['top']), s['v0'][:, :2].norm(dim=-1) < K.STILL
    k, x = draws(n, 7, .9)
    k = torch.arange(n, device=DEV) % 3
    lim = M.limits(s['v_max'])
    cuts = []
    for h in range(3):
        for st in (False, True):
            i = ((k == h) & (still == st)).nonzero()[:, 0]
            assert len(i) > 20
            q = T.C.tile(s, i)
            y = T.to_plan(x[i])
            m, g, _, th = T.curve(h, y, q, st)
            t = torch.linspace(0, 1, 6001, device=DEV)[None] * m.t[:, -1:]
            p, v, a, j = th.sample(t)
            for u, (o, lab) in enumerate(((v, 'speed'), (a, 'acceleration'), (j, 'jerk'))):
                assert float((o.abs().amax(1) / lim[i, u, 3]).max()) <= 1., (lab, float((o.abs().amax(1) / lim[i, u, 3]).max()))
            dt = (t[:, 1] - t[:, 0])[:, None]
            assert float(((p[:, 1:] - p[:, :-1]) / dt - (v[:, 1:] + v[:, :-1]) / 2).abs().max()) < .02, 'speed is the slope of the pitch'
            assert float(((v[:, 1:] - v[:, :-1]).abs() - lim[i, 1, 3][:, None] * dt).max()) < 1e-3 and float(((a[:, 1:] - a[:, :-1]).abs() - 1.01 * lim[i, 2, 3][:, None] * dt).max()) < 1e-2, 'a jump of speed or acceleration'
            w = (t >= m.t[:, g:g + 1] - K.PITCH_HOLD[0]) & (t <= m.t[:, g:g + 1] + K.PITCH_HOLD[1])
            r = torch.where(w, (p - th.grasp[:, None]).abs(), 0.).amax(1)
            ok = m.ok
            assert float(r[ok].max()) < 1e-3, 'the pitch moves around the grasp'
            assert float(th.grasp.min()) >= K.PITCH_GRASP[0] * D - 1e-5 and float(th.grasp.max()) <= K.PITCH_GRASP[1] * D + 1e-5 and float(p.abs().max()) <= 30 * D + 1e-5 and float(p[:, 0].abs().max()) == 0.
            # height of the grasp: gripper free of the board, beam below the top of the object
            pg, z = th.grasp, m.P[:, g, 2] - q['top']
            assert float((z - q['low'](pg)).min()) > -1e-4, 'the gripper is too low for its pitch'
            beam = z - q['ir_x'] * torch.sin(pg)
            room = torch.maximum(q['h'] - .012, q['low'](pg) - q['ir_x'] * torch.sin(pg))
            assert float((beam - room).max()) < 1e-4, 'the beam passes above the object'
            five = torch.zeros(len(i), 5, device=DEV)
            five[:, 2], five[:, 3], five[:, 4] = z, m.P[:, g, 3], pg
            import gripper as G
            tip = pose.gripper_points(q['X'], five, torch.full((len(i), 2), G.TRAVEL, device=DEV))[..., 2].amin(1)
            assert float(tip.min()) > .010, float(tip.min())
            u, w_ = pose.ir_segment(five, torch.full((len(i), 2), G.TRAVEL, device=DEV))
            assert float((u[:, 2] - beam).abs().max()) < 1e-3 and float((w_[:, 2] - beam).abs().max()) < 1e-3, 'height of the beam'
            cuts.append(float((th.cut[ok] > D).float().mean()))
    print('share brought nearer for lack of time, kinds x (moving, still)', [round(c, 3) for c in cuts])


def test_policy():
    """log pi, KL, entropy and mask with the pitch numbers in them; without pitch nothing of them is counted."""
    settings(1)
    o = T.observe(starts()).repeat_interleave(8, 0)
    use = A.used(True)
    assert use[2].all() and [int(v) for v in use.sum(1)] == [M.SIZE - 16, M.SIZE - 8, M.SIZE] and int(A.used(False)[:, PITCHES].sum()) == 0
    a, b, g = A.Actor(o.shape[1], pitch=True, head='gaussian').to(DEV), A.Actor(o.shape[1], pitch=False, head='gaussian').to(DEV), torch.Generator(device=DEV).manual_seed(0)
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters())), 'g2 and g3 begin with the same weights'
    with torch.no_grad():
        k, c, x = a.draw(o, g)
        d, i = a.dist(o), torch.arange(len(k), device=DEV)
        mean, std = d['mean'][i, k, 0], d['log_std'][i, k, 0].exp()
        N = torch.distributions.Normal(mean, std)
        assert float((a.log_prob(d, k, c, x) - d['kind'][i, k] - (N.log_prob(x) * use[k]).sum(1)).abs().max()) < 1e-3
        y = x.clone()
        y[:, T.G0 + 4] += .5
        assert float((a.log_prob(d, k, c, y) - a.log_prob(d, k, c, x)).abs().min()) > 0 and torch.equal(b.log_prob(b.dist(o), k, c, y), b.log_prob(b.dist(o), k, c, x))
        assert float((a.head.entropies(d)[1] - (d['kind'].exp() * (torch.distributions.Normal(d['mean'][:, :, 0], d['log_std'][:, :, 0].exp()).entropy() * use[None]).sum(-1)).sum(1)).abs().max()) < 1e-3
        e = {q: v.clone() for q, v in d.items()}
        e['mean'][..., PITCHES] += .1
        kl = a.kl(d, e)[0]
        want = (d['kind'].exp() * (use[None, :, PITCHES] * (.1 / d['log_std'][:, :, 0].exp()[..., PITCHES]) ** 2 / 2).sum(-1)).sum(1)
        assert float((kl - want).abs().max()) < 1e-4 and float(b.kl(d, e)[0].abs().max()) < 1e-5
        q = -((x - .3).square() * use[k])[:, PITCHES].sum(1)
    u = A.update(a, torch.optim.Adam(a.parameters(), 1e-3), o, k, c, x, A.advantage(q.view(-1, 8)).reshape(-1), clip=.2, kl_stop=.1, gen=g)
    with torch.no_grad():
        m2 = a.dist(o)['mean'][i, k, 0]
        f = lambda z: float(((z - .3).square() * use[k])[:, PITCHES].sum())
        assert u['log_prob_error_before'] < 1e-4 and f(m2) < f(mean), 'learns the pitch'


def test_reward():
    """Jerk of the pitch shares the cost of the yaw: never more than before, nothing for a pitch that stands still, whatever it is; failing or not running saves nothing."""
    settings(1)
    n = 6
    z = torch.zeros(n, device=DEV)
    big = torch.tensor([0., 0., 1e9, 0., 12., 7.], device=DEV)
    j = dict(held_after=torch.tensor([1, 1, 1, 0, 1, 1], device=DEV).bool(), slowest=z + .5, turn=z, jerk=z, jerk_yaw=torch.tensor([0., 1e9, 1e9, 0., 0., 5.], device=DEV), jerk_pitch=big, why=torch.tensor([0, 0, 0, 4, 0, 0], device=DEV), contact=z)
    geo = {q: z for q in ('rear', 'deep', 'back_approach', 'back_grasp')}
    plan = dict(ticks=torch.full((n,), 500, device=DEV), fine=torch.ones(n, dtype=torch.bool, device=DEV))
    r, part = R.reward(j, plan, geo)
    assert float(part['yaw'].min()) >= -K.W['yaw'] - 1e-6 and abs(float(part['yaw'][1] - part['yaw'][2])) < 1e-6 and float(part['yaw'][0]) == 0.
    r2, p2 = R.reward(j | dict(jerk_yaw=torch.full((n,), 12., device=DEV), jerk_pitch=z), plan, geo)
    assert abs(float(p2['yaw'][5] - part['yaw'][5])) < 1e-6 and abs(float(p2['yaw'][4] - part['yaw'][4])) < 1e-6
    assert float(r[3]) < float(r[2]) and K.WORST == -(sum(K.W[k] for k in ('rear', 'deep', 'back', 'jerk', 'yaw', 'table', 'pushed')) + K.W['time'] * K.LONGEST)
    assert abs(float(R.reward(j, plan | dict(fine=~plan['fine']), geo)[0][3]) - K.WORST) < 1e-6
    early = R.reward(j | dict(jerk_pitch=z + 50., held_after=z.bool()), plan, geo)[1]['yaw']
    assert float(early.max()) < 0, 'a failure pays for the jerk of the whole plan as well'


def test_saved_form():
    settings(1)
    f = json.loads(json.dumps(K.form()))
    settings(0)
    assert K.restore(dict(form=f), 'x')['PITCH'] == 1 and K.PITCH == 1 and K.PITCH_HOLD == (.25, .55)


if __name__ == '__main__':
    kept = K.form()
    for k, v in list(globals().items()):
        if k.startswith('test_'):
            v(), print('ok', k, flush=True)
    K.__dict__.update(kept)
