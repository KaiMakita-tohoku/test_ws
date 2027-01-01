"""python -m ee_field_rl.tests.test_detour"""
import math

import torch

from ee_field_rl import detour as D
from ee_field_rl import outline as O


def box(n=1):
    return dict(centre=torch.zeros(n, 2), tyaw=torch.zeros(n), half=torch.tensor([[.5, .4]]).expand(n, -1).clone())


def test_around():
    s = box(3)
    o = O.rectangle(s)
    a, b, deep = torch.tensor([[-2., 0.], [-2., 0.], [-2., 2.]]), torch.tensor([[.48, 0.], [2., 0.], [2., 2.]]), torch.full((3,), .1)
    w, f, l = D.around(o, a, b, deep)
    c = torch.tensor([.4, .3])                                               # corner of the allowed part
    want = (a[0] - c * torch.tensor([-1., 1.])).norm() + .8 + (b[0] - c).norm()
    assert abs(float(w[0] - want)) < 1e-4 and abs(float(w[2]) - 4) < 1e-5, w
    assert abs(float(w[1] - 2 * (a[1] - c * torch.tensor([-1., 1.])).norm() - .8)) < 1e-4
    assert abs(abs(float(f[0, 1])) - .3) < 1e-5 and abs(float(l[0, 0]) - .4) < 1e-5


def test_hole_of_a_U():
    """A way into the bay of a U goes round the arm, not through it; the straight line from above is free."""
    p = torch.tensor([[-1., -1.], [1., -1.], [1., 1.], [.5, 1.], [.5, -.5], [-.5, -.5], [-.5, 1.], [-1., 1.]])
    o = O.Outline(p[None].expand(2, -1, -1))
    w, _, _ = D.around(o, torch.tensor([[2., 0.], [0., 2.]]), torch.tensor([[0., 0.], [0., 0.]]), torch.full((2,), .05))
    assert float(w[0]) > 2.5 and abs(float(w[1]) - 2) < 1e-5, w


def test_curve():
    z = torch.zeros(4)
    q = torch.tensor([[2., 0.], [0., .6], [-2., 0.], [0., 2.]])
    w = D.curve_to(torch.zeros(4, 2), z, q, .3)
    assert abs(float(w[0]) - 2) < 1e-4 and abs(float(w[1]) - math.pi * .3) < 2e-3
    assert 2 + .3 * math.pi * .9 < float(w[2]) < 2 + 2 * math.pi * .3 and float(w[3]) > 2
    assert torch.allclose(w, D.curve_to(torch.zeros(4, 2), z, q * torch.tensor([1., -1.]), .3))


def test_motion():
    """A straight way past an object at the edge costs nothing, a detour its length; turning the world changes nothing."""
    s = box() | dict(obj=torch.tensor([[0., -.38, 0.]]), p0=torch.tensor([[-2., -.38, 0., 0.]]), region=torch.tensor([[2., -.38]]))
    for turn in (0., 1.1):
        r = lambda p: O.turn(torch.tensor([turn]), p)
        z = dict(s, obj=torch.cat((r(s['obj'][:, :2]), s['obj'][:, 2:]), 1), p0=torch.cat((r(s['p0'][:, :2]), s['p0'][:, 2:]), 1), region=r(s['region']), tyaw=torch.tensor([turn]))
        t = torch.arange(1, 401)[None, :, None] * .01
        x = torch.cat((-2 + t, -.38 + 0 * t), -1)
        v = torch.cat((1 + 0 * t, 0 * t), -1)
        P = dict(R=[r(x[0])[None], r(v[0])[None], torch.zeros(1, 400, 2)], ticks=torch.tensor([400]), tg=torch.tensor([2.]))
        m = D.measure(P, z)
        assert abs(float(m['excess'])) < .02 and bool(m['reached']), m
        bump = .5 * torch.sin(math.pi * (t - 2).clamp(0, 1.8) / 1.8)
        y = x.clone()
        y[..., 1:] -= bump
        w = torch.cat((y[:, 1:] - y[:, :-1], y[:, -1:] - y[:, -2:-1]), 1) / .01
        m = D.measure(P | dict(R=[r(y[0])[None], r(w[0])[None], torch.zeros(1, 400, 2)]), z)
        assert .2 < float(m['excess_out']) < .5 and abs(float(m['excess_in'])) < .02, m


def test_leaving_again():
    """The leaving of stored motions drawn again from its knots is the stored one; the parts of its time add up; every changed form starts from the same grasp without a jump."""
    from ee_field_rl import leaving_study as LS
    from ee_field_rl.passage import DEV, M
    s, c, p, k = LS.leaving_of('n1', 'V4', 25, 'E1')
    lim, some = M.limits(s['v_max']), c['some'].to(DEV)
    q = LS.split(k, lim)
    total = sum(q[a] for a in LS.PARTS)
    assert float((total - k['T']).abs()[some].max()) < 1e-4
    tg = c['t_grasp'].to(DEV)
    for name, (m, pose) in LS.forms(k, lim).items():
        R, ticks, into = LS.whole(c, m, pose, tg, s['region'], None)
        ok, share = LS.checked(s, c, p, R, ticks, into, m.ok)
        assert bool(ok['place_and_speed_without_a_jump'][some].all()), name
        assert float((m.V[:, 0, :2] - k['V'][:, 0, :2]).abs().max()) == 0 and float(m.A[:, 0].abs().max()) == 0, name
        if name.startswith('A '):
            n = min(R[0].shape[1], c['motion']['pref'].shape[1])
            on = (torch.arange(n, device=DEV)[None] < torch.minimum(ticks, c['ticks'].to(DEV))[:, None]) & some[:, None]
            assert float(((R[0][:, :n] - c['motion']['pref'].to(DEV)[:, :n]).abs().amax(-1) * on).max()) < 1e-3
            assert int((ticks - c['ticks'].to(DEV)).abs()[some].max()) <= 1


if __name__ == '__main__':
    for k, f in list(globals().items()):
        if k.startswith('test_'):
            f(), print('ok', k, flush=True)
