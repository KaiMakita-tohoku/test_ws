"""python -m ee_geometry_rl.tests.test_reach        (from src/; GPU, no simulator; needs ee_whole_body/cache/running_table.pt for the last two)"""
import math

import torch

from .. import reach as Q

DEV, D = Q.DEV, math.pi / 180


def brute(L, U, on, dt, slow, fast, n=600):
    """Is there a base s(t), slow <= speed <= fast, inside [L, U]? Interval arithmetic, step by step."""
    lo, hi = -1e9, 1e9
    for l, u, o in zip(L.tolist(), U.tolist(), on.tolist()):
        lo, hi = lo + slow * dt, hi + fast * dt
        if o:
            lo, hi = max(lo, l), min(hi, u)
            if lo > hi + 1e-6:
                return False
    return True


def test_running_room():
    """The formula says `possible` exactly when step-by-step interval arithmetic does."""
    g, right = torch.Generator().manual_seed(0), [0, 0]
    for k in range(400):
        T = 40
        c = (torch.randn(T, generator=g) * .08).cumsum(0) + torch.arange(T) * .05 * float(torch.rand(1, generator=g) * 2 - .3)
        w = .05 + .4 * torch.rand(T, generator=g)
        on = torch.rand(T, generator=g) < .9
        L, U = c - w, c + w
        a = brute(L, U, on, .05, .1, 3.)
        b = bool(Q.running_room(L[None].to(DEV), U[None].to(DEV), on[None].to(DEV), .05, .1, 3.).amin() >= -1e-5)
        assert a == b, (k, a, b)
        right[a] += 1
    assert min(right) > 40, right


def test_hand_still():
    """Hand at one place: a base at 0.1 m/s leaves a stretch of 0.4 m after 4 s."""
    t = torch.arange(200, device=DEV) * .05
    f = lambda n: Q.running_room(torch.zeros(1, n, device=DEV), torch.full((1, n), .4, device=DEV), torch.ones(1, n, dtype=torch.bool, device=DEV)).amin()
    assert abs(float(f(81))) < 1e-4 and float(f(70)) > 0 > float(f(100))


def plan(yaw, v, tyaw=0., side=1., pitch=0., n=300, depth=.12, turn=0.):
    """Hand passes the object behind the edge x = -0.4 of a board, along the edge with the speed v."""
    t = (torch.arange(1, n + 1, device=DEV) * .01)
    x, y = torch.full_like(t, -.4 + depth), side * v * (t - n * .005)
    c, s = math.cos(tyaw), math.sin(tyaw)
    p, w = torch.zeros(1, n, 5, device=DEV), torch.zeros(1, n, 5, device=DEV)
    p[..., 0], p[..., 1], p[..., 2], p[..., 3], p[..., 4] = c * x - s * y, s * x + c * y, .83, yaw + tyaw, pitch
    w[..., 0], w[..., 1] = -s * side * v, c * side * v
    sc = dict(centre=torch.zeros(1, 2, device=DEV), tyaw=torch.tensor([tyaw], device=DEV), half=torch.tensor([[.4, 2.]], device=DEV), top=torch.tensor([.775], device=DEV), obj=torch.tensor([[c * (depth - .4), s * (depth - .4), .85]], device=DEV))
    return dict(R=[p, w], ticks=torch.tensor([n], device=DEV), tg=torch.tensor([n * .005], device=DEV)), sc


def test_turned_table():
    f = Q.Reach()
    a, b = f(*plan(.5, .6)), f(*plan(.5, .6, tyaw=2.1))
    for k in ('M1', 'M2', 'M3', 'run', 'vel'):
        assert abs(float(a[k] - b[k])) < 2e-2, (k, a[k], b[k])
    assert int(a['side']) == int(b['side'])


def test_slow_hand_is_worse():
    """A hand that stays over one place for 6 s cannot be kept by a base that goes on; one that moves along with 0.4 m/s can."""
    f = Q.Reach()
    a, b = f(*plan(.5, .0, n=600)), f(*plan(.5, .4, n=600))
    assert float(a['run_worst']) < .3 < float(b['run_worst']), (a, b)


if __name__ == '__main__':
    for n, f in list(globals().items()):
        if n.startswith('test_'):
            f(), print('ok', n)
