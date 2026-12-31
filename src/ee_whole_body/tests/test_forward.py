"""python -m ee_whole_body.tests.test_forward     (from src/; GPU, no simulator)"""
import math

import torch

from .. import forward as F
from .. import plans as PL

DEV, D = F.DEV, math.pi / 180


def curve(v, w=0., n=30):
    """Base with the signed speed v (number or function of t), turning with w."""
    x = torch.zeros(1, n, 10, device=DEV)
    for k in range(1, n):
        for j in range(20):
            t = (k - 1 + (j + .5) / 20) * PL.H
            s, h = (v(t) if callable(v) else v), w * t
            x[0, k, :2] += torch.tensor([s * math.cos(h), s * math.sin(h)], device=DEV) * PL.H / 20
        x[0, k, :2] += x[0, k - 1, :2]
        x[0, k, 2] = w * k * PL.H
    last = torch.tensor([n - 1], device=DEV)
    t = (torch.arange(0, int((n - 1) * 10)) * .01).to(DEV)[None]
    p, dp, _ = PL.at(PL.smooth(x, last), last, t)
    return F.forward_speed(p, dp), t


def test_signed_speed():
    for w in (0., 1.):
        assert (curve(.5, w)[0] - .5).abs().max() < .01 and (curve(-.5, w)[0] + .5).abs().max() < .01, 'sign lost'


def test_between_the_knots():
    """Every knot speed is fine on average, the dip lies between: the curve must show it."""
    f, _ = curve(lambda t: .15 if not 1.2 < t < 1.3 else -.2)
    assert f.min() < 0


def test_exemption():
    t = (torch.arange(100, device=DEV) * .02)[None].expand(2, -1)
    a = F.least_speed(t, torch.tensor([True, False], device=DEV))
    assert (a[0, :25] < 0).all() and (a[0, 25:] == F.SLOWEST).all() and (a[1] == F.SLOWEST).all(), 'only the first 0.5 s of a standing start; a later stop has no excuse'


def test_edges():
    sc = dict(obj=torch.tensor([[.5, 0., .8], [.5, .45, .8]], device=DEV), centre=torch.zeros(2, 2, device=DEV), tyaw=torch.zeros(2, device=DEV), half=torch.tensor([[.6, .9], [.6, .6]], device=DEV))
    phi, use = F.both_edges(sc)
    assert torch.allclose(phi[:, 0], torch.full((2,), math.pi / 2, device=DEV)) and use.tolist() == [[True, False], [True, True]]
    e = F.half_turn(torch.tensor([0., math.pi, 10 * D, math.pi - 10 * D, math.pi / 2 - .01], device=DEV)).abs() / D
    assert torch.allclose(e, torch.tensor([0., 0., 10., 10., 90 - .01 / D], device=DEV), atol=1e-3), 'both directions of travel count'


def test_rolled():
    t = torch.arange(60, device=DEV) * PL.H
    tcp = torch.stack((torch.cos(t), torch.sin(1.5 * t)), 1)[None].expand(5, -1, -1)
    b = torch.tensor([[1., -.8, h] for h in (0., 1., 2., 3., -2.)], device=DEV)
    y = F.rolled(b, tcp, torch.tensor([0, 10, 30, 45, 59], device=DEV), None)
    d = y[:, 1:] - y[:, :-1]
    h = (y[:, 1:, 2] + y[:, :-1, 2]) / 2
    assert ((torch.cos(h) * d[..., 0] + torch.sin(h) * d[..., 1]) / PL.H).min() > .19 and (-torch.sin(h) * d[..., 0] + torch.cos(h) * d[..., 1]).abs().max() < 1e-4


if __name__ == '__main__':
    for n, f in list(globals().items()):
        if n.startswith('test_'):
            f(), print('ok', n)
