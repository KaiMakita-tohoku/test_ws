"""python -m ee_grasp_field.tests.test_fine       (from src/): the estimator on made-up fields whose truth is known, the look-up"""
import torch

from .. import fine as F
from ..lookup import Fine


def truth(q):
    """A sharp border at al = 20 + pitch / 3 (2 deg wide), a soft one on the other side, a narrow island."""
    p, a = q[:, 0], q[:, 1]
    r = .97 * torch.sigmoid((20 + p / 3 - a) / .7) * torch.sigmoid((a + 35) / 4.) * torch.sigmoid((p + 4) / 1.5)
    return torch.maximum(r, .95 * torch.exp(-.5 * (((p - 22) / 2.5) ** 2 + ((a - 48) / 2.5) ** 2) ** 2))


def test_estimator():
    g = torch.Generator().manual_seed(0)
    lat = torch.stack(torch.meshgrid(torch.arange(-15., 31., 2.), torch.arange(-60., 61., 2.), indexing='ij'), -1).view(-1, 2).repeat(2, 1)
    x = torch.cat((lat, torch.tensor([-15., -60.]) + torch.tensor([45., 120.]) * torch.rand(1000, 2, generator=g))).to(F.DEV)
    y = (torch.rand(len(x), generator=g).to(F.DEV) < truth(x)).float()
    b = F.bandwidths(x, y)
    q = (torch.tensor([-15., -60.]) + torch.tensor([45., 120.]) * torch.rand(4000, 2, generator=g)).to(F.DEV)
    p, e, s = F.estimate(x, y, q, b)
    r = (p - truth(q)).square().mean().sqrt()
    island = ((q[:, 0] - 22).abs() < 1.5) & ((q[:, 1] - 48).abs() < 1.5)
    inside = float(((p - truth(q)).abs() <= 1.96 * e + .05).float().mean())
    print('one speed, first stage only: error', round(float(r), 3), 'bandwidths', b['narrow'], b['wide'], b['slope'], 'island of 5 deg seen at', round(float(p[island].mean()), 2), 'within the error', round(inside, 2))
    assert float(r) < .1 and float(p[island].mean()) > .6 and inside > .85


def test_lookup():
    f = object.__new__(Fine)
    f.axes = [torch.tensor(a, dtype=torch.float32) for a in ((30, 40, 50), (.25, .5, .75, 1., 1.25), F.GP.tolist(), F.GA.tolist())]
    d, v, p, a = torch.meshgrid(*f.axes, indexing='ij')
    f.p = f.e = .01 * d + .1 * v + .003 * p - .002 * a
    x = [torch.tensor(t) for t in ([37., 30., 44.], [3.3, -15., 29.5], [10.25, -60., 419.5 - 360.], [.6, 1.25, .3])]
    assert torch.allclose(f(*x), .01 * x[0] + .1 * x[3] + .003 * x[1] - .002 * x[2], atol=1e-5)
    assert torch.isnan(f(*(torch.tensor([t]) for t in (40., 31., 0., .5))))[0]


if __name__ == '__main__':
    for n, f in list(globals().items()):
        if n.startswith('test_'):
            f(), print('ok', n)
