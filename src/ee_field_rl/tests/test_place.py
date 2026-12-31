"""python -m ee_field_rl.tests.test_place"""
import math

import torch

from ee_geometry_rl import config as K
from ee_geometry_rl import geometry as GE
from ee_field_rl import place as L


def scenes(n=4000):
    g = torch.Generator().manual_seed(1)
    u = lambda a, b, *k: a + (b - a) * torch.rand(n, *k, generator=g, dtype=torch.float64)
    half, d, h, top, yaw, centre = u(.25, .8, 2), u(.03, .05), u(.06, .1), u(.7, .85), u(-math.pi, math.pi), u(-.2, .2, 2)
    ax, sg = torch.randint(2, (n,), generator=g), torch.where(u(0, 1) < .5, -1., 1.).double()
    i, l, e = torch.arange(n), torch.zeros(n, 2).double(), torch.zeros(n, 2).double()
    l[i, ax], e[i, ax] = sg * (half[i, ax] - d / 2 - u(.005, .15)), sg
    l[i, 1 - ax] = (half[i, 1 - ax] - d / 2 - .005) * u(-1, 1)
    return dict(half=half, d=d, h=h, top=top, tyaw=yaw, centre=centre, edge_n=L.turn(yaw, e), obj=torch.cat((centre + L.turn(yaw, l), (top + h / 2)[:, None]), 1)), l, ax


def test_distance():
    """Any yaw, any edge, near corners: the asked distance, the place along the edge kept, no other edge crossed, the rest untouched."""
    s, l, ax = scenes()
    i = torch.arange(len(l))
    for room in L.ROOM.values():
        m = L.move(s, room)
        q = GE.local(m['obj'][:, None, :2], m)[:, 0]
        e = m['half'] - q.abs()
        assert ((e[i, ax] - m['d'] / 2 - room).abs() < 1e-9).all() and ((q - l)[i, 1 - ax].abs() < 1e-9).all()
        assert (e - m['d'][:, None] / 2 > -1e-9).all() and (q[i, ax] * l[i, ax] > 0).all()
        assert all(torch.equal(m[k], s[k]) for k in s if k != 'obj') and torch.equal(m['obj'][:, 2], s['obj'][:, 2])


def test_stored():
    """The files differ from the old starts only in the level place of the object."""
    s = torch.load(K.OLD_CACHE / 'starts_T.pt', weights_only=False)
    for e, room in L.ROOM.items():
        m = torch.load(L.F.CACHE / f'starts_T_{e}.pt', weights_only=False)
        assert set(m) == set(s) and all(torch.equal(m[k], s[k]) for k in s if k != 'obj')
        d = GE.board(m['obj'][:, None, :2], m)[0][:, 0]
        assert ((-d - m['d'] / 2 - room).abs() < 1e-6).all()


if __name__ == '__main__':
    for k, f in list(globals().items()):
        if k.startswith('test_'):
            f(), print('ok', k)
