"""python -m ee_field_rl.tests.test_outline        no simulator"""
import math

import torch

from ee_geometry_rl import config as K
from ee_geometry_rl import geometry as GE
from ee_field_rl import config as F
from ee_field_rl import outline as O

import gripper as G
from map_provider import OracleMap

DEV = F.DEV


def starts():
    s = {k: v.to(DEV) for k, v in torch.load(K.OLD_CACHE / 'starts_T.pt', weights_only=False).items()}
    return s, O.rectangle(s), OracleMap(s['centre'], s['tyaw'], s['half'], s['top'], s['thick'])


def test_rectangle_as_before():
    """Distance, normal, rays, points in the board, beam: the general formulas against OracleMap and gripper.segment_board on the 128 boards."""
    s, o, m = starts()
    b, g = O.Board(o, s['top'], s['thick']), torch.Generator(DEV).manual_seed(0)
    u = lambda *k: 2 * torch.rand(*k, generator=g, device=DEV) - 1
    p = s['centre'][:, None] + 1.5 * u(128, 3000, 2)
    assert (o.sdf(p) - m.sdf(p)).abs().max() < 2e-6 and (o.sdf(p) - GE.board(p, s)[0]).abs().max() < 2e-6
    w = o.nearest(p, 1e-3)
    far = w['one'] & (w['d'].abs() > 1e-3)
    assert ((w['normal'] - m.normal(p)).norm(dim=-1)[far]).max() < 1e-3 and far.float().mean() > .97
    for q in (p[:, 0], s['obj'][:, :2]):
        h = math.pi * u(128)
        (a, x), (c, y) = b.rays(q, h, 72, 7.), m.rays(q, h, 72, 7.)
        assert (x == y).float().mean() > .9995 and (a - c).abs()[x & y].max() < 2e-5
    z = torch.cat((p, s['top'][:, None, None] + .05 * u(128, 3000, 1)), -1)
    assert torch.equal(b.hits(z), m.hits(z))
    n = 0
    for _ in range(40):
        a, c = (torch.cat((s['centre'] + .9 * u(128, 2), s['top'][:, None] + .1 * u(128, 1)), 1) for _ in range(2))
        x, y = b.segment(a, c), G.segment_board(a, c, m)
        assert torch.equal(x, y)
        n += int(y.sum())
    assert 500 < n < 4600


def test_known_shapes():
    """Circle against its formula, area, sides, square with a hole at the rim (U): several crossings, opening counts as outside."""
    g = torch.Generator().manual_seed(1)
    w = torch.arange(96)[None] * 2 * math.pi / 96
    o = O.Outline(.5 * torch.stack((torch.cos(w), torch.sin(w)), -1).double())
    p = 1.5 * (2 * torch.rand(1, 4000, 2, generator=g).double() - 1)
    assert (o.sdf(p) - (p.norm(dim=-1) - .5)).abs().max() < .5 * (1 - math.cos(math.pi / 96)) + 1e-6      # 0.27 mm
    far = p.norm(dim=-1) > .1
    assert ((o.nearest(p)['normal'] - p / p.norm(dim=-1, keepdim=True)).norm(dim=-1)[far]).max() < .17
    U = O.Outline(torch.tensor([[[-1., -1.], [1., -1.], [1., 1.], [.4, 1.], [.4, -.4], [-.4, -.4], [-.4, 1.], [-1., 1.]]]).double())
    t, k, _ = U.rays(torch.tensor([[-2., .5]]).double(), torch.zeros(1, 1).double())
    assert int(k) == 4 and torch.allclose(t[0, 0], torch.tensor([1., 1.6, 2.4, 3.]).double())
    q = torch.tensor([[[0., .5], [0., -.7], [.7, .5], [0., 5.]]]).double()
    assert torch.allclose(U.sdf(q), torch.tensor([[.4, -.3, -.3, math.hypot(.4, 4.)]]).double())
    assert U.nearest(q)['one'].tolist() == [[False, False, False, False]]    # all four lie as far from two places
    assert abs(float(U.area) - (4 - .8 * 1.4)) < 1e-6
    c = O.Outline(U.a.flip(1))                                               # clockwise in, the same out
    assert torch.allclose(c.sdf(p[:, :500]), U.sdf(p[:, :500]))


def test_corners():
    """A ray through a corner crosses once, on the edge the distance is 0 and the normal that of a piece; lanes with fewer corners."""
    o = O.Outline(torch.tensor([[[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]], [[0., 0.], [1., 0.], [0., 1.], [9., 9.]]]).double(), torch.tensor([4, 3]))
    t, k, _ = o.rays(torch.tensor([[0., 0.], [.2, .2]]).double(), torch.tensor([[math.pi / 4, 0.], [math.pi, 0.]]).double())
    assert k.tolist() == [[1, 1], [1, 1]] and abs(float(t[0, 0, 0]) - 2 ** .5) < 1e-6 and torch.allclose(t[1, :, 0], torch.tensor([.2, .6]).double())
    w = o.nearest(torch.tensor([[[1., .3]], [[.5, 0.]]]).double())
    assert w['d'].abs().max() < 1e-12 and torch.allclose(w['normal'][:, 0], torch.tensor([[1., 0.], [0., -1.]]).double())
    assert abs(float(o.area[1]) - .5) < 1e-12 and not bool(o.inside(torch.tensor([[[5., 5.]], [[2., 2.]]]).double()).any())


def test_any_shape():
    """All kinds: steps along the normal change the distance one to one, crossings are even from outside and odd from inside, the raster agrees, the smooth normal has no jumps, the body for the simulator has the volume of the outline."""
    g = torch.Generator(DEV).manual_seed(2)
    for kind in O.KINDS:
        o = O.shapes(kind, 32, g, DEV)
        p = 1. * (2 * torch.rand(32, 800, 2, generator=g, device=DEV) - 1)
        w = o.nearest(p, 5e-3)
        q = o.sdf(p + .001 * w['normal'])
        ok = w['one'] & (w['d'].abs() > .002)
        assert ((q - w['d'])[ok] - .001).abs().max() < 1e-4, kind
        _, k, _ = o.rays(p[:, 0], torch.linspace(0, 6.2, 500, device=DEV)[None].expand(32, -1))
        assert ((k % 2 == 1) == o.inside(p[:, :1])).all(), kind
        z = O.Grid(o)
        e = (z.sdf(p) - o.sdf(p)).abs()[o.sdf(p) < .4]
        assert e.max() < .006 and e.mean() < .0005, (kind, float(e.max()))
        line = p[:, :1] + torch.linspace(0, 1, 2000, device=DEV)[None, :, None] * (p[:, 1:2] - p[:, :1])
        d, n = o.push(line)
        assert (n.norm(dim=-1) <= 1 + 1e-5).all() and torch.allclose(d, o.sdf(line))
        c = o.a[0].double().cpu()[:int(o.count[0])]
        v, f = O.prism(c, .8, .03)
        a, b, e_ = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        assert abs(float((a * torch.linalg.cross(b, e_)).sum() / 6) - .03 * float(o.area[0])) < 1e-6, kind


def test_beside():
    """The object at any edge of any shape: on the board as a whole, the asked room, no other edge crossed. On rectangles the places of place.py."""
    from ee_field_rl import place as L
    s, o, _ = starts()
    r = s['d'] / 2
    for e, room in L.ROOM.items():
        x, n, left, moved = O.beside(o, s['obj'][:, :2], r, torch.full_like(r, room), s['edge_n'])
        assert (x - L.move(s, room)['obj'][:, :2]).abs().max() < 1e-5 and (n - s['edge_n']).abs().max() < 1e-5 and (moved == 0).all()
        assert (left - room).abs().max() < 1e-5
    g = torch.Generator(DEV).manual_seed(3)
    for kind in O.KINDS:
        o = O.shapes(kind, 200, g, DEV)
        p = o.a.mean(1) + .3 * (2 * torch.rand(200, 2, generator=g, device=DEV) - 1)
        r, room = .015 + .01 * torch.rand(200, generator=g, device=DEV), .02 * torch.rand(200, generator=g, device=DEV)
        for z in (room, 0 * room):
            x, n, left, moved = O.beside(o, p, r, z)
            assert torch.isfinite(moved).all() and o.carries(x, r, 2e-5).all(), kind
            assert (left <= z + 2e-3).all() and (left >= -2e-5).all(), (kind, float((left - z).max()))      # curves: the corners of the polygon


if __name__ == '__main__':
    for k, f in list(globals().items()):
        if k.startswith('test_'):
            f(), print('ok', k, flush=True)
