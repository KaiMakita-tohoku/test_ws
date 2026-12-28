"""python tests/test_eleven.py     way and outline of E4 (torch only, CUDA)"""
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import far_d5 as D  # noqa: E402
import far_eleven as L  # noqa: E402
from trajectory import rot2  # noqa: E402

DEV = 'cuda:0'


def begin(n=2048):
    e = D.tiled(1)(D.settings(n, 1, mode='geometric'), DEV)
    e.gen.manual_seed(3), torch.manual_seed(0)
    e.reset(torch.ones(n, dtype=torch.bool, device=DEV))
    o = e.get_observations()
    A, _ = D.d4(e)
    g = D.propose(A.global_dist(o), D.KINDS, D.MEAN, *D.draws(n, D.KINDS, 0), 2.)
    return e, o, g, torch.stack([D.describe(e, g[:, i]) for i in range(D.K)], 1), torch.cat((o['policy'], o['via']), -1)


def test_map_between_the_rings():
    e, o, g, c, s = begin()
    n, col = o['policy'].shape[1], L.columns(e.layout)
    a, r = torch.rand(e.N, 200, device=DEV) * 2 * math.pi, .6 * torch.rand(e.N, 200, device=DEV).sqrt()
    x = torch.stack((r * a.cos(), r * a.sin()), -1)
    t = e.map.sdf(e.grasp_p[:, None, :2] + rot2(e.bearing()[:, None].expand(-1, 200), x))
    d = L.distance(x, .5 * s[:, n:][:, D.RINGS].reshape(-1, 3, 24), -.2 * s[:, col['object_depth']][:, 0])
    assert (d - t)[t < 0].abs().mean() < .02 and ((d < 0) != (t < 0)).float().mean() < .02


def test_way_goes_through_what_was_decided():
    """Start, via states and velocities, object, exit: compared in the world with decode_global."""
    e, o, g, c, s = begin()
    p, v, use, yaw, out = L.way(s, c, L.columns(e.layout), o['policy'].shape[1])
    B, ob, un = e.bearing(), e.grasp_p[:, :2], lambda a: torch.stack((a.cos(), a.sin()), -1)
    w = lambda x: ob + rot2(B, x)
    for i in range(D.K):
        P, V, n, pace, y, leave = e.decode_global(g[:, i])
        assert (w(p[:, i, 0]) - e.back.p[:, :2]).abs().max() < 1e-4 and (w(p[:, i, -1]) - e.scene['region']).abs().max() < 1e-4 and p[:, i, 3 * L.M].abs().max() < 1e-6
        if i:
            assert (w(p[:, i, L.M - 1]) - P[:, 0]).abs().max() < 1e-4 and (rot2(B, yaw[:, i]) - un(y)).abs().max() < 1e-4 and (rot2(B, out[:, i]) - un(leave)).abs().max() < 1e-4
        if D.KINDS[i] == D.TWO:
            assert (w(p[:, i, 2 * L.M - 1]) - P[:, 1]).abs().max() < 1e-4
        assert bool(use[:, i, L.M:2 * L.M].all()) == (i > 0) and bool(use[:, i, 2 * L.M:3 * L.M].any()) == (D.KINDS[i] == D.TWO)


def test_depths_against_the_map():
    """Largest intrusion of the described way as measured on the map itself; angles are unit vectors."""
    e, o, g, c, s = begin()
    col, n = L.columns(e.layout), o['policy'].shape[1]
    F, (p, _, use, _, _) = L.outline(s, c, col, n), L.way(s, c, col, n)
    B = e.bearing()[:, None].expand(-1, p.shape[2])
    for i in (0, 1, 4):
        t = -e.map.sdf(e.grasp_p[:, None, :2] + rot2(B, p[:, i]))
        t = t.masked_fill(~use[:, i], -1).amax(-1)
        assert (.2 * F[:, i, :3].amax(-1) - t).abs().mean() < .025
    for i in (8, 10, 12, 14, 16):
        assert (F[..., i:i + 2].norm(dim=-1) - 1).abs().max() < 1e-3
    assert F.isfinite().all()


def test_expected_return():
    """Q = p a + (1 - p) b; every loss reaches its own network only."""
    e, o, g, c, s = begin(128)
    torch.manual_seed(0)
    net = L.Parts([o['policy'].shape[1], o['via'].shape[1], c.shape[-1]], e.layout, True).to(DEV)
    G, ok = 10 * torch.randn(128, D.K, device=DEV), torch.rand(128, D.K, device=DEV) < .8
    net.fit(s, G, ok)
    z, a, b = net.parts(s, c)
    assert torch.allclose(net(s, c), z.sigmoid() * a + (1 - z.sigmoid()) * b) and torch.allclose(net(s, c, L.outline(s, c, net.col, net.n_policy)), net(s, c), atol=1e-4)
    for i, own in enumerate((net.p, net.good, net.bad)):
        net.zero_grad()
        L.losses(net, net.parts(s, c), G, ok)[i].backward()
        for q in (net.p, net.good, net.bad):
            assert any(x.grad is not None and bool(x.grad.abs().sum() > 0) for x in q.parameters()) == (q is own)


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_'):
            v(), print('ok', k, flush=True)
