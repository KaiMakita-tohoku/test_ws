"""`python -m ee_field_rl.tests.test_lidar` from src/; no simulator."""
import math

import torch

from ee_field_rl import lidar as LI
from ee_field_rl import outline as O
from ee_field_rl.passage import DEV

D = math.pi / 180


def made(n=1, d=.04, gap=0., top=.8):
    x = lambda v: torch.full((n,), v, device=DEV)
    s = dict(half=torch.full((n, 2), .5, device=DEV), centre=torch.zeros(n, 2, device=DEV), tyaw=x(0.), top=x(top), thick=x(.03), d=x(d), h=x(.08), edge_n=torch.tensor([[1., 0.]], device=DEV).expand(n, 2))
    return s | dict(obj=torch.tensor([[.5 - d / 2 - gap, 0., top + .04]], device=DEV).expand(n, 3))


def test_mount():
    """Axis 45 deg forwards and up, 0.511 m high; the same from the site of the MuJoCo model and from the mesh (dome on +Y)."""
    import re
    o, a = LI.mount()
    assert (a - torch.tensor([.5 ** .5, 0, .5 ** .5], dtype=torch.double)).abs().max() < 1e-6 and (o - torch.tensor([.0904, 0, .5110], dtype=torch.double)).abs().max() < 1e-3
    x = open(LI.URDF.replace('urdf/urdf_zentai.urdf', 'mujoco/urdf_zentai.xml')).read()
    m = re.search(r'name="mid360" pos="([^"]+)" xyaxes="([^"]+)"', x)
    v = torch.tensor([float(q) for q in m.group(2).split()], dtype=torch.double).view(2, 3)
    assert torch.allclose(LI.pose('Livox_Mid360_Link')[:3, :3] @ torch.linalg.cross(v[0], v[1]), a, atol=1e-6) and m.group(1) == '0 0.021 0'


def test_field():
    """Level body: straight ahead up to 7 deg above the horizon and 52 below, to the side more."""
    u = lambda az, el: torch.tensor([[[math.cos(el * D) * math.cos(az * D), math.cos(el * D) * math.sin(az * D), math.sin(el * D)]]], device=DEV)
    f = lambda az, el, t=0.: bool(LI.in_field(u(az, el), torch.zeros(1, device=DEV), t * D))
    assert f(0, 6.9) and not f(0, 7.1) and f(0, -51.9) and not f(0, -52.1) and f(90, 10) and not f(180, 0) and f(0, 16.9, -10) and not f(0, -2.9, 10)      # blind within 38 deg of the axis: front up helps


def test_hidden():
    """Object touching the near edge: nothing hidden. Behind x m of board: x * rise / run."""
    for gap, want in ((0., 1.), (.1, None), (.5, None)):
        s = made(gap=gap)
        eye, h = LI.place(s, 2., 0, 45)
        o = O.rectangle(s)
        p, mid, _ = LI.object_(s, o, eye, h, m=201)
        front = .5 - gap
        low = (.8 - .511) * (front - .5 + gap + gap) / (eye[0, 0] - .5)      # way over the board from the edge to the front of the object is the gap
        assert abs(float(mid) - (1 - min(float(low) / .08, 1))) < .02, (gap, float(mid), float(low))
    s = made()
    eye, h = LI.place(s, 2., 180, 45)                                         # from behind: 0.96 m of board between
    assert float(LI.object_(s, O.rectangle(s), eye, h)[0]) == 0


def test_points_and_information():
    """Number of points and smallest error against drawn rays."""
    s = made()
    eye, h = LI.place(s, 1., 0, 60)
    p, _, I = LI.object_(s, O.rectangle(s), eye, h)
    g = torch.Generator(device=DEV).manual_seed(0)
    n = 4_000_000
    az, el = 2 * math.pi * torch.rand(n, device=DEV, generator=g), torch.asin(2 * torch.rand(n, device=DEV, generator=g) - 1)
    u = torch.stack((el.cos() * az.cos(), el.cos() * az.sin(), el.sin()), 1)
    u = u[LI.in_field(u[None], h)[0]]
    r = s['obj'][0, :2] - eye[0, :2]
    c = u[:, :2].norm(dim=1)
    e = u[:, :2] / c[:, None]
    a, l = e @ r, e[:, 0] * r[1] - e[:, 1] * r[0]
    t = a - (.02 ** 2 - l * l).clamp_min(0).sqrt()
    z = eye[0, 2] + t / c * u[:, 2]
    hit = (l.abs() < .02) & (a > 0) & (z > .8) & (z < .88)
    rate = float(hit.sum()) / len(u) * LI.RATE
    assert abs(rate / float(p) - 1) < .06, (rate, float(p))
    k = hit.nonzero()[:, 0]
    L, q = t[k] / c[k], []
    for _ in range(300):                                                     # fit of the centre, radius known, from noisy points of one second
        j = k[torch.randint(len(k), (round(rate),), device=DEV, generator=g)]
        x = (L[torch.searchsorted(k, j)] + LI.S_RANGE * torch.randn(len(j), device=DEV, generator=g))[:, None] * c[j, None] * e[j]
        x = x + (t[j] * LI.S_ANGLE * torch.randn(len(j), device=DEV, generator=g))[:, None] * torch.stack((-e[j, 1], e[j, 0]), 1)
        n0 = (t[j, None] * e[j] - r) / .02
        f = -(n0 * e[j]).sum(1)
        w = 1 / ((f * LI.S_RANGE) ** 2 + (1 - f * f).clamp_min(0) * (t[j] * LI.S_ANGLE) ** 2)
        d = ((x - r) * n0).sum(1) - .02
        q.append(torch.linalg.solve((n0 * w[:, None]).T @ n0, (n0 * w[:, None]).T @ d))
    found = float(torch.stack(q).norm(dim=1).quantile(.95))
    assert .8 < found / float(LI.spread(I)) < 1.25, (found, float(LI.spread(I)))


def test_any_outline():
    g = torch.Generator(device=DEV).manual_seed(1)
    for k in ('rectangle', 'circle', 'L', 'U'):
        o = O.shapes(k, 8, g, DEV)
        s = {q: v.repeat(8, *([1] * (v.dim() - 1))) for q, v in made().items()}
        x, n, _, moved = O.beside(o, s['obj'][:, :2], s['d'] / 2, torch.zeros(8, device=DEV))
        s |= dict(obj=torch.cat((x, s['obj'][:, 2:]), 1), edge_n=n)
        r = LI.look(s, o, 2.5, 0, 45)
        m = torch.isfinite(moved) & r['free']
        assert bool(m.any()) and float(r['side'][m].max()) <= 1 and float((r['low'] - r['side'])[m].min()) > -.02 and float(r['points'][m].max()) > 5, k


if __name__ == '__main__':
    for k, f in list(globals().items()):
        if k.startswith('test_'):
            f()
            print('ok', k, flush=True)
