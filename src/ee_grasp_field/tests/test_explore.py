"""python -m ee_grasp_field.tests.test_explore      (from src/, no simulator)"""
import math

import torch

from .. import HERE, sim as S
from ..explore import space as E
from ..explore import worker as W
import gripper as G
import pose as P

DEV, D = S.DEV, math.pi / 180
CONF = E.load(HERE / 'explore/default.json')
SP = E.Space(CONF)


def some(n=400, seed=0):
    return SP.sobol(n, seed)


def test_space():
    X = some(4096)
    for k, n in enumerate(SP.names):
        a, b = SP.v[n]['range']
        assert float(X[:, k].min()) >= a - 1e-6 and float(X[:, k].max()) <= b + 1e-6, n
    assert float((SP.scale(SP.unit(X)) - X).abs().max()) < 1e-3 and len(X[:, SP.i['mu_f']].unique()) <= 36
    assert torch.equal(SP.sobol(10, 3, skip=20), SP.sobol(30, 3)[20:]), 'the sequence goes on where it stopped'
    q = X[:1].clone()
    q[0, SP.i['al']] = 190.
    assert abs(float(SP.wrap(q)[0, SP.i['al']]) + 170) < 1e-3


def test_height():
    vz = torch.tensor([-.5, -.1, 0., .3], dtype=torch.float64)
    t = torch.linspace(-.7, 1.2, 19001, dtype=torch.float64).expand(4, -1)
    z, v, a = E.height(t, vz[:, None])
    h = float(t[0, 1] - t[0, 0])
    assert float(((z[:, 1:] - z[:, :-1]) / h - (v[:, 1:] + v[:, :-1]) / 2).abs().max()) < 2e-3 and float((v[:, 1:] - v[:, :-1]).abs().max()) < 2e-3, 'smooth'
    i = int((t[0].abs()).argmin())
    assert float(z[:, i].abs().max()) < 1e-3 and float((v[:, i] - vz).abs().max()) < 1e-3 and float((z[:, -1] - .10).abs().max()) < 1e-6
    assert torch.allclose(E.dip(vz), -z.amin(1).clamp_max(0), atol=1e-3)


def test_way():
    """Nothing of the gripper goes below the board on the way it is asked to take; direction, side and edge are what the variables say."""
    X = some(600, 5)
    dims = W.boards(len(X), 1) | {k: X[:, SP.i[k]] for k in ('d', 'h', 'm')}
    s, yaw = W.scene(X, SP, dims, 9)
    x = {n: X[:, k].to(DEV) for n, k in SP.i.items()} | dict(yaw=yaw.to(DEV))
    s = {k: v.to(DEV) for k, v in s.items()}
    at, _ = W.way(s, x)
    g, least = G.GripperPoints(DEV), []
    for t in torch.linspace(-.7, 1.5, 60):
        p, v, _ = at(torch.full((len(X),), float(t), device=DEV))
        least.append(P.gripper_points(g, p, torch.full((len(X), 2), G.TRAVEL, device=DEV))[..., 2].amin(1) - s['top'])
    least = torch.stack(least).amin(0)
    assert float((least - x['clear']).min()) > -1.5e-3 and float((least - x['clear']).max()) < 4e-3, (float((least - x['clear']).min()), float((least - x['clear']).max()))
    p, v, _ = at(torch.zeros(len(X), device=DEV))
    w = torch.atan2(v[:, 1], v[:, 0])
    d = torch.atan2(torch.sin(w - p[:, 3] - x['al'] * D), torch.cos(w - p[:, 3] - x['al'] * D))
    assert float(d.abs().max()) < 1e-3
    e = p[:, :2] - s['obj'][:, :2]
    assert float((-torch.sin(w) * e[:, 0] + torch.cos(w) * e[:, 1] - x['side']).abs().max()) < 1e-5
    # travelling with edge = 0 goes straight into the table: 20 cm back lies outside
    q = X.clone()
    q[:, SP.i['edge']] = 0.
    s, yaw = W.scene(q, SP, dims, 9)
    w = yaw + q[:, SP.i['al']] * D
    b = s['obj'][:, :2] - (s['half'].amax(1) * 0 + q[:, SP.i['depth']].minimum(s['half'].amin(1)) + .01)[:, None] * torch.stack((torch.cos(w), torch.sin(w)), 1) - s['centre']
    c, z = torch.cos(s['tyaw']), torch.sin(s['tyaw'])
    l = torch.stack((c * b[:, 0] + z * b[:, 1], -z * b[:, 0] + c * b[:, 1]), 1).abs() - s['half']
    assert float((l.amax(1) > 0).float().mean()) > .99


def test_start_is_free():
    """At the beginning no point of the gripper is inside of the object."""
    X = some(3000, 6).to(DEV)
    x = {n: X[:, k] for n, k in SP.i.items()} | dict(yaw=torch.zeros(len(X), device=DEV))
    s = dict(top=torch.full((len(X),), .8, device=DEV), obj=torch.tensor([[0., 0., .8]], device=DEV).expand(len(X), 3))
    at, _ = W.way(s, x)
    p = at(-E.start_of(x['v']) / x['v'])[0]
    q = P.gripper_points(G.GripperPoints(DEV), p, torch.full((len(X), 2), G.TRAVEL, device=DEV))
    r = q[..., :2].norm(dim=-1).amin(1) - x['d'] / 2
    print('least room at the beginning', round(1000 * float(r.min())), 'mm')
    assert float(r.min()) > .003


def test_features():
    """The lateral place in the formulas is that of the object in the frame of the gripper."""
    X = some(2000, 7).to(DEV)
    X[:, SP.i['pitch']], X[:, SP.i['al']] = 0., X[:, SP.i['al']] / 180 * 80
    x = {n: X[:, k] for n, k in SP.i.items()} | dict(yaw=torch.zeros(len(X), device=DEV))
    s = dict(top=torch.full((len(X),), .8, device=DEV), obj=torch.zeros(len(X), 3, device=DEV))
    at, _ = W.way(s, x)
    al = x['al'] * D
    t = (x['side'] * torch.sin(al) - G.IR_X) / torch.cos(al) / x['v']         # object at the beam
    p = at(t)[0]
    r = -p[:, :2]                                                            # yaw 0: frame of the gripper = world
    assert float((r[:, 0] - G.IR_X).abs().max()) < 1e-4
    f = E.features(X, SP)
    room = .034388 + G.PAD_Y0 - x['d'] / 2
    assert float((f[:, 1] - (room - r[:, 1].abs()).clamp(-.06, .04)).abs().max()) < 1e-4


def test_function_as_json():
    from ..explore.model import Model, read_json, write_json
    X = some(6000, 9)
    y = (X[:, SP.i['al']].abs() < 50) & (X[:, SP.i['side']].abs() < .02)
    m = Model(CONF, 'cpu').fit(X, y.float())
    f = HERE / 'cache/test_function.json'
    write_json(m, f)
    assert float((m(X) - read_json(f)(X)).abs().max()) < 1e-4
    f.unlink()


if __name__ == '__main__':
    for n, f in list(globals().items()):
        if n.startswith('test_'):
            f(), print('ok', n)
