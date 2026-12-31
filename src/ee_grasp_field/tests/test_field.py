"""python -m ee_grasp_field.tests.test_field       (from src/, no simulator): signs, frames, moments, look-up"""
import math

import torch

from .. import sim as S
from ..lookup import Field, cost
import gripper as G
import pose as P

DEV, D = S.DEV, math.pi / 180


def test_pass():
    """At tp the TCP is beside the axis of the object, moving along yaw + al; the pitch points the fingers down for > 0."""
    n = 3
    s = dict(h=torch.full((n,), .08, device=DEV), top=torch.full((n,), .8, device=DEV), obj=torch.tensor([[1., 2., .84]], device=DEV).expand(n, 3))
    c = dict(v=torch.tensor([.5, 1., .25], device=DEV), th=torch.tensor([0., 20., -10.], device=DEV) * D, al=torch.tensor([0., 40., -60.], device=DEV) * D, yaw=torch.tensor([0., 90., 200.], device=DEV) * D, up=torch.zeros(n, device=DEV), side=torch.tensor([0., .01, 0.], device=DEV))
    ref, tp, z0 = S.references(s, c)
    p, v, a = ref(tp)
    w = c['yaw'] + c['al']
    left = torch.stack((-torch.sin(w), torch.cos(w)), 1)
    assert torch.allclose(p[:, :2], s['obj'][:, :2] + c['side'][:, None] * left, atol=1e-5) and torch.allclose(torch.atan2(v[:, 1], v[:, 0]), torch.atan2(torch.sin(w), torch.cos(w)), atol=1e-5)
    q, _, _ = ref(tp - .1)
    assert torch.allclose((p - q)[:, :2].norm(dim=1), .1 * c['v'], atol=1e-5) and torch.allclose(p[:, 2] - .8, z0, atol=1e-6)
    tip = P.points(torch.tensor([[.03, 0., 0.]], device=DEV), p)[:, 0] - p[:, :3]
    assert abs(float(tip[0, 2])) < 1e-6 and float(tip[1, 2]) < 0 < float(tip[2, 2]), 'fingers down for pitch > 0'
    assert torch.allclose(torch.atan2(tip[:, 1], tip[:, 0]), torch.atan2(torch.sin(c['yaw']), torch.cos(c['yaw'])), atol=1e-5)
    b = P.ir_segment(p, torch.full((n, 2), G.TRAVEL, device=DEV))
    mid = (b[0] + b[1]) / 2 - p[:, :3]
    assert abs(float(mid[0].norm()) - G.IR_X) < 1e-5 and float(mid[1, 2]) < 0, 'beam before the TCP, lower when the fingers point down'


def test_situations():
    cfg = S.config('v040', 64)
    s, q = S.situations(400, cfg, 3)
    e = torch.stack((torch.cos(s['edge']), torch.sin(s['edge'])), 1)
    d = s['obj'][:, :2] - s['centre']
    c, n = torch.cos(s['tyaw']), torch.sin(s['tyaw'])
    l = torch.stack((c * d[:, 0] + n * d[:, 1], -n * d[:, 0] + c * d[:, 1]), 1)
    room = s['half'] - l.abs()
    assert float(room.min()) > .02 and float((room.min(1).values - q['depth']).max()) < 1e-5
    out = s['obj'][:, :2] + e * (q['depth'] + .01)[:, None] - s['centre']
    k = torch.stack((c * out[:, 0] + n * out[:, 1], -n * out[:, 0] + c * out[:, 1]), 1).abs() - s['half']
    assert float(k.amax(1).min()) > 0, '`edge` points out of the table over that edge'
    a, b = S.situations(16, cfg, 71)[0], S.situations(16, cfg, 71)[0]
    assert all(torch.equal(a[k], b[k]) for k in a), 'the same situations for every diameter'


def test_need():
    th = torch.tensor([-15., 0., 10., 30.], device=DEV) * D
    p = torch.zeros(4, 5, device=DEV)
    p[:, 2], p[:, 4] = S.need(th), th
    z = P.gripper_points(G.GripperPoints(DEV), p, torch.full((4, 2), G.TRAVEL, device=DEV))[..., 2].amin(1)
    assert torch.allclose(z, torch.full((4,), .011, device=DEV), atol=1e-4), 'lowest corner 11 mm above the board'


def test_lookup(tmp=None):
    f = object.__new__(Field)
    f.axes = [torch.tensor(a, dtype=torch.float32) for a in ((30, 40, 50), (-15, -5, 0, 5, 10, 20, 30), (-60, -40, -20, 0, 20, 40, 60), (.25, .5, .75, 1., 1.25))]
    d, p, a, v = torch.meshgrid(*f.axes, indexing='ij')
    f.p = .3 + .004 * d + .002 * p - .001 * a + .1 * v
    g = torch.Generator().manual_seed(0)
    x = [ax[0] + (ax[-1] - ax[0]) * torch.rand(500, generator=g) for ax in f.axes]
    assert float((f(*x) - (.3 + .004 * x[0] + .002 * x[1] - .001 * x[2] + .1 * x[3])).abs().max()) < 1e-5
    assert torch.allclose(f(x[0], x[1], x[2] + 360., x[3]), f(*x), atol=1e-4), 'angles wrap'
    one = lambda *q: f(*(torch.tensor([float(t)]) for t in q))
    assert all(torch.isnan(one(*q)) for q in ((29, 0, 0, .5), (40, 31, 0, .5), (40, 0, 61, .5), (40, 0, 180, .5), (40, 0, 0, 1.3))), 'nothing beyond the tested range'
    f.p[1, 2, 3, 1] = torch.nan
    assert torch.isnan(one(40, 1, 5, .6)) and torch.isfinite(one(40, 5, 0, .5)), 'an untested neighbour is no number'
    assert cost(torch.tensor([.95, .9, .45, 0.])).tolist() == [0., 0., .25, 1.]


if __name__ == '__main__':
    for n, f in list(globals().items()):
        if n.startswith('test_'):
            f(), print('ok', n)
