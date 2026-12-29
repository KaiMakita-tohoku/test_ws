"""python tests/test_pose.py      definition of yaw, pitch, roll against the old functions and the forward kinematics of the URDF"""
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pose as P  # noqa: E402
import gripper as G  # noqa: E402
from model import Robot, level, turn  # noqa: E402

DEV = 'cuda:0'
g = torch.Generator(device=DEV).manual_seed(0)
u = lambda n, a, b: a + (b - a) * torch.rand(n, generator=g, device=DEV)


def test_matrix():
    y, p, r = u(500, -3, 3), u(500, -1.2, 1.2), u(500, -1, 1)
    R = P.matrix(y, p, r)
    assert (R - turn((0., 0., 1.), y) @ turn((0., 1., 0.), p) @ turn((1., 0., 0.), r)).abs().max() < 1e-5
    a = P.angles(R)
    assert max(float((x - z).abs().max()) for x, z in zip(a, (y, p, r))) < 1e-4
    assert bool((P.matrix(y, p)[p > .1][:, 2, 0] < 0).all())                # pitch > 0: finger tips below the TCP
    assert (P.from_g(level(y)) - P.matrix(y, 0 * y)).abs().max() < 1e-6      # the level grasp of the URDF model


def test_old_functions():
    n = 400
    p4, q = torch.stack((u(n, -1, 1), u(n, -1, 1), u(n, .6, 1), u(n, -3, 3)), 1), torch.stack((u(n, 0, G.TRAVEL), u(n, 0, G.TRAVEL)), 1)
    p5 = torch.cat((p4, 0 * p4[:, :1]), 1)
    X = G.GripperPoints(DEV)
    assert (X(p4, q) - P.gripper_points(X, p5, q)).abs().max() < 1e-6
    assert max(float((a - b).abs().max()) for a, b in zip(G.ir_segment(p4, q), P.ir_segment(p5, q))) < 1e-6


def test_forward_kinematics():
    """Gripper points and beam from the pose (x, y, z, yaw, pitch, roll) of the TCP = the links of the URDF moved by the joints."""
    r = Robot(DEV)
    n = 300
    q = r.lo + torch.rand(n, 5, generator=g, device=DEV) * (r.hi - r.lo)
    s, b = u(n, 0, .25)[:, None].expand(n, 2), torch.stack((u(n, -1, 1), u(n, -1, 1), u(n, -3, 3)), 1)
    W = r.stand(b, s)
    L = r.link_poses(q, s, finger=G.TRAVEL)
    T = W @ r.arm(q)
    R = P.from_g(T[:, :3, :3])
    assert (P.matrix(*P.angles(R)) - R).abs().max() < 1e-4
    for k, side in ((1, -1.), (2, 1.)):                                     # the two halves of the beam: origins of the IR links
        o = (W @ L[f'IR_Break_Sensor_{k}_Link'])[:, :3, 3]
        l = (R.transpose(1, 2) @ (o - T[:, :3, 3])[..., None])[..., 0]
        assert (l[:, 0] - G.IR_X).abs().max() < 2e-3 and l[:, 2].abs().max() < 2e-3 and bool((l[:, 1] * side > .03).all()), l.mean(0)
    j = turn((0., 1., 0.), torch.tensor([.2], device=DEV))                  # speeds
    p = torch.tensor([[0., 0., 0., .7, .3]], device=DEV)
    v = torch.tensor([[0., 0., 0., .5, -.8]], device=DEV)
    h = 1e-3
    A, B = P.matrix(*(p + h * v)[:, 3:].T), P.matrix(*(p - h * v)[:, 3:].T)
    S = ((A - B) / (2 * h)) @ P.matrix(*p[:, 3:].T).transpose(1, 2)
    assert (torch.stack((S[:, 2, 1], S[:, 0, 2], S[:, 1, 0]), -1) - P.rate(p, v)).abs().max() < 1e-3
    print('pitch and roll of random arm poses covered', [round(float(x.abs().max() * 57.3)) for x in P.angles(R)[1:]])


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_'):
            v(), print('ok', k)
