"""`python -m ee_field_rl.tests.test_drive` from src/; GPU, no simulator."""
import math

import torch

from ee_field_rl import drive as DR
from ee_field_rl import lidar as LI
from ee_field_rl import outline as O
from ee_field_rl.passage import DEV

D = math.pi / 180
S, C = DR.starts(64)
W = {w: DR.Way(w, S, step=.1, length=8.) for w in 'BDE'}


def test_sensor():
    f, z = DR.sensor()
    assert abs(f - .0504) < 2e-3 and abs(z - .511) < 1e-3
    assert abs(float(LI.pose('Left_Wheel_Link')[2, 3]) + DR.SLIDE[0] * DR.SLIDE[1][2] - .1) < 1.5e-3      # the wheels stand on the floor


def test_no_slipping():
    """dx = cos, dy = sin, d heading = curvature: the way is integrated again forwards, step by step; the board is never driven over."""
    d = .001
    s = d * torch.arange(7000, device=DEV, dtype=torch.double)
    o = O.rectangle(S)
    for w in DR.WAYS:
        B, h, k = DR.poses(w, S, s)
        v = (B[:, :-1] - B[:, 1:]) / d
        assert float((v - (h[:, :-1] + h[:, 1:]) / 2).norm(dim=-1).max()) < 2e-3, w
        side = (v * DR.turned(h[:, :-1])).sum(-1).abs().max()
        turn = (h[:, 1:, 0] * h[:, :-1, 1] - h[:, 1:, 1] * h[:, :-1, 0]) / d
        assert float(side) < 2e-3 and float((turn - k[:, :-1]).abs().median()) < 1e-6, w
        assert float(o.sdf(B.float()).amin()) > DR.GAP - .01, (w, float(o.sdf(B.float()).amin()))
        assert float((h.norm(dim=-1) - 1).abs().max()) < 1e-5


def moved(way, name, x, i):
    """The believed place of the object at the grasp, computed with full turns, not in the first order: seen from position i with one wrong number."""
    w = W[way]
    B, h, k = w.B[:, i], w.h[:, i], w.k[:, i]
    fwd, z0 = DR.sensor()
    p = torch.cat((S['obj'][:, :2], (S['top'] + S['h'] / 2)[:, None]), 1).double()
    n, o, e = len(p), torch.zeros(len(p), device=DEV, dtype=torch.double), torch.ones(len(p), device=DEV, dtype=torch.double)

    def R(roll, pitch, yaw):
        c, s_ = torch.cos, torch.sin
        r = lambda m: torch.stack([torch.stack(q, -1) for q in m], -2)
        return r([[c(yaw), -s_(yaw), o], [s_(yaw), c(yaw), o], [o, o, e]]) @ r([[c(pitch), o, s_(pitch)], [o, e, o], [-s_(pitch), o, c(pitch)]]) @ r([[e, o, o], [o, c(roll), -s_(roll)], [o, s_(roll), c(roll)]])
    th = torch.atan2(h[:, 1], h[:, 0])
    Rb, b = R(o, o, th), torch.cat((B, o[:, None]), 1)
    m = torch.tensor([fwd, 0, z0], device=DEV, dtype=torch.double).expand(n, 3)
    l = (Rb.transpose(1, 2) @ (p - b)[..., None])[..., 0] - m                # what the sensor measures
    q = {k_: (x if k_ == name else 0.) for k_ in DR.NAMES}
    l = l * (1 + q['range'] / l.norm(dim=1, keepdim=True))
    in_b = (R(o + q['mount_roll'], o + q['mount_pitch'], o + q['mount_yaw']) @ l[..., None])[..., 0] + m + torch.tensor([q['mount_x'], q['mount_y'], q['mount_z']], device=DEV, dtype=torch.double)
    in_b = (R(o + q['body_roll'], o + q['body_pitch'], o) @ in_b[..., None])[..., 0] + torch.tensor([0, 0, q['body_height']], device=DEV, dtype=torch.double)
    j = q['clock'] * 1.                                                      # 1 m/s: pose that is j m further on
    th2, b2 = th + k * j, b + torch.cat((h * j, o[:, None]), 1)
    return (R(o, o, th2) @ in_b[..., None])[..., 0] + b2 - p


def test_effects():
    """First order against full turns, every error that acts on one look."""
    for way, i in (('B', 12), ('D', 20), ('E', 15)):
        for j, k in enumerate(DR.NAMES):
            if k.startswith('odometry'):
                continue
            x = .2 * DR.SI[k]
            a, b = moved(way, k, x, i), x * W[way].obj[:, i, j]
            assert float((a - b).abs().max()) < .03 * float(b.abs().max()) + 2e-6, (way, k, float((a - b).abs().max()), float(b.abs().max()))


def test_odometry():
    """Driven again with a wrong scale and a drifting heading, from the observation to the grasp."""
    for way in 'BD':
        w, i = W[way], 30
        n = 6000
        L = float(w.S[i])
        s = torch.linspace(L, 0, n + 1, device=DEV, dtype=torch.double)
        B, h, _ = DR.poses(way, S, s)
        p = S['obj'][:, :2].double()
        for name, x in (('odometry_scale', .01), ('odometry_turn', .1 * D)):
            a = x * (L - s) if name.endswith('turn') else 0 * s
            rot = lambda v, q: torch.stack((torch.cos(q) * v[..., 0] - torch.sin(q) * v[..., 1], torch.sin(q) * v[..., 0] + torch.cos(q) * v[..., 1]), -1)
            g = L / n * (1 + (x if name.endswith('scale') else 0.))
            hm = (h[:, 1:] + h[:, :-1]) / 2
            end = B[:, 0] + (rot(hm, (a[None, 1:] + a[None, :-1]) / 2) * g).sum(1)      # where the robot believes to be
            want = B[:, -1] + rot(p - end, -a[-1:].expand(len(p))) - p       # the object in the frame of the base, put where the base really is
            got = x * w.obj[:, i, DR.NAMES.index(name), :2]
            assert float((want - got).norm(dim=1).max()) < .05 * float(want.norm(dim=1).max()) + 2e-4, (way, name, float((want - got).norm(dim=1).max()), float(want.norm(dim=1).max()))


def test_localisation_cancels():
    """Object and gripper are carried with the same wrong pose of the base: their difference stays, whatever that pose is."""
    from ee_field_rl import estimate as ES
    a = torch.full((64,), 3 * D, device=DEV)
    E = (a, torch.tensor([[.2, -.1]], device=DEV).expand(64, 2), S['p0'][:, :2])
    o, g = S['obj'][:, :2], C.P0['grasp'][:, :2]
    assert float(((ES.there(o, E) - ES.there(g, E)).norm(dim=1) - (o - g).norm(dim=1)).abs().max()) < 1e-5


def test_weighting():
    """Nothing seen after tau counts; more time gives smaller errors; the shares are those of drawn numbers."""
    w = W['B']
    a, b = w.at(1., 2.), w.at(1., .5)
    assert float((torch.linalg.det(b[0]) - torch.linalg.det(a[0]))[a[4]].max()) <= 1e-15
    u = C.way['travel']['left'].double()
    sd = DR.spread(b[0], b[1], u, DR.levels('usual'))
    r = DR.summary(sd, b[4])
    z = (sd[0][b[4]][:, None] * torch.randn(int(b[4].sum()), 20000, device=DEV, dtype=torch.double)).abs()
    assert abs(100 * float((z < .01).double().sum() / 20000 / 64) - r['within']['10']) < .5
    assert float((sd[0] - (sd[1].square() + sd[2].square()).sqrt())[b[4]].min()) > -1e-9


if __name__ == '__main__':
    for k, f in list(globals().items()):
        if k.startswith('test_'):
            f()
            print('ok', k, flush=True)
