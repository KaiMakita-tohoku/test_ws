"""`python -m ee_field_rl.tests.test_wrist` from src/; GPU, no simulator. 128 development starts."""
import math

import torch

from ee_field_rl import estimate as ES
from ee_field_rl import lidar as LI
from ee_field_rl import need as ND
from ee_field_rl import place as L
from ee_field_rl import wrist as WR
from ee_field_rl.passage import DEV

D = math.pi / 180
C = ND.Case(s=L.scene('E1'))
TRI = WR.meshes()
FREE = torch.full((90, 160), torch.inf, device=DEV)


def test_camera():
    """Lens as in the robot description (5 mm in front of Camera_Link), focal length of both simulators; fingers of the meshes where the calculation of contacts has them."""
    M = LI.pose('Gripper_Base_Link').inverse() @ LI.pose('Camera_Link')
    e = M[:3, 3] + .005 * M[:3, 0]
    assert abs(float(e[0]) - .1076 - WR.MOUNT['x']) < 1e-4 and abs(-float(e[2]) - WR.MOUNT['z']) < 1e-4
    fovy = 2 * math.atan(math.tan(27.5 * D) / math.hypot(1280 / 720, 1))
    assert abs(WR.FOCAL - 360 / math.tan(fovy / 2)) < 1e-3
    f = torch.cat((TRI['Finger_1_Link'], TRI['Finger_2_Link'])).view(-1, 3)
    x0, x1, y0, y1 = ES.FINGER
    assert abs(float(f[:, 0].min()) - x0) < 2e-3 and abs(float(f[:, 0].max()) - x1) < 2e-3 and abs(float(f[:, 1].abs().max()) - y1) < 2e-3
    assert abs(float(f[:, 2].abs().max()) - .03) < 2e-3


def test_mask():
    """A plate of 20 x 20 mm 0.1 m in front of the lens covers what it has to cover."""
    a = torch.tensor([[.1, -.01, -.01], [.1, .01, -.01], [.1, .01, .01], [.1, -.01, .01]], device=DEV) + torch.tensor([WR.MOUNT['x'], 0, WR.MOUNT['z']], device=DEV)
    M = WR.mask(a[torch.tensor([[0, 1, 2], [0, 2, 3]])])
    want = (.02 * WR.FOCAL / .1) ** 2 / (1280 * 720)
    assert abs(float(torch.isfinite(M).float().mean()) / want - 1) < .05 and abs(float(M.min()) - .1) < 1e-4


def test_picture():
    """Straight ahead: width and place by hand; the middle of the two sides is the axis there, and not when the object is beside the picture's middle; nothing behind the camera."""
    s = {k: v[:1] for k, v in C.s.items() if torch.is_tensor(v) and v.dim()}
    o, z = s['obj'][0], float(s['top'][0] + s['h'][0] / 2)
    def look(x, y, yaw):
        p = torch.tensor([[[x, y, z - .07, yaw, 0.]]], device=DEV)
        return WR.picture(p, s, FREE)
    a = look(float(o[0]) - .5 - WR.MOUNT['x'], float(o[1]), 0.)
    r = float(s['d'][0]) / 2
    assert abs(float(a['width'][0, 0]) - 2 * WR.FOCAL * math.tan(math.asin(r / .5))) < 2 and bool(a['good']) and bool(a['everything']) and abs(float(a['u'])) < .01 and abs(float(a['middle_of_the_sides'])) < .01
    b = look(float(o[0]) - .5 - WR.MOUNT['x'], float(o[1]) - .15, 0.)
    assert float(b['u']) < 0 and .1 < abs(float(b['middle_of_the_sides'])) < 3      # to the left; the middle of the sides is not the axis
    assert int(look(float(o[0]) + .5, float(o[1]), 0.)['why']) == 4 and int(look(float(o[0]) - .5, float(o[1]), 40 * D)['why']) == 1


def test_middle_angle_is_the_axis():
    """The middle of the two ANGLES, in the level plane, is the direction to the axis, wherever the object is in the picture."""
    p = WR.at(C.P0, C.P0['tg'][:, None] - .5)[0]
    e = WR.eye_of(p)[:, 0]
    r = C.s['obj'][:, :2] - e[:, :2]
    b, g = torch.atan2(r[:, 1], r[:, 0]), torch.asin(C.s['d'] / 2 / r.norm(dim=1))
    q = lambda a: C.s['obj'][:, :2] + C.s['d'][:, None] / 2 * torch.stack((a.cos(), a.sin()), 1) - e[:, :2]
    l, k = q(b + math.pi / 2 + g), q(b - math.pi / 2 - g)
    ang = lambda v: torch.atan2(v[:, 1], v[:, 0])
    w = ES.T.wrap
    assert float(w(ang(l) + w(ang(k) - ang(l)) / 2 - b).abs().max()) < 1e-5
    assert float((w(ang(l) - b).abs() - g).abs().max()) < 1e-5


def test_pictures_are_30_a_second():
    o = WR.frames(C.P0, C.s, FREE)
    dt = o['t'][:, 1:] - o['t'][:, :-1]
    assert float((dt - 1 / 30).abs().max()) < 1e-5 and float(o['t'].max()) <= 0 and float(o['t'][:, -1].min()) > -1 / 30 - 1e-6
    i, ok = WR.choose(o, .3, .05)
    t = o['t'][torch.arange(128, device=DEV), i]
    assert float(t[ok].max()) <= -.35 and bool(o['good'][torch.arange(128, device=DEV), i][ok].all())


def test_unit_effects():
    """One pixel, one degree, one ms against the picture itself."""
    o = WR.frames(C.P0, C.s, FREE)
    i, ok = WR.choose(o, .5)
    r, n, rho, ab, U = WR.unit_effects(C, o, i)
    k = torch.arange(128, device=DEV)
    s2 = C.s | dict(obj=C.s['obj'] + torch.nn.functional.pad(.002 * n, (0, 1)))
    u2 = WR.picture(o['p'][k, i][:, None], s2, FREE)['u'][:, 0]
    px = (u2 - o['u'][k, i]).abs()
    f = ok & C.P0['fine']
    assert float((px * U['pixel'] / .002 - 1).abs()[f].quantile(.95)) < .06      # 2 mm across the line of sight are as many pixels as it says
    a = WR.carried(C.P0, C.s, o['t'][k, i], 0.)
    assert float(a[f].norm(dim=1).max()) < 1e-5
    v = o['v'][k, i]
    b = WR.carried(C.P0, C.s, o['t'][k, i], .01)
    turn = C.s['obj'][:, :2] - o['p'][k, i][:, :2]
    want = .01 * (v[:, :2] + v[:, 3:4] * ND.left(turn))
    assert float((b - want)[f].norm(dim=1).quantile(.95)) < 1.5e-3


def test_ways_of_the_place():
    """The camera never gives the distance: with the LiDAR it has the LiDAR's error along the line of sight; across it its own."""
    o, g = WR.frames(C.P0, C.s, FREE), torch.Generator(device=DEV).manual_seed(0)
    a, _ = WR.measured(C, o, .5, 0., 'usual', g, 400, 'A')
    b, ok = WR.measured(C, o, .5, 0., 'usual', g, 400, 'B')
    f = ok & C.P0['fine']
    sd = lambda e, j: float(e[:, f, j].square().mean().sqrt())
    assert sd(b, 1) < .8 * sd(a, 1) and abs(sd(b, 0) / sd(a, 0) - 1) < .35


def test_corrections():
    """Nothing to correct: the way stays. Otherwise the grasp goes exactly where it should, without a jump, and the end is the old one."""
    P, left, f = C.P0, C.way['travel']['left'], C.P0['fine']
    n = torch.arange(128, device=DEV)
    for fn in (WR.over, WR.rebuilt):
        Q = fn(P, 0 * left, .5)
        assert max(float((x - y)[f].abs().max()) for x, y in zip(P['R'][:3], Q['R'][:3])) < .1, fn.__name__
        assert float((P['R'][0] - Q['R'][0])[f].abs().max()) < 1e-3, fn.__name__
        Q = fn(P, .01 * left, .5)
        d = (WR.at(Q, P['tg'][:, None])[0] - WR.at(P, P['tg'][:, None])[0])[:, 0]
        assert float((d[:, :2] - .01 * left)[f].abs().max()) < 4e-4 and float(d[f, 2:].abs().max()) < 2e-3, fn.__name__
        e = (P['ticks'] - 1)
        assert float((Q['R'][0][n, e] - P['R'][0][n, e])[f].abs().max()) < 1e-3, fn.__name__
        for a, b in ((0, 1), (1, 2)):                                        # each is the change of the one before
            x = (Q['R'][a][:, 1:] - Q['R'][a][:, :-1]) / .01 - (Q['R'][b][:, 1:] + Q['R'][b][:, :-1]) / 2
            on = torch.arange(1, x.shape[1] + 1, device=DEV)[None] < P['ticks'][:, None]
            assert float((x[..., :2].abs() * on[..., None])[f].max()) < (.003 if a == 0 else .15), (fn.__name__, a, float((x[..., :2].abs() * on[..., None])[f].max()))


def test_aim_is_kept():
    """Plan for a wrong place, corrected by the error: the grasp has the offset that V8 chose beside the object, not the middle of the object."""
    left = C.way['travel']['left']
    w = C.plan(dict(obj=.01 * left))
    Q = WR.over(w, -.01 * left, .5)
    off = lambda P: ((WR.at(P, P['tg'][:, None])[0][:, 0, :2] - C.s['obj'][:, :2]) * left).sum(1)
    f = w['fine'] & C.P0['fine']
    assert float((off(Q) - off(C.P0))[f].abs().median()) < .001 and float(off(C.P0)[f].abs().max()) > .02


def test_two_corrections():
    """1.0 s before by 10 mm, complete 0.5 s before; then -4 mm: together 6 mm at the grasp, 10 mm at 0.5 s before."""
    P, left, f = C.P0, C.way['travel']['left'], C.P0['fine']
    Q = WR.over(WR.over(P, .01 * left, 1., .5), -.004 * left, .5)
    for t, want in ((0., .006), (-.5, .01), (-1., 0.)):
        d = (WR.at(Q, P['tg'][:, None] + t)[0] - WR.at(P, P['tg'][:, None] + t)[0])[:, 0, :2]
        assert float((d - want * left)[f].abs().max()) < 4e-4, t


def test_asked_again():
    P, t = WR.again(C, C.P0, ES.estimated(C.s, {}), 1.)
    n, i = torch.arange(128, device=DEV), ((C.P0['tg'] - 1.) / .01).round().long()
    f = P['fine'] & C.P0['fine']
    assert int(f.sum()) > 60 and float((P['R'][0][n, i] - P['R'][0][n, i - 1])[f, :3].abs().max()) < .04


if __name__ == '__main__':
    for k, f in list(globals().items()):
        if k.startswith('test_'):
            f()
            print('ok', k, flush=True)
