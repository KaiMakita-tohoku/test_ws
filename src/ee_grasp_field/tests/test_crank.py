"""python -m ee_grasp_field.tests.test_crank      (from src/, CPU)"""
import importlib.util
import math

import torch

from .. import crank as C

ZENTAI = '/home/makita/test_ws/src/urdf_zentai'


def test_geometry():
    p = torch.linspace(0, C.OPEN, 200, dtype=torch.float64)
    a, x = C.PHASE - p, C.x(p)
    assert float(((x - C.R * torch.cos(a)) ** 2 + (C.OFF - C.R * torch.sin(a)) ** 2 - C.ROD ** 2).abs().max()) < 1e-15, 'length of the rod'
    q = C.travel(p)
    assert float(q[0]) == 0. and abs(float(q[-1]) - C.TRAVEL) < 1e-6 and bool((q[1:] > q[:-1]).all())
    h = 1e-6
    assert float(((C.travel(p + h) - C.travel(p - h)) / (2 * h) - C.slope(p)).abs().max()) < 1e-8
    f, J = C.of_travel(q)
    assert float((f - p).abs().max()) < 1e-5 and float((J - C.slope(p)).abs().max()) < 1e-6
    assert .019 < float(J.min()) and float(J.max()) < .043, 'no singular place inside the stroke'


def test_mjcf():
    """The phase is the one the MJCF is made with, the range of the joint too."""
    import re
    t = open(f'{ZENTAI}/mujoco/urdf_zentai.xml').read()
    m = re.search(r'name="Gripper_Robate" type="hinge" axis="-1 0 0" range="0 ([0-9.]+)".*?armature="([0-9.e-]+)"', t)
    assert abs(float(m[1]) - C.OPEN) < 1e-12 and abs(float(m[2]) - C.ROTOR) < 1e-9


def test_motor():
    w = torch.tensor([0., C.W_RATED, C.W_FREE, 60.], dtype=torch.float64)
    t = C.torque_left(w, C.PEAK)
    assert abs(float(t[0]) - C.PEAK) < 1e-9 and 1.2 < float(t[1]) < 1.7 and float(t[2]) < .1 and float(t[3]) == 0., t      # rated point of the data sheet: 1.3 N m at 370 rpm
    assert abs(C.GEAR * C.KT * 7.3 - C.PEAK) < .05, 'peak torque at the peak current'
    # power: what the fingers get is never more than what the motor gives, and both fingers share it
    q, v = torch.tensor([.01, .02, .03], dtype=torch.float64), torch.tensor([-.4, -.8, -.3], dtype=torch.float64)
    F, tau, w = C.force(q, v, torch.full((3,), -30., dtype=torch.float64), .5, C.PEAK)
    assert bool((2 * F * v <= tau * w + 1e-9).all()) and bool((2 * F * v > .8 * tau * w).all())
    F, tau, _ = C.force(q, 0 * v, torch.full((3,), -30., dtype=torch.float64), .5)
    assert torch.allclose(2 * F * C.of_travel(q)[1], tau) and abs(float(tau[0]) + C.RATED) < 1e-9
    assert 14.5 < float(-F.max()) and float(-F.min()) < 24


def test_closing_time():
    t, v, _ = C.closing(w_ask=C.W_RATED)
    I = C.ROTOR + C.CRANK
    assert t > math.sqrt(2 * C.OPEN * I / C.RATED), 'faster than the rated torque can turn the rotor alone'
    a = C.closing(v_ask=.1)[0]
    assert abs(a - C.TRAVEL / .1) < .02
    print('open to closed without anything:', {k: round(1000 * x, 1) for k, x in dict(rated_speed=t, v06=C.closing(v_ask=.6)[0], v04=C.closing(v_ask=.4)[0], v02=C.closing(v_ask=.2)[0], v01=a, peak_torque=C.closing(w_ask=C.W_RATED, limit=C.PEAK)[0]).items()}, 'ms; largest finger speed', round(v, 2), 'm/s')


if __name__ == '__main__':
    for n, f in list(globals().items()):
        if n.startswith('test_'):
            f(), print('ok', n)
