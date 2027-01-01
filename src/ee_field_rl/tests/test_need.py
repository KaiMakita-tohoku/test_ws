"""`python -m ee_field_rl.tests.test_need` from src/; GPU, no simulator. 128 development starts."""
import math

import torch

from ee_field_rl import estimate as ES
from ee_field_rl import need as ND
from ee_field_rl import passage as A
from ee_field_rl import place as L
from ee_field_rl.passage import DEV

C = ND.Case(s=L.scene('E1'))
D = math.pi / 180


def test_directions():
    """Unit, across, travel = direction of the speed at the planned grasp, front = yaw; they differ by alpha; none of them depends on an error."""
    W, P = C.way, C.P0
    for q in W.values():
        a, b = q.values()
        assert float((a.norm(dim=1) - 1).abs().max()) < 1e-5 and float((a * b).sum(1).abs().max()) < 1e-6 and float((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0] - 1).abs().max()) < 1e-5
    n, f = torch.arange(128, device=DEV), P['fine']
    v = P['R'][1][n, (P['tg'] / .01).round().long().clamp_min(1) - 1, :2]
    assert float(((v / v.norm(dim=1, keepdim=True)) * W['travel']['travel']).sum(1)[f].min()) > math.cos(.5 * D)
    c = (W['travel']['travel'] * W['gripper']['front']).sum(1)
    assert float((c - torch.cos(P['alpha'])).abs().max()) < 1e-5 and float(c.min()) < math.cos(40 * D)
    keep = {k: {h: x.clone() for h, x in q.items()} for k, q in W.items()}
    C.told(dict(obj=.03 * W['travel']['left']))
    assert all(torch.equal(W[k][h], x) for k, q in keep.items() for h, x in q.items())


def test_error_goes_where_it_should():
    """10 mm to the left: the planned grasp goes 10 mm to the left and not along the travel."""
    P = C.plan(dict(obj=.01 * C.way['travel']['left']))
    f = P['fine'] & C.P0['fine'] & (P['kind'] == C.P0['kind'])
    m = (P['grasp'] - C.P0['grasp'])[f, :2]
    l, a = (1000 * (m * C.way['travel'][k][f]).sum(1).median() for k in ('left', 'travel'))
    assert abs(float(l) - 10) < 2 and abs(float(a)) < 2, (l, a)


def test_nothing_wrong_is_nothing():
    r = C.against(C.told(dict(obj=0 * C.way['travel']['left'])))
    assert all(v == [0., 0.] for v in r.values()) and all(ND.enough(r).values())
    same = C.told({}, torch.zeros(128, device=DEV))
    assert torch.equal(same['said'], C.a['said'])


def test_lift_is_height():
    x = torch.full((128,), .005, device=DEV)
    a, b = C.told({}, x), C.told(dict(top=x))
    f = a['fine'] & b['fine'] & C.a['fine']
    assert abs(float((a['clear'] - C.a['clear'])[f].median()) - 5) < .3 and abs(float((b['clear'] - C.a['clear'])[f].median()) - 5) < 1.


def test_95_percent():
    z = torch.randn(400000, 2, generator=torch.Generator().manual_seed(0))
    assert abs(float((z.norm(dim=1) < ND.K95).float().mean()) - .95) < .002 and abs(ND.K95 - 2.4477) < 1e-3


def test_pushes_are_balanced():
    w = ND.pushes()
    assert torch.bincount(w).tolist() == [64] * 4 and torch.equal(w, ND.pushes())


def test_contact_and_kinds():
    """Made up records: who touched when, and what it is called."""
    n, T = 7, 60
    obj = torch.zeros(n, 3)
    X, P = torch.zeros(n, T, 3), torch.zeros(n, T, 5)
    P[..., 0] = -.05
    touch, axis, quat, force = torch.zeros(n, T, 3), torch.zeros(n, T, 3), torch.zeros(n, T, 4), torch.zeros(n, T, 2, 3)
    axis[..., 2], quat[..., 3] = 1, 1
    beam = torch.tensor([20, 20, 20, 20, 20, -1, -1])
    touch[0, 25:, 1:] = 1                                                    # after the beam only
    for i in range(1, 7):
        touch[i, 15:, 1], touch[i, 26:, 2], force[i, 15:, 0, 0] = 1, 1, 1
    for i, mm in enumerate((0, .3, 1., 4., 1., 30., 30.)):
        X[i, 16:, 0] = mm / 1000
    axis[6, 30:] = torch.tensor([1., 0., 0.])
    c = dict(some=torch.ones(n, dtype=torch.bool), ticks=torch.full((n,), 50), scene=dict(obj=obj))
    p = dict(series=dict(obj=X, p=P), notes=dict(touch=touch, axis=axis, quat=quat, force=force, board=torch.zeros(n, T)), judged=dict(beam=beam, hold=torch.where(beam < 0, -1, 30)))
    k = ND.contact(c, p)
    assert k['contact_before'].tolist() == [False] + [True] * 6 and k['by_the_front'].tolist() == [False] + [True] * 6
    assert k['first_finger_ms'][:2].tolist() == [50., -50.] and k['both_fingers_ms'][:2].tolist() == [50., 60.]
    assert abs(float(k['moved_before_mm'][3]) - 4) < 1e-3 and abs(float(k['tilt_deg'][6]) - 90) < .1
    o = dict(grasp=torch.tensor([1, 1, 1, 1, 0, 0, 0]).bool(), fell=torch.zeros(n, dtype=torch.bool), ran=torch.ones(n, dtype=torch.bool))
    assert ND.kinds(o, dict(sunk=torch.zeros(n)), k).tolist() == [0, 1, 2, 3, 4, 5, 7]


def test_reading_changes_nothing():
    """The recorder calls the step once with the same things and hands the object back as it was."""
    import types
    seen = []
    t = lambda *q: types.SimpleNamespace(torch=torch.zeros(*q))
    sensor = types.SimpleNamespace(data=types.SimpleNamespace(force_matrix_w=t(2, 1, 2, 3)))
    b = types.SimpleNamespace(cfg=types.SimpleNamespace(num_envs=2), sensors=[sensor] * 3, touch_body=torch.ones(2, 3), contact_max=torch.ones(2), obj_axis=torch.ones(2, 3), object=types.SimpleNamespace(data=types.SimpleNamespace(root_link_quat_w=t(2, 4))))
    b.advance = was = lambda *a: seen.append(a)
    r = ND.Notes(b)
    b.advance(1, 2, 3), b.advance(4)
    x = r.stacked()
    assert seen == [(1, 2, 3), (4,)] and b.advance is was and x['touch'].shape == (2, 2, 3) and x['force'].shape == (2, 2, 2, 3)


def test_camera_is_where_the_urdf_has_it():
    """Offset used in need.camera: behind and above the TCP (0.1076 m in front of Gripper_Base_Link, whose z axis points down in the level grasp); looks along the gripper."""
    import json
    from ee_field_rl import lidar as LI
    tcp = json.load(open('ee_reachability/settings.json'))['tcp']['xyz']
    M = LI.pose('Gripper_Base_Link').inverse() @ LI.pose('Camera_Link')
    assert abs(float(M[0, 3]) - tcp[0] + .0886) < 1e-4 and abs(-float(M[2, 3]) - .070) < 1e-4 and float(M[0, 0]) > .9999
    assert abs(float(LI.pose('Gripper_Base_Link')[2, 2]) + 1) < 1e-6
    d, r = math.tan(27.5 * D), math.hypot(1280, 720)
    assert abs(math.atan(d * 1280 / r) / D - 24.4) < .05 and abs(math.atan(d * 720 / r) / D - 14.3) < .05


if __name__ == '__main__':
    for k, f in list(globals().items()):
        if k.startswith('test_'):
            f()
            print('ok', k, flush=True)
