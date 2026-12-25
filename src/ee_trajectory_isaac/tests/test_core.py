"""python tests/test_core.py            torch-only tests (CUDA, and CPU against CUDA)
python tests/test_core.py physics    PhysX tests: tracking, coupling, latch, manual grasp (one Isaac Sim process)"""
import math
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evaluate as E  # noqa: E402
import gripper as G  # noqa: E402
from config import TASKS, make, replace  # noqa: E402
from env import REASONS, GraspEnv  # noqa: E402
from map_provider import OracleMap  # noqa: E402
from trajectory import CLOSING, HOLDING, OPEN, Planner, decode, group_norms, interface, jerk_integral, poly, quintic, savgol, wrap  # noqa: E402

DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
near = lambda a, b, t=1e-4: bool((torch.as_tensor(a, device=DEV).float() - torch.as_tensor(b, device=DEV).float()).abs().max() < t)
rnd = lambda *s: 2 * torch.rand(*s, device=DEV) - 1


def env_of(n=64, **k):
    return GraspEnv(make(**{**dict(num_envs=n, stage='S5'), **k}), DEV, record=True)


def rand_plan(n=256, method='D1', state=OPEN):
    c = make(method=method, num_envs=n)
    e = GraspEnv(replace(c, stage='S4'), DEV)
    e.grip.state[:] = state
    return e, e.make_plan(rnd(n, c.act_dim))


# ---------------------------------------------------------------- model
def test_usd_matches_urdf():
    from pxr import Usd, UsdGeom, UsdPhysics
    import numpy as np
    st = Usd.Stage.Open(str(G.USD))
    ex = G._extract()
    for b, (parts, m, com, I) in ex.items():
        p = st.GetPrimAtPath(f'/ee/{b}')
        assert abs(UsdPhysics.MassAPI(p).GetMassAttr().Get() - m) < 1e-6
        assert np.allclose(UsdPhysics.MassAPI(p).GetCenterOfMassAttr().Get(), com, atol=1e-6)
        w = np.sort(UsdPhysics.MassAPI(p).GetDiagonalInertiaAttr().Get())
        assert np.allclose(w, np.linalg.eigvalsh(I), rtol=1e-3)
        for n, mesh in parts:
            v = np.asarray(UsdGeom.Mesh(st.GetPrimAtPath(f'/ee/{b}/{n}')).GetPointsAttr().Get())
            assert np.allclose(v.min(0), mesh.bounds[0], atol=1e-5) and np.allclose(v.max(0), mesh.bounds[1], atol=1e-5)
    # TCP: the pads straddle the origin and the base is behind it
    f = ex['finger_1'][0][0][1].bounds
    assert abs(f[0][0] - G.FINGER_X[0]) < 1e-3 and abs(f[1][0] - G.FINGER_X[1]) < 1e-3
    for j in ('slide_1', 'slide_2'):
        q = [x for x in st.Traverse() if x.GetName() == j][0]
        assert abs(UsdPhysics.PrismaticJoint(q).GetUpperLimitAttr().Get() - 0.034388) < 1e-6


def test_no_forearm_points():
    p = G.GripperPoints(DEV).p
    assert p[:, 0].min() > -0.11                                            # Gripper_Base_Link origin at -0.1076


# ---------------------------------------------------------------- points, IR, closing
def test_points_follow_pose_and_opening():
    gp = G.GripperPoints(DEV)
    p, q = torch.tensor([[1., 2., 3., math.pi / 2]], device=DEV), torch.zeros(1, 2, device=DEV)
    a, b = gp(p, q)[0], gp(p, q + 0.02)[0]
    assert near(a[:, 0], 1 - gp.p[:, 1]) and near(a[:, 1], 2 + gp.p[:, 0]) and near(a[:, 2], 3 + gp.p[:, 2])
    assert near((b - a)[gp.s1 < 0], torch.tensor([0.02, 0., 0.])) and near((b - a)[gp.s2 > 0], torch.tensor([-0.02, 0., 0.]))


def test_ir_segment_position_and_length():
    p, q = torch.tensor([[0., 0., 1., 0.]], device=DEV), torch.tensor([[0.03, 0.03]], device=DEV)
    a, b = G.ir_segment(p, q)
    assert near(a, [[0.0124, -0.0316, 1.]]) and near(b, [[0.0124, 0.0316, 1.]])


def test_segment_cylinder_against_sampling():
    n = 4000
    a, b = rnd(n, 3) * 0.1, rnd(n, 3) * 0.1
    ax = torch.nn.functional.normalize(rnd(n, 3), dim=-1)
    ax[:500] = torch.tensor([0., 0., 1.], device=DEV)
    b[:250, 2] = a[:250, 2]                                                 # horizontal beam, upright cylinder
    c, r, h = rnd(n, 3) * 0.03, torch.rand(n, device=DEV) * 0.03 + 0.01, torch.rand(n, device=DEV) * 0.08 + 0.02
    got = G.segment_cylinder(a, b, c, ax, r, h)
    t = torch.linspace(0, 1, 4001, device=DEV)[None, :, None]
    m = a[:, None] + (b - a)[:, None] * t - c[:, None]
    z = (m * ax[:, None]).sum(-1)
    ref = ((z.abs() <= h[:, None] / 2) & ((m - z[..., None] * ax[:, None]).norm(dim=-1) <= r[:, None])).any(-1)
    assert (got != ref).float().mean() < 0.003 and not (ref & ~got).any()


def test_ir_board():
    m = OracleMap(torch.zeros(3, 2, device=DEV), torch.full((3,), 0.4, device=DEV), torch.full((3, 2), 0.4, device=DEV), torch.full((3,), 0.8, device=DEV), torch.full((3,), 0.03, device=DEV))
    z = torch.tensor([0.79, 0.81, 0.76], device=DEV)
    a, b = torch.stack((z * 0, z * 0 - 0.03, z), -1), torch.stack((z * 0, z * 0 + 0.03, z), -1)
    assert G.segment_board(a, b, m).tolist() == [True, False, False]


def test_closing_latch_speed_and_empty_grasp():
    c = make(num_envs=2)
    g, q, ticks = G.GripperControl(c, 2, DEV), torch.full((2,), G.TRAVEL, device=DEV), 0
    ir = torch.tensor([True, False], device=DEV)
    st = []
    for k in range(60):
        q = g.tick(ir if k == 0 else ir & False, q).clone()                 # one single detection
        st.append(g.state.tolist())
    assert st[-1] == [HOLDING, OPEN] and q[0] == 0 and near(q[1], G.TRAVEL)
    closed = [s[0] for s in st].index(HOLDING) * c.tick
    assert abs(closed - G.TRAVEL / c.close_speed) < 0.08 and [s[0] for s in st].index(CLOSING) == c.ir_delay_ticks
    g.reset(torch.tensor([True, True], device=DEV))
    assert g.state.sum() == 0 and not g.latched.any()


# ---------------------------------------------------------------- trajectories
def test_boundary_waypoint_c2():
    for method in ('D0', 'D05', 'D1'):
        e, pl = rand_plan(method=method)
        t0 = torch.zeros(e.N, 1, device=DEV)
        for x, r in zip(Planner.sample(pl, t0)[:3], e.ref):
            assert near(x[:, 0], r, 2e-3)
        T1, T2 = pl['T1'][:, None], pl['T2'][:, None]
        L, R = poly(pl['c1'], T1), poly(pl['c2'], t0)
        assert near(L[0][:, 0], pl['pm'], 2e-3) and near(L[0][:, 0, :3], pl['pm'][:, :3], 2e-3)
        for k, tol in ((0, 2e-3), (1, 5e-3), (2, 3e-2)):
            assert near(L[k], R[k], tol)
        z = poly(pl['c2'], T2)
        assert near(z[0][:, 0], pl['pe'], 2e-3) and near(z[1], 0., 5e-3) and near(z[2], 0., 3e-2)
        if method == 'D0':
            assert near(R[1], 0., 1e-5)


def test_derivatives_and_jerk():
    c = quintic(*(rnd(32, 4).double() for _ in range(6)), torch.full((32,), 1.3, device=DEV).double())
    t = torch.linspace(0.1, 1.2, 9, device=DEV).double().expand(32, 9)
    h = 1e-4
    p, v, a, j = poly(c, t)
    pp, pm = poly(c, t + h), poly(c, t - h)
    for k, d in ((0, v), (1, a), (2, j)):
        assert ((pp[k] - pm[k]) / (2 * h) - d).abs().max() < 1e-3


def test_replanning_is_c2_and_keeps_limits():
    e = env_of(128, stage='S2')
    prev, over = None, 0.
    for _ in range(12):
        plan = E.scripted(e)
        cur = Planner.sample(plan, torch.zeros(e.N, 1, device=DEV))
        if prev is not None:
            for k in range(3):
                assert near((cur[k][:, 0] - prev[k])[keep], 0., 2e-3)
        t = (torch.arange(1, 11, device=DEV) * 0.01)[None].expand(e.N, 10)
        s = Planner.sample(plan, t)
        for k in range(3):
            over = max(over, float((group_norms(s[k + 1]) / e.planner.lim[k]).max()))
        prev = [x[:, -1] for x in s]
        _, te, tu, _ = e.step_plan(plan)
        keep = ~(te | tu)
    assert over < 1.05, over


def test_stretch_only_changes_durations():
    e, pl = rand_plan(512)
    a = rnd(512, 11)
    a[:, 1] = -1
    tg = decode(e.cfg, a, e.ref[0], e.grip.state, e.grasp_p, e.yaw_l)
    pl = e.planner.plan(*e.ref, tg)
    assert near(pl['pm'], tg['pm']) and near(pl['pe'], tg['pe']) and (pl['T1'] >= tg['Tm'] - 1e-5).all()
    assert (pl['ratio'] <= pl['raw_ratio'] + 1e-5).all() and pl['corrected'].float().mean() > 0.5


def test_decoder_by_gripper_state():
    c = make(method='D1', num_envs=4)
    p, g, y = torch.zeros(4, 4, device=DEV), torch.tensor([[0.1, 0., 0.]], device=DEV).expand(4, 3), torch.full((4,), 0.7, device=DEV)
    a = torch.zeros(4, 11, device=DEV)
    a[:, 0] = torch.tensor([0.5, -1., 1., 0.5], device=DEV)
    st = torch.tensor([OPEN, CLOSING, CLOSING, HOLDING], device=DEV)
    d = decode(c, a, p, st, g, y)
    assert d['single'].tolist() == [False, False, False, True]
    assert near(d['pm'][:3, 0], [0.1, 0., 0.1]) and near(d['pm'][:3, 3], [math.pi / 2, 0.7, 0.7])


def test_wrap():
    assert near(wrap(torch.tensor([3.5, -3.5, 6.4], device=DEV)), [3.5 - 2 * math.pi, 2 * math.pi - 3.5, 6.4 - 2 * math.pi])


def test_interface():
    e, pl = rand_plan(8)
    o = interface(pl, 50, state=e.grip.state)
    assert o['position'].shape == (8, 50, 3) and o['orientation_quaternion'].shape == (8, 50, 4) and o['valid_mask'].shape == (8, 50)
    assert near(o['position'][:, 0], e.ref[0][:, :3], 2e-3) and near(o['orientation_quaternion'].norm(dim=-1), 1.)


# ---------------------------------------------------------------- map
def table(n=1, yaw=0.):
    f = lambda v: torch.full((n,), v, device=DEV)
    return OracleMap(torch.zeros(n, 2, device=DEV), f(yaw), torch.tensor([[0.5, 0.4]], device=DEV).expand(n, 2), f(0.8), f(0.03))


def test_sdf_sign_normal_edge_depth():
    m = table(yaw=math.pi / 2)                                              # world: half extent 0.4 along x, 0.5 along y
    p = torch.tensor([[[0.6, 0.], [0.3, 0.], [0., 0.55], [0.7, 0.9]]], device=DEV)
    assert near(m.sdf(p), [[0.2, -0.1, 0.05, 0.5]])
    assert near(m.normal(p)[0, :3], [[1., 0.], [1., 0.], [0., 1.]])
    assert near(m.edge_depth(p, torch.tensor([[0.35, 0.]], device=DEV)), [[-0.2, 0.1, 0.4, -0.3]])


def test_rays():
    m = table()
    d, ok = m.rays(torch.tensor([[0.9, 0.]], device=DEV), torch.tensor([math.pi], device=DEV), 36, 1.0)
    assert near(d[0, 0], 0.4) and ok[0, 0] and not ok[0, 18] and near(d[0, 18], 1.0)
    d, ok = m.rays(torch.tensor([[0.3, 0.]], device=DEV), torch.tensor([0.], device=DEV), 36, 1.0)
    assert near(d[0, 0], -0.2) and near(d[0, 9], -0.4) and near(d[0, 18], -0.8) and ok.all()


def test_board_hits():
    assert table().hits(torch.tensor([[[0., 0., 0.79], [0., 0., 0.81], [0.6, 0., 0.79]]], device=DEV)).tolist() == [[True, False, False]]


# ---------------------------------------------------------------- environment
def test_start_states():
    e = env_of(2048, stage='S5')
    s = e.scene
    assert not e.map.hits(e.points(e.ref[0], e.back.q)).any()
    assert (e.map.sdf(e.points(e.ref[0], e.back.q)[..., :2]).amin(-1) > 0).float().mean() > 0.995
    for k in (1, 2):
        assert (group_norms(e.ref[k]) <= e.planner.lim[k - 1] + 1e-4).all()
    assert (e.map.sdf(s['obj'][:, None, :2])[:, 0] <= -s['d'] / 2 + 1e-5).all()      # the object does not overhang


def test_still_has_no_progress_reward():
    e = env_of(64, stage='S1')
    for _ in range(5):
        _, _, _, i = e.step_plan(E._still(e))
        assert near(i['parts']['progress'], 0., 1e-5) and all(near(i['parts'][k], 0., 1e-6) for k in ('grasp', 'lift', 'exit', 'success', 'fail'))
        assert near(i['parts']['time'], -e.cfg.w_time * e.cfg.dt, 1e-5)


def test_observation_has_no_simulator_truth():
    e = env_of(64)
    for _ in range(6):
        e.step_plan(E.scripted(e))
    o = e.observe()
    b = e.back
    for x in ('obj_p', 'obj_v', 'obj_axis'):
        setattr(b, x, getattr(b, x) + 1.)
    b.captured, b.gone, b.contact = ~b.captured, ~b.gone, b.contact + 1
    e.hold_t, e.was_true, e.max_contact = e.hold_t + 1, ~e.was_true, e.max_contact + 1
    assert torch.equal(o, e.observe()) and o.shape[1] == sum(n for _, n in e.layout)


def test_reset_only_masked_lanes():
    e = env_of(32)
    for _ in range(5):
        e.step_plan(E.scripted(e))
    m = torch.arange(32, device=DEV) % 2 == 0
    p, sc, t = e.ref[0].clone(), {k: v.clone() for k, v in e.scene.items()}, e.t.clone()
    e.reset(m)
    assert torch.equal(e.ref[0][~m], p[~m]) and all(torch.equal(e.scene[k][~m], sc[k][~m]) for k in sc) and torch.equal(e.t[~m], t[~m])
    assert (e.t[m] == 0).all() and (e.ref[0][m] != p[m]).any(-1).all() and (e.grip.state[m] == 0).all()


def test_terminated_truncated_and_empty_grasp():
    e = env_of(32, stage='S1', max_time=0.5)
    for k in range(5):
        _, te, tu, i = e.step_plan(E._still(e))
    assert tu.all() and not te.any() and (i['reason'] == 5).all()
    e = env_of(32, stage='S1')
    for k in range(30):
        _, te, tu, i = e.step_plan(E._early_ir(e))
        if te.any():
            break
    assert te.all() and not tu.any() and (i['reason'] == REASONS.index('empty')).all()


def test_timeout_bootstrap_uses_final_state():
    e = GraspEnv(make(num_envs=8, stage='S2', max_time=0.3), DEV)
    a = torch.zeros(8, 6, device=DEV)
    for _ in range(3):
        before = e.get_observations()['policy']
        obs, _, done, ex = e.step(a)
    f = e.info['final_obs']['policy']
    assert done.all() and ex['time_outs'].all() and not torch.equal(f, obs['policy']) and not torch.equal(f, before)


def test_action_distribution_and_checkpoint():
    from train import build, load_policy
    c = make(num_envs=16, method='D1')
    e = GraspEnv(c, DEV)
    alg = build(e, c)
    o = e.get_observations()
    with torch.inference_mode():
        a = alg.act(o)
    pol, tr = alg.get_policy(), alg.transition
    mu, sd = pol(o), pol.output_std
    lp = torch.distributions.Normal(mu, sd).log_prob(a).sum(-1)             # of the unclipped sample
    assert near(lp, tr.actions_log_prob.flatten(), 1e-3)
    assert torch.equal(e.make_plan(a * 100)['pe'], e.make_plan((a * 100).clamp(-1, 1))['pe'])     # the environment clips
    with tempfile.TemporaryDirectory() as d:
        torch.save(dict(alg=alg.save()), d + '/m.pt')
        act = load_policy(d + '/m.pt', e, c)
        alg.eval_mode()
        assert torch.equal(act(e), alg.get_policy()(e.get_observations()))


def test_cpu_equals_gpu():
    if DEV.type != 'cuda':
        return
    c = make(method='D1', num_envs=64, stage='S4')
    e = GraspEnv(c, DEV)
    a = rnd(64, 11)
    ref = [x.cpu() for x in e.ref]
    tg = decode(c, a, e.ref[0], e.grip.state, e.grasp_p, e.yaw_l)
    g, h = e.planner.plan(*e.ref, tg), Planner(c, 'cpu').plan(*ref, {k: v.cpu() for k, v in tg.items()})
    t = torch.linspace(0, 1, 20)[None].expand(64, 20)
    for x, y in zip(Planner.sample(g, t.to(DEV)), Planner.sample(h, t)):
        assert near(x, y.to(DEV), 5e-3)
    m = OracleMap(*(x.cpu() for x in (e.map.centre, e.map.yaw, e.map.half, e.map.top, e.map.thick)))
    assert near(e.map.sdf(e.ref[0][:, None, :2]), m.sdf(ref[0][:, None, :2]).to(DEV), 1e-5)


def test_scripted_motion_grasps_geometrically():
    e = env_of(256, stage='S2')
    with torch.inference_mode():
        s = E.summarize(E.rollout(e, E.scripted))
    assert s['success_true'] > 0.9 and s['viol_rate'] < 0.02, s


# ---------------------------------------------------------------- stage 2
def test_d05_moves_along_the_approach_axis():
    e, _ = rand_plan(256, 'D05')
    a = rnd(256, 7)
    d = decode(e.cfg, a, e.ref[0], e.grip.state, e.grasp_p, e.yaw_l)
    # approach axis of the gripper from its own geometry: TCP -> IR beam (12.4 mm ahead)
    p = torch.cat((e.grasp_p, d['pm'][:, 3:]), -1)
    t1, t2 = G.ir_segment(p, torch.zeros(256, 2, device=DEV))
    ax = torch.nn.functional.normalize((t1 + t2) / 2 - p[:, :3], dim=-1)
    vg = (a[:, 6] + 1) / 2 * e.cfg.vg_max
    assert near(d['vm'][:, :3], vg[:, None] * ax, 1e-4) and near(d['vm'][:, 3], 0.) and vg.min() >= 0 and vg.max() <= 0.2
    pl = e.planner.plan(*e.ref, d)
    assert near(poly(pl['c1'], pl['T1'][:, None])[1][:, 0], d['vm'], 5e-3)


def test_exact_jerk_integral():
    e, pl = rand_plan(256, 'D1')
    T = pl['T1'] + pl['T2']
    K = 20000
    t = (torch.arange(K, device=DEV) + 0.5)[None] / K
    j = [poly(pl[c], t * pl[k][:, None])[3].square().mean(1) * pl[k][:, None] for c, k in (('c1', 'T1'), ('c2', 'T2'))]
    ref = j[0] + j[1]
    tr, yw = jerk_integral(pl)
    assert ((tr - ref[:, :3].sum(-1)).abs() / tr.clamp_min(1e-2)).max() < 5e-3 and ((yw - ref[:, 3]).abs() / yw.clamp_min(1e-2)).max() < 5e-3 and (T > 0).all()


def test_savgol_is_exact_for_cubics():
    t = torch.arange(60, device=DEV).double() * 0.01
    x = torch.stack((2 * t ** 3 - t, t ** 2), -1)[None]
    y = savgol(x, 0.01, 25, 3, 2)
    assert y.shape == (1, 36, 2) and (y[0, :, 0] - 12 * t[12:48]).abs().max() < 1e-6 and (y[0, :, 1] - 2).abs().max() < 1e-6


def test_start_cells_set_speed_and_direction_independently():
    for lo, hi, d0, d1 in ((0.2, 0.3, 60., 90.), (0.4, 0.5, 120., 180.)):
        e = env_of(1024, v0_range=(lo, hi), v0_dir=(d0, d1), v0_z=0.)
        v, to = e.ref[1][:, :2], e.grasp_p[:, :2] - e.ref[0][:, :2]
        ang = torch.rad2deg(torch.arccos(torch.nn.functional.cosine_similarity(v, to, dim=-1).clamp(-1, 1)))
        sp = v.norm(dim=-1)
        assert sp.min() > lo - 1e-4 and sp.max() < hi + 1e-4 and ang.min() > d0 - 0.1 and ang.max() < d1 + 0.1
        assert (ang - (d0 + d1) / 2).abs().mean() > 0.15 * (d1 - d0) and near(e.ref[1][:, 2:], 0.) and near(e.ref[2], 0.)
        assert (e.scene['start_ok'] > 0).float().mean() > 0.97


def test_exit_region_is_outside_and_required():
    e = env_of(512, **{k: v for k, v in TASKS['T4'].items() if k != 'stage'}, obs_exit=True)
    sd = e.map.sdf(e.scene['region'][:, None])[:, 0]
    assert (sd > e.cfg.region_sdf - 0.001).all() and (sd - e.cfg.region_r > e.cfg.clear).all() and (e.scene['region'] - e.scene['obj'][:, :2]).norm(dim=-1).max() < 1.2
    o = e.observe()
    assert o.shape[1] == 134 and (o[:, -1] == 1).all()
    d = o[:, -5:-3]
    yaw = e.ref[0][:, 3]
    w = torch.stack((torch.cos(yaw) * d[:, 0] - torch.sin(yaw) * d[:, 1], torch.sin(yaw) * d[:, 0] + torch.cos(yaw) * d[:, 1]), -1)
    assert near(w, torch.nn.functional.normalize(e.scene['region'] - e.ref[0][:, :2], dim=-1), 1e-3)
    with torch.inference_mode():
        good, bad = E.summarize(E.rollout(e, E.scripted)), E.summarize(E.rollout(e, lambda x: E.scripted(x, region=False)))
    assert good['success_true'] > 0.85 and bad['success_true'] < 0.5, (good['success_true'], bad['success_true'])
    m = env_of(2048, **{k: v for k, v in TASKS['T4'].items() if k != 'stage'}, obs_exit=True, exit_share=0.75)
    o, on = m.observe(), m.scene['demand'] > 0
    assert abs(on.float().mean() - 0.75) < 0.04 and near(o[~on][:, -5:], 0.) and (o[on][:, -1] == 1).all()
    f = env_of(16, obs_exit=True)                                           # no demand: zeros and mask 0
    assert near(f.observe()[:, -5:], 0.)


def test_table_proxy_uses_the_reference_pose():
    e = env_of(64, stage='S2')
    down = lambda x: E.scripted(x, dp=(0., 0., -0.085))
    adv = e.back.advance

    def blocked(p, v, a, q):                                                # a board that cannot be entered, as in PhysX
        p = p.clone()
        p[:, 2] = p[:, 2].maximum(e.scene['top'] + 0.0415)
        adv(p, v, a, q)
    e.back.advance = blocked
    with torch.inference_mode():
        k = E.rollout(e, down)
    assert (k['hit_ref'] > 0).float().mean() > 0.9 and (k['hit_act'] == 0).all() and ((k['reason'] == 2) == (k['hit_ref'] > 0)).all()


# ---------------------------------------------------------------- physics (one process, one scene)
def _infeasible_states(c, n=2048):
    """Moving references with random policy plans; a part of the plans breaks a limit with every duration."""
    e = GraspEnv(make(**{**TASKS['T5'], 'num_envs': n, 'seed': 3, 'method': 'D05', 'obs_exit': True, **c}), DEV, record=True)
    return e


def test_rest_of_a_plan_is_the_same_curve():
    e = _infeasible_states({})
    pl = e.make_plan(2 * torch.rand(e.N, 7, device=DEV) - 1)
    t = torch.linspace(0, 4, 40, device=DEV)[None].expand(e.N, -1)
    old, sh = pl, pl
    for k in range(1, 30):                                                  # repeated shifts cross the waypoint and the end
        sh = Planner.rest_of(sh, 0.1)
        a, b = Planner.sample(old, t + 0.1 * k), Planner.sample(sh, t)
        away = ((t + 0.1 * k - (old['T1'] + old['T2'])[:, None]).abs() > 0.02) & ((t + 0.1 * k - old['T1'][:, None]).abs() > 1e-3)
        for i, tol in enumerate((2e-3, 5e-3, 3e-2)):
            assert ((a[i] - b[i]).abs().amax(-1) * away).max() < tol, (k, i, float(((a[i] - b[i]).abs().amax(-1) * away).max()))


def test_brake_ends_at_rest_within_limits():
    e = _infeasible_states({})
    r, T, pe = e.planner.brake(*e.ref)
    z = torch.zeros_like(pe)
    p, v, a, _ = poly(quintic(*e.ref, pe, z, z, T), T[:, None])
    assert v.abs().max() < 1e-3 and a.abs().max() < 5e-3 and (p[:, 0] - pe).abs().max() < 1e-4
    assert (r <= 1.001).float().mean() > 0.5


def test_keep_executes_no_new_violation_and_stays_continuous():
    out = {}
    for mode in ('least', 'keep'):
        e = _infeasible_states({'on_infeasible': mode})
        g = torch.Generator(DEV).manual_seed(5)
        bad, start_ok = 0., 0.
        for _ in range(25):
            ref = [x.clone() for x in e.ref]
            r, te, tu, info = e.step_plan(e.make_plan(2 * torch.rand(e.N, 7, device=DEV, generator=g) - 1))
            s0 = Planner.sample(info['plan'], torch.zeros(e.N, 1, device=DEV))
            for x, y, tol in zip(s0, ref, (1e-4, 1e-3, 1e-2)):
                assert (x[:, 0] - y).abs().max() < tol
            bad += float((info['parts']['limit'] < 0).float().mean())
            e.reset(te | tu)
        out[mode] = bad / 25
    assert out['keep'] < 0.35 * out['least'], out


def test_keep_leaves_feasible_plans_alone():
    a, b = (_infeasible_states({'on_infeasible': m}) for m in ('least', 'keep'))
    act = 2 * torch.rand(a.N, 7, device=DEV) - 1
    p = a.make_plan(act)
    q = b._fallback(b.make_plan(act))
    ok = p['ratio'] <= 1.001
    assert ok.any() and (~ok).any()
    for k in ('c1', 'c2', 'T1', 'T2', 'pe'):
        assert torch.equal(p[k][ok], q[k][ok])


def test_grasp_time_is_not_put_off():
    for slack in (0., .05):
        e = _infeasible_states({'eta_slack': slack})
        g, kept, slips = torch.Generator(DEV).manual_seed(5), 0, 0
        for _ in range(25):
            ref, eta = [x.clone() for x in e.ref], e.eta.clone()
            on = (e.grip.state == OPEN) & e.hist_ok & (eta > 1e-3)
            pl = e.make_plan(2 * torch.rand(e.N, 7, device=DEV, generator=g) - 1)
            s0 = Planner.sample(pl, torch.zeros(e.N, 1, device=DEV))
            for x, y, tol in zip(s0, ref, (1e-4, 1e-3, 1e-2)):
                assert (x[:, 0] - y).abs().max() < tol
            assert ((pl['T1'] <= eta + slack + 1e-4) | ~on | e.eta_free).all()
            assert (pl['ratio'][e.eta_kept] <= 1.001).all() and ((pl['T1'] - eta).abs() * e.eta_kept < 1e-4).all()
            assert not (e.eta_kept & e.eta_free).any() and not ((e.eta_kept | e.eta_free) & ~on).any()
            kept, slips = kept + int(e.eta_kept.sum()), slips + int(e.eta_free.sum())
            _, te, tu, _ = e.step_plan(pl)
            e.reset(te | tu)
        assert kept > 0 and slips < kept, (kept, slips)


def test_no_standing_still_in_front_of_the_object():
    """Speed v and time T at the waypoint chosen anew every 0.1 s stop at 0.4 v T (stage 3); not with a limited grasp time."""
    out = {}
    for slack in (None, .02):
        e = GraspEnv(make(num_envs=16, method='D05', stage='S1', eta_slack=slack), DEV, record=True)
        e.back.advance = (lambda b: lambda p, v, a, q: (setattr(b, 'p', p), setattr(b, 'v', v)))(e.back)      # nothing to grasp, no IR
        near_ = torch.full((16,), 9., device=DEV)
        for _ in range(100):
            to = e.grasp_p[:, :2] - e.ref[0][:, :2]
            yg = e.ref[0][:, 3]
            z = torch.zeros(16, device=DEV)
            pl = e.plan(dict(single=torch.zeros(16, dtype=torch.bool, device=DEV), Tm=z + 1.5, pm=torch.cat((e.grasp_p, yg[:, None]), -1), vm=torch.stack((.1 * torch.cos(yg), .1 * torch.sin(yg), z, z), -1),
                              Te=z + 1.5, pe=torch.cat((e.grasp_p + torch.tensor([0., 0., .1], device=DEV), yg[:, None]), -1)))
            e.step_plan(pl)
            e.ir = torch.zeros_like(e.ir)
            near_ = torch.minimum(near_, to.norm(dim=-1))
        out[slack] = float(near_.max())
    assert out[None] > .04 and out[.02] < .02, out


def test_truth_is_fixed_at_the_end_of_the_episode():
    def run(hit=None):
        """hit: tick (counted over the episode) at which any physics step touches the table with 9 N -> last info, ticks until the end."""
        e, tick = env_of(8, stage='S1'), [0]                                # no randomisation: all lanes are equal
        adv = e.back.advance

        def advance(*a):
            adv(*a)
            tick[0] += 1
            e.back.contact_max = torch.full((8,), 9. if tick[0] == hit else 0., device=DEV)
        e.back.advance = advance
        with torch.inference_mode():
            for s in range(150):
                _, te, tu, i = e.step_plan(E.scripted(e))
                if te.any():
                    return i, 10 * s + int(torch.stack([f['live'] for f in i['frames']], 1)[0].sum())
    i, end = run()
    assert i['true'].all() and end % 10, end                                # the end lies inside a policy step
    assert run(end + 1)[0]['true'].all()                                    # a contact after the end does not count
    assert not run(end)[0]['true'].any() and not run(end - 30)[0]['true'].any()     # b.contact (last physics step) stays 0


def test_limits_count_until_the_end_of_the_episode():
    e = env_of(8, stage='S1')
    pl = E.scripted(e)
    pl['c1'] = pl['c1'].clone()
    pl['c1'][:, :, 1:] = 0.
    pl['c1'][:, 0, 5] = 40.                                               # breaks the limits only late in the 0.1 s
    P = Planner.sample(pl, torch.arange(1, 11, device=DEV)[None].expand(8, 10) * .01)
    r = torch.stack([(group_norms(x) / e.planner.lim[k]).amax(-1) for k, x in enumerate(P[1:])]).amax(0)[0]
    first = int((r > 1.001).float().argmax())
    assert first > 2
    e.map.hits = lambda pts: torch.ones(pts.shape[:2], dtype=torch.bool, device=DEV)      # the episode ends in the first tick
    i = e.step_plan(pl)[3]
    assert (i['reason'] == 2).all() and (i['parts']['limit'] == 0).all() and (e.S['exec_ratio'] <= 1.001).all() and (e.S['exec_ratio_old'] > 1.001).all()


def test_pred_shares_add_up_and_diagnosis_does_not_change_the_reward():
    e = _infeasible_states({})
    f = GraspEnv(e.cfg, DEV, record=False)
    act = 2 * torch.rand(e.N, 7, device=DEV) - 1
    r1, r2 = e.step_plan(e.make_plan(act))[0], f.step_plan(f.make_plan(act))[0]
    assert torch.equal(r1, r2)
    tot = sum(e.S['p_' + n] for n in ('jerk', 'excess', 'raw', 'correction', 'hit'))
    assert (tot - e.S['r_pred']).abs().max() < 1e-5
    n = lambda k: sum(e.S[f'{k}_{x}'] for x in ('start', 'policy', 'state'))
    assert torch.equal(n('inf'), e.S['viol']) and torch.equal(n('ev'), e.S['exec_viol'])


def test_d1_lifted_from_d05_plans_the_same_trajectory():
    import contextlib
    import io
    from train import build, lift_d05
    geo = {**TASKS['T5'], 'num_envs': 512, 'seed': 3, 'obs_exit': True}
    e5, e1 = (GraspEnv(make(**{**geo, 'method': m}), DEV) for m in ('D05', 'D1'))
    with contextlib.redirect_stdout(io.StringIO()):
        a5, a1 = build(e5, e5.cfg), build(e1, e1.cfg)
    f = Path(__file__).resolve().parents[1] / 'results/stage3/D05_20M/model_20M.pt'
    if f.exists():                                                          # a trained policy, else random weights
        a5.load(torch.load(f, map_location=DEV, weights_only=False)['alg'], None, True)
    actor, critic = lift_d05(dict(alg=a5.save()), e1.cfg)
    a1.actor.load_state_dict(actor)
    a1.critic.load_state_dict(critic)
    n5, n1 = a5.get_policy(), a1.get_policy()
    inside = 0
    with torch.inference_mode():
        for st in (OPEN, CLOSING, HOLDING):
            e5.grip.state[:] = e1.grip.state[:] = st
            assert torch.equal(e5.observe(), e1.observe())
            x, y = n5(e5.get_observations()), n1(e1.get_observations())
            assert near(x[:, :6], y[:, :6], 1e-5) and near(y[:, 7:], 0., 1e-6)
            p, q = e5.make_plan(x), e1.make_plan(y)
            ok = x[:, 6].abs() <= 1                                         # outside, D0.5 clips the speed
            inside += int(ok.sum())
            t = torch.linspace(0, 3, 30, device=DEV)[None].expand(512, -1)
            for u, v, tol in zip(Planner.sample(p, t), Planner.sample(q, t), (1e-3, 2e-3, 1e-2, 1e-1)):
                assert (u - v)[ok].abs().max() < tol, float((u - v)[ok].abs().max())
            assert near(a5.critic(e5.get_observations()), a1.critic(e1.get_observations()), 1e-4)
    assert inside > 200, inside
    s = a1.actor.state_dict()['distribution.log_std_param'].exp()
    assert s[7:].max() < 0.16


def physics():
    import sim
    c = make(mode='physics', stage='S2', num_envs=64, seed=3)
    b = sim.PhysicsBackend(c)
    out = []

    def check(name, ok, info=''):
        out.append(ok)
        print(('ok   ' if ok else 'FAIL ') + name, info, flush=True)
    e = GraspEnv(c, 'cuda:0', b, record=True)
    # 1 TCP pose from the bodies equals the joint coordinates while translating and turning
    p0 = e.ref[0].clone()
    p0[:, 2] += 0.3
    w, amp, err, body, verr, z = 2 * math.pi * 0.5, 0.15, 0., 0., 0., torch.zeros_like(p0)
    ids = [b.robot.find_bodies(n)[0][0] for n in ('ee_base', 'finger_1', 'finger_2')]
    b.reset(torch.ones(64, dtype=torch.bool, device=DEV), p0, z, e.scene)
    k = torch.tensor([amp, amp, 0.05, 0.5], device=DEV)
    for i in range(300):
        t = (i + 1) * c.tick
        ph = 1 - math.cos(w * t)
        P, V, A = p0 + k * ph, z + k * w * math.sin(w * t), z + k * w * w * math.cos(w * t)
        b.advance(P, V, A, torch.full((64,), G.TRAVEL, device=DEV))
        if i > 20:
            err = max(err, float((b.p - P)[:, :3].norm(dim=-1).max()))
            verr = max(verr, float((b.v - V)[:, :3].norm(dim=-1).max()))
        bp = b.robot.data.body_link_pos_w.torch[:, ids[0]] - b.org
        q = b.robot.data.body_link_quat_w.torch[:, ids[0]]
        yaw = 2 * torch.atan2(q[:, 2], q[:, 3])
        body = max(body, float((bp - b.p[:, :3]).norm(dim=-1).max()), float(wrap(yaw - b.p[:, 3]).abs().max()))
    check('TCP = joint coordinates while turning', body < 1e-3, f'max {body:.2e}')
    check('free tracking', err < 2e-3 and verr < 0.02, f'position {1000 * err:.2f} mm, velocity {verr:.4f} m/s (peak {amp * w * 1.41:.2f} m/s, {amp * w * w * 1.41:.2f} m/s2)')
    # 2 fingers: range, coupling, closing time
    q_cmd, n = torch.full((64,), G.TRAVEL, device=DEV), 0
    couple = 0.
    while n < 100 and float(b.q.max()) > 5e-4:
        q_cmd = (q_cmd - c.close_speed * c.tick).clamp_min(0)
        b.advance(P, z, z, q_cmd)
        couple, n = max(couple, float((b.q[:, 0] - b.q[:, 1]).abs().max())), n + 1
    check('fingers close together', couple < 2e-4 and float(b.q.max()) < 5e-4, f'max difference {1000 * couple:.3f} mm, {n * c.tick:.2f} s')
    f = b.robot.data.body_link_pos_w.torch
    check('empty closing leaves no hold', not b.held().any())
    # initial acceleration: the drive follows it from the first tick (joint velocity written, acceleration by feed-forward)
    a0 = torch.zeros(64, 4, device=DEV)
    a0[:, 0], a0[:, 1], a0[:, 3] = 0.6, -0.5, 2.5
    v0 = torch.zeros(64, 4, device=DEV)
    v0[:, 0], v0[:, 3] = 0.3, -1.0
    b.reset(torch.ones(64, dtype=torch.bool, device=DEV), p0, v0, e.scene)
    ev, ea, last = 0., 0., v0
    for i in range(20):
        t = (i + 1) * c.tick
        b.advance(p0 + v0 * t + a0 * t * t / 2, v0 + a0 * t, a0, torch.full((64,), G.TRAVEL, device=DEV))
        ev = max(ev, float((b.v - v0 - a0 * t)[:, :3].abs().max()))
        if i > 0:
            ea = max(ea, float(((b.v - last) / c.tick - a0)[:, :3].abs().max()))
        last = b.v.clone()
    check('initial velocity and acceleration are physical', ev < 0.01 and ea < 0.1, f'velocity error {ev:.4f} m/s, acceleration error {ea:.3f} m/s2 from the second tick')
    # 3 manual grasp with the diagnostic motion
    with torch.inference_mode():
        s = E.summarize(E.rollout(e, E.scripted))
    check('manual motion grasps, lifts and leaves by contact only', s['success_true'] > 0.9, f"true {s['success_true']:.3f} proxy {s['success_proxy']:.3f} slip {1000 * s['slip_obj_ok']:.1f} mm")
    with torch.inference_mode():
        s = E.summarize(E.rollout(e, E._early_ir))
    check('empty closing is no success', s['empty'] > 0.95 and s['success_true'] == 0, f"empty {s['empty']:.2f}")
    print(f'{sum(out)}/{len(out)} physics tests passed', flush=True)
    import os
    os._exit(0 if all(out) else 1)


if __name__ == '__main__':
    if 'physics' in sys.argv:
        physics()
    fns = [(k, v) for k, v in list(globals().items()) if k.startswith('test_')]
    bad = 0
    for k, fn in fns:
        torch.manual_seed(0)
        try:
            fn()
            print('ok  ', k)
        except Exception as ex:  # noqa: BLE001
            import traceback
            bad += 1
            print('FAIL', k, type(ex).__name__, str(ex)[:300], traceback.extract_tb(ex.__traceback__)[-1].lineno, traceback.extract_tb(ex.__traceback__)[-1].line)
    print(f'{len(fns) - bad}/{len(fns)} tests passed on {DEV}')
    sys.exit(bad > 0)
