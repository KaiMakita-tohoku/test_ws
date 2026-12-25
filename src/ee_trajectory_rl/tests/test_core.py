"""Unit tests: python tests/test_core.py (CUDA if available, else CPU; no pytest needed)."""
import math
import sys
from dataclasses import replace
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evaluate as E  # noqa: E402
import sensors  # noqa: E402
import trajectory as T  # noqa: E402
from config import Config  # noqa: E402
from env import Env, gripper_points, rect_sdf, traj_wrap  # noqa: E402
from ppo import gae  # noqa: E402

DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def rnd(*shape, scale=1.0, seed=0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    return (torch.rand(*shape, generator=g, device=DEV) * 2 - 1) * scale


# ---------------------------------------------------------------- trajectory representations
def test_quintic_boundaries():
    cfg = Config(rehearsal=0.0, )
    Minv, P, V, A, J = T.quintic_bases(cfg.horizon, torch.tensor([0.0, cfg.horizon]))
    p0, v0, a0, pT, vT, aT = (rnd(8, 4, seed=i) for i in range(6))
    c = T.quintic_coeffs(Minv.float().to(DEV), cfg.horizon, p0, v0, a0, pT, vT, aT)
    for basis, start, end in ((P, p0, pT), (V, v0, vT), (A, a0, aT)):
        x = c @ basis.float().to(DEV).T
        assert torch.allclose(x[..., 0], start, atol=1e-5) and torch.allclose(x[..., 1], end, atol=1e-4)


def test_quintic_jerk_integral_exact():
    c = rnd(4, 4, 6, seed=3)
    Tend = torch.tensor([0.1, 0.37, 0.8, 1.0], device=DEV)
    ana = T.jerk_sq_integral_quintic(c, Tend)
    for i in range(4):
        t = torch.linspace(0, float(Tend[i]), 20001, device=DEV)
        j = 6 * c[i, :, 3:4] + 24 * c[i, :, 4:5] * t + 60 * c[i, :, 5:6] * t ** 2
        num = torch.trapezoid(j ** 2, t, dim=-1)
        assert torch.allclose(ana[i], num, rtol=1e-3, atol=1e-4)


def test_jerk_rollout_exact_and_c2():
    p0, v0, a0 = rnd(5, 4, seed=1), rnd(5, 4, seed=2), rnd(5, 4, seed=3)
    jerk = rnd(5, 5, 4, seed=4, scale=3)
    Tseg = 0.2
    # independent float64 propagation segment by segment
    p, v, a = p0.double(), v0.double(), a0.double()
    ends = []
    for s_ in range(5):
        j = jerk[:, s_].double()
        p, v, a = p + v * Tseg + a * Tseg ** 2 / 2 + j * Tseg ** 3 / 6, v + a * Tseg + j * Tseg ** 2 / 2, a + j * Tseg
        ends.append((p, v, a))
    t_end = torch.tensor([0.2, 0.4, 0.6, 0.8, 1.0], device=DEV)
    P, V, A, _ = T.jerk_rollout(p0, v0, a0, jerk, Tseg, t_end)
    for k in range(5):
        for X, ref in zip((P, V, A), ends[k]):
            assert torch.allclose(X[:, k].double(), ref, atol=1e-5)
    # left and right limits at the segment ends agree (C2)
    eps = 1e-4
    tl = t_end[:4] - eps
    tr = t_end[:4] + eps
    L, R = T.jerk_rollout(p0, v0, a0, jerk, Tseg, tl), T.jerk_rollout(p0, v0, a0, jerk, Tseg, tr)
    for x, y in zip(L[:3], R[:3]):
        assert (x - y).abs().max() < 3 * eps * 10
    assert (L[3] - R[3]).abs().max() > 0.1                                # the jerk itself jumps


def test_planner_respects_limits_by_norm():
    for method in 'ABC':
        cfg = Config(rehearsal=0.0, method=method)
        pl = T.Planner(cfg, DEV)
        N = 512
        v0 = T.clip_groups(rnd(N, 4, seed=5), (cfg.v_h * .5, cfg.v_z * .5, cfg.w_yaw * .5))
        a0 = T.clip_groups(rnd(N, 4, seed=6), (cfg.a_h * .5, cfg.a_z * .5, cfg.al_yaw * .5))
        out = pl.plan(rnd(N, cfg.action_dim, seed=7), rnd(N, 4, seed=8), v0, a0, a0)
        ok = ~out['fallback']
        for x, o in ((out['v'], 1), (out['a'], 2), (out['j'], 3)):
            r = T.group_norms(x) / torch.tensor(T.limit_table(cfg)[o], device=DEV)
            assert r[ok].max() <= 1 + 1e-4, (method, o, float(r[ok].max()))
        assert out['fallback'].float().mean() < 0.02, (method, float(out['fallback'].float().mean()))


def test_feasible_action_is_not_changed():
    cfg = Config(rehearsal=0.0, method='C')
    pl = T.Planner(cfg, DEV)
    z = torch.zeros(4, 4, device=DEV)
    act = torch.full((4, cfg.action_dim), 0.01, device=DEV)
    out = pl.plan(act, z, z, z, z)
    assert torch.allclose(out['lam'], torch.ones(4, device=DEV)) and out['correction'].max() < 1e-6


def test_diagonal_velocity_limited_by_norm():
    lam, ok = T.max_lambda(torch.zeros(1, 1, 4, device=DEV), torch.tensor([[[1.0, 1.0, 0, 0]]], device=DEV), (0.5, 0.3, 1.0))
    assert ok.all() and abs(float(lam) - 0.5 / math.sqrt(2)) < 1e-5


def test_replanning_is_c2():
    """The next plan starts exactly at the executed state (position, velocity, acceleration)."""
    for method in 'BC':
        cfg = Config(rehearsal=0.0, method=method, num_envs=64, stage='2c')
        env = Env(cfg, DEV, seed=0)
        for _ in range(3):
            obs, r, te, tr, info = env.step(rnd(64, cfg.action_dim, seed=9))
        live = ~(te | tr)
        p, v, a = env.p.clone(), env.v.clone(), env.a.clone()
        out = env.planner.plan(rnd(64, cfg.action_dim, seed=10), p, v, a, env.a_prev)
        dt = cfg.sample_dt
        # first sample against the Taylor step from the current state (error O(dt^2) in v, O(dt) in a)
        assert ((out['v'][:, 0] - v)[live].abs().max()) < 1.0 * dt * 5 + 1e-3
        assert ((out['p'][:, 0] - p - v * dt)[live].abs().max()) < 1e-3


def test_yaw_wrap():
    a = torch.tensor([math.pi - 0.1, -math.pi + 0.1], device=DEV)
    assert torch.allclose(traj_wrap(a[1] - a[0]), torch.tensor(0.2, device=DEV), atol=1e-5)
    cfg = Config(rehearsal=0.0, stage='2a', num_envs=8)
    env = Env(cfg, DEV)
    env.p[:, 3] = 3.0
    env.goal[:, 3] = -3.0
    pT, _, _ = E.goal_state(env)
    assert torch.allclose(pT[:, 3], torch.full((8,), 3.0 + (2 * math.pi - 6.0), device=DEV), atol=1e-5)


# ---------------------------------------------------------------- table, gripper, events
def test_rect_sdf_exact_and_rotation():
    centre = torch.tensor([[0.3, -0.2]], device=DEV)
    half = torch.tensor([[0.5, 0.25]], device=DEV)
    pts = rnd(1, 2000, 2, scale=1.5)
    s0 = rect_sdf(pts, centre, torch.zeros(1, device=DEV), half)
    # brute force: distance to a dense outline sample, sign by inside test
    u = torch.linspace(-1, 1, 4001, device=DEV)
    outline = torch.cat([torch.stack((u * .5, torch.full_like(u, s)), -1) for s in (-.25, .25)]
                        + [torch.stack((torch.full_like(u, s), u * .25), -1) for s in (-.5, .5)]) + centre
    d = torch.cdist(pts[0], outline).amin(-1)
    loc = pts[0] - centre
    inside = (loc[:, 0].abs() < .5) & (loc[:, 1].abs() < .25)
    assert torch.allclose(s0[0], torch.where(inside, -d, d), atol=1e-3)
    th = 0.7
    R = torch.tensor([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]], device=DEV)
    s1 = rect_sdf((pts - centre) @ R.T + centre, centre, torch.tensor([th], device=DEV), half)
    assert torch.allclose(s0, s1, atol=1e-5)


def test_gripper_points_from_model():
    cfg = Config(rehearsal=0.0, )
    pts, labels = gripper_points(cfg)
    f1 = pts[[i for i, l in enumerate(labels) if l == 'finger_1']]
    assert abs(float(f1[:, 1].min()) - (0.0001 + cfg.opening)) < 1e-6 and abs(float(f1[:, 0].max()) - 0.1451) < 1e-6
    assert labels[0] == 'tcp' and torch.allclose(pts[0], torch.tensor([0.1076, 0, 0]))


def test_horizontal_grasp_orientation():
    """roll = pi: G z points down, so the gripper base box (z up to +0.04 in G) reaches 0.04 m below the TCP
    and the camera (z -0.105 in G) sits above it."""
    env = Env(Config(rehearsal=0.0, num_envs=1), DEV)
    pts = env.points(torch.zeros(1, 3, device=DEV), torch.zeros(1, device=DEV))[0]
    assert abs(float(pts[:, 2].min()) + 0.04) < 1e-5 and abs(float(pts[:, 2].max()) - 0.105) < 1e-5
    assert abs(float(pts[:, 0].max()) - (0.1451 - 0.1076)) < 1e-5          # fingertips ahead of the TCP


def test_goal_pose_is_clear_and_depth_allowance():
    env = Env(Config(rehearsal=0.0, stage='4', num_envs=2048), DEV, seed=3)
    assert env.goal_clear.all()
    d, below, _ = env.depth(env.points(env.goal[:, :3], env.goal[:, 3]))
    assert torch.allclose(env.d_allow, d.amax(-1) + env.cfg.depth_margin)
    assert (env.d_allow > 0.03).float().mean() > 0.9                     # fingertips over the table at the goal


def test_table_collision_and_failure_first():
    cfg = Config(rehearsal=0.0, stage='3a', num_envs=4, method='C', pass_share=0.0)
    env = Env(cfg, DEV, seed=0)
    env.p[:, :2] = env.t_centre
    env.p[:, 2] = env.t_height - 0.05                                    # TCP below the top inside the outline
    env.v.zero_(), env.a.zero_()
    env.goal[:, :3] = env.p[:, :3]                                      # goal reached at the same sample
    env.prev_phi = env._phi(env.p)
    _, r, te, tr, info = env.step(torch.zeros(4, cfg.action_dim, device=DEV))
    assert (info['reason'] == 2).all() and te.all()


def test_reset_only_done_lanes():
    cfg = Config(rehearsal=0.0, num_envs=16)
    env = Env(cfg, DEV, seed=0)
    before = env.goal.clone()
    mask = torch.zeros(16, dtype=torch.bool, device=DEV)
    mask[3] = True
    env.reset(mask)
    keep = ~mask
    assert torch.equal(env.goal[keep], before[keep]) and not torch.equal(env.goal[3], before[3])


def test_staying_still_with_unit_progress_gamma_is_not_rewarded():
    for g in (0.99, 1.0):
        cfg = Config(rehearsal=0.0, stage='3a', num_envs=64, progress_gamma=g, init_vel=False, init_acc=False)   # at rest
        env = Env(cfg, DEV, seed=0)
        _, r, *_ = env.execute(E.Still().plan(env))
        if g == 1.0:
            assert torch.allclose(r, torch.full_like(r, -cfg.w_time * cfg.replan), atol=1e-5)
        else:
            assert (r > -cfg.w_time * cfg.replan).all()


# ---------------------------------------------------------------- sensors, interface, PPO
def test_camera_bbox_centred():
    cfg = Config(rehearsal=0.0, )
    Rrp = sensors.rotation_rp(cfg.roll, cfg.pitch, DEV)
    tcp = torch.tensor([[0., 0., 1.0]], device=DEV)
    cam_world_z = 1.0 + 0.07                                              # camera 0.07 above the TCP
    c = torch.tensor([[[0.6 + dx, dy, cam_world_z + dz] for dx in (-.02, .02) for dy in (-.02, .02) for dz in (-.03, .03)]], device=DEV)
    det, centre, size = sensors.camera_bbox(c, tcp, torch.zeros(1, device=DEV), Rrp)
    assert det.all() and centre.abs().max() < 0.01 and (size > 0).all()
    det2, *_ = sensors.camera_bbox(c, tcp, torch.tensor([math.pi], device=DEV), Rrp)
    assert not det2.any()


def test_interface_format():
    cfg = Config(rehearsal=0.0, method='C', num_envs=3)
    env = Env(cfg, DEV)
    out = env.plan(rnd(3, cfg.action_dim))
    d = T.interface(cfg, out, env.p, env.v, env.a)
    K = cfg.samples + 1
    assert d['position'].shape == (3, K, 3) and d['orientation'].shape == (3, K, 4) and d['time'].shape == (K,)
    assert torch.allclose(d['orientation'].norm(dim=-1), torch.ones(3, K, device=DEV), atol=1e-5)
    assert torch.allclose(d['position'][:, 0], env.p[:, :3])


def test_gae_truncation_bootstraps():
    r = torch.zeros(3, 1)
    v = torch.zeros(3, 1)
    term = torch.zeros(3, 1, dtype=torch.bool)
    trunc = torch.tensor([[False], [True], [False]])
    fv = torch.tensor([[0.], [5.], [0.]])
    adv, _ = gae(r, v, term, trunc, fv, torch.zeros(1), 0.9, 1.0)
    assert abs(float(adv[1]) - 4.5) < 1e-6 and abs(float(adv[0]) - 0.9 * 4.5) < 1e-6
    adv2, _ = gae(r, v, trunc, torch.zeros_like(trunc), fv, torch.zeros(1), 0.9, 1.0)
    assert float(adv2[1]) == 0.0


def test_baseline_reaches_goal_without_table():
    cfg = Config(rehearsal=0.0, stage='1', num_envs=256)
    ev = E.evaluate(cfg, E.baseline_actor(E.MinJerk(online=True)), DEV, 256, 1)['summary']
    assert ev['success_rate'] > 0.95 and ev['violation_rate'] < 0.01


# ---------------------------------------------------------------- scenes S1-S4, variants (2026-12-24, second version)
def test_initial_states_within_limits_and_recoverable():
    cfg = Config(rehearsal=0.0, stage='4', num_envs=4096)
    env = Env(cfg, DEV, seed=5)
    for x, o in ((env.v, 1), (env.a, 2)):
        assert (T.group_norms(x) <= torch.tensor(T.limit_table(cfg)[o], device=DEV) * (1 + 1e-6)).all()
    # horizontal speed after driving the acceleration to zero at the jerk limit stays within the limit
    vh, ah = env.v[:, :2].norm(dim=-1), env.a[:, :2].norm(dim=-1)
    assert (vh + ah ** 2 / (2 * cfg.j_h) <= cfg.v_h).all()
    assert env.start_ok.float().mean() > 0.99


def test_velocity_modes_point_as_defined():
    cfg = Config(rehearsal=0.0, stage='3b', num_envs=4096, init_acc=False)
    env = Env(cfg, DEV, seed=6)
    to = env.goal[:, :2] - env.p[:, :2]
    vm, v = env.vel_mode, env.v[:, :2]
    cos = lambda a, b: (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1)).clamp_min(1e-9)
    assert (cos(v, to)[vm == 0] > 0.999).all() and (cos(v, to)[vm == 2] < -0.999).all()
    assert (cos(v, to)[vm == 1].abs() < 1e-3).all()
    assert (cos(v, env.edge_n)[vm == 3] > 0.999).all()                     # edge_n points into the table
    assert (cos(v, env.edge_n)[vm == 4].abs() < 1e-3).all()
    assert set(vm[env.edge_start].tolist()) <= {3, 4} and env.edge_start.float().mean() > 0.4


def _at_goal(cfg, vel):
    env = Env(cfg, DEV, seed=0)
    env.p = env.goal.clone()
    env.v = torch.cat((vel(env), torch.zeros(env.N, 1, device=DEV)), -1)
    env.a.zero_()
    env.prev_phi = env._phi(env.p)
    return env


def test_pass_success_needs_speed_and_direction():
    cfg = Config(rehearsal=0.0, stage='2d', num_envs=64, pass_share=1.0)
    Z = lambda env: torch.zeros(env.N, cfg.action_dim, device=DEV)
    for vel, expect in ((lambda e: e.goal_vel, True), (lambda e: torch.zeros_like(e.goal_vel), False),
                        (lambda e: -e.goal_vel, False)):
        env = _at_goal(cfg, vel)
        reach = env._reached(env.p[:, None], env.v[:, None])[:, 0]
        assert bool(reach.all()) == expect and bool(reach.any()) == expect


def test_departure_continues_after_pass():
    cfg = Config(rehearsal=0.0, stage='3c', num_envs=256, pass_share=1.0, edge_start_share=0.0, method='C')
    env = _at_goal(cfg, lambda e: e.goal_vel)
    env.prev_plan = None
    import evaluate as E_
    b = E_.MinJerk(online=True)
    _, r, te, tr, info = env.execute(b.plan(env))
    assert not te.any() and info['departing'].all()                        # passed, not finished
    T_d = env.depart_T.clone()
    steps, done = 1, te.clone()
    ok = torch.zeros(256, dtype=torch.bool, device=DEV)
    while not done.all() and steps < 30:
        _, r, te, tr, info = env.execute(b.plan(env))
        new = te & ~done
        ok |= new & (info['reason'] == 1)
        t_end = steps * cfg.replan + (info['end'] + 1) * cfg.sample_dt
        assert (t_end[new & (info['reason'] == 1)] >= (T_d[new & (info['reason'] == 1)] - 1e-4)).all()
        done |= te | tr
        steps += 1
    assert ok.float().mean() > 0.5


def test_b_variants_respect_limits_and_shapes():
    for mode, dim in (('full', 12), ('zero_acc', 8), ('dynamic', 12), ('residual', 12)):
        cfg = Config(rehearsal=0.0, method='B', b_mode=mode, stage='2c', num_envs=512)
        env = Env(cfg, DEV, seed=2)
        assert cfg.action_dim == dim
        out = env.plan(rnd(512, dim, seed=3))
        ok = ~out['fallback']
        for x, o in ((out['v'], 1), (out['a'], 2), (out['j'], 3)):
            assert (T.group_norms(x)[ok] <= torch.tensor(T.limit_table(cfg)[o], device=DEV) * (1 + 1e-4)).all(), mode
        if mode == 'zero_acc':                                             # actor's terminal a = 0 (no blending)
            act = env.planner.actor_params(rnd(512, dim, seed=3).clamp(-1, 1), env.p, env.v, env.a)
            assert act[2].abs().max() == 0
        if mode == 'residual':
            z = env.plan(torch.zeros(512, 12, device=DEV))
            assert (z['lam'] > 0.999).float().mean() > 0.9                   # the reference itself is feasible


def test_c0_tail_follows_braking_law_and_limits():
    cfg = Config(rehearsal=0.0, method='C', c_mode='single', stage='2c', num_envs=256)
    env = Env(cfg, DEV, seed=4)
    out = env.plan(rnd(256, 4, seed=5))
    seq = out['params']
    assert seq.shape == (256, 10, 4)
    P, V, A, _ = T.jerk_rollout(env.p, env.v, env.a, seq, 0.1, torch.tensor([0.1, 0.2], device=DEV))
    j1 = (-V[:, 0] / cfg.brake_tau - A[:, 0]) / T.C0_GAIN_T
    assert torch.allclose(seq[:, 1], j1, atol=1e-4)
    ok = ~out['fallback']
    for x, o in ((out['v'], 1), (out['a'], 2), (out['j'], 3)):
        assert (T.group_norms(x)[ok] <= torch.tensor(T.limit_table(cfg)[o], device=DEV) * (1 + 1e-4)).all()


def test_aux_terms_recorded_separately():
    cfg = Config(rehearsal=0.0, method='C', aux_prediction=True, stage='3b', num_envs=64)
    env = Env(cfg, DEV, seed=1)
    _, r, *_, info = env.step(rnd(64, cfg.action_dim))
    keys = set(info['parts'])
    assert {'aux_progress', 'aux_penetration', 'aux_jerk', 'aux_interference', 'aux_violation'} <= keys
    assert torch.allclose(r, sum(info['parts'].values()), atol=1e-5)


# ---------------------------------------------------------------- third version: per-group lam, rehearsal
def test_group_lam_keeps_translation_when_yaw_binds():
    """Large yaw request, small translation request: with one lam per group the translation is used as it is."""
    for mode, expect_full in (('group', True), ('common', False)):
        cfg = Config(rehearsal=0.0, method='C', lam_mode=mode, num_envs=8)
        pl = T.Planner(cfg, DEV)
        z = torch.zeros(8, 4, device=DEV)
        act = torch.zeros(8, cfg.action_dim, device=DEV).view(8, cfg.jerk_segments, 4)
        act[..., 0] = 0.05                                                  # small x jerk
        act[..., 3] = 1.0                                                   # full yaw jerk for 1 s: infeasible
        out = pl.plan(act.flatten(1), z, z, z, z)
        assert (out['lam_groups'][:, 2] < 0.9).all()
        assert bool((out['lam_groups'][:, 0] > 0.999).all()) == expect_full
        for x, o in ((out['v'], 1), (out['a'], 2), (out['j'], 3)):
            assert (T.group_norms(x) <= torch.tensor(T.limit_table(cfg)[o], device=DEV) * (1 + 1e-4)).all()


def test_rehearsal_mixes_earlier_stages_per_lane():
    cfg = Config(rehearsal=0.3, stage='3a', num_envs=4096)
    env = Env(cfg, DEV, seed=0)
    for _ in range(6):                                                      # several resets: several earlier stages
        env.reset(torch.ones(4096, dtype=torch.bool, device=DEV))
        no_table = (~env.has_table).float().mean()
        assert 0.15 < float(no_table) < 0.45
    env2 = Env(replace(cfg, num_envs=256, rehearsal=0.0), DEV, seed=1)                  # evaluation setting
    assert env2.has_table.all()


def test_old_runs_load_with_common_lam():
    import json, tempfile, os
    d = tempfile.mkdtemp()
    json.dump({'method': 'B'}, open(os.path.join(d, 'config.json'), 'w'))
    c = Config.load(os.path.join(d, 'config.json'))
    assert c.lam_mode == 'common' and c.rehearsal == 0.0


def test_yaw_follows_safe_plan_without_yaw_goal():
    cfg = Config(rehearsal=0.0, method='A', stage='1', num_envs=64, stage1_yaw_hold=False)
    env = Env(cfg, DEV, seed=0)
    env.v[:, 3] = 0.5
    act = torch.zeros(64, cfg.action_dim, device=DEV); act[:, 3] = 1.0
    pl = env.plan(act)
    assert (pl['lam_groups'][:, 2] == 0).all() and (pl['lam_groups'][:, 0] > 0.99).all()
    env2 = Env(replace(cfg, stage='2a'), DEV, seed=0)
    assert (env2.plan(act)['lam_groups'][:, 2] > 0).all()


def test_stage1_holds_start_yaw():
    env = Env(Config(rehearsal=0.0, stage='1', num_envs=256), DEV, seed=0)
    assert env.yaw_goal.all()
    assert torch.allclose(env.goal[:, 3], env.p[:, 3], atol=1e-6)
    env2 = Env(Config(rehearsal=0.0, stage='2a', num_envs=256), DEV, seed=0)
    assert (traj_wrap_abs := (env2.goal[:, 3] - env2.p[:, 3]).abs()).max() > 0.5
    assert not Config(stage1_yaw_hold=False).flags()['yaw_goal']


def test_pass_velocity_potential_only_on_pass_lanes():
    env = Env(Config(rehearsal=0.0, stage='2d', num_envs=512), DEV, seed=0)
    p = env.goal.clone(); v = torch.zeros(512, 4, device=DEV)
    phi_still, phi_matched = env._phi(p, v), env._phi(p, torch.cat((env.goal_vel, v[:, :1]), -1))
    pm = env.pass_mode
    assert pm.any() and (~pm).any()
    assert torch.allclose(phi_still[~pm], phi_matched[~pm]) and (phi_matched[pm] > phi_still[pm] + 0.05).all()
    assert torch.allclose(phi_matched[pm], torch.zeros_like(phi_matched[pm]), atol=1e-5)


if __name__ == '__main__':
    import time
    names = [k for k in list(globals()) if k.startswith('test_')]
    failed = []
    for n in names:
        t0 = time.perf_counter()
        try:
            globals()[n]()
            print(f'ok   {n} ({time.perf_counter() - t0:.1f}s)', flush=True)
        except Exception as e:  # report every failure, then exit non-zero
            failed.append(n)
            print(f'FAIL {n}: {type(e).__name__} {e}', flush=True)
    print(f'{len(names) - len(failed)}/{len(names)} tests passed on {DEV}')
    sys.exit(1 if failed else 0)
