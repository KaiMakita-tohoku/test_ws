"""Unit tests (plain asserts). Usage: python tests/test_core.py [cpu|cuda]"""
import math
import sys
from dataclasses import replace
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ee_traj import trajectory as traj  # noqa: E402
from ee_traj.baselines import potential, straight  # noqa: E402
from ee_traj.config import Config  # noqa: E402
from ee_traj.env import EETrajectoryEnv  # noqa: E402
from ee_traj.evaluate import evaluate  # noqa: E402
from ee_traj.geometry import (FAR, SHAPES, distance, overlap, random_shapes, ray_cast, rotate,  # noqa: E402
                              transform, wrap)

DEV = torch.device(sys.argv[1] if len(sys.argv) > 1 else ('cuda' if torch.cuda.is_available() else 'cpu'))
F = dict(dtype=torch.float32, device=DEV)
RESULTS = []


def test(fn):
    fn()
    RESULTS.append(fn.__name__)
    print('ok', fn.__name__, flush=True)
    return fn


def square(cx, cy, h):
    return torch.tensor([[cx - h, cy - h], [cx + h, cy - h], [cx + h, cy + h], [cx - h, cy + h]], **F)


@test
def geometry_known_cases():
    a = square(0, 0, 1)
    assert overlap(a, square(1.5, 0, 1)) and overlap(a, square(2.0, 0, 1))            # overlap, touching
    assert not overlap(a, square(2.01, 0, 1))
    assert abs(float(distance(a, square(3, 0, 1))) - 1.0) < 1e-6
    assert abs(float(distance(a, square(3, 3, 1))) - math.sqrt(2)) < 1e-5
    assert float(distance(a, square(0.5, 0.5, 1))) == 0.0
    r = ray_cast(torch.zeros(1, 2, **F), torch.tensor([[[1., 0.], [0., 1.], [-1., 0.]]], **F),
                 square(3, 0, 1)[None, None], 5.0)
    assert torch.allclose(r, torch.tensor([[2.0, 5.0, 5.0]], **F))


@test
def shapes_are_convex_and_sized():
    g = torch.Generator(device=DEV).manual_seed(1)
    parts, valid, kind, radius = random_shapes(4096, SHAPES, (0.1, 0.4), 12, g, **F)
    assert set(kind.unique().tolist()) == set(range(len(SHAPES)))
    P = parts[valid]
    e = P.roll(-1, -2) - P
    cr = e[..., 0] * e.roll(-1, -2)[..., 1] - e[..., 1] * e.roll(-1, -2)[..., 0]
    assert ((cr >= -1e-6).all(-1) | (cr <= 1e-6).all(-1)).all(), 'non-convex part'
    assert (radius <= 0.4 / 2 * math.sqrt(2) + 1e-5).all() and (radius > 0.04).all()
    assert (parts[~valid] == FAR).all()


@test
def sat_matches_sampling():
    """Overlap agrees with a dense point-in-polygon sampling on random convex pairs (where the sampling is
    conclusive) and distance is 0 exactly on overlaps."""
    g = torch.Generator(device=DEV).manual_seed(2)
    A, va, _, _ = random_shapes(2000, ('rect', 'circle', 'trapezoid'), (0.1, 0.3), 12, g, **F)
    B, vb, _, _ = random_shapes(2000, ('rect', 'ellipse', 'trapezoid'), (0.1, 0.3), 12, g, **F)
    pa = torch.cat((torch.rand(2000, 2, generator=g, **F) * 0.5, torch.rand(2000, 1, generator=g, **F) * 6), -1)
    A, B = transform(pa, A[:, 0]), B[:, 0]
    ov = overlap(A, B)
    d = distance(A, B)
    assert (d[ov] == 0).all() and (d[~ov] > 0).all()
    # sampling: points of A's area inside B
    w = torch.rand(2000, 400, 12, generator=g, **F) ** 4
    pts = (w / w.sum(-1, keepdim=True)) @ A                                     # inside A
    e = B.roll(-1, -2) - B
    rel = pts[:, :, None] - B[:, None]
    cr = e[:, None, :, 0] * rel[..., 1] - e[:, None, :, 1] * rel[..., 0]
    inside = ((cr >= 0).all(-1) | (cr <= 0).all(-1)).any(-1)
    assert (ov | ~inside).all(), 'sampled overlap missed by SAT'
    assert (ov.float().mean() > 0.1) and (ov.float().mean() < 0.9)


def limits_hold(cfg, out, pose, vel):
    dt = cfg.sample_dt
    v = out['velocity']
    prev = torch.cat((vel[:, None], v[:, :-1]), 1)
    acc = (v - prev) / dt
    tol = 1 + 1e-4
    assert (v[..., :2].norm(dim=-1) <= cfg.v_max * tol).all()
    assert (v[..., 2].abs() <= cfg.w_max * tol).all()
    assert (acc[..., :2].norm(dim=-1) <= cfg.a_max * tol).all(), float(acc[..., :2].norm(dim=-1).max())
    assert (acc[..., 2].abs() <= cfg.alpha_max * tol).all()
    p = torch.cat((pose[:, None], out['position']), 1)
    assert torch.allclose(torch.diff(p, dim=1), v * dt, atol=1e-5), 'position is not the integral of velocity'


@test
def trajectory_limits_and_continuity():
    g = torch.Generator(device=DEV).manual_seed(3)
    for mode in 'ABC':
        cfg = Config(action_mode=mode)
        n = 4096
        pose = torch.cat((torch.randn(n, 2, generator=g, **F), (torch.rand(n, 1, generator=g, **F) * 2 - 1) * math.pi), -1)
        vel = torch.randn(n, 3, generator=g, **F)
        vel = torch.cat((traj._clip_norm(vel[:, :2], cfg.v_max), vel[:, 2:].clamp(-cfg.w_max, cfg.w_max)), -1)
        for scale in (0.3, 1.0, 5.0):                                            # includes clipped actions
            a = torch.randn(n, traj.action_dim(cfg), generator=g, **F) * scale
            out = traj.plan(cfg, a, pose, vel)
            limits_hold(cfg, out, pose, vel)
            assert out['position'].shape == (n, cfg.samples, 3)


@test
def feasible_reference_passes_unchanged():
    cfg = Config()
    n, K, dt = 256, cfg.samples, cfg.sample_dt
    g = torch.Generator(device=DEV).manual_seed(4)
    pose = torch.cat((torch.randn(n, 2, generator=g, **F), (torch.rand(n, 1, generator=g, **F) * 2 - 1) * math.pi), -1)
    vel = torch.cat((torch.rand(n, 2, generator=g, **F) * 0.2, torch.rand(n, 1, generator=g, **F) * 0.5), -1)
    acc = torch.cat((torch.rand(n, 2, generator=g, **F) * 0.1, torch.rand(n, 1, generator=g, **F) * 0.5), -1)
    # speeds stay below 0.43 m/s and 1.0 rad/s, accelerations below the limits: feasible
    v = vel[:, None] + acc[:, None] * dt * torch.arange(1, K + 1, **F)[None, :, None]
    ref = pose[:, None] + torch.cumsum(v * dt, 1)                                  # feasible by construction
    p, vv = traj.feasible(cfg, ref, pose, vel)
    assert torch.allclose(p, ref, atol=1e-4) and torch.allclose(vv, v, atol=1e-3)


@test
def compiled_filter_matches_eager():
    if DEV.type != 'cuda':
        return
    from ee_traj.env import _compiled_filter
    g = torch.Generator(device=DEV).manual_seed(14)
    for mode in 'ABC':
        cfg = Config(action_mode=mode)
        n = 4096
        pose = torch.cat((torch.randn(n, 2, generator=g, **F), (torch.rand(n, 1, generator=g, **F) * 2 - 1) * math.pi), -1)
        vel = torch.cat((traj._clip_norm(torch.randn(n, 2, generator=g, **F), cfg.v_max),
                         (torch.randn(n, 1, generator=g, **F)).clamp(-cfg.w_max, cfg.w_max)), -1)
        a = torch.randn(n, traj.action_dim(cfg), generator=g, **F) * 2
        e = traj.plan(cfg, a, pose, vel)
        c = traj.plan(cfg, a, pose, vel, _compiled_filter(cfg))
        limits_hold(cfg, c, pose, vel)
        dp = (e['position'] - c['position']).abs().max().item()
        dv = (e['velocity'] - c['velocity']).abs().max().item()
        assert dp < 1e-5 and dv < 1e-4, (mode, dp, dv)
        print(f'   {mode}: compiled vs eager max |dp| {dp:.1e} m, |dv| {dv:.1e}')


@test
def bezier_and_waypoint_properties():
    n = 64
    g = torch.Generator(device=DEV).manual_seed(5)
    pose = torch.cat((torch.randn(n, 2, generator=g, **F), (torch.rand(n, 1, generator=g, **F) * 2 - 1) * math.pi), -1)
    vel = torch.randn(n, 3, generator=g, **F) * 0.2
    c = Config(action_mode='C')
    a = torch.rand(n, 6, generator=g, **F) * 2 - 1
    ref = traj.reference(c, a, pose, vel)
    v_start = (ref[:, 0] - pose) / c.sample_dt
    assert (v_start - vel).abs().max() < 0.25 * c.sample_dt * 60, 'Bezier initial velocity != v0'
    # the end point is P3
    off = traj._local_offset(pose, a.view(-1, 2, 3), c.v_max * c.horizon, c.w_max * c.horizon)
    assert torch.allclose(ref[:, -1], pose + off[:, 1], atol=1e-5)
    b = Config(action_mode='B')
    a = torch.rand(n, 15, generator=g, **F) * 2 - 1
    ref = traj.reference(b, a, pose, vel)
    steps = traj._local_offset(pose, a.view(-1, 5, 3), b.v_max * b.horizon / 5, b.w_max * b.horizon / 5)
    nodes = pose[:, None] + steps.cumsum(1)
    assert torch.allclose(ref[:, 9::10], nodes, atol=1e-5), 'Hermite curve misses the waypoints'


@test
def receding_horizon_executes_generated_samples():
    for mode in 'ABC':
        cfg = Config(num_envs=512, action_mode=mode, stage=3)
        env = EETrajectoryEnv(cfg, DEV, seed=6)
        g = torch.Generator(device=DEV).manual_seed(7)
        for _ in range(15):
            pose, vel = env.pose.clone(), env.vel.clone()
            a = torch.rand(512, env.act_dim, generator=g, **F) * 2 - 1
            expect = traj.plan(cfg, a, pose, vel)
            obs, r, term, trunc, info = env.step(a)
            run = ~(term | trunc)
            M = cfg.executed
            assert torch.allclose(info['plan']['position'], expect['position'], atol=1e-5)  # compiled filter: rounding only
            assert torch.allclose(info['pose'][run, :2], info['plan']['position'][run, M - 1, :2], atol=1e-6)
            assert torch.allclose(wrap(info['pose'][run, 2] - expect['position'][run, M - 1, 2]),
                                  torch.zeros_like(info['pose'][run, 2]), atol=1e-5)
            assert torch.equal(env.vel[run], info['plan']['velocity'][run, M - 1])
            assert (env.pose[:, 2].abs() <= math.pi + 1e-6).all()
            # observation of the previous plan: first remaining point is the old plan at +0.1 s
            rest0 = obs[run, 10 + 2 * cfg.rays:12 + 2 * cfg.rays]
            want = rotate(-env.pose[run, 2], expect['position'][run, 2 * M - 1, :2] - env.pose[run, :2])
            assert torch.allclose(rest0, want, atol=2e-5)


@test
def yaw_wraps_continuously():
    cfg = Config(num_envs=4, action_mode='A', stage=2)
    env = EETrajectoryEnv(cfg, DEV, seed=8)
    env.pose[:] = torch.tensor([0., 0., math.pi - 0.05], **F)
    env.vel[:] = torch.tensor([0., 0., cfg.w_max], **F)
    env.goal[:] = torch.tensor([1., 0., -math.pi + 0.05], **F)
    env.prev_dist = env._distance(env.pose)
    obs, r, term, trunc, info = env.step(torch.tensor([[0., 0., 1.]] * 4, **F))
    assert (info['pose'][:, 2] < 0).all(), 'yaw did not wrap'
    # progress counts the 0.15 rad of rotation through +-pi as getting closer to the goal yaw
    assert (r > 0).all()


@test
def collision_between_samples_and_first_event():
    cfg = Config(num_envs=2, action_mode='A', stage=3, collision_substeps=4)
    env = EETrajectoryEnv(cfg, DEV, seed=9)
    env.obstacles[:] = FAR
    # thin wall crossing the path: x in [0.105, 0.110]; the fingertips (0.07 ahead of the EE) reach it
    wall = torch.tensor([[0.105, -1.], [0.110, -1.], [0.110, 1.], [0.105, 1.]], **F)
    env.obstacles[:, 0, :4] = wall
    env.obstacles[:, 0, 4:] = wall[-1]
    env.pose[:] = torch.tensor([0., 0., 0.], **F)
    env.vel[:] = torch.tensor([cfg.v_max, 0., 0.], **F)
    env.goal[:] = torch.tensor([2., 0., 0.], **F)
    env.prev_dist = env._distance(env.pose)
    obs, r, term, trunc, info = env.step(torch.tensor([[1., 0., 0.]] * 2, **F))
    assert (info['reason'] == 2).all() and term.all() and (r < -5).all()
    assert info['pose'][0, 0] <= 0.05 + 1e-6, 'episode must end at the first colliding interval'
    # dense and broad-phase checks agree on random scenes
    cfg = Config(num_envs=1024, stage=3)
    env = EETrajectoryEnv(cfg, DEV, seed=10)
    g = torch.Generator(device=DEV).manual_seed(11)
    cen = env.obstacles[:, 0].mean(-2)
    poses = torch.cat((cen[:, None] + torch.randn(1024, 20, 2, generator=g, **F) * 0.2,
                       torch.rand(1024, 20, 1, generator=g, **F) * 6), -1)
    a, b = env.collide(poses), env.collide(poses, dense=True)
    assert torch.equal(a, b) and a.any() and (~a).any()


@test
def base_lidar_sees_with_occlusion_in_ee_frame():
    cfg = Config(num_envs=1, action_mode='A', stage=3, sensor='base', lidar_rays=720, lidar_offset=0.)
    env = EETrajectoryEnv(cfg, DEV, seed=21)
    env.obstacles[:] = FAR
    def put(i, poly):
        env.obstacles[:, i, :4] = poly
        env.obstacles[:, i, 4:] = poly[-1]
    env.base[:] = torch.tensor([0., 0., 0.], **F)
    env.pose[:] = torch.tensor([0.5, 0., math.pi / 2], **F)              # EE 0.5 m ahead of the base, facing +y
    put(0, square(0.5, 0.6, 0.05))                                        # 0.55 m in front of the EE (EE +x)
    r = env.sense(env.pose)[0]
    # the base sees the square's face nearest the base (y = 0.55 for x near 0.5): the EE-frame sector 0
    assert abs(float(r[0]) - 0.55) < 0.01, r
    assert (r[1:-1] >= cfg.ray_range - 1e-6).all() or float(r[1:-1].min()) > 0.55
    # a wall between the base and the square hides it (the EE-centred virtual sensor would still see it)
    put(1, torch.tensor([[0.2, 0.15], [0.3, 0.15], [0.3, 1.5], [0.2, 1.5]], **F))
    r = env.sense(env.pose)[0]
    assert float(r[0]) >= cfg.ray_range - 1e-6, 'occluded obstacle must not be seen'
    assert float(r.min()) < cfg.ray_range, 'the occluding wall is seen'
    ee = replace(cfg, sensor='ee')
    env2 = EETrajectoryEnv(ee, DEV, seed=21)
    env2.obstacles[:] = env.obstacles
    env2.pose[:] = env.pose
    assert abs(float(env2.sense(env2.pose)[0, 0]) - 0.55) < 1e-4


@test
def base_follows_the_ee_within_limits():
    cfg = Config(num_envs=2, action_mode='A', stage=1, sensor='base', base_avoid=False)
    env = EETrajectoryEnv(cfg, DEV, seed=22)
    d0 = (env.pose[:, :2] - env.shoulder()).norm(dim=-1)
    assert torch.allclose(d0, torch.full_like(d0, cfg.base_distance), atol=1e-5)
    env.pose[:] = torch.tensor([0., 0., 0.], **F)
    env.base[:] = torch.tensor([-cfg.base_distance - cfg.base_shoulder, 0., 0.], **F)
    env.vel[:] = 0
    env.goal[:] = torch.tensor([3., 0., 0.], **F)
    env.prev_dist = env._distance(env.pose)
    for _ in range(30):                                                   # 3 s straight at full speed
        obs, r, term, trunc, info = env.step(torch.tensor([[1., 0., 0.]] * 2, **F))
        assert (env.base_vel[:, 0].abs() <= cfg.base_v_max + 1e-5).all()
    gap = (env.pose[:, :2] - env.shoulder()).norm(dim=-1)
    lag = cfg.v_max / cfg.base_k_v
    assert torch.allclose(gap, torch.full_like(gap, cfg.base_distance + lag), atol=0.02), gap
    assert env.base[:, 1].abs().max() < 1e-4 and obs.shape[1] == env.obs_dim
    rel = env.base_relative()
    assert torch.allclose(rel[:, 0], -gap / cfg.base_distance, atol=1e-4)


@test
def base_avoids_what_its_lidar_sees():
    # the EE passes 0.22 m beside a post; the 0.68 m wide base behind it would hit the post unless it steers
    out = {}
    for avoid in (False, True):
        cfg = Config(num_envs=2, action_mode='A', stage=3, sensor='base', base_avoid=avoid)
        env = EETrajectoryEnv(cfg, DEV, seed=26, record_metrics=True)
        env.obstacles[:] = FAR
        post = square(1.2, 0.3, 0.08)
        env.obstacles[:, 0, :4] = post
        env.obstacles[:, 0, 4:] = post[-1]
        env.pose[:] = torch.tensor([0., 0., 0.], **F)
        env.base[:] = torch.tensor([-cfg.base_distance - cfg.base_shoulder, 0., 0.], **F)
        env.base_vel[:] = 0
        env.vel[:] = 0
        env.goal[:] = torch.tensor([3., 0., 0.], **F)
        env.prev_dist = env._distance(env.pose)
        env.observe()
        reasons, vmin, gap = [], 0., 0.
        for _ in range(45):
            gap = max(gap, float((env.pose[:, :2] - env.shoulder()).norm(dim=-1).max()))
            obs, r, term, trunc, info = env.step(torch.tensor([[1., 0., 0.]] * 2, **F))
            vmin = min(vmin, float(env.base_vel[:, 0].min()))
            if (term | trunc).any():
                reasons.append(int(info['reason'][0]))
                assert (r < -5).all()
                break
        out[avoid] = (reasons, gap, vmin)
    assert out[False][0] == [5], out        # without avoidance the base hits the post: the episode ends
    assert out[True][0] == [] and out[True][2] >= 0, out    # with it: no end, forward only
    assert out[True][1] < cfg.base_reach[1], out            # and the EE stays within reach


@test
def out_of_reach_ends_and_base_sectors():
    cfg = Config(num_envs=2, action_mode='A', stage=1, sensor='base', base_v_max=0.1)   # a base too slow to follow
    env = EETrajectoryEnv(cfg, DEV, seed=27)
    env.pose[:] = torch.tensor([0., 0., 0.], **F)
    env.base[:] = torch.tensor([-cfg.base_distance - cfg.base_shoulder, 0., 0.], **F)
    env.base_vel[:] = 0
    env.vel[:] = 0
    env.goal[:] = torch.tensor([3., 0., 0.], **F)
    env.prev_dist = env._distance(env.pose)
    env.observe()
    for k in range(30):
        obs, r, term, trunc, info = env.step(torch.tensor([[1., 0., 0.]] * 2, **F))
        if term.any():
            break
    assert (info['reason'] == 6).all() and (r < -5).all(), info['reason']
    # base sectors: a wall 0.3 m in front of the footprint shows in the front sector as 0.3 / base_obs_range
    cfg = Config(num_envs=1, action_mode='A', stage=3, sensor='base', base_memory=0)
    env = EETrajectoryEnv(cfg, DEV, seed=28)
    env.obstacles[:] = FAR
    wall = torch.tensor([[0.398, -1.], [0.5, -1.], [0.5, 1.], [0.398, 1.]], **F)
    env.obstacles[:, 0, :4] = wall
    env.obstacles[:, 0, 4:] = wall[-1]
    env.base[:] = torch.tensor([0., 0., 0.], **F)
    env.pose[:] = torch.tensor([0.25, 0., 0.], **F)
    env.lidar()
    sec = env.base_sectors()[0]
    assert abs(float(sec[0]) * cfg.base_obs_range - 0.3) < 2e-3 and float(sec[8]) == 1.0, sec


@test
def lidar_field_and_wrist_camera():
    cfg = Config(num_envs=1, action_mode='A', stage=3, sensor='base', camera=True, lidar_offset=0.)
    env = EETrajectoryEnv(cfg, DEV, seed=23)
    env.obstacles[:] = FAR
    def put(i, poly):
        env.obstacles[:, i, :4] = poly
        env.obstacles[:, i, 4:] = poly[-1]
    env.base[:] = torch.tensor([0., 0., 0.], **F)
    env.pose[:] = torch.tensor([-0.4, 0., math.pi], **F)                  # EE behind the base, facing backwards
    put(0, square(-0.9, 0.3, 0.05))
    assert (env.sense(env.pose)[0] >= cfg.ray_range - 1e-6).all(), 'behind the base: outside the LiDAR field'
    half = math.tan(cfg.camera_fov / 2)
    env.object[:] = torch.tensor([-0.9, 0., 0.], **F)                     # 0.5 m straight ahead of the EE
    vis, centre, width = env.camera()[0].tolist()
    assert vis == 1 and abs(centre) < 1e-5 and abs(width - cfg.object_size / 0.5 / half) < 1e-5
    env.object[:] = torch.tensor([-0.9, -0.1, 0.], **F)                   # to the EE's left (EE faces -x)
    vis, centre, _ = env.camera()[0].tolist()
    assert vis == 1 and abs(centre - 0.1 / 0.5 / half) < 1e-5
    for deg, seen in ((20, True), (30, False), (-20, True), (-30, False)):  # field edge +-24.4 deg
        a = math.pi + math.radians(deg)
        env.object[:] = torch.tensor([-0.4 + 0.5 * math.cos(a), 0.5 * math.sin(a), 0.], **F)
        assert bool(env.camera()[0, 0]) == seen, deg
    env.object[:] = torch.tensor([-2.1, 0., 0.], **F)                     # beyond camera_range
    assert env.camera()[0, 0] == 0
    env.object[:] = torch.tensor([-0.9, 0., 0.], **F)
    put(1, square(-0.6, 0., 0.03))                                        # an obstacle on the line of sight
    assert env.camera()[0].tolist() == [0., 0., 0.]
    env.pose[:] = torch.tensor([-0.4, 0., 0.], **F)                       # facing away
    assert env.camera()[0, 0] == 0
    assert env.observe().shape[1] == env.obs_dim
    # known object position error: a per-episode offset; the camera uses the true object
    noisy = EETrajectoryEnv(replace(cfg, num_envs=4096, object_noise=0.05), DEV, seed=24)
    off = noisy.object_offset
    assert abs(float(off.std()) - 0.05) < 0.003 and torch.equal(noisy.object_offset, off)
    # the base starts clear of the obstacles
    big = EETrajectoryEnv(replace(cfg, num_envs=4096), DEV, seed=25)
    fp = transform(big.base, big.base_shape[None])
    assert not overlap(fp[:, None], big.obstacles).any()


@test
def success_and_bounds():
    cfg = Config(num_envs=2, action_mode='A', stage=1)
    env = EETrajectoryEnv(cfg, DEV, seed=12)
    env.pose[:] = torch.tensor([0., 0., 0.], **F)
    env.vel[:] = torch.tensor([cfg.v_max, 0., 0.], **F)
    env.goal[:] = torch.tensor([0.03, 0., 1.], **F)       # yaw ignored in stage 1
    env.prev_dist = env._distance(env.pose)
    obs, r, term, trunc, info = env.step(torch.tensor([[1., 0., 0.]] * 2, **F))
    assert (info['reason'] == 1).all() and (r > 9).all(), 'passing through the goal at speed counts'
    env.pose[:] = torch.tensor([cfg.bound - 0.01, 0., 0.], **F)
    env.vel[:] = torch.tensor([cfg.v_max, 0., 0.], **F)
    env.goal[:] = torch.tensor([0., 1., 0.], **F)
    env.prev_dist = env._distance(env.pose)
    obs, r, term, trunc, info = env.step(torch.tensor([[1., 0., 0.]] * 2, **F))
    assert (info['reason'] == 3).all()


@test
def spawn_and_partial_reset():
    cfg = Config(num_envs=4096, stage=3)
    env = EETrajectoryEnv(cfg, DEV, seed=13)
    start = torch.stack((env.pose, env.goal), 1)
    assert not env.collide(start).any(), 'obstacle overlaps the gripper at start or goal'
    assert (env.clearance(start) >= cfg.spawn_clearance - 1e-5).all()
    present = (env.obstacles[:, ::2, 0, 0] < FAR / 2).sum(-1)
    assert present.min() >= 1 and present.max() <= cfg.obstacles[1]
    assert ((env.goal[:, :2] - env.pose[:, :2]).norm(dim=-1) >= cfg.goal_distance[0] - 1e-5).float().mean() > 0.99
    before = (env.pose.clone(), env.obstacles.clone())
    mask = torch.zeros(4096, dtype=torch.bool, device=DEV)
    mask[::2] = True
    env.reset(mask)
    assert torch.equal(env.pose[1::2], before[0][1::2]) and torch.equal(env.obstacles[1::2], before[1][1::2])
    assert not torch.equal(env.pose[::2], before[0][::2])
    s1 = EETrajectoryEnv(replace(cfg, stage=1), DEV, seed=13)
    assert (s1.obstacles == FAR).all()


@test
def baselines_reach_goals():
    cfg = Config(action_mode='A', stage=1)
    ev = evaluate(cfg, lambda env, obs: straight(env), DEV, 256, 20_000)
    assert ev['summary']['success_rate'] > 0.97, ev['summary']
    s = ev['summary']
    assert s['speed_max'] <= cfg.v_max * (1 + 1e-4) and s['acc_max'] <= cfg.a_max * (1 + 1e-4)
    ev3 = evaluate(replace(cfg, stage=3), lambda env, obs: potential(env), DEV, 256, 20_000)
    ev3s = evaluate(replace(cfg, stage=3), lambda env, obs: straight(env), DEV, 256, 20_000)
    print('   straight stage1', round(s['success_rate'], 3), '| stage3 straight', round(ev3s['summary']['success_rate'], 3),
          'collision', round(ev3s['summary']['collision_rate'], 3), '| potential', round(ev3['summary']['success_rate'], 3),
          'collision', round(ev3['summary']['collision_rate'], 3))


if __name__ == '__main__':
    print(f'all {len(RESULTS)} tests passed on {DEV}')
