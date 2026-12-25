"""Batched GPU environment for receding-horizon EE trajectory generation in SE(2).

Per policy step: observe -> actor -> trajectory over the horizon -> execute its first `replan` seconds
(executed motion is exactly the generated samples, piecewise constant velocity) -> collision / success
checks on the executed part -> reward -> automatic reset of finished lanes.

Scene: tables (the EE moves above them: no collision, not sensed), one object on a table, obstacles (the EE
collides with them; they are sensed). The sensor and the geometric truth are separate: the actor sees only
ranges and hit masks per EE-centred sector; collision and success use the true polygons.

Sensor 'base' (the robot's setup: the EE carries no LiDAR): a mobile base follows the EE as a unicycle with a
simple controller (speed and acceleration limits); its LiDAR casts rays from the base, so obstacles hidden
behind others are not seen; the hit points are moved into the EE frame (base-EE relative pose from the
kinematics) and binned into the sectors. The base-EE relative pose is observed too. The base does not end the
episode; its overlap with obstacles and the EE reach are reported as metrics. Sensor 'ee' is the earlier
EE-centred virtual sensor (not available on the robot).
"""
import math

import torch

from . import trajectory as traj
from .geometry import (FAR, distance, gripper_parts, overlap, random_shapes, ray_cast, rotate, transform,
                       wrap)

REASONS = ('running', 'success', 'collision', 'out_of_bounds', 'timeout', 'base_collision', 'out_of_reach')
PLAN_POINTS = 9          # remaining part of the previous plan in the observation (every `replan`)


_COMPILED = {}


def _compiled_filter(cfg):
    """One compiled filter per set of limits (compiling takes about a minute)."""
    key = (cfg.samples, cfg.sample_dt, cfg.v_max, cfg.w_max, cfg.a_max, cfg.alpha_max)
    if key not in _COMPILED:
        _COMPILED[key] = torch.compile(lambda ref, pose, vel: traj.feasible(cfg, ref, pose, vel), dynamic=True)
    return _COMPILED[key]


_RAY_CAST = {}
_AVOID = {}


def avoid_command(pts, valid, bearing, v_des, footprint, margin, look, k_w, v_max, w_max, a_max, headings=33,
                  span=2.0, swing_time=0.5):
    """Base command from the scan (a simple direction-of-travel method, as a base's local planner would do).
    pts [N, P, 2] scan points in the base frame, valid [N, P], bearing [N] of the EE seen from the base,
    v_des [N] the follower's forward speed. Among `headings` relative headings in [-span, span] rad, the free
    ones have no point in the corridor ahead of the base origin (length `look`, half width footprint half
    width + margin); the base turns towards the free heading nearest to the EE bearing and its speed is
    capped by braking (a_max) to stop `margin` before the nearest point in front of the footprint, and its
    yaw rate is capped so that the body's swing over swing_time does not reach the points alongside it.
    Points already within the margin of the footprint are ignored. Returns v, w, stuck (no heading free)."""
    x0, x1, hw = footprint
    dev, dt_ = pts.device, pts.dtype
    phi = torch.linspace(-span, span, headings, device=dev, dtype=dt_)          # H
    px, py = pts[..., 0], pts[..., 1]
    dx = torch.clamp(torch.maximum(x0 - px, px - x1), min=0)
    dy = torch.clamp(py.abs() - hw, min=0)
    use = valid & (torch.sqrt(dx * dx + dy * dy) > margin)                      # N, P
    cx = torch.cos(phi)[None, :, None] * px[:, None] + torch.sin(phi)[None, :, None] * py[:, None]   # N, H, P
    cy = -torch.sin(phi)[None, :, None] * px[:, None] + torch.cos(phi)[None, :, None] * py[:, None]
    blocked = (use[:, None] & (cx > 0) & (cx < look) & (cy.abs() < hw + margin)).any(-1)              # N, H
    err = torch.abs(torch.remainder(phi[None] - bearing[:, None] + math.pi, 2 * math.pi) - math.pi)
    err = torch.where(blocked, torch.full_like(err, 1e3), err)
    best = err.argmin(-1)
    stuck = blocked.all(-1)
    target = torch.where(stuck, bearing, phi[best])
    w = (k_w * target).clamp(-w_max, w_max)
    # turning swings the body sideways: a point alongside it at lever x moves laterally by about x * angle
    # (left turn: points behind the origin go right, points ahead go left). Cap the angle over swing_time.
    along = use & (px > x0 - margin) & (px < x1 + margin)
    side = py.abs() - hw - margin
    lever = px.abs().clamp_min(0.05)
    lim = torch.where(along & (side > -1e-6), side.clamp_min(0) / lever, torch.full_like(px, 1e3))
    left_hit = ((py < 0) & (px < 0)) | ((py > 0) & (px > 0))        # threatened by a left turn
    w_left = torch.where(left_hit, lim, torch.full_like(lim, 1e3)).amin(-1) / swing_time
    w_right = torch.where(~left_hit, lim, torch.full_like(lim, 1e3)).amin(-1) / swing_time
    w = torch.minimum(torch.maximum(w, -w_right), w_left)
    ahead = use & (py.abs() < hw + margin) & (px > x1)
    d = torch.where(ahead, px - x1 - margin, torch.full_like(px, 1e3)).amin(-1).clamp_min(0)
    v = torch.minimum(v_des * torch.cos(target).clamp_min(0), torch.sqrt(2 * a_max * d)).clamp(0, v_max)
    return torch.where(stuck, 0., v), w, stuck


def _compiled_avoid():
    if 'f' not in _AVOID:
        _AVOID['f'] = torch.compile(avoid_command, dynamic=True)
    return _AVOID['f']


def _compiled_ray_cast():
    """The base LiDAR casts many rays; compiled, the elementwise ops fuse (about 14x faster, ~2e-6 m apart)."""
    if 'f' not in _RAY_CAST:
        _RAY_CAST['f'] = torch.compile(ray_cast, dynamic=True)
    return _RAY_CAST['f']


class EETrajectoryEnv:
    def __init__(self, cfg, device, seed=None, record_metrics=False):
        self.cfg, self.device = cfg.check(), torch.device(device)
        self.N, self.K, self.M = cfg.num_envs, cfg.samples, cfg.executed
        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(cfg.seed if seed is None else seed)
        self.record_metrics = record_metrics
        f = dict(dtype=torch.float32, device=self.device)
        self.f = f
        self.grip = gripper_parts(cfg, **f)                                   # 3, 4, 2
        self.grip_radius = float(self.grip.norm(dim=-1).max())
        ang = torch.arange(cfg.rays, **f) * (2 * math.pi / cfg.rays)
        self.ray_dirs = torch.stack((ang.cos(), ang.sin()), -1)                # R, 2 (EE frame)
        self.act_dim = traj.action_dim(cfg)
        self.filter_fn = None
        self.lidar_cast = ray_cast
        self.avoid_fn = avoid_command
        if cfg.compile_filter and self.device.type == 'cuda':
            self.filter_fn = _compiled_filter(cfg)
            self.lidar_cast = _compiled_ray_cast()
            self.avoid_fn = _compiled_avoid()
        self.obs_dim = 3 + 5 + 2 + 2 * cfg.rays + 3 * PLAN_POINTS + self.act_dim + (4 if cfg.sensor == 'base' else 0)
        la = (torch.arange(cfg.lidar_rays, **f) + 0.5) / cfg.lidar_rays * cfg.lidar_fov - cfg.lidar_fov / 2
        self.lidar_dirs = torch.stack((la.cos(), la.sin()), -1)               # L, 2 (base frame)
        x0, x1, hw = cfg.base_footprint
        self.base_shape = torch.tensor([[x0, -hw], [x1, -hw], [x1, hw], [x0, hw]], **f)
        self.obs_dim += 3 if cfg.camera else 0
        self.obs_dim += cfg.base_obs_sectors if cfg.sensor == 'base' else 0
        self.O = cfg.obstacles[1]
        N, V = self.N, cfg.polygon_vertices
        self.pose = torch.zeros(N, 3, **f)
        self.vel = torch.zeros(N, 3, **f)
        self.base = torch.zeros(N, 3, **f)                                    # base pose (x, y, yaw)
        self.base_vel = torch.zeros(N, 2, **f)                                # forward speed, yaw rate
        Km = cfg.base_memory
        self.scan_mem = torch.zeros(N, Km, (cfg.lidar_rays + 1) // 2, 2, **f)  # past scan points (world)
        self.scan_mem_ok = torch.zeros(N, Km, (cfg.lidar_rays + 1) // 2, dtype=torch.bool, device=self.device)
        self.goal = torch.zeros(N, 3, **f)
        self.obstacles = torch.full((N, 2 * self.O, V, 2), FAR, **f)
        self.tables = torch.full((N, 2 * cfg.tables, V, 2), FAR, **f)
        self.object = torch.zeros(N, 3, **f)
        self.object_offset = torch.zeros(N, 2, **f)                           # error of the known object position
        self.prev_plan = torch.zeros(N, self.K, 3, **f)
        self.prev_action = torch.zeros(N, self.act_dim, **f)
        self.steps = torch.zeros(N, dtype=torch.long, device=self.device)
        self.metric_names = ('path', 'speed_sum', 'speed_max', 'omega_sum', 'omega_max', 'acc_max', 'alpha_max',
                             'jerk_sum', 'jerk_max', 'min_clearance', 'replan_jump_sum', 'replan_jump_max',
                             'pred_collision', 'pred_samples', 'violation_sum', 'deviation_sum', 'samples',
                             'base_collision', 'reach_out', 'base_stuck')
        self.metrics = torch.zeros(N, len(self.metric_names), **f)
        self.last_acc = torch.zeros(N, 3, **f)
        self.reset(torch.ones(N, dtype=torch.bool, device=self.device))

    # ------------------------------------------------------------------ scene
    def _rand(self, *shape):
        return torch.rand(*shape, generator=self.gen, **self.f)

    def _scene(self):
        """A full batch of new scenes (selected per lane by reset)."""
        c, N, f = self.cfg, self.N, self.f
        A = c.arena
        start = torch.cat(((self._rand(N, 2) * 2 - 1) * A, (self._rand(N, 1) * 2 - 1) * math.pi), -1)
        # goal: distance and direction from the start; the first of 8 candidates inside the arena
        C = 8
        d = c.goal_distance[0] + (c.goal_distance[1] - c.goal_distance[0]) * self._rand(N, C)
        phi = self._rand(N, C) * 2 * math.pi
        cand = start[:, None, :2] + d[..., None] * torch.stack((phi.cos(), phi.sin()), -1)
        inside = (cand.abs() <= A).all(-1)
        first = torch.where(inside.any(-1), inside.float().argmax(-1), 0)
        gxy = cand[torch.arange(N, device=self.device), first].clamp(-A, A)
        goal = torch.cat((gxy, (self._rand(N, 1) * 2 - 1) * math.pi), -1)
        # tables and the object on the first table
        T = c.tables
        tparts, tvalid, _, _ = random_shapes(N * T, c.table_shapes, c.table_size, c.polygon_vertices, self.gen, **f)
        tpose = torch.cat(((self._rand(N * T, 2) * 2 - 1) * A, (self._rand(N * T, 1) * 2 - 1) * math.pi), -1)
        tworld = torch.where(tvalid[..., None, None], transform(tpose[:, None], tparts),
                             torch.full_like(tparts, FAR)).view(N, 2 * T, -1, 2)
        w = self._rand(N, c.polygon_vertices)
        w = w / w.sum(-1, keepdim=True)
        obj_xy = (w[..., None] * tworld[:, 0]).sum(1)                          # inside the convex first part
        obj = torch.cat((obj_xy, (self._rand(N, 1) * 2 - 1) * math.pi), -1)
        # obstacles (stage 3): per slot, the first valid of `spawn_candidates` placements
        O, Kc = self.O, c.spawn_candidates
        n = N * O * Kc
        parts, valid, _, radius = random_shapes(n, c.obstacle_shapes, c.obstacle_size, c.polygon_vertices,
                                                self.gen, **f)
        centre = (self._rand(n, 2) * 2 - 1) * A
        u = 0.3 + 0.4 * self._rand(n, 1)
        s0, g0 = start[:, :2].repeat_interleave(O * Kc, 0), gxy.repeat_interleave(O * Kc, 0)
        seg = g0 - s0
        perp = torch.stack((-seg[:, 1], seg[:, 0]), -1) / seg.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        on_path = s0 + u * seg + perp * (torch.randn(n, 1, generator=self.gen, **f) * 0.15)
        slot = torch.arange(O, device=self.device).repeat_interleave(Kc).repeat(N)
        use_path = (slot == 0) & (self._rand(n) < c.obstacle_on_path)
        centre = torch.where(use_path[:, None], on_path, centre)
        keep = radius + self.grip_radius + c.spawn_clearance
        ok = ((centre - s0).norm(dim=-1) > keep) & ((centre - g0).norm(dim=-1) > keep)
        base0 = None
        if c.sensor == 'base':                  # the base starts clear too (bounding circle of its footprint)
            heading = torch.atan2(gxy[:, 1] - start[:, 1], gxy[:, 0] - start[:, 0])     # the base faces the goal
            psi = heading + (self._rand(N) * 2 - 1) * c.base_init_yaw
            u = torch.stack((psi.cos(), psi.sin()), -1)
            origin = start[:, :2] - (c.base_distance + c.base_shoulder) * u
            base0 = torch.cat((origin, psi[:, None]), -1)
            x0, x1, hw = c.base_footprint
            fc = (origin + (x0 + x1) / 2 * u).repeat_interleave(O * Kc, 0)
            ok = ok & ((centre - fc).norm(dim=-1) > radius + math.hypot((x1 - x0) / 2, hw) + c.spawn_clearance)
        opose = torch.cat((centre, (self._rand(n, 1) * 2 - 1) * math.pi), -1)
        oworld = torch.where(valid[..., None, None], transform(opose[:, None], parts), torch.full_like(parts, FAR))
        ok = ok.view(N, O, Kc)
        pick = torch.where(ok.any(-1), ok.float().argmax(-1), 0)                # N, O
        oworld = oworld.view(N, O, Kc, 2, -1, 2)
        chosen = oworld.gather(2, pick[:, :, None, None, None, None].expand(N, O, 1, *oworld.shape[3:]))[:, :, 0]
        lo, hi = c.obstacles
        count = lo + (self._rand(N) * (hi - lo + 1)).long().clamp_max(hi - lo)
        present = (torch.arange(O, device=self.device)[None] < count[:, None]) & ok.any(-1) & (c.stage >= 3)
        chosen = torch.where(present[..., None, None, None], chosen, torch.full_like(chosen, FAR))
        return start, goal, tworld, obj, chosen.flatten(1, 2), base0

    def reset(self, mask):
        start, goal, tables, obj, obstacles, base0 = self._scene()
        m1 = mask[:, None]
        self.pose = torch.where(m1, start, self.pose)
        self.vel = torch.where(m1, torch.zeros_like(self.vel), self.vel)
        c = self.cfg
        if base0 is not None:                   # sensor 'base' only ('ee' runs draw no extra random numbers)
            self.base = torch.where(m1, base0, self.base)
            self.scan_mem_ok = self.scan_mem_ok & ~mask[:, None, None]
            self.base_vel = torch.where(m1, torch.zeros_like(self.base_vel), self.base_vel)
        self.goal = torch.where(m1, goal, self.goal)
        self.tables = torch.where(mask[:, None, None, None], tables, self.tables)
        self.object = torch.where(m1, obj, self.object)
        if self.cfg.object_noise > 0:
            off = torch.randn(self.N, 2, generator=self.gen, **self.f) * self.cfg.object_noise
            self.object_offset = torch.where(m1, off, self.object_offset)
        self.obstacles = torch.where(mask[:, None, None, None], obstacles, self.obstacles)
        self.prev_plan = torch.where(mask[:, None, None], self.pose[:, None].expand_as(self.prev_plan), self.prev_plan)
        self.prev_action = torch.where(m1, torch.zeros_like(self.prev_action), self.prev_action)
        self.steps = torch.where(mask, torch.zeros_like(self.steps), self.steps)
        self.last_acc = torch.where(m1, torch.zeros_like(self.last_acc), self.last_acc)
        blank = torch.zeros_like(self.metrics)
        blank[:, self.metric_names.index('min_clearance')] = FAR
        self.metrics = torch.where(m1, blank, self.metrics)
        self.prev_dist = torch.where(mask, self._distance(self.pose), getattr(self, 'prev_dist', self._distance(self.pose)))

    # ------------------------------------------------------------------ observation
    def lidar(self, rows=None):
        """Base LiDAR scan: origin [N, 2], world directions [N, L, 2], ranges [N, L] (lidar_range if no hit).
        rows: recast only these lanes and reuse the last scan elsewhere (same instant, nothing else moved)."""
        c, b = self.cfg, self.base
        origin = b[:, :2] + c.lidar_offset * torch.stack((b[:, 2].cos(), b[:, 2].sin()), -1)
        dirs = rotate(b[:, None, 2], self.lidar_dirs[None])
        if rows is None:
            r = self.lidar_cast(origin, dirs, self.obstacles, c.lidar_range)
            r = torch.where(r < c.lidar_min_range, c.lidar_range, r)            # inside the minimum range: no return
            if c.obs_noise > 0:
                r = (r + torch.randn(r.shape, generator=self.gen, **self.f) * c.obs_noise).clamp(0, c.lidar_range)
        else:
            r = self._scan.clone()
            i = rows.nonzero(as_tuple=True)[0]
            if len(i):
                ri = self.lidar_cast(origin[i], dirs[i], self.obstacles[i], c.lidar_range)
                ri = torch.where(ri < c.lidar_min_range, c.lidar_range, ri)
                if c.obs_noise > 0:
                    ri = (ri + torch.randn(ri.shape, generator=self.gen, **self.f) * c.obs_noise).clamp(0, c.lidar_range)
                r[i] = ri
        self._scan = r
        return origin, dirs, r

    def sense(self, pose, rows=None):
        """Distance per EE-centred sector [N, R] (ray_range when nothing is seen there)."""
        c = self.cfg
        if c.sensor == 'ee':
            dirs = rotate(pose[:, None, 2], self.ray_dirs[None])
            r = ray_cast(pose[:, :2], dirs, self.obstacles, c.ray_range)
            if c.obs_noise > 0:
                r = (r + torch.randn(r.shape, generator=self.gen, **self.f) * c.obs_noise).clamp(0, c.ray_range)
            return r
        origin, dirs, r = self.lidar(rows)
        hit = r < c.lidar_range
        pts = rotate(-pose[:, None, 2], origin[:, None] + dirs * r[..., None] - pose[:, None, :2])   # EE frame
        d = pts.norm(dim=-1)
        sector = torch.round(torch.atan2(pts[..., 1], pts[..., 0]) / (2 * math.pi / c.rays)).long() % c.rays
        d = torch.where(hit, d, torch.full_like(d, c.ray_range)).clamp_max(c.ray_range)
        out = torch.full((pose.shape[0], c.rays), c.ray_range, **self.f)
        return out.scatter_reduce(1, sector, d, reduce='amin')

    def shoulder(self):
        b = self.base
        return b[:, :2] + self.cfg.base_shoulder * torch.stack((b[:, 2].cos(), b[:, 2].sin()), -1)

    def camera(self):
        """Wrist camera box of the target object [N, 3]: visible, centre, width (0, 0 when not visible).
        Visible: in front, centre within the horizontal field, within camera_range, and no obstacle on the line
        of sight to the object centre (the true object position; the camera does not use the known one)."""
        c, p = self.cfg, self.pose
        origin = p[:, :2] + c.camera_offset * torch.stack((p[:, 2].cos(), p[:, 2].sin()), -1)
        rel = rotate(-p[:, 2], self.object[:, :2] - origin)                     # camera frame
        dist = rel.norm(dim=-1)
        half = math.tan(c.camera_fov / 2)
        centre = rel[:, 1] / rel[:, 0].clamp_min(1e-6) / half
        width = c.object_size / dist.clamp_min(1e-6) / half
        u = (self.object[:, :2] - origin) / dist.clamp_min(1e-9)[:, None]
        blocked = ray_cast(origin, u[:, None], self.obstacles, c.camera_range)[:, 0] < dist
        vis = (rel[:, 0] > 0) & (centre.abs() <= 1) & (dist <= c.camera_range) & ~blocked
        if c.camera_noise > 0:
            centre = centre + torch.randn(centre.shape, generator=self.gen, **self.f) * c.camera_noise
            width = (width + torch.randn(width.shape, generator=self.gen, **self.f) * c.camera_noise).clamp_min(0)
        z = torch.zeros_like(centre)
        return torch.stack((vis.float(), torch.where(vis, centre, z), torch.where(vis, width, z)), -1)

    def map_points(self):
        """Current scan + short-term map in the world frame [N, P, 2] and validity [N, P] (sensor 'base')."""
        c, b = self.cfg, self.base
        if not hasattr(self, '_scan'):
            self.lidar()
        origin = b[:, :2] + c.lidar_offset * torch.stack((b[:, 2].cos(), b[:, 2].sin()), -1)
        dirs = rotate(b[:, None, 2], self.lidar_dirs[None])
        world = origin[:, None] + dirs * self._scan[..., None]
        ok = self._scan < c.lidar_range
        if c.base_memory:                       # the previous scans (the memory is pushed in base_command)
            world = torch.cat((world, self.scan_mem[:, :-1].flatten(1, 2)), 1)
            ok = torch.cat((ok, self.scan_mem_ok[:, :-1].flatten(1, 2)), 1)
        return world, ok

    def base_sectors(self):
        """Distance from the base footprint to the nearest map point per base sector [N, S] / base_obs_range."""
        c, b = self.cfg, self.base
        world, ok = self.map_points()
        pts = rotate(-b[:, None, 2], world - b[:, None, :2])
        x0, x1, hw = c.base_footprint
        px, py = pts[..., 0], pts[..., 1]
        dx = torch.clamp(torch.maximum(x0 - px, px - x1), min=0)
        dy = torch.clamp(py.abs() - hw, min=0)
        gap = torch.where(ok, torch.sqrt(dx * dx + dy * dy), c.base_obs_range).clamp_max(c.base_obs_range)
        S = c.base_obs_sectors
        sector = torch.round(torch.atan2(py, px - (x0 + x1) / 2) / (2 * math.pi / S)).long() % S
        out = torch.full((b.shape[0], S), c.base_obs_range, **self.f)
        return out.scatter_reduce(1, sector, gap, reduce='amin') / c.base_obs_range

    def base_relative(self):
        """Shoulder position and base yaw in the EE frame (arm kinematics on the robot): x, y / base_distance, sin, cos."""
        p, b = self.pose, self.base
        xy = rotate(-p[:, 2], self.shoulder() - p[:, :2]) / self.cfg.base_distance
        dy = wrap(b[:, 2] - p[:, 2])
        return torch.cat((xy, dy.sin()[:, None], dy.cos()[:, None]), -1)

    def _follow(self, ee):
        """Follower command towards the EE position ee [N, 2]: forward speed, yaw rate."""
        c, b = self.cfg, self.base
        e = ee - b[:, :2]
        rho = (ee - self.shoulder()).norm(dim=-1)
        bearing = wrap(torch.atan2(e[:, 1], e[:, 0]) - b[:, 2])
        lo = 0. if c.base_avoid else -c.base_v_max                  # forward only when avoiding (no rear view)
        v_des = (c.base_k_v * (rho - c.base_distance) * bearing.cos()).clamp(lo, c.base_v_max)
        w_des = (c.base_k_w * bearing).clamp(-c.base_w_max, c.base_w_max)
        return v_des, w_des

    def base_command(self, ee):
        """Command for the next policy step from the last LiDAR scan (the one in the observation)."""
        c, b = self.cfg, self.base
        v_des, w_des = self._follow(ee)
        if not c.base_avoid:
            return v_des, w_des, torch.zeros_like(v_des, dtype=torch.bool)
        if not hasattr(self, '_scan'):
            self.lidar()
        origin = b[:, :2] + c.lidar_offset * torch.stack((b[:, 2].cos(), b[:, 2].sin()), -1)
        dirs = rotate(b[:, None, 2], self.lidar_dirs[None])
        r = self._scan
        world = origin[:, None] + dirs * r[..., None]
        ok = r < c.lidar_range
        if c.base_memory:                       # short-term map: the last scans, kept in the world frame
            self.scan_mem = torch.cat((world[:, None, ::2], self.scan_mem[:, :-1]), 1)
            self.scan_mem_ok = torch.cat((ok[:, None, ::2], self.scan_mem_ok[:, :-1]), 1)
            world = torch.cat((world, self.scan_mem[:, 1:].flatten(1, 2)), 1)
            ok = torch.cat((ok, self.scan_mem_ok[:, 1:].flatten(1, 2)), 1)
        pts = rotate(-b[:, None, 2], world - b[:, None, :2])                    # base frame
        e = ee - b[:, :2]
        bearing = wrap(torch.atan2(e[:, 1], e[:, 0]) - b[:, 2])
        rho = (ee - self.shoulder()).norm(dim=-1)
        v_follow = (c.base_k_v * (rho - c.base_distance)).clamp(0, c.base_v_max)
        return self.avoid_fn(pts, ok, bearing, v_follow, c.base_footprint, c.base_avoid_margin,
                             c.base_avoid_look, c.base_k_w, c.base_v_max, c.base_w_max, c.base_a_max)

    def _base_rollout(self, pos):
        """Base over the M executed samples: (stuck or None, poses [N, M, 3], velocities [N, M, 2]); the base state
        is left unchanged (step keeps the sample where the step ends)."""
        c, M = self.cfg, self.M
        b0, bv0 = self.base, self.base_vel
        command, stuck = None, None
        if c.base_avoid:                        # one command per scan, towards the EE at the end of the step
            v_cmd, w_cmd, stuck = self.base_command(pos[:, M - 1, :2])
            command = (v_cmd, w_cmd)
        poses, vels = [], []
        on = torch.ones(self.N, dtype=torch.bool, device=self.device)
        for m in range(M):
            self._move_base(pos[:, m, :2], on, command)
            poses.append(self.base)
            vels.append(self.base_vel)
        self.base, self.base_vel = b0, bv0
        return stuck, torch.stack(poses, 1), torch.stack(vels, 1)

    def _move_base(self, ee, active, command=None):
        """One sample period of the base (lanes where active): towards `command` (v, w) when given (avoidance,
        held over the policy step), otherwise following the EE position ee [N, 2] every sample."""
        c, dt, b, bv = self.cfg, self.cfg.sample_dt, self.base, self.base_vel
        v_des, w_des = command if command is not None else self._follow(ee)
        v = bv[:, 0] + (v_des - bv[:, 0]).clamp(-c.base_a_max * dt, c.base_a_max * dt)
        w = bv[:, 1] + (w_des - bv[:, 1]).clamp(-c.base_alpha_max * dt, c.base_alpha_max * dt)
        yaw = b[:, 2] + w * dt
        nb = torch.stack((b[:, 0] + v * dt * yaw.cos(), b[:, 1] + v * dt * yaw.sin(), wrap(yaw)), -1)
        a1 = active[:, None]
        self.base = torch.where(a1, nb, b)
        self.base_vel = torch.where(a1, torch.stack((v, w), -1), bv)

    def observe(self, rows=None):
        """rows ('base' sensor): only these lanes changed since the last observation (see lidar)."""
        c, p = self.cfg, self.pose
        th = p[:, 2]
        v = rotate(-th, self.vel[:, :2]) / c.v_max
        w = self.vel[:, 2:] / c.w_max
        g = rotate(-th, self.goal[:, :2] - p[:, :2])
        dyaw = wrap(self.goal[:, 2] - th)
        o = rotate(-th, self.object[:, :2] + self.object_offset - p[:, :2])     # known position (with its error)
        r = self.sense(p, rows) if c.sensor == 'base' else self.sense(p)
        hit = (r < c.ray_range).float()
        idx = torch.arange(1, PLAN_POINTS + 1, device=self.device) * self.M + self.M - 1   # old plan at +0.1..0.9 s
        rest = self.prev_plan[:, idx]
        rest_xy = rotate(-th[:, None], rest[..., :2] - p[:, None, :2])
        rest_yaw = wrap(rest[..., 2] - th[:, None])
        parts = [v, w, g, g.norm(dim=-1, keepdim=True), dyaw.sin()[:, None], dyaw.cos()[:, None], o,
                 r / c.ray_range, hit, rest_xy.flatten(1), rest_yaw, self.prev_action]
        if c.sensor == 'base':
            parts.append(self.base_relative())
            if c.base_obs_sectors:
                parts.append(self.base_sectors())
        if c.camera:
            parts.append(self.camera())
        return torch.cat(parts, -1)

    # ------------------------------------------------------------------ dynamics
    def _distance(self, pose):
        c = self.cfg
        d = (pose[..., :2] - self.goal[..., :2] if pose.dim() == 2 else pose[..., :2] - self.goal[:, None, :2]).norm(dim=-1)
        if c.stage >= 2:
            gy = self.goal[:, 2] if pose.dim() == 2 else self.goal[:, None, 2]
            d = d + c.yaw_weight * wrap(pose[..., 2] - gy).abs()
        return d

    def _reached(self, pose):
        c = self.cfg
        ok = (pose[..., :2] - self.goal[:, None, :2]).norm(dim=-1) <= c.pos_tol
        if c.stage >= 2:
            ok &= wrap(pose[..., 2] - self.goal[:, None, 2]).abs() <= c.yaw_tol
        return ok

    def collide(self, poses, dense=False):
        """poses [N, S, 3] -> gripper overlaps any obstacle [N, S].
        Broad phase: bounding circles of the gripper and of each obstacle part; the exact SAT test runs only
        on the pairs whose circles meet (same result as the dense test, which `dense=True` runs on all pairs)."""
        g = transform(poses[:, :, None], self.grip[None, None])               # N, S, 3, 4, 2
        if dense:
            return overlap(g[:, :, :, None], self.obstacles[:, None, None]).flatten(2).any(-1)
        centre = self.obstacles.mean(-2)                                      # N, P, 2
        radius = (self.obstacles - centre[..., None, :]).norm(dim=-1).amax(-1)
        near = (poses[:, :, None, :2] - centre[:, None]).norm(dim=-1) <= radius[:, None] + self.grip_radius + 1e-6
        n, s, q = near.nonzero(as_tuple=True)
        hit = torch.zeros(poses.shape[:2], dtype=torch.bool, device=self.device)
        if len(n):
            pair = overlap(g[n, s], self.obstacles[n, q][:, None]).any(-1)    # Q (any gripper part)
            hit.index_put_((n, s), pair, accumulate=True)
        return hit

    def clearance(self, poses):
        g = transform(poses[:, :, None], self.grip[None, None])
        return distance(g[:, :, :, None], self.obstacles[:, None, None]).flatten(2).amin(-1)

    def step(self, action):
        c, N, M, K = self.cfg, self.N, self.M, self.K
        out = traj.plan(c, action, self.pose, self.vel, self.filter_fn)
        pos, vel = out['position'], out['velocity']
        # executed part with interpolation for the collision checks (motion is linear within an interval)
        S = c.collision_substeps
        prev = torch.cat((self.pose[:, None], pos[:, :M - 1]), 1)               # N, M, 3
        frac = torch.arange(1, S + 1, **self.f) / S
        sub = (prev[:, :, None] + (pos[:, :M] - prev)[:, :, None] * frac[None, None, :, None]).flatten(1, 2)
        hit_sub = self.collide(sub).view(N, M, S)
        hit = hit_sub.any(-1)                                                    # collision during interval k
        reach = self._reached(pos[:, :M])
        out_b = (pos[:, :M, :2].abs() > c.bound).any(-1)
        k_idx = torch.arange(M, device=self.device)
        big = torch.full((N, M), M, device=self.device)
        first_hit = torch.where(hit, k_idx, big).amin(-1)
        first_reach = torch.where(reach, k_idx, big).amin(-1)
        first_out = torch.where(out_b, k_idx, big).amin(-1)
        first_bhit = first_far = big[:, 0]
        if c.sensor == 'base':                  # the base over the executed samples (it moves under every lane)
            stuck, base_traj, base_vel_traj = self._base_rollout(pos)
            fp = transform(base_traj, self.base_shape)                                   # N, M, 4, 2
            bhit = overlap(fp[:, :, None], self.obstacles[:, None]).any(-1)              # N, M
            shoulder = base_traj[..., :2] + c.base_shoulder * torch.stack(
                (base_traj[..., 2].cos(), base_traj[..., 2].sin()), -1)
            rho = (pos[:, :M, :2] - shoulder).norm(dim=-1)
            far = (rho < c.base_reach[0]) | (rho > c.base_reach[1])                       # N, M
            if c.base_terminate:
                first_bhit = torch.where(bhit, k_idx, big).amin(-1)
                first_far = torch.where(far, k_idx, big).amin(-1)
        # the first event ends the episode; ties: collision, base collision, out of reach, success, out of bounds
        times = torch.stack((first_hit, first_bhit, first_far, first_reach, first_out), -1)   # N, 5
        t_end = times.amin(-1)
        kind = torch.where(t_end < M, (times == t_end[:, None]).float().argmax(-1), -1)
        collided, base_hit, out_reach, success, outside = (kind == i for i in range(5))
        end = torch.where(t_end < M, t_end, torch.full_like(t_end, M - 1))
        ar = torch.arange(N, device=self.device)
        new_pose, new_vel = pos[ar, end], vel[ar, end]
        if c.track_pos_noise > 0 or c.track_yaw_noise > 0:
            noise = torch.randn(N, 3, generator=self.gen, **self.f) * torch.tensor(
                [c.track_pos_noise, c.track_pos_noise, c.track_yaw_noise], **self.f)
            new_pose = new_pose + noise
        dist = self._distance(new_pose)
        reward = c.w_progress * (self.prev_dist - dist) + c.r_time
        reward = reward + torch.where(success, c.r_success, 0.) + torch.where(collided, c.r_collision, 0.)
        reward = reward + torch.where(base_hit | out_reach, c.r_collision, 0.)
        if c.aux_prediction or self.record_metrics:
            future = pos[:, M::M]                                                # predicted samples after execution
            pred_hit = self.collide(future).float()
            dev = traj.deviation(c, out)
            if c.aux_prediction:
                reward = reward - c.w_aux_collision * pred_hit.mean(-1) - c.w_aux_violation * dev
        if self.record_metrics:
            self._record(out, end, pred_hit, dev, new_vel)
        if c.sensor == 'base':
            ar = torch.arange(N, device=self.device)
            self.base, self.base_vel = base_traj[ar, end], base_vel_traj[ar, end]
            if self.record_metrics:
                idx = self.metric_names.index
                used = (k_idx[None] <= end[:, None]).float()
                hit_b = (bhit.float() * used).amax(-1)
                self.metrics[:, idx('base_collision')] = torch.maximum(self.metrics[:, idx('base_collision')], hit_b)
                self.metrics[:, idx('reach_out')] += (far.float() * used).sum(-1)
                if stuck is not None:
                    self.metrics[:, idx('base_stuck')] += stuck.float()
        self.prev_dist = dist
        self.steps = self.steps + 1
        self.pose = torch.cat((new_pose[:, :2], wrap(new_pose[:, 2:])), -1)
        self.vel = new_vel
        self.prev_plan = pos
        self.prev_action = action.clamp(-1, 1)
        terminated = collided | success | outside | base_hit | out_reach
        truncated = ~terminated & (self.steps >= c.max_steps)
        reason = torch.where(success, 1, torch.where(collided, 2, torch.where(outside, 3, torch.where(truncated, 4, 0))))
        reason = torch.where(base_hit, 5, torch.where(out_reach, 6, reason))
        done = terminated | truncated
        info = dict(reason=reason, final_obs=self.observe(), metrics=self.metrics.clone(), plan=out,
                    steps=self.steps.clone(), pose=self.pose.clone(), goal=self.goal.clone())
        self.reset(done)
        return self.observe(done if c.sensor == 'base' else None), reward, terminated, truncated, info

    def _record(self, out, end, pred_hit, dev, new_vel):
        """Quality metrics of the executed part (up to the end sample) and of the whole prediction."""
        c, M, N = self.cfg, self.M, self.N
        dt = c.sample_dt
        idx = self.metric_names.index
        vel = out['velocity'][:, :M]
        used = torch.arange(M, device=self.device)[None] <= end[:, None]       # N, M
        u = used.float()
        speed = vel[..., :2].norm(dim=-1)
        omega = vel[..., 2].abs()
        prev_v = torch.cat((self.vel[:, None], vel[:, :-1]), 1)
        acc = (vel - prev_v) / dt
        prev_a = torch.cat((self.last_acc[:, None], acc[:, :-1]), 1)
        jerk = ((acc - prev_a)[..., :2].norm(dim=-1) / dt)
        first = self.steps == 0
        jerk = torch.where(first[:, None] & (torch.arange(M, device=self.device) == 0)[None], 0., jerk)
        m = self.metrics.clone()
        m[:, idx('path')] += (speed * dt * u).sum(-1)
        m[:, idx('speed_sum')] += (speed * u).sum(-1)
        m[:, idx('speed_max')] = torch.maximum(m[:, idx('speed_max')], (speed * u).amax(-1))
        m[:, idx('omega_sum')] += (omega * u).sum(-1)
        m[:, idx('omega_max')] = torch.maximum(m[:, idx('omega_max')], (omega * u).amax(-1))
        m[:, idx('acc_max')] = torch.maximum(m[:, idx('acc_max')], (acc[..., :2].norm(dim=-1) * u).amax(-1))
        m[:, idx('alpha_max')] = torch.maximum(m[:, idx('alpha_max')], (acc[..., 2].abs() * u).amax(-1))
        m[:, idx('jerk_sum')] += (jerk * u).sum(-1)
        m[:, idx('jerk_max')] = torch.maximum(m[:, idx('jerk_max')], (jerk * u).amax(-1))
        clr = torch.where(used, self.clearance(out['position'][:, :M]), FAR).amin(-1)
        m[:, idx('min_clearance')] = torch.minimum(m[:, idx('min_clearance')], clr)
        # replanning jump: new plan vs the previous plan over the common future part (velocities)
        # (mean translational velocity difference over the part both plans cover)
        old_v = torch.diff(self.prev_plan[:, M - 1:], dim=1) / dt              # old plan, intervals after now
        jump = (out['velocity'][:, :self.K - M, :2] - old_v[..., :2]).norm(dim=-1).mean(-1)
        jump = torch.where(first, 0., jump)
        m[:, idx('replan_jump_sum')] += jump
        m[:, idx('replan_jump_max')] = torch.maximum(m[:, idx('replan_jump_max')], jump)
        m[:, idx('pred_collision')] += pred_hit.sum(-1)
        m[:, idx('pred_samples')] += pred_hit.shape[-1]
        ref = out['reference']
        rv = torch.diff(torch.cat((self.pose[:, None], ref), 1), dim=1) / dt
        ra = torch.diff(torch.cat((self.vel[:, None], rv), 1), dim=1) / dt
        viol = ((rv[..., :2].norm(dim=-1) > c.v_max * (1 + 1e-4)) | (rv[..., 2].abs() > c.w_max * (1 + 1e-4))
                | (ra[..., :2].norm(dim=-1) > c.a_max * (1 + 1e-4)) | (ra[..., 2].abs() > c.alpha_max * (1 + 1e-4)))
        m[:, idx('violation_sum')] += viol.float().mean(-1)
        m[:, idx('deviation_sum')] += dev
        m[:, idx('samples')] += u.sum(-1)
        self.metrics = m
        self.last_acc = acc[torch.arange(N, device=self.device), end]
