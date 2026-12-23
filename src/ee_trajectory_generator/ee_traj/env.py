"""Batched GPU environment for receding-horizon EE trajectory generation in SE(2).

Per policy step: observe -> actor -> trajectory over the horizon -> execute its first `replan` seconds
(executed motion is exactly the generated samples, piecewise constant velocity) -> collision / success
checks on the executed part -> reward -> automatic reset of finished lanes.

Scene: tables (the EE moves above them: no collision, not sensed), one object on a table, obstacles (the EE
collides with them; they are sensed by the EE-centred virtual range sensor). The sensor and the geometric
truth are separate: the actor sees only ranges and hit masks; collision and success use the true polygons.
"""
import math

import torch

from . import trajectory as traj
from .geometry import (FAR, distance, gripper_parts, overlap, random_shapes, ray_cast, rotate, transform,
                       wrap)

REASONS = ('running', 'success', 'collision', 'out_of_bounds', 'timeout')
PLAN_POINTS = 9          # remaining part of the previous plan in the observation (every `replan`)


_COMPILED = {}


def _compiled_filter(cfg):
    """One compiled filter per set of limits (compiling takes about a minute)."""
    key = (cfg.samples, cfg.sample_dt, cfg.v_max, cfg.w_max, cfg.a_max, cfg.alpha_max)
    if key not in _COMPILED:
        _COMPILED[key] = torch.compile(lambda ref, pose, vel: traj.feasible(cfg, ref, pose, vel), dynamic=True)
    return _COMPILED[key]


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
        if cfg.compile_filter and self.device.type == 'cuda':
            self.filter_fn = _compiled_filter(cfg)
        self.obs_dim = 3 + 5 + 2 + 2 * cfg.rays + 3 * PLAN_POINTS + self.act_dim
        self.O = cfg.obstacles[1]
        N, V = self.N, cfg.polygon_vertices
        self.pose = torch.zeros(N, 3, **f)
        self.vel = torch.zeros(N, 3, **f)
        self.goal = torch.zeros(N, 3, **f)
        self.obstacles = torch.full((N, 2 * self.O, V, 2), FAR, **f)
        self.tables = torch.full((N, 2 * cfg.tables, V, 2), FAR, **f)
        self.object = torch.zeros(N, 3, **f)
        self.prev_plan = torch.zeros(N, self.K, 3, **f)
        self.prev_action = torch.zeros(N, self.act_dim, **f)
        self.steps = torch.zeros(N, dtype=torch.long, device=self.device)
        self.metric_names = ('path', 'speed_sum', 'speed_max', 'omega_sum', 'omega_max', 'acc_max', 'alpha_max',
                             'jerk_sum', 'jerk_max', 'min_clearance', 'replan_jump_sum', 'replan_jump_max',
                             'pred_collision', 'pred_samples', 'violation_sum', 'deviation_sum', 'samples')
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
        return start, goal, tworld, obj, chosen.flatten(1, 2)

    def reset(self, mask):
        start, goal, tables, obj, obstacles = self._scene()
        m1 = mask[:, None]
        self.pose = torch.where(m1, start, self.pose)
        self.vel = torch.where(m1, torch.zeros_like(self.vel), self.vel)
        self.goal = torch.where(m1, goal, self.goal)
        self.tables = torch.where(mask[:, None, None, None], tables, self.tables)
        self.object = torch.where(m1, obj, self.object)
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
    def sense(self, pose):
        dirs = rotate(pose[:, None, 2], self.ray_dirs[None])
        r = ray_cast(pose[:, :2], dirs, self.obstacles, self.cfg.ray_range)
        if self.cfg.obs_noise > 0:
            r = (r + torch.randn(r.shape, generator=self.gen, **self.f) * self.cfg.obs_noise).clamp(0, self.cfg.ray_range)
        return r

    def observe(self):
        c, p = self.cfg, self.pose
        th = p[:, 2]
        v = rotate(-th, self.vel[:, :2]) / c.v_max
        w = self.vel[:, 2:] / c.w_max
        g = rotate(-th, self.goal[:, :2] - p[:, :2])
        dyaw = wrap(self.goal[:, 2] - th)
        o = rotate(-th, self.object[:, :2] - p[:, :2])
        r = self.sense(p)
        hit = (r < c.ray_range).float()
        idx = torch.arange(1, PLAN_POINTS + 1, device=self.device) * self.M + self.M - 1   # old plan at +0.1..0.9 s
        rest = self.prev_plan[:, idx]
        rest_xy = rotate(-th[:, None], rest[..., :2] - p[:, None, :2])
        rest_yaw = wrap(rest[..., 2] - th[:, None])
        return torch.cat((v, w, g, g.norm(dim=-1, keepdim=True), dyaw.sin()[:, None], dyaw.cos()[:, None], o,
                          r / c.ray_range, hit, rest_xy.flatten(1), rest_yaw, self.prev_action), -1)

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
        collided = (first_hit < M) & (first_hit <= first_reach) & (first_hit <= first_out)
        success = (first_reach < M) & ~collided & (first_reach <= first_out)
        outside = (first_out < M) & ~collided & ~success
        end = torch.where(collided, first_hit, torch.where(success, first_reach,
                          torch.where(outside, first_out, torch.full_like(first_hit, M - 1))))
        ar = torch.arange(N, device=self.device)
        new_pose, new_vel = pos[ar, end], vel[ar, end]
        if c.track_pos_noise > 0 or c.track_yaw_noise > 0:
            noise = torch.randn(N, 3, generator=self.gen, **self.f) * torch.tensor(
                [c.track_pos_noise, c.track_pos_noise, c.track_yaw_noise], **self.f)
            new_pose = new_pose + noise
        dist = self._distance(new_pose)
        reward = c.w_progress * (self.prev_dist - dist) + c.r_time
        reward = reward + torch.where(success, c.r_success, 0.) + torch.where(collided, c.r_collision, 0.)
        if c.aux_prediction or self.record_metrics:
            future = pos[:, M::M]                                                # predicted samples after execution
            pred_hit = self.collide(future).float()
            dev = traj.deviation(c, out)
            if c.aux_prediction:
                reward = reward - c.w_aux_collision * pred_hit.mean(-1) - c.w_aux_violation * dev
        if self.record_metrics:
            self._record(out, end, pred_hit, dev, new_vel)
        self.prev_dist = dist
        self.steps = self.steps + 1
        self.pose = torch.cat((new_pose[:, :2], wrap(new_pose[:, 2:])), -1)
        self.vel = new_vel
        self.prev_plan = pos
        self.prev_action = action.clamp(-1, 1)
        terminated = collided | success | outside
        truncated = ~terminated & (self.steps >= c.max_steps)
        reason = torch.where(success, 1, torch.where(collided, 2, torch.where(outside, 3, torch.where(truncated, 4, 0))))
        done = terminated | truncated
        info = dict(reason=reason, final_obs=self.observe(), metrics=self.metrics.clone(), plan=out,
                    steps=self.steps.clone(), pose=self.pose.clone(), goal=self.goal.clone())
        self.reset(done)
        return self.observe(), reward, terminated, truncated, info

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
