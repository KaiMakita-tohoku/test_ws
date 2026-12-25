"""Batched EE environment (TCP position and yaw in 3D; table, object and the gripper only).

Per policy step: observe -> actor -> plan over the horizon (limits applied, trajectory.Planner) -> execute the
first `replan` seconds (the executed motion is the plan's samples) -> events and penetration on the executed
samples -> reward -> reset of finished lanes (batched; no per-lane Python loops).

Scenes (Config.flags, stages in config.STAGE_FLAGS): S0 stop at the object; S1 non-zero initial velocity (towards
the goal, orthogonal, away, into the table, along the edge) and acceleration, within the limits and recoverable;
S2 pass-through goals (position, yaw, speed |v| within pass_speed_tol and direction within pass_dir_tol of the
goal velocity; along the edge or out of the table); S3 starts near the approach edge moving along it or into the
table, above the top; S4 after a pass the episode continues depart_time (0.5-1.0 s) and succeeds only at its end
without failure (the predicted future after the pass is executed, not hidden by an early end).

Table: a rectangle top (planar SDF exact under rotation and translation), solid below the top height (the
gripper may not go under it). Penetration = depth of the gripper outline points inside the top's outline;
d_allow = depth needed at the grasp pose + depth_margin; excess = max(0, depth - d_allow). A point inside the
outline and below the top height is a table collision (episode end, failure). Points: corners and edge
midpoints of the finger, gripper-base, camera and forearm boxes plus the TCP (gripper outline from the model,
config.py), so a violation between those points can be missed (box faces are not tested).
"""
import math
from dataclasses import replace

import torch

import sensors
import trajectory as traj
from config import (CAMERA_BOX, FINGER_THICK, FINGER_X, FINGER_Y_INNER0, FINGER_Z, GRIPPER_BASE_BOX, TCP_G,
                    WRIST_BOX)

REASONS = ('running', 'success', 'table_collision', 'out_of_bounds', 'timeout')


def box_points(lo, hi):
    """8 corners and 12 edge midpoints of an axis-aligned box [20, 3]."""
    lo, hi = torch.tensor(lo, dtype=torch.float64), torch.tensor(hi, dtype=torch.float64)
    mid = (lo + hi) / 2
    grid =torch.stack(torch.meshgrid(*[torch.stack((lo[i], mid[i], hi[i])) for i in range(3)], indexing='ij'), -1)
    grid = grid.reshape(-1, 3)
    n_mid = ((grid == mid).sum(-1))
    return grid[n_mid <= 1]                                       # corners (0 mids) and edge midpoints (1 mid)


def gripper_points(cfg):
    """Outline points in G [P, 3] and their part labels."""
    q = cfg.opening
    y0, y1 = FINGER_Y_INNER0 + q, FINGER_Y_INNER0 + q + FINGER_THICK
    boxes = {'finger_1': ((FINGER_X[0], y0, FINGER_Z[0]), (FINGER_X[1], y1, FINGER_Z[1])),
             'finger_2': ((FINGER_X[0], -y1, FINGER_Z[0]), (FINGER_X[1], -y0, FINGER_Z[1])),
             'gripper_base': GRIPPER_BASE_BOX, 'camera': CAMERA_BOX,
             'forearm': ((-cfg.wrist_length,) + WRIST_BOX[0][1:], WRIST_BOX[1])}
    pts, labels = [torch.tensor([TCP_G], dtype=torch.float64)], ['tcp']
    for name, (lo, hi) in boxes.items():
        p = box_points(lo, hi)
        pts.append(p)
        labels += [name] * len(p)
    return torch.cat(pts).float(), labels


def rect_sdf(p, centre, yaw, half):
    """Planar signed distance of points p [N, ..., 2] to rectangles (centre [N, 2], yaw [N], half [N, 2]);
    outside > 0, inside < 0 (exact)."""
    shape = (p.shape[0],) + (1,) * (p.dim() - 2)
    d = p - centre.view(*shape, 2)
    c, s = torch.cos(yaw).view(shape), torch.sin(yaw).view(shape)
    local = torch.stack((c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]), -1).abs()
    q = local - half.view(*shape, 2)
    return q.clamp_min(0).norm(dim=-1) + q.amax(-1).clamp_max(0)


VEL_MODES = ('toward', 'ortho', 'away', 'inward', 'edge')


class Env:
    def __init__(self, cfg, device, seed=None, record=False):
        self.cfg, self.device = cfg.check(), torch.device(device)
        f = dict(dtype=torch.float32, device=self.device)
        self.f = f
        self.N, self.K, self.M = cfg.num_envs, cfg.samples, cfg.executed
        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(cfg.seed if seed is None else seed)
        self.cpu_gen = torch.Generator().manual_seed(cfg.seed if seed is None else seed)
        self.record = record
        self.planner = traj.Planner(cfg, self.device)
        pts, self.point_labels = gripper_points(cfg)
        self.Rrp = sensors.rotation_rp(cfg.roll, cfg.pitch, self.device)
        self.points_yawframe = ((pts.to(self.device) - torch.tensor(TCP_G, **f)) @ self.Rrp.T)   # P, 3
        self.wj = torch.tensor([1 / cfg.j_lin_ref ** 2] * 3 + [1 / cfg.j_yaw_ref ** 2], **f)
        self.obs_dim = None
        N = self.N
        z3, z4 = torch.zeros(N, 3, **f), torch.zeros(N, 4, **f)
        b = lambda: torch.zeros(N, dtype=torch.bool, device=self.device)
        self.p, self.v, self.a, self.a_prev = z4.clone(), z4.clone(), z4.clone(), z4.clone()
        self.goal, self.goal_vel, self.obj_bias = z4.clone(), z3.clone(), z3.clone()
        self.pass_mode, self.depart_mode, self.departing, self.has_table, self.edge_start = b(), b(), b(), b(), b()
        self.yaw_goal = b()
        self.depart_T, self.depart_end = torch.zeros(N, **f), torch.full((N,), float('inf'), **f)
        self.vel_mode = torch.full((N,), -1, dtype=torch.long, device=self.device)
        self.t_centre, self.t_half = torch.zeros(N, 2, **f), torch.ones(N, 2, **f)
        self.t_yaw, self.t_height = torch.zeros(N, **f), torch.zeros(N, **f)
        self.edge_n, self.edge_p = torch.zeros(N, 2, **f), torch.zeros(N, 2, **f)
        self.d_allow, self.obj_size = torch.zeros(N, **f), torch.zeros(N, 3, **f)
        self.start_ok = torch.ones(N, dtype=torch.bool, device=self.device)
        self.prev_plan, self.prev_valid = None, b()
        self.steps = torch.zeros(N, dtype=torch.long, device=self.device)
        self.cam_last = torch.zeros(N, 4, **f)
        self.cam_age = torch.full((N,), 10., **f)
        self.metric_names = ('path', 'max_tcp_depth', 'max_depth', 'max_excess', 'excess_time', 'excess_integral',
                             'jerk_sq', 'jerk_max_lin', 'jerk_max_yaw', 'jerk_sum_lin', 'jerk_sum_yaw', 'v_max',
                             'a_max', 'lam_sum', 'corrected', 'fallback', 'raw_violation', 'violation',
                             'overlap_pos', 'overlap_yaw', 'overlap_vel', 'overlap_acc', 'jerk_jump', 'curv_max',
                             'curv_sum', 'curv_n', 'curv_change', 'samples', 'replans', 'pred_max_excess',
                             'pred_interference', 'pred_jerk', 'pred_progress', 'pred_n', 'depart_max_excess',
                             'pass_speed_error', 'pass_dir_error', 'passed')
        self.metrics = torch.zeros(N, len(self.metric_names), **f)
        self.last_curv = torch.zeros(N, **f)
        self.last_j = torch.zeros(N, 4, **f)
        self.prev_phi = torch.zeros(N, **f)
        self.reset(torch.ones(N, dtype=torch.bool, device=self.device))
        self.obs_dim = self.observe().shape[1]

    # ------------------------------------------------------------------ helpers
    def _u(self, *shape):
        return torch.rand(*shape, generator=self.gen, **self.f)

    def _rng(self, lo, hi, *shape):
        return lo + (hi - lo) * self._u(*shape)

    def _choice(self, mask):
        """Uniform choice among the allowed columns of mask [N, C] (rows without any: column 0)."""
        w = mask.float() + (~mask.any(-1, keepdim=True)).float() * torch.nn.functional.one_hot(
            torch.zeros(mask.shape[0], dtype=torch.long, device=self.device), mask.shape[1]).float()
        return torch.multinomial(w, 1, generator=self.gen)[:, 0]

    def points(self, pos, yaw):
        """Gripper outline in the world for TCP positions pos [N, ..., 3] and yaws [N, ...] -> [N, ..., P, 3]."""
        P = self.points_yawframe
        c, s = torch.cos(yaw)[..., None], torch.sin(yaw)[..., None]
        x = c * P[:, 0] - s * P[:, 1]
        y = s * P[:, 0] + c * P[:, 1]
        return torch.stack((x, y, P[:, 2].expand_as(x)), -1) + pos[..., None, :]

    def depth(self, pts):
        """pts [N, ..., 3] -> (depth inside the top outline [N, ...], below-top collision [N, ...], sdf)."""
        sdf = rect_sdf(pts[..., :2], self.t_centre, self.t_yaw, self.t_half)
        shape = (pts.shape[0],) + (1,) * (pts.dim() - 2)
        inside = (sdf < 0) & self.has_table.view(shape)
        if self.cfg.depth_mode == 'sdf':
            d = -sdf
        else:
            d = ((pts[..., :2] - self.edge_p.view(*shape, 2)) * self.edge_n.view(*shape, 2)).sum(-1)
        d = torch.where(inside, d.clamp_min(0), torch.zeros_like(d))
        below = inside & (pts[..., 2] < self.t_height.view(shape))
        return d, below, sdf

    # ------------------------------------------------------------------ scene
    def _scene(self):
        """A full batch of new scenes; with rehearsal, a share of the lanes gets a scene of one earlier stage
        (drawn per call, so all earlier stages recur over the resets)."""
        c = self.cfg
        s = self._scene_flags(c.flags())
        i = c.stages.index(c.stage) if c.stage in c.stages else 0
        if c.rehearsal > 0 and i > 0:
            prev = c.stages[int(torch.randint(i, (1,), generator=self.cpu_gen))]      # CPU: no GPU sync
            sp = self._scene_flags(replace(c, stage=prev).flags())
            m = self._u(self.N) < c.rehearsal
            s = {k: torch.where(m.view(-1, *([1] * (v.dim() - 1))), sp[k], v) for k, v in s.items()}
        return s

    def _scene_flags(self, fl):
        """A full batch of new scenes (S0-S4 by the flags fl)."""
        c, N, f = self.cfg, self.N, self.f
        tab = fl['table']
        x0, x1, y0, y1, z0, z1 = c.workspace
        T = lambda x: torch.tensor(x, device=self.device)
        if fl['random_table']:
            width, depth_ = self._rng(*c.table_width_range, N), self._rng(*c.table_depth_range, N)
            height = self._rng(*c.table_height_range, N)
        else:
            width, depth_ = torch.full((N,), c.table_size[0], **f), torch.full((N,), c.table_size[1], **f)
            height = torch.full((N,), c.table_height, **f)
        half = torch.stack((width, depth_), -1) / 2
        tyaw = self._rng(-math.pi, math.pi, N)
        centre = self._rng(-0.5, 0.5, N, 2)
        e = (self._u(N) * 4).long().clamp_max(3)                    # approach edge
        ang = tyaw + e * (math.pi / 2)                              # its outward normal
        out_n = torch.stack((torch.cos(ang), torch.sin(ang)), -1)
        along = torch.stack((-out_n[:, 1], out_n[:, 0]), -1)
        h_edge = torch.where(e % 2 == 0, half[:, 0], half[:, 1])
        l_edge = torch.where(e % 2 == 0, half[:, 1], half[:, 0])
        edge_p = centre + out_n * h_edge[:, None]
        dt_ = self._rng(*c.target_depth, N)
        lat = self._rng(-1, 1, N) * (l_edge - c.edge_margin).clamp_min(0)
        ow, oh = self._rng(*c.object_width, N), self._rng(*c.object_height, N)
        obj_xy = edge_p - out_n * dt_[:, None] + along * lat[:, None]
        goal_t = torch.cat((obj_xy, (height + oh / 2)[:, None], torch.atan2(-out_n[:, 1], -out_n[:, 0])[:, None]), -1)
        goal_f = torch.cat((self._rng(-1.2, 1.2, N, 2), self._rng(0.6, 1.2, N, 1), self._rng(-math.pi, math.pi, N, 1)), -1)
        goal = torch.where(T(tab), goal_t, goal_f)
        # start candidates: around the goal (outside the approach side with a table) or, for S3, near the edge
        C = 16
        dist = self._rng(*c.start_distance, N, C)
        es = (self._u(N) < fl['edge_start_share']) & T(tab)
        if tab:
            phi = torch.atan2(out_n[:, 1], out_n[:, 0])[:, None] + self._rng(-1.4, 1.4, N, C)
            sz = height[:, None] + self._rng(*c.start_height, N, C)
            syaw = goal[:, 3:4] + self._rng(-math.pi / 2, math.pi / 2, N, C)
        else:
            phi = self._rng(-math.pi, math.pi, N, C)
            sz = self._rng(0.5, 1.3, N, C)
            syaw = self._rng(-math.pi, math.pi, N, C)
        sxy = goal[:, None, :2] + dist[..., None] * torch.stack((torch.cos(phi), torch.sin(phi)), -1)
        side = torch.where(self._u(N, C) < 0.5, -1., 1.)
        off = side * self._rng(*c.edge_start_offset, N, C)
        out = self._rng(*c.edge_start_out, N, C)
        exy = obj_xy[:, None] + along[:, None] * off[..., None] + out_n[:, None] * (dt_[:, None] + out)[..., None]
        ez = height[:, None] + self._rng(*c.edge_start_height, N, C)
        eyaw = goal[:, 3:4] + self._rng(-0.6, 0.6, N, C)
        sxy = torch.where(es[:, None, None], exy, sxy)
        sz, syaw = torch.where(es[:, None], ez, sz), torch.where(es[:, None], eyaw, syaw)
        spos = torch.cat((sxy, sz[..., None]), -1)
        inside_ws = ((sxy[..., 0] > x0 + 0.1) & (sxy[..., 0] < x1 - 0.1) & (sxy[..., 1] > y0 + 0.1)
                     & (sxy[..., 1] < y1 - 0.1) & (sz > z0 + 0.05) & (sz < z1 - 0.05))
        sdf = rect_sdf(self.points(spos, syaw)[..., :2], centre, tyaw, half)
        clear = (sdf > torch.where(es, 0.02, c.start_clearance)[:, None, None]).all(-1) | (not tab)
        ok = inside_ws & clear
        pick = torch.where(ok.any(-1), ok.float().argmax(-1), 0)
        ar = torch.arange(N, device=self.device)
        start = torch.cat((spos[ar, pick], syaw[ar, pick, None]), -1)
        edge_sign = -torch.sign(off[ar, pick])                     # along the edge towards the object
        if fl.get('yaw_hold'):                                     # Stage 1: yaw goal = start yaw (hold the orientation)
            goal = torch.cat((goal[:, :3], start[:, 3:]), -1)
        s = dict(start=start, goal=goal, centre=centre, tyaw=tyaw, half=half, height=height, edge_p=edge_p,
                 edge_n=-out_n, obj_size=torch.stack((ow, ow, oh), -1), start_ok=ok.any(-1), edge_start=es,
                 has_table=torch.full((N,), tab, dtype=torch.bool, device=self.device))
        # S1: initial velocity by mode (horizontal), small vertical and yaw rates; then initial acceleration
        v0, a0 = torch.zeros(N, 4, **f), torch.zeros(N, 4, **f)
        mode = torch.full((N,), -1, dtype=torch.long, device=self.device)
        if fl['init_vel']:
            allowed = torch.tensor([m in c.vel_modes for m in VEL_MODES], device=self.device)[None].expand(N, -1).clone()
            if not tab:
                allowed[:, 3:] = False
            allowed[es] &= torch.tensor([False, False, False, True, True], device=self.device)
            mode = self._choice(allowed)
            to = goal[:, :2] - start[:, :2]
            to = to / to.norm(dim=-1, keepdim=True).clamp_min(1e-9)
            ortho = torch.stack((-to[:, 1], to[:, 0]), -1) * torch.where(self._u(N, 1) < 0.5, -1., 1.)
            esgn = torch.where(es, edge_sign, torch.where(self._u(N) < 0.5, -1., 1.))[:, None]
            dirs = torch.stack((to, ortho, -to, -out_n, along * esgn), 1)        # N, 5, 2
            spd = self._rng(*c.init_vel_frac, N) * c.v_h
            v0[:, :2] = dirs[ar, mode] * spd[:, None]
            v0[:, 2] = self._rng(-0.2, 0.2, N) * c.v_z
            v0[:, 3] = self._rng(-0.3, 0.3, N) * c.w_yaw
        if fl['init_acc']:
            d = torch.randn(N, 2, generator=self.gen, **f)
            a0[:, :2] = d / d.norm(dim=-1, keepdim=True).clamp_min(1e-9) * (self._u(N, 1) * c.init_acc_frac * c.a_h)
            a0[:, 2] = self._rng(-1, 1, N) * c.init_acc_frac * c.a_z
            a0[:, 3] = self._rng(-1, 1, N) * c.init_acc_frac * c.al_yaw
        s.update(v0=v0, a0=a0, vel_mode=mode, yaw_goal=torch.full((N,), bool(fl['yaw_goal']), dtype=torch.bool, device=self.device))
        # S2: pass-through goals (speed from pass_speeds, direction by pass_dirs); S4: departure afterwards
        pm = self._u(N) < fl['pass_share']
        spd = torch.tensor(c.pass_speeds, **f)[(self._u(N) * len(c.pass_speeds)).long().clamp_max(len(c.pass_speeds) - 1)]
        gy = goal[:, 3]
        fwd = torch.stack((torch.cos(gy), torch.sin(gy)), -1)
        sgn = torch.where(self._u(N, 1) < 0.5, -1., 1.)
        if tab:
            opts = torch.stack((along * sgn, out_n), 1)
            allow = torch.tensor([d in c.pass_dirs for d in ('edge', 'leave')], device=self.device)
        else:
            opts = torch.stack((fwd, torch.stack((-fwd[:, 1], fwd[:, 0]), -1) * sgn, -fwd), 1)
            allow = torch.tensor([d in c.pass_dirs_free for d in ('forward', 'lateral', 'backward')], device=self.device)
        k = self._choice(allow[None].expand(N, -1))
        gv = torch.cat((opts[ar, k] * spd[:, None], torch.zeros(N, 1, **f)), -1)
        s.update(pass_mode=pm, goal_vel=torch.where(pm[:, None], gv, torch.zeros_like(gv)),
                 depart_mode=pm & T(bool(fl['depart'])), depart_T=self._rng(*c.depart_time, N))
        s['obj_bias'] = self._rng(-c.object_bias, c.object_bias, N, 3) if c.object_bias > 0 else torch.zeros(N, 3, **f)
        return s

    def reset(self, mask):
        s = self._scene()
        w = lambda new, old: torch.where(mask.view(-1, *([1] * (new.dim() - 1))), new, old)
        self.p = w(s['start'], self.p)
        self.v, self.a = w(s['v0'], self.v), w(s['a0'], self.a)
        self.a_prev = w(s['a0'], self.a_prev)
        for k in ('goal', 'goal_vel', 'pass_mode', 'depart_mode', 'depart_T', 'obj_bias', 'has_table', 'edge_start', 'yaw_goal',
                  'vel_mode', 'start_ok', 'obj_size', 'edge_p', 'edge_n'):
            setattr(self, k, w(s[k], getattr(self, k)))
        self.t_centre, self.t_half = w(s['centre'], self.t_centre), w(s['half'], self.t_half)
        self.t_yaw, self.t_height = w(s['tyaw'], self.t_yaw), w(s['height'], self.t_height)
        self.departing = self.departing & ~mask
        self.depart_end = w(torch.full_like(self.depart_end, float('inf')), self.depart_end)
        # allowed depth from the gripper at the goal pose (the depth a normal grasp needs) + margin
        d_goal, below_goal, _ = self.depth(self.points(self.goal[:, :3], self.goal[:, 3]))
        self.d_allow = w(d_goal.amax(-1) + self.cfg.depth_margin, self.d_allow)
        self.goal_clear = ~below_goal.any(-1)
        self.steps = w(torch.zeros_like(self.steps), self.steps)
        self.metrics = w(torch.zeros_like(self.metrics), self.metrics)
        self.cam_last = w(torch.zeros_like(self.cam_last), self.cam_last)
        self.cam_age = w(torch.full_like(self.cam_age, 10.), self.cam_age)
        self.last_curv = w(torch.zeros_like(self.last_curv), self.last_curv)
        self.last_j = w(torch.zeros_like(self.last_j), self.last_j)
        self.prev_valid = self.prev_valid & ~mask
        self.prev_phi = w(self._phi(self.p, self.v), self.prev_phi)

    # ------------------------------------------------------------------ task
    def _errors(self, pos, yaw):
        """Position and yaw errors to the goal for pos [N, ..., 3], yaw [N, ...]."""
        shape = (pos.shape[0],) + (1,) * (pos.dim() - 2)
        e = (pos - self.goal[:, :3].view(*shape, 3)).norm(dim=-1)
        y = traj_wrap(yaw - self.goal[:, 3].view(shape))
        return e, y

    def _phi(self, p, v=None):
        """Potential for p [N, ..., 4] (and v [N, ..., 4]): -(position error + pass lanes only: pass_vel_tau *
        |linear velocity - goal velocity|) / l_ref - yaw term. The velocity part makes a pass goal a state
        (position and velocity) rather than a point, so missing it at speed and stopping before it both lose."""
        c = self.cfg
        e, y = self._errors(p[..., :3], p[..., 3])
        shape = (-1,) + (1,) * (e.dim() - 1)
        yg = self.yaw_goal.view(shape).float()
        if v is not None and c.pass_vel_tau > 0:
            gv = self.goal_vel.view(e.shape[0], *([1] * (e.dim() - 1)), 3)
            e = e + self.pass_mode.view(shape).float() * c.pass_vel_tau * (v[..., :3] - gv).norm(dim=-1)
        return -e / c.l_ref - yg * c.lambda_yaw * (1 - torch.cos(y))

    def _reached(self, P, V):
        """Goal condition per sample [N, S]: position (and yaw); stop, or pass with speed and direction."""
        c = self.cfg
        e, y = self._errors(P[..., :3], P[..., 3])
        ok = (e <= c.pos_tol) & ((y.abs() <= c.yaw_tol) | ~self.yaw_goal[:, None])
        stop = (V[..., :3].norm(dim=-1) <= c.stop_speed) & (V[..., 3].abs() <= c.stop_yaw_rate)
        sp_err, dir_err = self._pass_errors(V)
        passing = (sp_err <= c.pass_speed_tol) & (dir_err <= c.pass_dir_tol)
        return ok & torch.where(self.pass_mode[:, None], passing, stop)

    def _pass_errors(self, V):
        sp = V[..., :3].norm(dim=-1)
        gs = self.goal_vel.norm(dim=-1)[:, None]
        cosang = (V[..., :3] * self.goal_vel[:, None]).sum(-1) / (sp * gs).clamp_min(1e-9)
        return (sp - gs).abs(), torch.arccos(cosang.clamp(-1, 1))

    # ------------------------------------------------------------------ observation
    def observe(self):
        c, p, v, a = self.cfg, self.p, self.v, self.a
        fl = c.flags()
        yaw = p[:, 3]
        cs, sn = torch.cos(yaw), torch.sin(yaw)
        def yf(x):                      # horizontal vector into the yaw frame, z kept
            return torch.stack((cs * x[:, 0] + sn * x[:, 1], -sn * x[:, 0] + cs * x[:, 1], x[:, 2]), -1)
        sv, sa = traj.scale_vec(c, 1, self.device), traj.scale_vec(c, 2, self.device)
        target = self.goal[:, :3] + self.obj_bias                     # known object position (with its error)
        rel = yf(target - p[:, :3])
        gy = traj_wrap(self.goal[:, 3] - yaw)
        ymask = self.yaw_goal[:, None].float()
        now = self.steps.float() * c.replan
        left = torch.where(self.departing, (self.depart_end - now).clamp(0, 1), torch.zeros_like(now))
        parts = [p[:, 2:3], torch.stack((sn, cs), -1), yf(v[:, :3]) / sv[:3], v[:, 3:4] / sv[3],
                 yf(a[:, :3]) / sa[:3], a[:, 3:4] / sa[3], rel, torch.stack((torch.sin(gy), torch.cos(gy)), -1) * ymask,
                 ymask, self.pass_mode[:, None].float(), yf(self.goal_vel) / sv[:3],
                 self.depart_mode[:, None].float(), self.departing[:, None].float(), left[:, None]]
        if c.table_obs == 'oracle':
            tm = self.has_table[:, None].float()
            tc = yf(torch.cat((self.t_centre - p[:, :2], torch.zeros(self.N, 1, **self.f)), -1))[:, :2]
            dt_ = self.t_yaw - yaw
            en = yf(torch.cat((self.edge_n, torch.zeros(self.N, 1, **self.f)), -1))[:, :2]
            d, _, sdf = self.depth(self.points(p[:, :3], yaw))
            parts += [tm * x for x in (tc, torch.stack((torch.sin(2 * dt_), torch.cos(2 * dt_)), -1), self.t_half,
                                       (self.t_height - p[:, 2])[:, None], en, self.d_allow[:, None],
                                       d.amax(-1, keepdim=True), sdf.amin(-1, keepdim=True).clamp(-1, 1))] + [tm]
        if c.camera_obs:
            parts.append(self._camera())
        H = c.history_points
        hist = torch.zeros(self.N, 4 * H + 1, **self.f)
        if self.prev_plan is not None and self.prev_plan.shape[1] == self.K:
            idx = torch.arange(1, H + 1, device=self.device) * (self.K // (H + 1)) + self.M - 1
            idx = idx.clamp_max(self.K - 1)
            pp = self.prev_plan[:, idx]                                            # N, H, 4
            d = pp[..., :3] - p[:, None, :3]
            rel_h = torch.stack((cs[:, None] * d[..., 0] + sn[:, None] * d[..., 1],
                                 -sn[:, None] * d[..., 0] + cs[:, None] * d[..., 1], d[..., 2]), -1)
            vm = self.prev_valid[:, None].float()
            hist = torch.cat(((torch.cat((rel_h, (pp[..., 3] - yaw[:, None])[..., None]), -1) * vm[..., None]).flatten(1), vm), -1)
        parts.append(hist)
        return torch.cat(parts, -1)

    def object_corners(self):
        hw = self.obj_size / 2
        sx = torch.tensor([-1, 1, 1, -1, -1, 1, 1, -1], **self.f)
        sy = torch.tensor([-1, -1, 1, 1, -1, -1, 1, 1], **self.f)
        sz = torch.tensor([-1, -1, -1, -1, 1, 1, 1, 1], **self.f)
        yaw = self.goal[:, 3:4]
        lx, ly = sx * hw[:, :1], sy * hw[:, 1:2]
        x = torch.cos(yaw) * lx - torch.sin(yaw) * ly
        y = torch.sin(yaw) * lx + torch.cos(yaw) * ly
        return torch.stack((x, y, sz * hw[:, 2:3]), -1) + self.goal[:, None, :3]

    def _camera(self):
        det, centre, size = sensors.camera_bbox(self.object_corners(), self.p[:, :3], self.p[:, 3], self.Rrp)
        cur = torch.cat((centre, size), -1)
        delta = torch.where(det[:, None] & (self.cam_age[:, None] < 1.0), cur - self.cam_last, torch.zeros_like(cur))
        self.cam_last = torch.where(det[:, None], cur, self.cam_last)
        self.cam_age = torch.where(det, torch.zeros_like(self.cam_age), self.cam_age + self.cfg.replan)
        return torch.cat((cur, delta, det[:, None].float(), self.cam_age[:, None].clamp_max(1.0)), -1)

    # ------------------------------------------------------------------ step
    def goal_state(self):
        """Target state for references (N1, B3): the observed object position (with its bias), the goal yaw
        (unwrapped near the current yaw; the current yaw without a yaw goal), the goal velocity, zero
        acceleration. While departing: a point moving on with the goal velocity."""
        p = self.p
        gy = torch.where(self.yaw_goal, p[:, 3] + traj_wrap(self.goal[:, 3] - p[:, 3]), p[:, 3])
        pos = self.goal[:, :3] + self.obj_bias
        now = self.steps.float() * self.cfg.replan
        since = torch.where(self.departing, now - (self.depart_end - self.depart_T), torch.zeros_like(now))
        pos = pos + self.goal_vel * since[:, None]
        pT = torch.cat((pos, gy[:, None]), -1)
        vT = torch.cat((self.goal_vel, torch.zeros_like(gy[:, None])), -1)
        return pT, vT, torch.zeros_like(pT)

    def reference(self):
        if self.cfg.method == 'B' and self.cfg.b_mode == 'residual':
            return traj.reference_terminal(self.cfg, self.p, self.v, self.a, *self.goal_state(), self.cfg.horizon)
        return None

    def plan(self, action):
        return self.planner.plan(action, self.p, self.v, self.a, self.a_prev, self.reference(),
                                 yaw_free=self.yaw_goal if self.cfg.yaw_fixed_without_goal else None)

    def step(self, action):
        return self.execute(self.plan(action))

    def execute(self, plan):
        """Run one policy period of a plan (from the planner or a non-learned baseline: dict with samples
        p, v, a, j [N, K, 4] from the current state, lam, fallback, raw_violation, violation and either the
        method's parameters or 'jerk_cost' = callable(t_end) -> integral)."""
        c, N, M, K = self.cfg, self.N, self.M, self.K
        P, V, A, J = plan['p'], plan['v'], plan['a'], plan['j']
        Pe, Ve = P[:, :M], V[:, :M]
        d, below, _ = self.depth(self.points(Pe[..., :3], Pe[..., 3]))          # N, M, P
        dg, dt_ = d.amax(-1), d[..., 0]                                              # gripper, TCP depth
        excess = (dg - self.d_allow[:, None]).clamp_min(0)
        hit = below.any(-1)
        x0, x1, y0, y1, z0, z1 = c.workspace
        out_b = ((Pe[..., 0] < x0) | (Pe[..., 0] > x1) | (Pe[..., 1] < y0) | (Pe[..., 1] > y1)
                 | (Pe[..., 2] < z0) | (Pe[..., 2] > z1))
        was_dep = self.departing
        reach = self._reached(Pe, Ve) & ~was_dep[:, None]
        k = torch.arange(M, device=self.device)
        big = torch.full((N, M), M, device=self.device)
        first = lambda x: torch.where(x, k, big).amin(-1)
        k_reach = first(reach)
        ar = torch.arange(N, device=self.device)
        tabs = self.steps.float()[:, None] * c.replan + (k + 1).float() * c.sample_dt      # N, M
        new_pass = k_reach < M
        dep_end = torch.where(new_pass & self.depart_mode, tabs[ar, k_reach.clamp_max(M - 1)] + self.depart_T,
                              self.depart_end)
        k_succ = torch.where(self.depart_mode, first(tabs >= dep_end[:, None] - 1e-6), k_reach)
        times = torch.stack((first(hit), first(out_b), k_succ), -1)
        t_end = times.amin(-1)
        kind = torch.where(t_end < M, (times == t_end[:, None]).float().argmax(-1), -1)  # ties: failure first
        collided, outside, success = kind == 0, kind == 1, kind == 2
        end = torch.where(t_end < M, t_end, torch.full_like(t_end, M - 1))
        used = (k[None] <= end[:, None]).float()
        t_exec = (end + 1).float() * c.sample_dt
        new_p, new_v, new_a = P[ar, end], V[ar, end], A[ar, end]
        # reward (progress frozen once the goal has been passed in S4)
        kp = torch.where(new_pass, k_reach.clamp_max(M - 1), end)
        phi = self._phi(P[ar, kp], V[ar, kp])
        r_prog = torch.where(was_dep, torch.zeros_like(phi), c.progress_gamma * phi - self.prev_phi)
        c_in = ((excess / c.depth_ref) ** 2 * used).sum(-1) * c.sample_dt
        c_jerk = plan['jerk_cost'](t_exec) if 'jerk_cost' in plan else self.planner.jerk_cost(plan, self.a_prev, t_exec)
        failure = collided | outside
        parts = dict(progress=c.w_progress * r_prog, goal=c.w_goal * success.float(), penetration=-c.w_in * c_in,
                     jerk=-c.w_jerk * c_jerk, time=-c.w_time * t_exec, failure=-c.w_failure * failure.float())
        reward = sum(parts.values())
        pred = self._pred_quality(plan, was_dep) if P.shape[1] == K and (c.aux_prediction or self.record) else None
        if c.aux_prediction and pred is not None:
            s = c.aux_weight * c.replan / pred['T']
            aux = dict(aux_progress=s * c.w_progress * pred['progress'], aux_penetration=-s * c.w_in * pred['c_in'],
                       aux_jerk=-s * c.w_jerk * pred['c_jerk'], aux_interference=-s * c.w_failure * pred['interference'],
                       aux_violation=-s * c.w_failure * (1 - plan.get('lam_groups', plan['lam'][:, None])).mean(-1))
            reward = reward + sum(aux.values())
            parts.update(aux)
        if self.record:
            self._metrics(plan, used, dg, dt_, excess, end, c_jerk, pred, was_dep, new_pass, k_reach)
        self.prev_phi = phi
        self.steps += 1
        self.a_prev = plan['params'] if (c.method == 'A' and 'jerk_cost' not in plan) else new_a
        self.p, self.v, self.a = new_p, new_v, new_a
        self.departing = was_dep | (new_pass & self.depart_mode)
        self.depart_end = dep_end
        self.prev_plan, self.prev_valid = P, torch.ones(N, dtype=torch.bool, device=self.device)
        terminated = success | failure
        truncated = ~terminated & (self.steps >= c.max_steps)
        reason = torch.where(success, 1, torch.where(collided, 2, torch.where(outside, 3, torch.where(truncated, 4, 0))))
        done = terminated | truncated
        info = dict(reason=reason, plan=plan, parts=parts, final_obs=self.observe(),
                    metrics=self.metrics.clone() if self.record else None, steps=self.steps.clone(),
                    p=self.p.clone(), v=self.v.clone(), a=self.a.clone(), end=end, depth=dg, excess=excess,
                    tcp_depth=dt_, departing=self.departing.clone())
        self.reset(done)
        return self.observe(), reward, terminated, truncated, info

    def _pred_quality(self, plan, was_dep):
        """Predicted part after the executed period (not executed; its end is not treated as reached):
        potential gain to the closest predicted sample, excess-depth and jerk integrals, interference share."""
        c, M = self.cfg, self.M
        P, Jp = plan['p'][:, M:], plan['j'][:, M:]
        T = (self.K - M) * c.sample_dt
        prog = self._phi(P, plan['v'][:, M:]).amax(-1) - self._phi(plan['p'][:, M - 1], plan['v'][:, M - 1])
        prog = torch.where(was_dep, torch.zeros_like(prog), prog)
        d, below, _ = self.depth(self.points(P[..., :3], P[..., 3]))
        ex = (d.amax(-1) - self.d_allow[:, None]).clamp_min(0)
        return dict(T=T, progress=prog, c_in=((ex / c.depth_ref) ** 2).sum(-1) * c.sample_dt,
                    c_jerk=(Jp ** 2 * self.wj).sum(-1).sum(-1) * c.sample_dt, max_excess=ex.amax(-1),
                    interference=below.any(-1).float().mean(-1))

    def _metrics(self, plan, used, dg, dt_, excess, end, c_jerk, pred, was_dep, new_pass, k_reach):
        c, M, m = self.cfg, self.M, self.metrics.clone()
        idx = self.metric_names.index
        if pred is not None:
            m[:, idx('pred_max_excess')] = torch.maximum(m[:, idx('pred_max_excess')], pred['max_excess'])
            m[:, idx('pred_interference')] = torch.maximum(m[:, idx('pred_interference')], (pred['interference'] > 0).float())
            m[:, idx('pred_jerk')] += pred['c_jerk'] / pred['T']
            m[:, idx('pred_progress')] += pred['progress']
            m[:, idx('pred_n')] += 1
        m[:, idx('depart_max_excess')] = torch.maximum(m[:, idx('depart_max_excess')],
                                                      (excess * used).amax(-1) * was_dep.float())
        ar = torch.arange(self.N, device=self.device)
        se, de = self._pass_errors(plan['v'][ar, k_reach.clamp_max(M - 1)][:, None])
        np_ = new_pass & self.pass_mode
        m[:, idx('pass_speed_error')] = torch.where(np_, se[:, 0], m[:, idx('pass_speed_error')])
        m[:, idx('pass_dir_error')] = torch.where(np_, de[:, 0], m[:, idx('pass_dir_error')])
        m[:, idx('passed')] = torch.maximum(m[:, idx('passed')], np_.float())
        V, A, J = plan['v'][:, :M], plan['a'][:, :M], plan['j'][:, :M]
        sp = V[..., :3].norm(dim=-1)
        m[:, idx('path')] += (sp * used).sum(-1) * c.sample_dt
        for name, x in (('max_tcp_depth', dt_), ('max_depth', dg), ('max_excess', excess),
                        ('v_max', sp), ('a_max', A[..., :3].norm(dim=-1))):
            m[:, idx(name)] = torch.maximum(m[:, idx(name)], (x * used).amax(-1))
        m[:, idx('excess_time')] += ((excess > 0).float() * used).sum(-1) * c.sample_dt
        m[:, idx('excess_integral')] += (excess * used).sum(-1) * c.sample_dt
        m[:, idx('jerk_sq')] += c_jerk
        jl, jy = J[..., :3].norm(dim=-1), J[..., 3].abs()
        m[:, idx('jerk_max_lin')] = torch.maximum(m[:, idx('jerk_max_lin')], (jl * used).amax(-1))
        m[:, idx('jerk_max_yaw')] = torch.maximum(m[:, idx('jerk_max_yaw')], (jy * used).amax(-1))
        m[:, idx('jerk_sum_lin')] += (jl ** 2 * used).sum(-1)
        m[:, idx('jerk_sum_yaw')] += (jy ** 2 * used).sum(-1)
        m[:, idx('lam_sum')] += plan['lam']
        m[:, idx('corrected')] += (plan['lam'] < 1 - 1e-6).float()
        m[:, idx('fallback')] += plan['fallback'].float()
        m[:, idx('raw_violation')] += plan['raw_violation'].float()
        m[:, idx('violation')] += plan['violation'].float()
        # replanning: the new plan against the previous plan over their common future (B, C)
        if plan['p'].shape[1] == self.K and self.prev_plan is not None and self.prev_plan.shape[1] == self.K:
            K, valid = self.K, self.prev_valid.float()
            old = self.prev_plan[:, M:]
            new = plan['p'][:, :K - M]
            dp = (new[..., :3] - old[..., :3]).norm(dim=-1).mean(-1)
            dy = traj_wrap(new[..., 3] - old[..., 3]).abs().mean(-1)
            ov, oa = self.prev_vel[:, M:], self.prev_acc[:, M:]
            dv = (plan['v'][:, :K - M, :3] - ov[..., :3]).norm(dim=-1).mean(-1)
            da = (plan['a'][:, :K - M, :3] - oa[..., :3]).norm(dim=-1).mean(-1)
            for name, x in (('overlap_pos', dp), ('overlap_yaw', dy), ('overlap_vel', dv), ('overlap_acc', da)):
                m[:, idx(name)] += x * valid
        self.prev_vel, self.prev_acc = plan['v'], plan['a']
        m[:, idx('jerk_jump')] += (J[:, 0, :3] - self.last_j[:, :3]).norm(dim=-1) * (m[:, idx('replans')] > 0).float()
        self.last_j = J[torch.arange(self.N, device=self.device), end]
        # curvature |v x a| / |v|^3 where |v| > 0.05 m/s (it diverges near zero speed)
        cr = torch.linalg.cross(V[..., :3], A[..., :3]).norm(dim=-1)
        ok = (sp > 0.05).float() * used
        kappa = cr / sp.clamp_min(0.05) ** 3
        m[:, idx('curv_max')] = torch.maximum(m[:, idx('curv_max')], (kappa * ok).amax(-1))
        m[:, idx('curv_sum')] += (kappa * ok).sum(-1)
        m[:, idx('curv_n')] += ok.sum(-1)
        dk = torch.diff(torch.cat((self.last_curv[:, None], kappa), 1), dim=1).abs()
        m[:, idx('curv_change')] += (dk * ok).sum(-1)
        self.last_curv = kappa[torch.arange(self.N, device=self.device), end]
        m[:, idx('samples')] += used.sum(-1)
        m[:, idx('replans')] += 1
        self.metrics = m


def traj_wrap(a):
    return torch.remainder(a + math.pi, 2 * math.pi) - math.pi
