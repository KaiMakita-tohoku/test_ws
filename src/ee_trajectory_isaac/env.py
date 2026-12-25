"""Batched grasp-and-leave task for the EE alone (4 DoF TCP). RSL-RL VecEnv interface.

One policy step = 0.1 s = 10 ticks of 100 Hz (EE command, IR, automatic gripper) = 20 physics steps.
The task logic is shared; the backend moves the EE and the object:
  GeometricBackend  ideal tracking, geometric capture (NOT a physical grasp; for fast checks)
  sim.PhysicsBackend  Isaac Lab / PhysX, the object is held by contact and friction only

True object pose, contacts and the true hold are used for the virtual IR sensor and for the evaluation (`true_*`)
only; observations, rewards, terminations and the decoder use the known initial object position and size, the TCP
state, the IR reading, the finger opening and the oracle map.
"""
import math

import torch
from tensordict import TensorDict

import gripper as G
from map_provider import OracleMap
from trajectory import CLOSING, HOLDING, OPEN, Planner, decode, group_norms, jerk_cost_rate, jerk_integral, quintic, rot2, wrap

REASONS = ('running', 'success', 'table', 'empty', 'drop', 'timeout')        # outcome as seen by the proxies


class GeometricBackend:
    can_resize = True

    def __init__(self, cfg, device):
        self.cfg, self.device = cfg, device
        N = cfg.num_envs
        z = lambda *s: torch.zeros(N, *s, device=device)
        self.p, self.v, self.q = z(4), z(4), z(2)
        self.obj_p, self.obj_axis, self.obj_v = z(3), z(3), z(3)
        self.obj_axis[:, 2] = 1
        self.captured, self.gone = z().bool(), z().bool()
        self.rel = z(3)
        self.contact = self.contact_max = z()
        self.offset = z()

    def reset(self, m, p, v, s):
        M = m[:, None]
        self.p, self.v = torch.where(M, p, self.p), torch.where(M, v, self.v)
        self.q = torch.where(M, G.TRAVEL, self.q)
        self.obj_p = torch.where(M, s['obj'], self.obj_p)
        self.obj_v = torch.where(M, 0., self.obj_v)
        self.captured, self.gone = self.captured & ~m, self.gone & ~m
        self.r, self.h = s['d'] / 2, s['h']

    def advance(self, p, v, a, q_cmd):
        """Ideal tracking. The fingers stop at the object when its axis lies between the pads; an object touched
        from outside the opening is counted as knocked away."""
        dt = self.cfg.tick
        self.p, self.v = p, v
        l = rot2(-p[:, 3], self.obj_p - p[:, :3])
        x, y = l[:, 0], l[:, 1]
        overlap = l[:, 2].abs() < self.h / 2 + 0.018
        lo, hi = G.FINGER_X
        q = self.q[:, 0]
        near = overlap & ~self.captured & ~self.gone
        inside = (x > lo + 0.005) & (x < hi - 0.002)
        # finger slabs: inner face at q + pad, about 0.012 thick near the tip
        dx = (lo - x).clamp_min(0) + (x - hi).clamp_min(0)
        ay, inner = y.abs(), q + G.PAD_Y0
        dy = (inner - ay).clamp_min(0) + (ay - inner - 0.012).clamp_min(0)
        blocked = near & (dx.square() + dy.square() < (self.r - 0.002).clamp_min(0) ** 2)
        palm = near & (x < lo + self.r - 0.002) & (x > lo - 0.05) & (ay < 0.08)
        closing = q_cmd < G.TRAVEL
        stop = (self.r - G.PAD_Y0).clamp_min(0)
        cap = near & closing & inside & (ay < inner) & (torch.maximum(q_cmd, stop - 1e-4) <= stop)
        self.captured |= cap
        self.gone |= (blocked & ~(closing & inside & (ay < inner)) | palm) & ~self.captured
        self.rel = torch.where(cap[:, None], torch.stack((x, torch.zeros_like(y), l[:, 2]), -1), self.rel)
        new = p[:, :3] + rot2(p[:, 3], self.rel)
        old = self.obj_p
        self.obj_p = torch.where(self.captured[:, None], new, self.obj_p)
        self.obj_p = torch.where(self.gone[:, None], torch.full_like(old, -9.), self.obj_p)
        self.obj_v = torch.where(self.captured[:, None], (self.obj_p - old) / dt, 0.)
        self.q = torch.where(self.captured, torch.maximum(q_cmd, stop), q_cmd)[:, None].expand(-1, 2)

    def held(self):
        return self.captured


class GraspEnv:
    def __init__(self, cfg, device='cuda:0', backend=None, record=False):
        self.cfg, self.device, self.N = cfg, torch.device(device), cfg.num_envs
        self.gen = torch.Generator(self.device).manual_seed(cfg.seed)
        self.planner = Planner(cfg, self.device)
        self.points = G.GripperPoints(self.device)
        self.grip = G.GripperControl(cfg, self.N, self.device)
        self.back = backend or GeometricBackend(cfg, self.device)
        self.record = record
        N = self.N
        z = lambda *s: torch.zeros(N, *s, device=self.device)
        self.scene = dict(centre=z(2), tyaw=z(), half=z(2), top=z(), thick=z(), d=z(), h=z(), m=z(), obj=z(3),
                          edge_n=z(2), region=z(2), demand=z(), start_ok=z())
        self.cell = None                                                     # optional per-lane start bins (analyze.py)
        self.dims = None if self.back.can_resize else self.back.dims
        self.ref = [z(4), z(4), z(4)]
        self.v_prev, self.a_est, self.grasp_p, self.yaw_l = z(4), z(4), z(3), z()
        self.eta, self.prev_yaw, self.hist, self.hist_ok = z(), z(), z(5, 4), z().bool()
        self.exit_d, self.exit_lift, self.z_hold = z(), z(), z()
        self.t, self.first_ir, self.first_hold, self.max_contact = z(), z() - 1, z() - 1, z()
        self.hold_p, self.hold_t, self.was_held, self.was_true = z(), z(), z().bool(), z().bool()
        self.ir = z().bool()
        self.ex_peak, self.contact_last, self.stall_t = z(), z(), z()
        self.eta_kept = self.eta_free = z().bool()
        self.S = {}                                                         # per-episode sums / maxima
        self.reject = z()
        # rsl_rl VecEnv attributes
        self.num_envs, self.num_actions, self.max_episode_length = N, cfg.act_dim, cfg.max_steps
        self.episode_length_buf = torch.zeros(N, dtype=torch.long, device=self.device)
        self.log = {}
        self.reset(torch.ones(N, dtype=torch.bool, device=self.device))
        self.obs_dim = self.observe().shape[1]

    # ------------------------------------------------------------------ scenes
    def _u(self, lo, hi, *s):
        return lo + (hi - lo) * torch.rand(self.N, *s, generator=self.gen, device=self.device)

    def sample_dims(self, rand):
        c = self.cfg
        f = lambda r: self._u(*r) if rand else torch.full((self.N,), sum(r) / 2, device=self.device)
        return dict(half=torch.stack((f(c.table_w), f(c.table_d)), -1) / 2, thick=f(c.table_t), d=f(c.obj_d), h=f(c.obj_h),
                    m=f(c.obj_m) if rand else torch.full((self.N,), 0.1, device=self.device))

    def _new_scene(self):
        c, N, fl = self.cfg, self.N, self.cfg.flags()
        rs = fl['rand_scene']
        s = dict(self.dims or self.sample_dims(rs))
        pick = lambda r, v: self._u(*r) if rs else torch.full((N,), v, device=self.device)
        s['top'], s['tyaw'] = pick(c.table_h, 0.75), pick((-math.pi, math.pi), 0.)
        s['centre'] = torch.stack((pick((-0.2, 0.2), 0.), pick((-0.2, 0.2), 0.)), -1)
        depth = torch.maximum(pick(c.obj_edge, 0.10), s['d'] / 2 + 0.005)
        side = torch.randint(4, (N,), generator=self.gen, device=self.device) if rs else torch.zeros(N, dtype=torch.long, device=self.device)
        ax, sg = side % 2, torch.where(side < 2, -1., 1.)
        ar = torch.arange(N, device=self.device)
        along = (s['half'][ar, 1 - ax] - depth).clamp_min(0) * pick((-1., 1.), 0.)
        if c.obj_corner > 0:
            d2 = torch.maximum(self._u(*c.obj_edge), s['d'] / 2 + 0.005)
            near = (s['half'][ar, 1 - ax] - d2) * torch.where(self._u(0, 1) < 0.5, -1., 1.)
            along = torch.where(self._u(0, 1) < c.obj_corner, near, along)
        l = torch.zeros(N, 2, device=self.device)
        l[ar, ax], l[ar, 1 - ax] = sg * (s['half'][ar, ax] - depth), along
        n = torch.zeros_like(l)
        n[ar, ax] = sg
        s['edge_n'] = rot2(s['tyaw'], n)
        s['obj'] = torch.cat((s['centre'] + rot2(s['tyaw'], l), (s['top'] + s['h'] / 2)[:, None]), -1)
        s['region'], s['demand'] = torch.zeros(N, 2, device=self.device), torch.zeros(N, device=self.device)
        if c.exit_mode == 'region':
            # first point at region_sdf outside the outline on a ray from the object
            f = self._u(-c.region_fan, c.region_fan) * math.pi / 180
            m = OracleMap(s['centre'], s['tyaw'], s['half'], s['top'], s['thick'])
            t = torch.linspace(0, 2.5, 126, device=self.device)
            p = s['obj'][:, None, :2] + t[None, :, None] * rot2(f, s['edge_n'])[:, None]
            s['region'] = p[ar, (m.sdf(p) >= c.region_sdf).float().argmax(-1)]
            s['demand'] = (self._u(0, 1) < c.exit_share).float() if c.exit_share < 1 else torch.ones(N, device=self.device)
        return s

    def _start(self, s, K=24):
        """Start states: K candidates per lane, the first valid one (outside the table outline, recoverable)."""
        c, N, fl = self.cfg, self.N, self.cfg.flags()
        rnd = fl['rand_start']
        u = lambda lo, hi, v: self._u(lo, hi, K) if rnd else torch.full((N, K), v, device=self.device)
        r, fan, dyaw, dz = u(*c.start_r, 0.45), u(-c.start_fan, c.start_fan, 0.), u(-c.start_yaw, c.start_yaw, 0.), u(*c.start_z, 0.15)
        ang = torch.atan2(s['edge_n'][:, 1], s['edge_n'][:, 0])[:, None] + fan
        xy = s['obj'][:, None, :2] + r[..., None] * torch.stack((torch.cos(ang), torch.sin(ang)), -1)
        p = torch.cat((xy, (s['top'][:, None] + dz)[..., None], wrap(ang + math.pi + dyaw)[..., None]), -1)
        v, a = torch.zeros(N, K, 4, device=self.device), torch.zeros(N, K, 4, device=self.device)
        rand_dir = lambda: torch.nn.functional.normalize(torch.randn(N, K, 2, generator=self.gen, device=self.device), dim=-1)
        if fl['v0']:
            v[..., :2] = rand_dir() * self._u(*c.v0_frac, K)[..., None] * c.v_lim[0]
            v[..., 2:] = self._u(-0.4, 0.4, K, 2) * torch.tensor(c.v_lim[1:], device=self.device)
        if fl['a0']:
            a[..., :2] = rand_dir() * self._u(0, c.a0_frac, K)[..., None] * c.a_lim[0]
            a[..., 2:] = self._u(-c.a0_frac, c.a0_frac, K, 2) * torch.tensor(c.a_lim[1:], device=self.device)
        fits = None
        if c.v0_range is not None or self.cell is not None:
            rad = math.pi / 180
            sign = lambda: torch.where(self._u(0, 1, K) < 0.5, -1., 1.)
            b = self.cell or dict(v=torch.tensor(c.v0_range, device=self.device).expand(N, 2), dir=torch.tensor(c.v0_dir, device=self.device).expand(N, 2))
            mix = lambda r: r[:, :1] + (r[:, 1:] - r[:, :1]) * self._u(0, 1, K)
            sp, th = mix(b['v']), ang + math.pi + sign() * mix(b['dir']) * rad     # ang + pi: from the TCP to the object
            v = torch.stack((sp * torch.cos(th), sp * torch.sin(th), self._u(-c.v0_z, c.v0_z, K) * c.v_lim[1], sign() * self._u(*c.w0_range, K) * rad), -1)
            am, at = self._u(*c.a0_range, K), self._u(-math.pi, math.pi, K)
            a = torch.stack((am * torch.cos(at), am * torch.sin(at), torch.zeros_like(am), sign() * self._u(*c.alpha0_range, K) * rad), -1)
            # the initial acceleration can only be removed at the jerk limit: speed reached meanwhile
            peak = (v[..., :2] + a[..., :2] * (am / (2 * c.j_lim[0]))[..., None]).norm(dim=-1)
            peak_w = (v[..., 3] + a[..., 3] * a[..., 3].abs() / (2 * c.j_lim[2])).abs()
            fits = (peak <= c.v_lim[0]) & (peak_w <= c.v_lim[2])
        m = OracleMap(s['centre'], s['tyaw'], s['half'], s['top'], s['thick'])
        q = torch.full((N * K, 2), G.TRAVEL, device=self.device)
        sdf = m.sdf(self.points(p.flatten(0, 1), q)[..., :2].reshape(N, -1, 2)).view(N, K, -1).amin(-1)
        # outside the outline, and room to brake (about v^2 / 2a plus the jerk-limited build-up)
        vh, vz = v[..., :2].norm(dim=-1), v[..., 2]
        room = vh ** 2 / (2 * c.a_lim[0]) + 0.3 * vh
        low = dz - 0.07 < (-vz).clamp_min(0) * 0.3 + vz ** 2 / (2 * c.a_lim[1])
        ok = (sdf > 0.01 + torch.where(low, room, 0.)) if rnd else sdf > 0.01
        if fits is not None:
            ok &= fits
        s['start_ok'] = ok.any(-1).float()
        ar, i = torch.arange(N, device=self.device), torch.where(ok.any(-1), ok.float().argmax(-1), sdf.argmax(-1))
        return p[ar, i], v[ar, i], a[ar, i], 1 - ok.float().mean(-1)

    def reset(self, m):
        """Masked reset of all lanes in m (bool [N])."""
        s = self._new_scene()
        w = lambda new, old: torch.where(m.view(-1, *([1] * (old.dim() - 1))), new, old)
        p, v, a, rej = self._start(s)
        self.scene = {k: w(s[k], self.scene[k]) for k in self.scene}
        s = self.scene
        self.map = OracleMap(s['centre'], s['tyaw'], s['half'], s['top'], s['thick'])
        self.grasp_p = torch.cat((s['obj'][:, :2], (s['top'] + (s['h'] / 2).clamp_min(self.cfg.grasp_h_min))[:, None]), -1)
        self.obj_depth = (-self.map.sdf(s['obj'][:, None, :2])[:, 0]).clamp_min(0)
        self.region_d0 = (s['region'] - s['obj'][:, :2]).norm(dim=-1).clamp_min(0.1)
        self.back.reset(m, p, v, s)
        self.grip.reset(m)
        self.ref = [w(x, y) for x, y in zip((p, v, a), self.ref)]
        self.v_prev, self.a_est = w(v, self.v_prev), w(a, self.a_est)
        self.yaw_l, self.prev_yaw = w(p[:, 3], self.yaw_l), w(p[:, 3], self.prev_yaw)
        for k, x in dict(eta=0., hist=0., t=0., hold_p=0., hold_t=0., exit_d=0., exit_lift=0., z_hold=0., max_contact=0., ex_peak=0., contact_last=0., stall_t=0.,
                         first_ir=-1., first_hold=-1.).items():
            setattr(self, k, w(torch.full_like(getattr(self, k), x), getattr(self, k)))
        for k in ('hist_ok', 'was_held', 'was_true', 'ir'):
            setattr(self, k, getattr(self, k) & ~m)
        self.episode_length_buf = torch.where(m, 0, self.episode_length_buf)
        self.reject = w(rej, self.reject)
        self.dist = torch.where(m, (p[:, :3] - self.grasp_p).norm(dim=-1), getattr(self, 'dist', self.reject))
        self.S = {k: torch.where(m, 0., x) for k, x in self.S.items()}

    # ------------------------------------------------------------------ observation
    def observe(self):
        """Policy input; every entry is available on the robot (map: oracle condition). OBS lists the layout."""
        c, m, b = self.cfg, self.map, self.back
        p, v, q, yaw = b.p, b.v, b.q, b.p[:, 3]
        s = self.scene
        N, st = self.N, self.grip.state
        body = lambda x: rot2(-yaw, x)
        one = lambda x: x[:, None].float()
        lv = lambda x, l: torch.cat((body(x[:, :3]) / torch.tensor([l[0], l[0], l[1]], device=self.device), x[:, 3:] / l[2]), -1)
        xy = p[:, None, :2]
        n = m.normal(xy)[:, 0]
        sd = m.sdf(xy)[:, 0]
        pts = self.points(p, q)
        sdp = m.sdf(pts[..., :2])
        deep = (-sdp).amax(-1).clamp_min(0)
        clear = torch.maximum(sdp, pts[..., 2] - s['top'][:, None]).amin(-1)          # distance to the board from above/outside
        rays, ok = m.rays(p[:, :2], yaw, c.n_dirs, c.ray_max)
        known = one(st != HOLDING)                                         # initial position: meaningless once moved
        dpsi = self.prev_yaw - yaw
        H = self.hist
        hl = torch.cat([torch.cat((body(H[:, i, :3] - p[:, :3]) / 0.5, torch.sin(H[:, i, 3:] - p[:, 3:])), -1)
                        for i in range(5)], -1)
        parts = [('v', lv(v, c.v_lim)), ('a', lv(self.a_est, c.a_lim)),
                 ('object', body(self.grasp_p - p[:, :3]) / 0.5 * known), ('object_known', known),
                 ('object_size', torch.stack((s['d'] / 0.05, s['h'] / 0.1), -1)),
                 ('depth_tcp', one((-sd).clamp_min(0)) / 0.2), ('depth_max', one(deep) / 0.2),
                 ('depth_object', one(self.obj_depth) / 0.2), ('depth_rel', one(deep - self.obj_depth) / 0.2),
                 ('sdf_tcp', one(sd.clamp(-1, 1))),
                 ('normal', body(n)), ('v_n', one((v[:, :2] * n).sum(-1)) / c.v_lim[0]),
                 ('a_n', one((self.a_est[:, :2] * n).sum(-1)) / c.a_lim[0]),
                 ('height', one(p[:, 2] - s['top']) / 0.2), ('clearance', one(clear.clamp(-0.2, 0.5)) / 0.2),
                 ('map_confidence', torch.full((N, 1), m.confidence, device=self.device)),
                 ('rays', rays / c.ray_max), ('rays_valid', ok.float()),
                 ('prev_yaw', torch.stack((torch.sin(dpsi), torch.cos(dpsi)), -1)), ('prev_eta', one(self.eta) / c.t_grasp[1]),
                 ('hist', hl * one(self.hist_ok)), ('hist_ok', one(self.hist_ok)),
                 ('ir', one(self.ir)), ('ir_time', one((self.grip.since_ir * c.tick).clamp_max(2.)) / 2),
                 ('opening', one(q.mean(-1)) / G.TRAVEL), ('finger_speed', one((q.mean(-1) - self.grip.prev_q) / c.tick) / 0.1),
                 ('state', torch.nn.functional.one_hot(st, 3).float())]
        if c.obs_exit:                                                      # demanded exit in the TCP frame, zeros without a demand
            on = one(s['demand'])
            r = body(s['region'] - p[:, :2]) * on
            parts += [('exit_dir', r / r.norm(dim=-1, keepdim=True).clamp_min(1e-6)), ('exit_pos', r / 0.5), ('exit_mask', on)]
        self.layout = [(k, x.shape[1]) for k, x in parts]
        return torch.cat([x for _, x in parts], -1).clamp(-5, 5)

    def get_observations(self):
        return TensorDict({'policy': self.observe()}, batch_size=[self.N], device=self.device)

    # ------------------------------------------------------------------ step
    def make_plan(self, action):
        tg = decode(self.cfg, action, self.ref[0], self.grip.state, self.grasp_p, self.yaw_l)
        return self.plan(tg)

    def plan(self, tg):
        """Targets -> plan. eta_slack: while the gripper is open and the planned grasp time is still ahead, the new grasp time (after
        the stretching) is at most the remaining one + eta_slack. If no such duration keeps the motion limits, the rest of the
        previous plan goes on (same gripper state, same grasp time); if that one breaks a limit too, the limits come first and the
        time may slip (eta_free). After the arrival without an IR reading, or once the IR reacted, a new time is free."""
        c, off = self.cfg, torch.zeros(self.N, dtype=torch.bool, device=self.device)
        self.eta_kept = self.eta_free = off
        if c.eta_slack is None:
            return self.planner.plan(*self.ref, tg)
        on = (self.grip.state == OPEN) & self.hist_ok & (self.eta > 1e-3) & ~tg['single']
        new = self.planner.plan(*self.ref, {**tg, 'cap': torch.where(on, self.eta + c.eta_slack, math.inf)})
        late = on & ~new['in_cap']
        if not bool(late.any()):
            return new
        keep = late & (self.last_plan['ratio'] <= 1.001)
        out = self._swap(new, late & ~keep, self.planner.plan(*self.ref, tg), all_keys=True)
        out = self._swap(out, keep, Planner.rest_of(self.last_plan, c.dt))
        self.eta_kept, self.eta_free = keep, late & ~keep
        out['corrected'] = out['corrected'] | late
        return out

    @staticmethod
    def _swap(plan, m, other, all_keys=False):
        """Trajectory of other in the lanes m; the request (raw_ratio, correction) stays the one of plan unless all_keys."""
        out = dict(plan)
        for k in plan if all_keys else ('c1', 'c2', 'T1', 'T2', 'single', 'pe', 'pm', 'ratio'):
            out[k] = torch.where(m.view(-1, *([1] * (plan[k].dim() - 1))), other[k], plan[k])
        return out

    def step(self, action):
        reward, term, trunc, info = self.step_plan(self.make_plan(action))
        done = term | trunc
        extras = dict(time_outs=trunc.float(), log=self.log)
        self.info = info
        info['final_obs'] = self.get_observations() if bool(trunc.any()) else None     # before the reset
        self.reset(done)
        return self.get_observations(), reward, done.long(), extras

    def _add(self, k, x, mode='sum'):
        o = self.S.get(k)
        if o is None:
            o = torch.zeros(self.N, device=self.device)
        self.S[k] = torch.maximum(o, x) if mode == 'max' else o + x

    def step_plan(self, plan):
        """Execute the first 0.1 s of a plan. -> reward, terminated, truncated, info (no reset)."""
        c, s, m, b = self.cfg, self.scene, self.map, self.back
        N, dt, z = self.N, c.tick, torch.zeros(self.N, device=self.device)
        if c.on_infeasible == 'keep':
            plan = self._fallback(plan)
        region, free = c.exit_mode == 'region', s['demand'] == 0
        K = c.replan_ticks
        t = torch.arange(1, K + 1, device=self.device) * dt
        P, V, A, J = Planner.sample(plan, t[None].expand(N, K))
        st0 = self.grip.state.clone()
        # planned grasp time slipping: 0 when the previous plan is kept
        two = ~plan['single']
        slip = torch.where(self.hist_ok & two & (st0 == OPEN), plan['T1'] - self.eta, 0.)
        dyaw = torch.where(self.hist_ok & (st0 == OPEN), wrap(plan['pm'][:, 3] - self.prev_yaw).abs(), 0.)
        self.yaw_l = torch.where(st0 == OPEN, plan['pm'][:, 3], self.yaw_l)
        live = torch.ones(N, dtype=torch.bool, device=self.device)
        reason = torch.zeros(N, dtype=torch.long, device=self.device)
        parts = {k: z.clone() for k in ('progress', 'grasp', 'lift', 'exit', 'success', 'fail', 'excess', 'jerk', 'time')}
        true_ok = true_now = true_old = z.bool()
        ran = []                                                            # ticks before and at the end of the episode
        frames = []
        for k in range(K):
            f = live.float()
            ran.append(live)
            q_cmd = self.grip.tick(self.ir, b.q.mean(-1))
            # finished lanes follow the plan until the reset at the end of the policy step, but no longer count
            pk, vk, ak = P[:, k], V[:, k], A[:, k]
            b.advance(pk, vk, ak, q_cmd)
            self.t = self.t + dt * f
            p, v, q = b.p, b.v, b.q
            a_raw = (v - self.v_prev) / dt
            a_new = self.a_est + c.acc_filter * (a_raw - self.a_est)
            j_act = (a_new - self.a_est) / dt
            self.a_est, self.v_prev = a_new, v
            e1, e2 = G.ir_segment(p, q)
            by_obj = G.segment_cylinder(e1, e2, b.obj_p, b.obj_axis, s['d'] / 2, s['h'])
            by_tab = G.segment_board(e1, e2, m)
            self.ir = by_obj | by_tab
            if self.record and not b.can_resize:
                self._first_touch(f, p, v, q, pk, vk, plan)
            now_ir = self.ir & (self.first_ir < 0) & live
            self.first_ir = torch.where(now_ir, self.t, self.first_ir)
            st = self.grip.state
            pts = self.points(p, q)
            depth = (-m.sdf(pts[..., :2])).amax(-1).clamp_min(0)
            excess = (depth - self.obj_depth - c.d_allow).clamp_min(0)
            hit_act, hit_ref = m.hits(pts).any(-1), m.hits(self.points(pk, q)).any(-1)
            table = hit_ref if c.table_proxy == 'reference' else hit_act
            # proxy hold: closing finished and the opening matches the known diameter
            op = G.opening(q.mean(-1))
            holding = st == HOLDING
            fits = holding & (op - s['d'] > -c.open_tol) & (op - s['d'] < c.open_tol_hi)
            self.z_hold = torch.where(holding & (self.first_hold < 0), p[:, 2], self.z_hold)
            self.first_hold = torch.where(holding & (self.first_hold < 0), self.t, self.first_hold)
            self.hold_p = torch.where(fits, self.hold_p + dt, 0.)
            got = (self.hold_p >= 0.1) & ~self.was_held & live
            sd = m.sdf(p[:, None, :2])[:, 0]
            goal_sd = c.clear + s['d'] / 2 + 0.03                          # the object may sit 0.03 ahead of the TCP
            ex_now = torch.minimum(sd, goal_sd) / 0.2
            if region:                                                      # half for leaving the table, half for nearing the disc
                rd = (s['region'] - p[:, :2]).norm(dim=-1)
                ex_now = torch.where(free, ex_now, 0.5 * ex_now + 0.5 * (1 - rd / self.region_d0))
            li_now = (p[:, 2] - self.z_hold).clamp(0, c.lift + 0.005) / c.lift
            h = (self.was_held & fits & live).float()
            parts['exit'] += h * c.w_exit * (ex_now - self.exit_d)
            parts['lift'] += h * c.w_lift * (li_now - self.exit_lift)
            self.exit_d, self.exit_lift = ex_now, li_now
            parts['grasp'] += c.w_grasp * got.float()
            self.was_held |= got
            d = (p[:, :3] - self.grasp_p).norm(dim=-1)
            parts['progress'] += f * (~holding).float() * c.w_progress * (self.dist - d) / 0.5
            self.dist = d
            jr = jerk_cost_rate(J[:, k], c)
            parts['jerk'] -= f * c.w_jerk * jr * dt
            parts['excess'] -= f * (c.w_excess * (excess / c.d_ref) ** 2 * dt + c.w_excess_lin * excess / c.d_ref * dt + c.w_excess_peak * (excess - self.ex_peak).clamp_min(0) / c.d_ref)
            self.ex_peak = torch.maximum(self.ex_peak, excess * f)
            parts['time'] -= f * c.w_time * dt
            # strict (simulator) evaluation
            hold = b.held()
            self.max_contact = torch.maximum(self.max_contact, b.contact_max * f)       # every physics step
            if not b.can_resize:
                self._add('touch', b.touch, 'max')
                first = (self.S.get('t_moved', self.t * 0) == 0) & ((b.obj_p - s['obj']).norm(dim=-1) > 0.004)
                r = pts - b.obj_p[:, None]
                gap = torch.maximum(r[..., :2].norm(dim=-1) - s['d'][:, None] / 2, r[..., 2].abs() - s['h'][:, None] / 2).amin(-1)
                self._add('t_moved', first * self.t, 'max')
                self._add('gap_moved', first * gap)                         # gripper - object distance when the object first moved
            self.hold_t = torch.where(hold, self.hold_t + dt, 0.)
            self.was_true |= self.hold_t > 0.1
            bottom = b.obj_p[:, 2] - s['h'] / 2 - s['top']
            placed = (self.hold_t >= c.hold_time) & (bottom >= c.lift) & (m.sdf(b.obj_p[:, None, :2])[:, 0] - s['d'] / 2 >= c.clear)
            if region:
                placed = placed & (free | ((b.obj_p[:, :2] - s['region']).norm(dim=-1) <= c.region_r))
            true_now = placed & (self.max_contact <= 2.0)
            true_ok = torch.where(live, true_now, true_ok)                  # fixed at the tick that ends the episode
            if self.record:                                                 # stages 1 - 3: end of the policy step, contact of the last physics step only
                self.contact_last = torch.maximum(self.contact_last, b.contact * f)
                true_old = placed & (self.contact_last <= 2.0)
            # events: failure first
            ok = self.was_held & (self.hold_p >= c.hold_time) & (li_now >= 1 + 0.004 / c.lift) & (sd >= goal_sd)
            if region:
                ok = ok & (free | (rd <= c.region_r - 0.03))                         # the object may sit 0.03 ahead of the TCP
            lost = holding & (op < s['d'] - c.open_tol)
            ev = torch.where(table, 2, torch.where(lost & ~self.was_held, 3, torch.where(lost, 4, torch.where(ok, 1, 0))))
            new = live & (ev > 0)
            reason = torch.where(new, ev, reason)
            self._sum(f, now_ir, by_obj, by_tab, got, p, v, J[:, k], jr, j_act, depth, excess, pts, hold, bottom, true_now, pk, new, st, hit_act, hit_ref, plan)
            live = live & (ev == 0)
            if self.record:
                frames.append(dict(p=p.clone(), v=v.clone(), a=self.a_est.clone(), pref=pk, vref=vk, aref=ak, jref=J[:, k], q=q.clone(), ir=self.ir.clone(),
                                   state=st.clone(), obj=b.obj_p.clone(), axis=b.obj_axis.clone(), depth=depth, excess=excess, contact=b.contact_max.clone(), held=hold.clone(), hit_ref=hit_ref, hit_act=hit_act,
                                   live=f > 0, tip1=e1, tip2=e2))
        # limits broken in the part of the 0.1 s that is executed (until the end of the episode): never silent (cost, statistics)
        ex = torch.stack([(group_norms(x) / self.planner.lim[i]).amax(-1) for i, x in enumerate((V, A, J))], -1).amax(-1)
        ex_all, ex = ex.amax(-1), (ex * torch.stack(ran, 1)).amax(-1)
        parts['limit'] = -c.w_limit * c.dt * (ex > 1.001).float()
        if self.record:
            self._causes(plan, ex)
        if self.record:                                                     # replanning boundary: previous reference end -> start of this plan
            s0 = Planner.sample(plan, torch.zeros(N, 1, device=self.device))
            for n, x, r in zip(('p', 'v', 'a'), s0, self.ref):
                self._add('jump_' + n, (x[:, 0, :3] - r[:, :3]).norm(dim=-1), 'max')
            if hasattr(self, 'j_last'):
                self._add('jump_j', torch.where(self.hist_ok, (s0[3][:, 0, :3] - self.j_last[:, :3]).norm(dim=-1), 0.), 'max')
            self.j_last = J[:, -1]
            self._add('exec_viol', (ex > 1.001).float())
            self._add('exec_ratio', ex, 'max')
            self._add('exec_ratio_old', ex_all, 'max')
            self.S['true_old'] = true_old.float()
            ahead = self.hist_ok & (st0 == OPEN) & two & (self.eta > 1e-3)
            late = torch.where(ahead, plan['T1'] - self.eta, 0.)            # planned grasp time put off before the arrival
            for n, x in dict(late_n=(late > 1e-3).float(), late_s=late.clamp_min(0), eta_steps=ahead.float(), eta_kept=self.eta_kept.float(), eta_free=self.eta_free.float(),
                             retry=(self.hist_ok & (st0 == OPEN) & two & (self.eta <= 1e-3)).float()).items():
                self._add(n, x)
            jt, jy = jerk_integral(plan)
            T = plan['T1'] + plan['T2']
            for n, x in dict(plan_jerk_int=jt, plan_jerk_yaw_int=jy, plan_jerk_ms=jt / T, plan_jerk_yaw_ms=jy / T, plan_time=T,
                             req_time=T - plan['correction'], postponed=(slip > 0.02).float()).items():
                self._add(n, x)
            for i, n in enumerate(('v', 'a', 'j')):
                self._add('raw_' + n, plan['raw_orders'][:, i], 'max')
                self._add('used_' + n, plan['orders'][:, i], 'max')
        self.ref = [P[:, -1], V[:, -1], A[:, -1]]
        self.last_plan = plan
        term = reason > 0
        parts['success'] = c.w_success * (reason == 1).float()
        parts['fail'] = -c.w_fail * (reason > 1).float()
        pred = self._predicted(plan)
        parts['pred'] = -c.w_pred * c.dt * (pred['jerk_mean'].clamp_max(5.) + pred['excess_mean'].clamp_max(5.)
                                            + (plan['raw_ratio'] - 1).clamp(0, 3) + plan['correction'].clamp(0, 3)) \
            - c.w_pred_hit * c.dt * pred['hit_share']
        if self.record:                                                     # shares of 'pred' (sum = r_pred)
            u = -c.w_pred * c.dt
            for n, x in dict(jerk=u * pred['jerk_mean'].clamp_max(5.), excess=u * pred['excess_mean'].clamp_max(5.), raw=u * (plan['raw_ratio'] - 1).clamp(0, 3),
                             correction=u * plan['correction'].clamp(0, 3), hit=-c.w_pred_hit * c.dt * pred['hit_share']).items():
                self._add('p_' + n, x)
        reward = sum(parts.values())
        self.episode_length_buf = self.episode_length_buf + 1
        trunc = (self.episode_length_buf >= c.max_steps) & ~term
        reason = torch.where(trunc, 5, reason)
        for k, x in parts.items():
            self._add('r_' + k, x)
        for k, x in dict(slip=slip.clamp_min(0), dyaw=dyaw, steps=torch.ones_like(slip), raw_viol=(plan['raw_ratio'] > 1).float(),
                         viol=(plan['ratio'] > 1.001).float(), corrected=plan['corrected'].float(), correction=plan['correction'],
                         pred_jerk_int=pred['jerk_int'], pred_jerk_mean=pred['jerk_mean'], pred_excess_int=pred['excess_int'],
                         pred_hit=(pred['hit_share'] > 0).float()).items():
            self._add(k, x)
        self._add('pred_jerk_max', pred['jerk_max'], 'max')
        self._add('pred_excess_max', pred['excess_max'], 'max')
        # history in world coordinates: 5 points of this plan over its remaining part
        tot = plan['T1'] + plan['T2']
        th = c.dt + (tot - c.dt).clamp_min(0)[:, None] * torch.arange(1, 6, device=self.device) / 5
        upd = self._drift(plan, th)
        self.hist = Planner.sample(plan, th)[0]
        self._add('plan_change', upd)
        self.eta = torch.where(two, (plan['T1'] - c.dt).clamp_min(0), 0.)
        self.prev_yaw = plan['pm'][:, 3]
        self.hist_ok = torch.ones_like(self.hist_ok)
        done = term | trunc
        # simulator fault monitor (diagnosis only): the object sank although the gripper never touched it
        fault = (self.S['touch'] < 0.01) & (b.obj_p[:, 2] < s['top']) if not b.can_resize else z.bool()
        self._add('fault', fault.float(), 'max')
        if not b.can_resize and bool((fault & done).any()):
            i = (fault & done).nonzero()[:8, 0]
            b._log('object fell without contact', lanes=i.tolist(), t=self.t[i].tolist(), t_moved=self.S['t_moved'][i].tolist(), t_since_reset_steps=self.episode_length_buf[i].tolist(), reason=[REASONS[r] for r in reason[i].tolist()],
                   object_pos=b.obj_p[i].tolist(), object_vel=b.obj_v[i].tolist(), object_start=s['obj'][i].tolist(), tcp=b.p[i].tolist(), touch=self.S['touch'][i].tolist(), near_mm=(1000 * self.S['gap_moved'][i]).tolist(),
                   object_size=torch.stack((s['d'], s['h'], s['m']), 1)[i].tolist(), table_half=s['half'][i].tolist())
        info = dict(state0=st0, fault=fault & done, reason=reason, true=true_ok, plan=plan, frames=frames, parts=parts, done=done)
        info['episode'] = self._episode(reason, true_ok) if self.record else None
        if not self.record:
            n = done.float().sum().clamp_min(1)
            self.log = {'/task/done': done.float().mean(), '/task/success_proxy': (reason == 1).float().sum() / n,
                        '/task/success_true': (true_ok & done).float().sum() / n, '/task/table': (reason == 2).float().sum() / n,
                        '/task/empty': (reason == 3).float().sum() / n, '/task/timeout': (reason == 5).float().sum() / n}
        return reward, term, trunc, info

    def _fallback(self, plan):
        """on_infeasible = 'keep': a plan that breaks a limit with every duration is not executed. Instead the rest of the
        previous plan of the policy (it kept the limits), or a stop when there is none. Neither looks at object, map or exit."""
        bad = plan['ratio'] > 1.001
        self.n_keep = self.n_brake = torch.zeros_like(bad)
        if not bool(bad.any()):
            return plan
        r, T, pe = self.planner.brake(*self.ref)
        z = torch.zeros_like(pe)
        stop = {'c1': plan['c1'], 'c2': quintic(*self.ref, pe, z, z, T), 'T1': 0 * T, 'T2': T, 'single': torch.ones_like(bad), 'pe': pe, 'pm': plan['pm'], 'ratio': r}
        brake, out = bad & (r < plan['ratio']), dict(plan)
        out = self._swap(out, brake, stop)
        if hasattr(self, 'last_plan'):
            keep = bad & self.hist_ok & (self.last_plan['ratio'] <= 1.001)
            out = self._swap(out, keep, Planner.rest_of(self.last_plan, self.cfg.dt))
            brake = brake & ~keep
            self.n_keep = keep
        self.n_brake = brake
        out['corrected'] = plan['corrected'] | bad
        return out

    def _causes(self, plan, ex):
        """Why a limit is broken: 'start' the reference state itself is over a limit, 'policy' a stop from the same state would
        keep the limits, 'state' not even a stop does. inf_*: whole plan although stretched, ev_*: the executed 0.1 s."""
        over = torch.stack([(group_norms(x) / self.planner.lim[i]).amax(-1) for i, x in enumerate(self.ref[1:])], -1).amax(-1) > 1.001
        can = self.planner.brake(*self.ref)[0] <= 1.001
        for n, bad in (('inf', plan['ratio'] > 1.001), ('ev', ex > 1.001)):
            for k, m in (('start', over), ('policy', ~over & can), ('state', ~over & ~can)):
                self._add(f'{n}_{k}', (bad & m).float())
        if self.cfg.on_infeasible == 'keep':
            self._add('kept', self.n_keep.float())
            self._add('braked', self.n_brake.float())
        op = self.grip.state == OPEN
        vw = plan['c2'][:, :2, 1].norm(dim=-1)
        self.S['v_way'] = torch.where(op & ~plan['single'], vw, self.S.get('v_way', torch.zeros_like(vw)))   # last plan before the closing

    def _first_touch(self, f, p, v, q, pref, vref, plan):
        """State at the first contact between gripper and object (evaluation only), in the TCP frame."""
        s, b = self.scene, self.back
        new = (b.touch > 0.05) & (self.S.get('ft_t', self.t * 0) == 0) & (f > 0)
        rel = rot2(-p[:, 3], b.obj_p - p[:, :3])
        w = v[:, 3]
        d = b.obj_p - p[:, :3]
        vt = v[:, :3] + torch.stack((-w * d[:, 1], w * d[:, 0], 0 * w), -1)   # gripper velocity at the object
        vr = rot2(-p[:, 3], vt)
        g = self.grasp_p[:, :2] - p[:, :2]
        n = self.map.normal(p[:, None, :2])[:, 0]
        x = dict(t=self.t, body=b.touch_body.argmax(-1).float(), force=b.touch, before_ir=((self.first_ir < 0) & ~self.ir).float(), state=self.grip.state.float(), x=rel[:, 0], y=rel[:, 1], z=rel[:, 2],
                 vx=vr[:, 0], vy=vr[:, 1], vz=vr[:, 2], w=w, opening=G.opening(q.mean(-1)), err=(p[:, :3] - pref[:, :3]).norm(dim=-1), err_yaw=wrap(p[:, 3] - pref[:, 3]).abs(),
                 yaw_to_plan=wrap(plan['pm'][:, 3] - p[:, 3]), yaw_to_edge=wrap(p[:, 3] - torch.atan2(-n[:, 1], -n[:, 0])), dist=g.norm(dim=-1), eta=plan['T1'])
        for k, y in x.items():
            self._add('ft_' + k, y * new)

    def start_info(self):
        """Initial condition of every lane (evaluation: pairing and strata)."""
        s, (p, v, a) = self.scene, self.ref
        to = torch.atan2(*(self.grasp_p[:, :2] - p[:, :2]).flip(-1).unbind(-1))
        ex = torch.atan2(*(s['region'] - s['obj'][:, :2]).flip(-1).unbind(-1))
        out = dict(speed=v[:, :2].norm(dim=-1), dir=wrap(torch.atan2(v[:, 1], v[:, 0]) - to).abs(), yaw_err=wrap(p[:, 3] - to).abs(), w=v[:, 3].abs(), acc=a[:, :2].norm(dim=-1), alpha=a[:, 3].abs(),
                   bearing=to, dist=(self.grasp_p[:, :2] - p[:, :2]).norm(dim=-1), exit_turn=wrap(ex - to - math.pi).abs(), demand=s['demand'], depth=self.obj_depth, d=s['d'],
                   key=p.sum(-1) + 3 * v.sum(-1) + 7 * a.sum(-1) + s['region'].sum(-1) + s['tyaw'])
        return {'i_' + k: x.clone() for k, x in out.items()}

    def _drift(self, plan, th):
        """Mean distance between the previous prediction's last point and the new exit (trajectory update size)."""
        return torch.where(self.hist_ok, (self.hist[:, -1, :3] - plan['pe'][:, :3]).norm(dim=-1), 0.)

    def _predicted(self, plan, n=12):
        """Whole predicted trajectory: jerk, excess depth and board interference (integral, time mean, maximum)."""
        c, m, N = self.cfg, self.map, self.N
        T = plan['T1'] + plan['T2']
        t = (torch.arange(n, device=self.device) + 0.5)[None] / n * T[:, None]
        p, _, _, j = Planner.sample(plan, t)
        jr = jerk_cost_rate(j, c)
        pts = self.points(p.flatten(0, 1), self.back.q[:, None].expand(-1, n, -1).flatten(0, 1)).view(N, -1, 3)
        ex = ((-m.sdf(pts[..., :2])).view(N, n, -1).amax(-1) - self.obj_depth[:, None] - c.d_allow).clamp_min(0)
        er = (ex / c.d_ref) ** 2
        hit = m.hits(pts).view(N, n, -1).any(-1).float()
        return dict(jerk_mean=jr.mean(-1), jerk_int=jr.mean(-1) * T, jerk_max=j[..., :3].norm(dim=-1).amax(-1),
                    excess_mean=er.mean(-1), excess_int=er.mean(-1) * T, excess_max=ex.amax(-1), hit_share=hit.mean(-1))

    # ------------------------------------------------------------------ statistics
    def _sum(self, f, now_ir, by_obj, by_tab, got, p, v, j, jr, j_act, depth, excess, pts, hold, bottom, true_ok, pref, new, st, hit_act, hit_ref, plan):
        if not self.record:
            return
        s, b, dt = self.scene, self.back, self.cfg.tick
        sp = v[:, :3].norm(dim=-1)
        closing = (st == CLOSING).float() * f
        a = lambda k, x, mode='sum': self._add(k, x * f, mode)
        a('ir_object', (now_ir & by_obj).float(), 'max')
        a('ir_table', by_tab.float(), 'max')
        a('closed', (st > 0).float(), 'max')
        a('v_at_ir', now_ir.float() * sp, 'max')
        self._add('yaw_at_ir', now_ir * f * p[:, 3])
        a('yaw_err_ir', now_ir.float() * wrap(plan['pm'][:, 3] - p[:, 3]).abs(), 'max')
        # standing still in front of the grasp point: open, slower than 0.02 m/s, 0.02 - 0.15 m away
        dist = (p[:, :3] - self.grasp_p).norm(dim=-1)
        self.stall_t = torch.where((st == OPEN) & (sp < 0.02) & (dist > 0.02) & (dist < 0.15), self.stall_t + dt, 0.)
        a('stall_max', self.stall_t, 'max')
        a('excess_ref_max', ((-self.map.sdf(self.points(pref, b.q)[..., :2])).amax(-1) - self.obj_depth - self.cfg.d_allow).clamp_min(0), 'max')
        a('v_at_hold', got.float() * sp, 'max')
        a('proxy_grasp', self.was_held.float(), 'max')
        a('true_grasp', (self.hold_t > 0.1).float(), 'max')
        a('true_lift', (hold & (bottom >= self.cfg.lift)).float(), 'max')
        a('true_success', true_ok.float(), 'max')
        new_true = (hold & (self.S.get('t_true', f * 0) == 0)).float()
        a('t_true', new_true * self.t, 'max')
        a('close_move', closing * sp * dt)
        a('close_yaw', closing * v[:, 3].abs() * dt)
        a('path', sp * dt)
        a('jerk_int', (j[:, :3] ** 2).sum(-1) * dt)
        a('jerk_cost', jr * dt)
        a('jerk_max', j[:, :3].norm(dim=-1), 'max')
        a('jerk_yaw_int', j[:, 3] ** 2 * dt)
        a('jerk_yaw_max', j[:, 3].abs(), 'max')
        a('jerk_act_int', (j_act[:, :3] ** 2).sum(-1) * dt)                 # stage 1 estimate, dominated by noise
        a('hit_act', hit_act.float(), 'max')
        a('hit_ref', hit_ref.float(), 'max')
        a('v_max', v[:, :2].norm(dim=-1), 'max')
        a('a_max', self.a_est[:, :2].norm(dim=-1), 'max')
        a('time', torch.full_like(sp, dt))
        a('depth_max', depth, 'max')
        a('depth_tcp', (-self.map.sdf(p[:, None, :2])[:, 0]).clamp_min(0), 'max')
        a('excess_max', excess, 'max')
        a('excess_int', excess * dt)
        a('edge_excess_max', (self.map.edge_depth(pts[..., :2], s['obj'][:, :2]).amax(-1) - self.map.edge_depth(s['obj'][:, None, :2], s['obj'][:, :2])[:, 0]
                              - self.cfg.d_allow).clamp_min(0), 'max')
        clear = torch.maximum(self.map.sdf(pts[..., :2]), pts[..., 2] - s['top'][:, None]).amin(-1)
        a('near', (0.5 - clear).clamp_min(0), 'max')                        # minimum clearance = 0.5 - near
        a('track_err', (p[:, :3] - pref[:, :3]).norm(dim=-1), 'max')
        a('track_yaw', wrap(p[:, 3] - pref[:, 3]).abs(), 'max')
        a('contact_table', b.contact, 'max')
        a('contact_table_all', b.contact_max, 'max')
        lost = self.was_true & ~hold
        a('true_drop', lost.float(), 'max')
        moved = (b.obj_p[:, :2] - s['obj'][:, :2]).norm(dim=-1) > 0.02
        a('knocked', ((moved | (b.obj_axis[:, 2] < 0.86)) & ~self.was_true & (self.first_ir < 0)).float(), 'max')
        rel = rot2(-p[:, 3], b.obj_p - p[:, :3])
        if not hasattr(self, 'rel0'):
            self.rel0 = rel.clone()
        self.rel0 = torch.where((self.hold_t <= 0.1)[:, None], rel, self.rel0)
        a('slip_obj', torch.where(hold, (rel - self.rel0).norm(dim=-1), 0.), 'max')
        a('tilt', torch.where(hold, torch.arccos(b.obj_axis[:, 2].clamp(-1, 1)), 0.), 'max')
        a('t_ir', torch.where(self.first_ir > 0, self.first_ir, 0.), 'max')
        a('t_hold', torch.where(self.first_hold > 0, self.first_hold, 0.), 'max')

    def _episode(self, reason, true_ok):
        out = {k: x.clone() for k, x in self.S.items()}
        out['reason'] = reason.clone()
        out['reject'] = self.reject.clone()
        out['start_ok'] = self.scene['start_ok'].clone()
        return out
