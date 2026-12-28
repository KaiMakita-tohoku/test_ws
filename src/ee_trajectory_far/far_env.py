"""Long-range grasp - carry - leave task for the EE alone (TCP x, y, z, yaw). RSL-RL VecEnv interface.

One policy step = 0.1 s = 10 ticks of 100 Hz (command, IR, gripper) = 20 physics steps. Shared with ee_trajectory_isaac:
polynomials, gripper model, IR, map, PhysX backend. New: starts 1 - 5 m away in any direction, D2-A actions (a future state of the
TCP instead of a grasp waypoint), intrusion cost by depth and time without any allowed region, exit disc that is passed in motion.

Nothing here tells the policy a direction of approach, a way round the table or a grasp yaw. The true object pose, contacts and
hold feed the virtual IR sensor and the evaluation (`true_*`) only.
"""
import math

import torch
from tensordict import TensorDict

from far_config import make  # noqa: F401  (sets the module path)
import gripper as G
from env import GeometricBackend
from map_provider import OracleMap
from trajectory import CLOSING, HOLDING, OPEN, Planner, group_norms, logmap, quintic, rot2, wrap

REASONS = ('running', 'success', 'table', 'pushed', 'empty', 'drop', 'outside', 'timeout')         # as seen by the proxies


class FarPlanner(Planner):
    """Limits per lane: self.L [N, order, group] instead of one set."""

    def ratio(self, c, T):
        from trajectory import poly
        L = self.L.repeat_interleave(len(c) // len(self.L), 0)
        _, *d = poly(c, self.u[None] * T[:, None])
        return torch.stack([(group_norms(x) / L[:, None, i]).amax((1, 2)) for i, x in enumerate(d)], -1)


def unit(a):
    """Vector [..., D] shortened to the unit ball."""
    return a / a.norm(dim=-1, keepdim=True).clamp_min(1.)


def decode_d2a(c, action, ref, v_max):
    """9 actions in the TCP frame of the reference -> future state. 0:3 position, 3 yaw, 4:7 velocity, 7 yaw rate, 8 duration T.
    Units: velocity = the present one + a * dv, position = where a smooth change to that velocity ends + a * dp. dv and dp are the share
    act_share of what the acceleration and jerk limits allow within T (peak of the quintic: 1.5 dv / T, 6 dv / T^2, 5.77 dp / T^2, 60 dp / T^3).
    Independent absolute states were tried first: 98 % of random requests broke a limit. The horizontal velocity keeps its norm below 0.95 v_max [N].
    Uses the reference state and the limits only."""
    a = action.clamp(-1, 1)
    T = logmap(a[:, 8], c.t_pred)[:, None]
    p0, v0, a0 = ref
    yaw, A, J = p0[:, 3], torch.tensor(c.a_lim, device=a.device)[[0, 0, 1, 2]], torch.tensor(c.j_lim, device=a.device)[[0, 0, 1, 2]]
    dv = c.act_share * torch.minimum(A * T / 1.5, J * T ** 2 / 6)
    dp = c.act_share * torch.minimum(A * T ** 2 / 5.77, J * T ** 3 / 60)
    u = lambda x: torch.cat((rot2(yaw, unit(x[:, :2])), x[:, 2:]), -1)
    v1 = v0 + dv * u(a[:, 4:8])
    h = v1[:, :2]
    v1 = torch.cat((h * (.95 * v_max[:, None] / h.norm(dim=-1, keepdim=True).clamp_min(1e-6)).clamp_max(1.), v1[:, 2:3].clamp(-c.v_lim[1], c.v_lim[1]), v1[:, 3:].clamp(-c.v_lim[2], c.v_lim[2])), -1)
    return dict(p1=p0 + (v0 + v1) / 2 * T + a0 * T ** 2 / 12 + dp * u(a[:, :4]), v1=v1, T=T[:, 0])


def decode_candidate(c, a, yaw, scene):
    """D3: raw candidate [N, 4 or 7] -> world quantities [N, 7]: grasp position of the TCP, grasp yaw, entry speed along that yaw, exit direction, exit
    speed. Angles come out relative to the present gripper yaw (no preferred direction in the world) and are kept in the world, so turning the gripper does
    not change a candidate. Offsets are limited by the opening, the beam and the size of the object."""
    a = a.clamp(-1, 1)
    yg = yaw + math.pi * a[:, 3]
    side = (G.opening(G.TRAVEL) / 2 - scene['d'] / 2 - c.c_side_gap).clamp_min(0)
    lo, hi = c.grasp_h_min + 0 * side, (scene['h'] - .012).clamp_min(c.grasp_h_min)            # body above the table, beam below the top of the object
    off = rot2(yg, torch.stack((c.c_forward * a[:, 0], side * a[:, 1]), -1))
    z = scene['top'] + lo + (hi - lo) * (a[:, 2] + 1) / 2
    v = torch.zeros(len(a), 3, device=a.device) if a.shape[1] == 4 else torch.stack((c.c_speed_in * (a[:, 4] + 1) / 2, wrap(yaw + math.pi * a[:, 5]), scene['v_max'] * (a[:, 6] + 1) / 2), -1)
    return torch.cat((scene['obj'][:, :2] + off, z[:, None], wrap(yg)[:, None], v), -1)


class FarEnv:
    def __init__(self, cfg, device='cuda:0', backend=None, record=False):
        self.cfg, self.device, self.N, self.record = cfg, torch.device(device), cfg.num_envs, record
        N = self.N
        self.gen = torch.Generator(self.device).manual_seed(cfg.seed)
        self.planner = FarPlanner(cfg, self.device)
        self.planner.L = torch.tensor([cfg.v_lim, cfg.a_lim, cfg.j_lim], device=self.device).expand(N, 3, 3).clone()
        self.points, self.grip = G.GripperPoints(self.device), G.GripperControl(cfg, N, self.device)
        nb, n2 = int(((self.points.s1 == 0) & (self.points.s2 == 0)).sum()), int((self.points.s2 != 0).sum())
        self.points.parts = dict(base=slice(0, nb), fingers=slice(nb, None)) if n2 else {}
        self.back = backend or GeometricBackend(cfg, self.device)
        self.dims = None if self.back.can_resize else self.back.dims
        z = lambda *s: torch.zeros(N, *s, device=self.device)
        self.scene = dict(centre=z(2), tyaw=z(), half=z(2), top=z(), thick=z(), d=z(), h=z(), m=z(), obj=z(3), edge_n=z(2), region=z(2), v_max=z(), start_ok=z(), rejected=z())
        self.ref, self.v_prev, self.a_est, self.grasp_p = [z(4), z(4), z(4)], z(4), z(4), z(3)
        self.STATE = ('t', 'hold_p', 'hold_t', 'z_hold', 'pass_p', 'pass_t', 'pot', 'max_contact', 'lifted', 'upd', 'stall_t', 'contact_last', 'push_t')
        for k in self.STATE:
            setattr(self, k, z())
        self.first_ir, self.first_hold, self.hist = z() - 1, z() - 1, z(5, 4)
        self.FLAGS = ('hist_ok', 'was_held', 'was_true', 'ir', 'passed', 'true_passed')
        for k in self.FLAGS:
            setattr(self, k, z().bool())
        self.last_plan, self.S = None, {}
        self.was_commit, self.cand_v = z().bool(), z()
        self.eta, self.commit = z(), z().bool()                              # D3-G: planned time to the candidate, plan runs through it
        self.cand, self.cand_upd = z(7), z(3)                              # D3: last candidate (world), its change: position, yaw, exit direction
        self.num_envs, self.num_actions, self.max_episode_length = N, cfg.act_dim, cfg.max_steps
        self.episode_length_buf, self.log = torch.zeros(N, dtype=torch.long, device=self.device), {}
        self.reset(torch.ones(N, dtype=torch.bool, device=self.device))
        self.obs_dim = self.observe().shape[1]

    # ------------------------------------------------------------------ scenes
    def _u(self, lo, hi, *s):
        return lo + (hi - lo) * self._same(torch.rand(self.N // self.tiles, *s, generator=self.gen, device=self.device))

    tiles = 1                                                               # > 1: the lanes are this many copies of the same starts (far_fast.evaluate_together)

    def _same(self, x):
        return x if self.tiles == 1 else x.repeat(self.tiles, *([1] * (x.dim() - 1)))

    def _new_scene(self):
        c, N, dev = self.cfg, self.N, self.device
        s = dict(self.dims) if self.dims else dict(half=torch.stack((self._u(*c.table_w), self._u(*c.table_d)), -1) / 2, thick=self._u(*c.table_t), d=self._u(*c.obj_d), h=self._u(*c.obj_h), m=self._u(*c.obj_m))
        s['top'], s['tyaw'], s['centre'] = self._u(*c.table_h), self._u(-math.pi, math.pi), self._u(-.2, .2, 2)
        ar = torch.arange(N, device=dev)
        depth = torch.maximum(self._u(*c.obj_edge), s['d'] / 2 + .005)
        side = self._same(torch.randint(4, (N // self.tiles,), generator=self.gen, device=dev))
        ax, sg = side % 2, torch.where(side < 2, -1., 1.)
        along = (s['half'][ar, 1 - ax] - depth).clamp_min(0) * self._u(-1, 1)
        near = (s['half'][ar, 1 - ax] - torch.maximum(self._u(*c.obj_edge), s['d'] / 2 + .005)) * torch.where(self._u(0, 1) < .5, -1., 1.)
        along = torch.where(self._u(0, 1) < c.obj_corner, near, along)
        l, n = torch.zeros(N, 2, device=dev), torch.zeros(N, 2, device=dev)
        l[ar, ax], l[ar, 1 - ax], n[ar, ax] = sg * (s['half'][ar, ax] - depth), along, sg
        s['edge_n'] = rot2(s['tyaw'], n)
        s['obj'] = torch.cat((s['centre'] + rot2(s['tyaw'], l), (s['top'] + s['h'] / 2)[:, None]), -1)
        s['v_max'] = self._u(*c.v_max)
        s['moving'] = torch.ones(N, device=dev)
        if sum(c.mix) > 0:                                                  # no draw otherwise: the evaluation episodes stay the same
            u = self._u(0, 1)
            s['v_max'], s['moving'] = torch.where(u < c.mix[0], 1., s['v_max']), (u >= sum(c.mix)).float()
        # exit disc: distance and direction from the object, the first candidate region_sdf outside the table
        m, K = OracleMap(s['centre'], s['tyaw'], s['half'], s['top'], s['thick']), 24
        r, f = self._u(*c.exit_r, K), self._u(-c.exit_fan, c.exit_fan, K) * math.pi / 180
        g = s['obj'][:, None, :2] + r[..., None] * rot2(f.flatten(), s['edge_n'].repeat_interleave(K, 0)).view(N, K, 2)
        ok = m.sdf(g) >= c.region_sdf
        s['region'] = g[ar, torch.where(ok.any(-1), ok.float().argmax(-1), m.sdf(g).argmax(-1))]
        return s

    def _start(self, s, K=32):
        """K candidates per lane, the first with the whole gripper outside the table outline and all limits recoverable."""
        c, N, dev, rad = self.cfg, self.N, self.device, math.pi / 180
        r, fan = self._u(*c.r0, K), self._u(-c.fan0, c.fan0, K) * rad
        ang = torch.atan2(s['edge_n'][:, 1], s['edge_n'][:, 0])[:, None] + fan
        xy = s['obj'][:, None, :2] + r[..., None] * torch.stack((torch.cos(ang), torch.sin(ang)), -1)
        yaw = wrap(ang + math.pi + self._u(-c.yaw0, c.yaw0, K) * rad)
        p = torch.cat((xy, (s['top'][:, None] + self._u(*c.start_z, K))[..., None], yaw[..., None]), -1)
        th, ta = self._u(-math.pi, math.pi, K), self._u(-math.pi, math.pi, K)
        mv = s['moving'][:, None]
        if c.depart == 'front':                                             # same draws: velocity along the gripper, acceleration forwards or backwards on that line
            th, ta = yaw, torch.where(torch.cos(ta) < 0, yaw + math.pi, yaw)
        sp, am = self._u(0, c.v0, K) * s['v_max'][:, None] * mv, self._u(0, c.a0, K) * c.a_lim[0] * mv
        v = torch.stack((sp * torch.cos(th), sp * torch.sin(th), self._u(-.4, .4, K) * c.v_lim[1] * (c.v0 > 0) * mv, self._u(-c.w0, c.w0, K) * c.v_lim[2] * mv), -1)
        a = torch.stack((am * torch.cos(ta), am * torch.sin(ta), 0 * am, self._u(-c.a0, c.a0, K) * c.a_lim[2] * mv), -1)
        peak = (v[..., :2] + a[..., :2] * (am / (2 * c.j_lim[0]))[..., None]).norm(dim=-1)            # speed reached while the acceleration is removed
        peak_w = (v[..., 3] + a[..., 3] * a[..., 3].abs() / (2 * c.j_lim[2])).abs()
        m = OracleMap(s['centre'], s['tyaw'], s['half'], s['top'], s['thick'])
        q = torch.full((N * K, 2), G.TRAVEL, device=dev)
        sdf = m.sdf(self.points(p.flatten(0, 1), q)[..., :2].reshape(N, -1, 2)).view(N, K, -1).amin(-1)
        pt = self.points(p.flatten(0, 1), q).view(N, -1, 3)
        r3 = pt - s['obj'][:, None]                                          # room to the object cylinder and a clear beam: the gripper starts open and empty
        gap = torch.maximum(r3[..., :2].norm(dim=-1) - s['d'][:, None] / 2, r3[..., 2].abs() - s['h'][:, None] / 2).view(N, K, -1).amin(-1)
        beam = rot2(-yaw.flatten(), (s['obj'][:, None, :2] - p[..., :2]).flatten(0, 1)).view(N, K, 2)
        empty = (gap > c.start_gap) & ~((beam[..., 0].abs() < .06) & (beam[..., 1].abs() < .06))
        ok = (sdf > -c.start_depth) & empty & ~m.hits(pt).view(N, K, -1).any(-1) & (peak <= s['v_max'][:, None]) & (peak_w <= c.v_lim[2])
        s['start_ok'], s['rejected'] = ok.any(-1).float(), 1 - ok.float().mean(-1)
        if c.depart == 'front':                                             # still forwards once the acceleration is removed
            ok &= sp + am * torch.cos(ta - yaw) * am / (2 * c.j_lim[0]) >= 0
        i, ar = torch.where(ok.any(-1), ok.float().argmax(-1), sdf.argmax(-1)), torch.arange(N, device=dev)
        return p[ar, i], v[ar, i], a[ar, i]

    def reset(self, m):
        s = self._new_scene()
        w = lambda new, old: torch.where(m.view(-1, *([1] * (old.dim() - 1))), new, old)
        p, v, a = self._start(s)
        self.scene = {k: w(s[k], self.scene[k]) for k in self.scene}
        s = self.scene
        self.map = OracleMap(s['centre'], s['tyaw'], s['half'], s['top'], s['thick'])
        self.grasp_p = torch.cat((s['obj'][:, :2], (s['top'] + (s['h'] / 2).clamp_min(self.cfg.grasp_h_min))[:, None]), -1)      # known initial position, height the body can reach
        self.obj_depth = (-self.map.sdf(s['obj'][:, None, :2])[:, 0]).clamp_min(0)
        self.region_d0 = (s['region'] - s['obj'][:, :2]).norm(dim=-1).clamp_min(.1)
        self.planner.L[:, 0, 0] = s['v_max']
        self.back.reset(m, p, v, s)
        self.grip.reset(m)
        self.ref = [w(x, y) for x, y in zip((p, v, a), self.ref)]
        self.v_prev, self.a_est = w(v, self.v_prev), w(a, self.a_est)
        front = torch.stack((torch.cos(p[:, 3]), torch.sin(p[:, 3])), -1)
        self.dep_p, self.dep_f = w(p[:, :2], getattr(self, 'dep_p', p[:, :2])), w(front, getattr(self, 'dep_f', front))
        self.departing = torch.where(m, (v[:, :2].norm(dim=-1) < self.cfg.depart_v) & (self.cfg.depart == 'front'), getattr(self, 'departing', m))
        if self.cfg.noise_tau > 0:                                          # stationary from the first step
            self.eps = w(torch.randn(self.N, 2, 2, device=self.device), getattr(self, 'eps', torch.zeros(self.N, 2, 2, device=self.device)))
        self.p_prev, self.q_prev = w(p, getattr(self, 'p_prev', p)), self.back.q.clone()
        for k in self.STATE:
            setattr(self, k, torch.where(m, 0., getattr(self, k)))
        for k in self.FLAGS:
            setattr(self, k, getattr(self, k) & ~m)
        self.first_ir, self.first_hold, self.hist = torch.where(m, -1., self.first_ir), torch.where(m, -1., self.first_hold), w(torch.zeros_like(self.hist), self.hist)
        self.eta, self.commit = torch.where(m, 0., self.eta), self.commit & ~m
        self.was_commit = self.was_commit & ~m
        self.cand, self.cand_upd = torch.where(m[:, None], 0., self.cand), torch.where(m[:, None], 0., self.cand_upd)
        self.d0 = torch.where(m, (p[:, :3] - self.grasp_p).norm(dim=-1), getattr(self, 'd0', self.t))
        self.pot = torch.where(m, self._approach(p), self.pot)
        self.episode_length_buf = torch.where(m, 0, self.episode_length_buf)
        self.S = {k: torch.where(m, 0., x) for k, x in self.S.items()}

    # ------------------------------------------------------------------ observation
    def observe(self):
        """Policy input, everything available on the robot (map: oracle condition). self.layout lists the parts."""
        c, m, b, s, N = self.cfg, self.map, self.back, self.scene, self.N
        p, v, yaw, st = b.p, b.v, b.p[:, 3], self.grip.state
        body, one = lambda x: rot2(-yaw, x), lambda x: x[:, None].float()
        lv = lambda x, l: torch.cat((body(x[:, :3]) / torch.tensor([l[0], l[0], l[1]], device=self.device), x[:, 3:] / l[2]), -1)
        err = self.ref[0] - p
        pts = self.points(p, b.q)
        sd, sdp = m.sdf(p[:, None, :2])[:, 0], m.sdf(pts[..., :2])
        clear = torch.maximum(sdp, pts[..., 2] - s['top'][:, None]).amin(-1)
        far, fok = m.rays(p[:, :2], yaw, c.far_dirs, c.far_range)
        near, nok = m.rays(p[:, :2], yaw, c.near_dirs, c.near_range)
        known = one(st != HOLDING)                                          # initial position of the object: meaningless once it is moved
        o, g = body(self.grasp_p - p[:, :3]), body(s['region'] - p[:, :2])
        multi = lambda x: torch.cat((x / 5, (x / .5).clamp(-2, 2), (x / .1).clamp(-2, 2)), -1)
        H = self.hist
        hl = torch.cat([torch.cat((body(H[:, i, :3] - p[:, :3]), torch.sin(H[:, i, 3:] - p[:, 3:])), -1) for i in range(5)], -1)
        parts = [('v', lv(v, c.v_lim)), ('a', lv(self.a_est, c.a_lim)), ('v_ref', lv(self.ref[1], c.v_lim)), ('a_ref', lv(self.ref[2], c.a_lim)),
                 ('track', torch.cat((body(err[:, :3]), wrap(err[:, 3:])), -1) / .01), ('v_max', one(s['v_max']) / c.v_scale),
                 ('object', multi(o) * known), ('object_dist', one(o[:, :2].norm(dim=-1)) / 5 * known), ('object_known', known), ('object_dir', o[:, :2] / o[:, :2].norm(dim=-1, keepdim=True).clamp_min(1e-3) * known),
                 ('object_size', torch.stack((s['d'] / .05, s['h'] / .1), -1)), ('object_depth', one(self.obj_depth) / .2),
                 ('exit', torch.cat((g / 5, (g / .5).clamp(-2, 2)), -1)), ('exit_dist', one(g.norm(dim=-1)) / 5), ('exit_dir', g / g.norm(dim=-1, keepdim=True).clamp_min(1e-3)), ('passed', one(self.passed)),
                 ('depth_tcp', one((-sd).clamp_min(0)) / .2), ('depth_max', one((-sdp).amax(-1).clamp_min(0)) / .2), ('sdf_tcp', one(sd.clamp(-1, 1))), ('sdf_far', one(sd) / 5), ('normal', body(m.normal(p[:, None, :2])[:, 0])),
                 ('height', one(p[:, 2] - s['top']) / .2), ('clearance', one(clear.clamp(-.2, .5)) / .2), ('map_confidence', torch.full((N, 1), m.confidence, device=self.device)),
                 ('rays_far', far / c.far_range), ('rays_far_ok', fok.float()), ('rays_near', near / c.near_range), ('rays_near_ok', nok.float()),
                 ('hist', hl * one(self.hist_ok)), ('hist_ok', one(self.hist_ok)), ('plan_update', one(self.upd)),
                 ('ir', one(self.ir)), ('ir_time', one((self.grip.since_ir * c.tick).clamp_max(2.)) / 2), ('opening', one(b.q.mean(-1)) / G.TRAVEL), ('finger_speed', one((b.q.mean(-1) - self.grip.prev_q) / c.tick) / .1),
                 ('state', torch.nn.functional.one_hot(st, 3).float()), ('time_left', one(1 - self.t / c.max_time))]
        if c.method != 'D2A':                                               # previous candidate, seen from the gripper
            q, on = self.cand, one(self.hist_ok)
            ang = lambda x: torch.stack((torch.sin(x - yaw), torch.cos(x - yaw)), -1)
            parts += [('cand_pos', torch.cat((body(q[:, :3] - p[:, :3]) / .5, body(q[:, :3] - self.grasp_p) / .02), -1) * on * known), ('cand_yaw', ang(q[:, 3]) * on), ('cand_upd', self.cand_upd * on)]
            if c.method == 'D3G':
                parts += [('commit', one(self.commit)), ('eta', one(self.eta) / c.c_time[1])]
            if c.method in ('D3B', 'D3G'):
                parts += [('cand_motion', torch.cat((q[:, 4:5], ang(q[:, 5]), q[:, 6:] / c.v_scale), -1) * on)]
        self.layout = [(k, x.shape[1]) for k, x in parts]
        return torch.cat([x for _, x in parts], -1).clamp(-5, 5)

    def get_observations(self):
        o = {'policy': self.observe()}
        if self.cfg.noise_tau > 0:                                          # state of the exploration noise: read by the sampling and the critic, never by the mean action
            c, d = self.cfg, (self.back.p[:, :2] - self.grasp_p[:, :2]).norm(dim=-1)
            g = ((d - c.noise_near[0]) / (c.noise_near[1] - c.noise_near[0])).clamp(0, 1) * (self.grip.state == OPEN)
            rho, gain = math.exp(-c.dt / c.noise_tau) * g, 1 + (c.noise_gain - 1) * g
            self.eps_yaw = self.back.p[:, 3].clone()
            o['noise'] = torch.cat((rot2(-self.eps_yaw, self.eps[:, 0]), rot2(-self.eps_yaw, self.eps[:, 1]), rho[:, None], gain[:, None]), -1)
        return TensorDict(o, batch_size=[self.N], device=self.device)

    def keep_noise(self, e):
        """The noise of the action just drawn (4 values, gripper frame of the observation), kept in the world: turning the gripper does not turn it."""
        self.eps = torch.stack((rot2(self.eps_yaw, e[:, :2]), rot2(self.eps_yaw, e[:, 2:])), 1)

    # ------------------------------------------------------------------ plans
    def make_plan(self, action):
        """D2-A: one quintic from the reference state to the state asked for, zero acceleration at its end. Only the duration is stretched."""
        if self.cfg.method != 'D2A':                                        # the candidate acts through the network only (far_policy), it is no waypoint
            q = decode_candidate(self.cfg, action[:, 9:16], self.ref[0][:, 3], self.scene)
            self.cand_upd = torch.where(self.hist_ok[:, None], torch.stack(((q[:, :3] - self.cand[:, :3]).norm(dim=-1) / .02, wrap(q[:, 3] - self.cand[:, 3]).abs(), wrap(q[:, 5] - self.cand[:, 5]).abs()), -1), 0.)
            self.cand, full = q, action
            action = action[:, :9]
        d, z, off = decode_d2a(self.cfg, action, self.ref, self.scene['v_max']), torch.zeros(self.N, device=self.device), torch.ones(self.N, dtype=torch.bool, device=self.device)
        s0, s1 = tuple(self.ref), (d['p1'], d['v1'], torch.zeros_like(d['p1']))
        T, raw, used = self.planner.stretch(s0, s1, d['T'])
        c2 = quintic(*s0, *s1, T)
        pl = dict(c1=torch.zeros_like(c2), c2=c2, T1=z, T2=T, single=off, pm=d['p1'], pe=d['p1'], raw_ratio=raw.amax(-1), ratio=used.amax(-1), raw_orders=raw, orders=used, corrected=T > d['T'] + 1e-4, correction=T - d['T'])
        return self._through_candidate(pl, full, q) if self.cfg.method == 'D3G' else pl

    def _through_candidate(self, local, a, q):
        """D3-G. a[16] > 0: the plan runs through the grasp candidate, reference state -> candidate (its position, yaw, entry speed) -> exit motion (its
        direction and speed); otherwise the local plan of D2-A, free to go anywhere. The switch is an action; it only takes effect if the candidate can be
        reached within c_time and the limits. While the plan runs through a candidate the grasp time cannot be put off (c_slack), which rules out standing still
        before the object (ee_trajectory_isaac, stage 3). While the gripper closes the plan goes on as it is; afterwards the local plan takes over."""
        c, z, st = self.cfg, torch.zeros(self.N, device=self.device), self.grip.state
        yaw0, zero4 = self.ref[0][:, 3], torch.zeros(self.N, 4, device=self.device)
        yaw = yaw0 + wrap(q[:, 3] - yaw0)
        vec = lambda s, h: torch.stack((s * torch.cos(h), s * torch.sin(h), z, z), -1)
        p1, v1, v2 = torch.cat((q[:, :3], yaw[:, None]), -1), vec(q[:, 4], yaw), vec(q[:, 6], q[:, 5])
        up = c.c_lift * (a[:, 2].clamp(-1, 1) + 1) / 2
        T2q = z + c.c_exit_time
        p2 = p1 + (v1 + v2) / 2 * T2q[:, None] + torch.stack((z, z, up, z), -1)
        go_on = self.commit & self.hist_ok & (st == OPEN) & (self.eta > 1e-3)
        cap = torch.where(go_on, self.eta + c.c_slack, c.c_time[1])
        T1q = torch.minimum(logmap(a[:, 8], c.c_time), cap)
        T1, r1, u1 = self.planner.stretch(tuple(self.ref), (p1, v1, zero4), T1q, cap)
        T2, r2, u2 = self.planner.stretch((p1, v1, zero4), (p2, v2, zero4), T2q)
        raw, used = torch.maximum(r1, r2), torch.maximum(u1, u2)
        new = dict(c1=quintic(*self.ref, p1, v1, zero4, T1), c2=quintic(p1, v1, zero4, p2, v2, zero4, T2), T1=T1, T2=T2, single=torch.zeros_like(go_on), pm=p1, pe=p2, raw_ratio=raw.amax(-1), ratio=used.amax(-1), raw_orders=raw, orders=used,
                   corrected=(T1 > T1q + 1e-4) | (T2 > T2q + 1e-4), correction=T1 - T1q + T2 - T2q)
        use = (st == OPEN) & (a[:, 16] > 0) & (used.amax(-1) <= 1.001)
        pick = lambda m, x, y: torch.where(m.view(-1, *([1] * (x.dim() - 1))), x, y)
        out = {k: pick(use, new[k], local[k]) for k in local}
        run = use
        if self.last_plan is not None:                                      # closing, or no plan keeps the time: the plan through the candidate goes on
            stay = self.commit & self.hist_ok & (self.last_plan['ratio'] <= 1.001) & (self.last_plan['T1'] + self.last_plan['T2'] >= 2 * c.dt - 1e-4) & ((st == CLOSING) | (go_on & (a[:, 16] > 0) & ~use))
            old = Planner.rest_of(self.last_plan, c.dt)
            for k in ('c1', 'c2', 'T1', 'T2', 'single', 'pe', 'pm', 'ratio'):
                out[k] = pick(stay, old[k], out[k])
            run = use | stay
        self.was_open = st == OPEN
        self.asked = self.was_open & (a[:, 16] > 0)
        self.refused, self.gave_up = self.asked & ~run, go_on & ~run
        self.commit, self.eta = run, torch.where(run, (out['T1'] - c.dt).clamp_min(0), 0.)
        return out

    def _depart(self, plan):
        """F1: until the gripper has moved depart_d, the horizontal motion of any plan is reduced to its part along the start yaw, at least depart_v at its
        end. Height and yaw stay as planned. A quintic from the present reference state: no step in speed or acceleration."""
        m, c = self.departing, self.cfg
        if not bool(m.any()):
            return plan
        f, (p0, v0, a0), z = self.dep_f, self.ref, torch.zeros(self.N, device=self.device)
        T = (plan['T1'] + plan['T2']).clamp(.3, .8)
        p, v, a, _ = (x[:, 0] for x in Planner.sample(plan, T[:, None]))
        dot = lambda x: (x[:, :2] * f).sum(-1)
        u = torch.minimum(dot(v).clamp_min(c.depart_v), .95 * self.scene['v_max'])
        way = (dot(v0) + u) / 2 * T + dot(a0) * T ** 2 / 12
        s0 = (p0, v0, a0)
        s1 = (torch.cat((p0[:, :2] + way[:, None] * f, p[:, 2:]), -1), torch.cat((u[:, None] * f, v[:, 2:]), -1), torch.cat((0 * f, a[:, 2:]), -1))
        T, raw, used = self.planner.stretch(s0, s1, T)
        c2 = quintic(*s0, *s1, T)
        new = dict(c1=torch.zeros_like(c2), c2=c2, T1=z, T2=T, single=torch.ones_like(m), pm=s1[0], pe=s1[0], raw_ratio=raw.amax(-1), ratio=used.amax(-1), raw_orders=raw, orders=used)
        self.commit, self.eta = self.commit & ~m, torch.where(m, 0., self.eta)
        return {k: torch.where(m.view(-1, *([1] * (x.dim() - 1))), new[k], x) if k in new else x for k, x in plan.items()}

    def plan(self, tg):
        """Two segments through a waypoint (baselines, D0.5), same limits."""
        return self.planner.plan(*self.ref, tg)

    def _fallback(self, plan):
        """A plan that breaks a limit with every duration is not executed: the rest of the previous plan if that one kept the limits and
        still covers the next step, else the shortest stop. If not even the stop keeps the limits, the least violating of the two
        is executed and marked (unsafe): there is no guarantee. None of this looks at object, table or exit."""
        bad = plan['ratio'] > 1.001
        self.kept = self.braked = self.unsafe = torch.zeros_like(bad)
        if not bool(bad.any()):
            return plan
        keep, out = torch.zeros_like(bad), dict(plan)
        pick = lambda m, x, y: torch.where(m.view(-1, *([1] * (x.dim() - 1))), x, y)
        r, T, pe = self.planner.brake(*self.ref)
        z = torch.zeros_like(pe)
        stop = dict(c1=plan['c1'], c2=quintic(*self.ref, pe, z, z, T), T1=0 * T, T2=T, single=torch.ones_like(bad), pe=pe, pm=pe, ratio=r)
        if self.last_plan is not None:
            old = Planner.rest_of(self.last_plan, self.cfg.dt)
            keep = bad & self.hist_ok & (self.last_plan['ratio'] <= 1.001) & (self.last_plan['T1'] + self.last_plan['T2'] >= 2 * self.cfg.dt - 1e-4)
        brake = bad & ~keep & (r < plan['ratio'])
        for k in stop:
            out[k] = pick(brake, stop[k], out[k])
            if self.last_plan is not None:
                out[k] = pick(keep, old[k], out[k])
        self.kept, self.braked, self.unsafe = keep, brake, bad & ~keep & (out['ratio'] > 1.001)
        return out

    # ------------------------------------------------------------------ step
    def _approach(self, p):
        """Potential of the approach: distance covered, and the object between the fingers (its position in the gripper frame)."""
        c, e = self.cfg, self.grasp_p - p[:, :3]
        l = rot2(-p[:, 3], e)
        far = c.w_progress * (1 - e.norm(dim=-1) / self.d0)
        if c.near_form == 'ball':
            return far + c.w_near * torch.exp(-(l * torch.tensor([1., 2., 2.], device=self.device)).norm(dim=-1) / c.near_len)
        return far + c.w_near * torch.exp(-self.capture(l) / c.near_len)

    def capture(self, l):
        """Length of the way left until the object l (gripper frame: forward, left, up) sits between the fingers. The object can only come in
        through the front opening: beside a finger, or behind the tips and off the axis, the gripper has to go back out first. Depends on the
        shape of the gripper only, not on a direction in the world, and is negligible beyond a few near_len (no pointing at the object from afar)."""
        s = self.scene
        x, y, z = l[:, 0] - G.IR_X, l[:, 1].abs(), l[:, 2].abs()
        room = (G.opening(G.TRAVEL) / 2 - s['d'] / 2).clamp_min(.004)          # lateral room of the open gripper
        tip = G.FINGER_X[1] - G.IR_X + s['d'] / 2
        blocked = ((y - room) / .01).clamp(0, 1)                              # 0 in line with the opening .. 1 beside it
        back = (tip - x).clamp_min(0) * blocked + (-x - .05).clamp_min(0)     # way back out; the palm is behind -0.05
        return (x + back).abs() + back + 2 * y + 2 * z

    def step(self, action):
        r, term, trunc, info = self.step_plan(self.make_plan(action))
        self.info = info
        self.reset(term)
        return self.get_observations(), r, term.long(), dict(time_outs=torch.zeros_like(r), log=self.log)

    def _add(self, k, x, mode='sum'):
        o = self.S.get(k)
        o = torch.zeros(self.N, device=self.device) if o is None else o
        self.S[k] = torch.maximum(o, x) if mode == 'max' else o + x

    def _tick(self, p, now_ir, got):
        """Every 0.01 s, nothing here (far_flow: speed kept through the grasp)."""

    def step_plan(self, plan):
        """Executes the first 0.1 s of a plan. -> reward, terminated (time over included), truncated (never), info. No reset."""
        c, s, m, b, N, dt, dev = self.cfg, self.scene, self.map, self.back, self.N, self.cfg.tick, self.device
        z, K = torch.zeros(N, device=dev), c.replan_ticks
        plan = self._fallback(self._depart(plan))
        P, V, A, J = Planner.sample(plan, (torch.arange(1, K + 1, device=dev) * dt)[None].expand(N, K))
        if self.record:
            s0 = Planner.sample(plan, torch.zeros(N, 1, device=dev))
            for n, x, y in zip('pva', s0, self.ref):
                self._add('jump_' + n, (x[:, 0, :3] - y[:, :3]).norm(dim=-1), 'max')
            if hasattr(self, 'j_last'):
                self._add('jump_j', torch.where(self.hist_ok, (s0[3][:, 0, :3] - self.j_last[:, :3]).norm(dim=-1), 0.), 'max')
            self.j_last = J[:, -1]
        live, reason, true_ok, ran, frames = torch.ones(N, dtype=torch.bool, device=dev), torch.zeros(N, dtype=torch.long, device=dev), z.bool(), [], []
        parts = {k: z.clone() for k in ('progress', 'grasp', 'lift', 'exit', 'pass', 'success', 'fail', 'in_time', 'in_depth', 'jerk', 'jerk_yaw', 'time', 'limit', 'request')}
        off = torch.tensor([G.IR_X, 0.], device=dev)
        held_end = passed_end = z.bool()
        for k in range(K):
            f = live.float()
            ran.append(live)
            b.advance(P[:, k], V[:, k], A[:, k], self.grip.tick(self.ir, b.q.mean(-1)))
            self.t = self.t + dt * f
            p, v, q, st = b.p, b.v, b.q, self.grip.state
            self.a_est, self.v_prev = self.a_est + c.acc_filter * ((v - self.v_prev) / dt - self.a_est), v
            # IR beam, also half way between the ticks (3 cm per tick at 3 m/s)
            by_obj, by_tab = z.bool(), z.bool()
            for pp, qq in ((p, q), ((p + self.p_prev) / 2, (q + self.q_prev) / 2)):
                e1, e2 = G.ir_segment(pp, qq)
                by_obj, by_tab = by_obj | G.segment_cylinder(e1, e2, b.obj_p, b.obj_axis, s['d'] / 2, s['h']), by_tab | G.segment_board(e1, e2, m)
            self.p_prev, self.q_prev, self.ir = p, q, by_obj | by_tab
            now_ir = self.ir & (self.first_ir < 0) & live
            self.first_ir = torch.where(now_ir, self.t, self.first_ir)
            pts, pts_ref = self.points(p, q), self.points(P[:, k], q)
            sd_p = -m.sdf(pts[..., :2])
            depth, depth_ref = sd_p.amax(-1).clamp_min(0), (-m.sdf(pts_ref[..., :2])).amax(-1).clamp_min(0)
            hit = m.hits(pts_ref).any(-1)
            # proxy hold: closing finished, opening = known diameter
            op, holding = G.opening(q.mean(-1)), st == HOLDING
            fits = holding & (op - s['d'] > -c.open_tol) & (op - s['d'] < c.open_tol_hi)
            newly = holding & (self.first_hold < 0)
            self.z_hold, self.first_hold = torch.where(newly, p[:, 2], self.z_hold), torch.where(newly, self.t, self.first_hold)
            self.hold_p = torch.where(fits, self.hold_p + dt, 0.)
            got = (self.hold_p >= .1) & ~self.was_held & live
            before = ~self.was_held & ~got
            pot_a = self._approach(p)
            carried = p[:, :2] + rot2(p[:, 3], off.expand(N, 2))               # expected object position
            rd = (s['region'] - carried).norm(dim=-1)
            pot_e = c.w_exit * (1 - rd / self.region_d0) + c.w_lift * ((p[:, 2] - self.z_hold) / c.lift).clamp(0, 1.1)
            parts['progress'] += f * before * (pot_a - self.pot)
            parts['exit'] += f * (self.was_held & ~self.passed) * (pot_e - self.pot)
            self.pot = torch.where(before, pot_a, pot_e)
            parts['grasp'] += c.w_grasp * got + c.w_ir * now_ir
            self.was_held |= got
            lift_ok = (p[:, 2] - self.z_hold) >= c.lift + .004
            now_pass = self.was_held & fits & lift_ok & (rd <= c.region_r - .02) & ~self.passed & live
            parts['pass'] += c.w_pass * now_pass
            self.passed |= now_pass
            self.pass_p = torch.where(self.passed & fits, self.pass_p + dt, 0.)
            # costs of the executed motion
            din = torch.maximum(depth, depth_ref)                               # both: contact can hide a reference that goes deeper
            parts['in_time'] -= f * c.w_in_t * (din / c.d_s).clamp_max(1.) * dt
            parts['in_depth'] -= f * c.w_in_d * (din / c.d_in) ** 2 * dt
            parts['jerk'] -= f * c.w_jerk * (J[:, k, :3] / c.j_ref).square().sum(-1) * dt
            parts['jerk_yaw'] -= f * c.w_jerk_yaw * (J[:, k, 3] / c.j_lim[2]).square() * dt
            parts['time'] -= f * c.w_time * dt
            self._tick(p, now_ir, got)
            # simulator truth: evaluation only
            hold = b.held()
            self.max_contact = torch.maximum(self.max_contact, b.contact_max * f)
            self.hold_t = torch.where(hold, self.hold_t + dt, 0.)
            self.was_true |= self.hold_t > .1
            bottom = b.obj_p[:, 2] - s['h'] / 2 - s['top']
            o_sdf = m.sdf(b.obj_p[:, None, :2])[:, 0] - s['d'] / 2
            self.true_passed = (self.true_passed | ((self.hold_t >= c.hold_time) & (bottom >= c.lift) & (o_sdf > 0) & ((b.obj_p[:, :2] - s['region']).norm(dim=-1) <= c.region_r))) & hold
            self.pass_t = torch.where(self.true_passed, self.pass_t + dt, 0.)
            true_ok = torch.where(live, (self.pass_t >= c.pass_time - 1e-4) & (self.max_contact <= 2.), true_ok)
            # events, failure first
            r3 = pts - s['obj'][:, None]
            inside = ((r3[..., :2].norm(dim=-1) < s['d'][:, None] / 2 - c.bump_tol) & (r3[..., 2].abs() < s['h'][:, None] / 2 - c.bump_tol)).any(-1)      # known initial pose
            l = rot2(-p[:, 3], s['obj'] - p[:, :3])
            gone = (l[:, 0].abs() < .01) & (l[:, 1].abs() < .01) & (l[:, 2].abs() < s['h'] / 2)      # the object should block the beam here
            push = ~self.grip.latched & ~self.ir & (inside | gone)
            self.push_t = torch.where(push & (self.push_t == 0) & live, self.t, self.push_t)
            push = (self.push_t > 0) & (self.t - self.push_t >= c.push_wait - 1e-4) & ~self.grip.latched & ~self.ir & c.push_end
            lost = holding & (op < s['d'] - c.open_tol)
            h = p[:, 2] - s['top']
            out = ((p[:, :2] - s['obj'][:, :2]).norm(dim=-1) > c.r_max) | (h < c.z_lo) | (h > c.z_hi)
            ok = self.passed & (self.pass_p >= c.pass_time)
            ev = torch.where(hit, 2, torch.where(push, 3, torch.where(lost & ~self.was_held, 4, torch.where(lost, 5, torch.where(out, 6, torch.where(ok, 1, 0))))))
            reason = torch.where(live & (ev > 0), ev, reason)
            if self.record:
                self._sum(f, now_ir, by_obj, got, now_pass, p, v, J[:, k], depth, depth_ref, hold, bottom, P[:, k], st, hit, din, sd_p)
                frames.append(dict(p=p.clone(), v=v.clone(), a=self.a_est.clone(), pref=P[:, k], vref=V[:, k], aref=A[:, k], jref=J[:, k], q=q.clone(), ir=self.ir.clone(), state=st.clone(), obj=b.obj_p.clone(), depth=depth, held=hold.clone(), live=f > 0, passed=self.passed.clone(), cand=self.cand, commit=self.commit, truep=self.true_passed.clone(), pass_t=self.pass_t, contact=b.contact_max.clone()))
            held_end, passed_end = torch.where(live, hold, held_end), torch.where(live, self.true_passed, passed_end)      # evaluation only
            live = live & (ev == 0)
        ran = torch.stack(ran, 1)
        ex = (torch.stack([(group_norms(x) / self.planner.L[:, None, i]).amax(-1) for i, x in enumerate((V, A, J))], -1).amax(-1) * ran).amax(-1)
        parts['limit'] = -c.w_limit * c.dt * (ex > 1.001).float()
        parts['request'] = -c.w_req * c.dt * (plan['raw_ratio'] - 1).clamp(0, 5)
        if self.record and self.last_plan is not None:                      # new plan against the rest of the previous one, over the time both cover
            L = self.last_plan
            T = torch.minimum(L['T1'] + L['T2'] - c.dt, plan['T1'] + plan['T2']).clamp_min(.05)
            u = T[:, None] * (torch.arange(10, device=dev) + 1.)[None] / 10
            D = Planner.sample(plan, u)[0] - Planner.sample(L, u + c.dt)[0]
            on = (self.hist_ok & (L['T1'] + L['T2'] > c.dt + .05)).float()
            for q, x in dict(overlap=D[..., :3].norm(dim=-1).mean(1), overlap_yaw=wrap(D[..., 3]).abs().mean(1), overlap_n=z + 1).items():
                self._add(q, x * on)
        self.ref, self.last_plan = [P[:, -1], V[:, -1], A[:, -1]], plan
        self.departing = self.departing & (((self.ref[0][:, :2] - self.dep_p) * self.dep_f).sum(-1) < c.depart_d)
        self.episode_length_buf = self.episode_length_buf + 1
        reason = torch.where((reason == 0) & (self.episode_length_buf >= c.max_steps), 7, reason)
        term = reason > 0
        parts['success'], parts['fail'] = c.w_success * (reason == 1).float(), -(reason > 1).float() * (c.w_fail + c.w_time * (c.max_time - self.t).clamp_min(0)) - c.w_contact * ((reason == 2) | (reason == 3)).float()
        reward = sum(parts.values())
        tot = plan['T1'] + plan['T2']
        th = c.dt + (tot - c.dt).clamp_min(0)[:, None] * torch.arange(1, 6, device=dev) / 5
        new_end = Planner.sample(plan, tot[:, None])[0][:, 0]
        self.upd = torch.where(self.hist_ok, (self.hist[:, -1, :3] - new_end[:, :3]).norm(dim=-1), 0.)
        self.hist, self.hist_ok = Planner.sample(plan, th)[0], torch.ones_like(self.hist_ok)
        self._unwind()
        if self.record:
            for k, x in parts.items():
                self._add('r_' + k, x)
            pt = Planner.sample(plan, (torch.arange(12, device=dev) + .5)[None] / 12 * tot[:, None])[0]
            pd = (-m.sdf(self.points(pt.flatten(0, 1), b.q[:, None].expand(-1, 12, -1).flatten(0, 1))[..., :2].reshape(N, -1, 2))).amax(-1).clamp_min(0)
            self.S['push_t'] = self.push_t.clone()
            self.S['held_now'], self.S['passed_now'] = held_end.float(), passed_end.float()
            self.S['carried'] = ((reason == 1) & self.true_passed & (self.max_contact <= 2.)).float()      # passed and still held when the proxies ended the episode, however long after the true passage
            for k, x in dict(steps=z + 1, exec_viol=(ex > 1.001).float(), kept=self.kept.float(), braked=self.braked.float(), unsafe=self.unsafe.float(), corrected=plan['corrected'].float(), raw_viol=(plan['raw_ratio'] > 1).float(), plan_change=self.upd, plan_time=tot).items():
                self._add(k, x)
            if c.method == 'D3G':
                self._add('committed', self.commit.float())
                self._add('switches', ((self.commit != self.was_commit) & self.was_open).float())       # plan through the candidate <-> local plan
                self.was_commit = self.commit.clone()
                now, d = self.commit & (self.S.get('commit_first', z) == 0), (self.back.p[:, :2] - s['obj'][:, :2]).norm(dim=-1)
                for k, x in dict(open_steps=self.was_open, asked=self.asked, refused=self.refused, gave_up=self.gave_up).items():
                    self._add(k, x.float())
                self._add('commit_first', now * d)                          # distance to the object, first plan through a candidate
                self._add('commit_ir', (self.commit & (self.first_ir >= 0) & (self.first_hold < 0)).float(), 'max')
            if c.method != 'D2A':
                op = (self.grip.state == OPEN).float()
                for k, x in dict(cand_speed=(self.cand[:, 4] - self.cand_v).abs() * (self.episode_length_buf > 1), cand_pos=self.cand_upd[:, 0] * .02, cand_yaw=self.cand_upd[:, 1], cand_exit=self.cand_upd[:, 2], cand_steps=z + 1).items():
                    self._add(k, x * op)
                self.cand_v = self.cand[:, 4].clone()
            for k, x in dict(exec_ratio=ex, depth_pred_max=pd).items():
                self._add(k, x, 'max')
        fault = (self.S.get('touch', z) < .01) & (b.obj_p[:, 2] < s['top']) if self.record and not b.can_resize else z.bool()
        info = dict(reason=reason, true=true_ok, plan=plan, frames=frames, parts=parts, done=term, fault=fault & term, episode={k: x.clone() for k, x in self.S.items()} if self.record else None)
        n = term.float().sum().clamp_min(1)
        self.log = {'/task/' + r: (reason == i).float().sum() / n for i, r in enumerate(REASONS) if i}
        return reward, term, torch.zeros_like(term), info

    def _unwind(self):
        """The yaw joint of PhysX wraps at +-2 pi: a gripper that has turned that far is thrown off its reference (found in stage 2: all 23 failures of
        B3 in L2). Beyond 1.4 pi the yaw is moved by one full turn, in the simulator and in everything that remembers it. The pose stays the same."""
        yaw = self.ref[0][:, 3]
        d = torch.where(yaw.abs() > 1.4 * math.pi, -2 * math.pi * yaw.sign(), 0.)
        m = d != 0
        if not bool(m.any()):
            return
        add = lambda x, *i: torch.cat((x[..., :3], x[..., 3:] + (d if x.dim() == 2 else d[:, None])[..., None]), -1)
        self.ref[0], self.hist, self.p_prev, self.back.p = add(self.ref[0]), add(self.hist), add(self.p_prev), add(self.back.p)
        q = dict(self.last_plan)
        q['pm'], q['pe'] = add(q['pm']), add(q['pe'])
        for k in ('c1', 'c2'):
            q[k] = q[k].clone()
            q[k][:, 3, 0] += d
        self.last_plan = q
        if not self.back.can_resize:
            b, ids = self.back, m.nonzero()[:, 0]
            b.robot.write_joint_position_to_sim_index(position=torch.cat((b.p, b.q), -1)[ids], joint_ids=b.jid, env_ids=ids)

    # ------------------------------------------------------------------ statistics
    def _sum(self, f, now_ir, by_obj, got, now_pass, p, v, j, depth, depth_ref, hold, bottom, pref, st, hit, din, sd_p):
        c, s, b, dt = self.cfg, self.scene, self.back, self.cfg.tick
        a = lambda k, x, mode='sum': self._add(k, x.float() * f, mode)
        sp, hs = v[:, :3].norm(dim=-1), v[:, :2].norm(dim=-1)
        tcp = (-self.map.sdf(p[:, None, :2])[:, 0]).clamp_min(0)
        for k, x in dict(time=f * 0 + dt, path=sp * dt, path_in=sp * dt * (self.first_ir < 0), jerk_int=j[:, :3].square().sum(-1) * dt, jerk_yaw_int=j[:, 3].square() * dt, in_time=(depth > 0) * dt, in_int=depth * dt, in_sq=depth.square() * dt, tcp_in_time=(tcp > 0) * dt,
                         stop_time=(hs < .05) * dt, stop_after_grasp=(self.was_held & (hs < .05)) * dt, v_at_ir=now_ir * hs, v_at_hold=got * hs, v_at_pass=now_pass * hs, t_ir=now_ir * self.t, t_hold=got * self.t, t_pass=now_pass * self.t).items():
            a(k, x)
        for k, x in dict(in_time_ref=(depth_ref > 0) * dt, in_int_ref=depth_ref * dt, in_sq_ref=depth_ref.square() * dt).items():
            a(k, x)
        for k, i in self.points.parts.items():
            a('depth_' + k, sd_p[:, i].amax(-1).clamp_min(0), 'max')
        self.stall_t = torch.where((st == OPEN) & (sp < .02), self.stall_t + dt, 0.)
        for k, x in dict(jerk_max=j[:, :3].norm(dim=-1), acc_max=self.a_est[:, :2].norm(dim=-1), v_max=hs, depth_max=depth, depth_ref_max=depth_ref, depth_tcp_max=tcp, ir_object=now_ir & by_obj, proxy_grasp=self.was_held, proxy_pass=self.passed,
                         true_grasp=self.hold_t > .1, true_lift=hold & (bottom >= c.lift), true_pass=self.true_passed, contact_table=b.contact_max, track_err=(p[:, :3] - pref[:, :3]).norm(dim=-1), stall=self.stall_t, hit_ref=hit,
                         true_drop=self.was_true & ~hold, knocked=((b.obj_p[:, :2] - s['obj'][:, :2]).norm(dim=-1) > .02) & ~self.was_true & (self.first_ir < 0)).items():
            a(k, x, 'max')
        rel = rot2(-p[:, 3], b.obj_p - p[:, :3])                             # object in the gripper: slip since the hold began
        self.rel0 = torch.where((self.hold_t <= .1)[:, None], rel, getattr(self, 'rel0', rel))
        a('slip_hold', torch.where(hold, (rel - self.rel0).norm(dim=-1), 0.), 'max')
        if not b.can_resize:
            a('touch', b.touch, 'max')
            moved = (b.obj_p[:, :2] - s['obj'][:, :2]).norm(dim=-1)
            open_ = self.first_hold < 0
            a('moved_before_ir', moved * (self.first_ir < 0), 'max')
            a('moved_open', moved * open_, 'max')
            first = (b.touch > .05) & (self.S.get('t_touch', f * 0) == 0)
            a('t_touch', first * self.t, 'max')
            a('v_touch', first * hs, 'max')

    def start_info(self):
        s, (p, v, a) = self.scene, self.ref
        d = p[:, :2] - s['obj'][:, :2]
        side = wrap(torch.atan2(d[:, 1], d[:, 0]) - torch.atan2(s['edge_n'][:, 1], s['edge_n'][:, 0]))
        e = s['region'] - s['obj'][:, :2]
        cor = self.map.half.sub(rot2(-s['tyaw'], s['obj'][:, :2] - s['centre']).abs()).amax(-1)
        out = dict(dist=d.norm(dim=-1), side=side, yaw=wrap(p[:, 3] - torch.atan2(-d[:, 1], -d[:, 0])), v_lim=s['v_max'], speed=v[:, :2].norm(dim=-1), rejected=s['rejected'], exit_side=wrap(torch.atan2(e[:, 1], e[:, 0]) - torch.atan2(s['edge_n'][:, 1], s['edge_n'][:, 0])), exit_dist=e.norm(dim=-1),
                   obj_depth=self.obj_depth, corner=(cor < .2).float(), ok=s['start_ok'], key=p.sum(-1) + 3 * v.sum(-1) + 7 * a.sum(-1) + s['region'].sum(-1) + s['tyaw'])
        o = s['obj'][:, :2] - p[:, :2]
        out['away'] = wrap(torch.atan2(v[:, 1], v[:, 0]) - torch.atan2(o[:, 1], o[:, 0]))      # start velocity against the direction to the object
        return {**{'i_' + k: x.clone().float() for k, x in out.items()}, 'i_obj': s['obj'][:, :2].clone()}
