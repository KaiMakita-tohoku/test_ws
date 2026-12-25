"""Batched waypoint-constrained quintic trajectories (no simulator dependency).

State q = [x, y, z, yaw] of the TCP in the world frame (z up), yaw continuous. A plan has two segments sharing
position, velocity and acceleration at the middle waypoint (C2):  current -> waypoint -> exit.  A single-segment
plan (HOLDING) is stored with a first segment of duration 0.

Constraint handling: only the two durations are stretched (factors cfg.stretch, the first that keeps every limit,
else the least violating one). Waypoints, yaw and direction always stay those of the policy, and no sample is
clipped, so the waypoint and the C2 continuity are kept. The requested durations, the used ones and the violation
of both are returned.
"""
import math

import torch


def wrap(a):
    return torch.remainder(a + math.pi, 2 * math.pi) - math.pi


def quintic(p0, v0, a0, p1, v1, a1, T):
    """Coefficients [N, 4, 6] (powers 0..5) for boundary states [N, 4] and durations T [N] > 0."""
    T = T[:, None]
    dp = p1 - p0
    c3 = (20 * dp - (8 * v1 + 12 * v0) * T - (3 * a0 - a1) * T ** 2) / (2 * T ** 3)
    c4 = (-30 * dp + (14 * v1 + 16 * v0) * T + (3 * a0 - 2 * a1) * T ** 2) / (2 * T ** 4)
    c5 = (12 * dp - 6 * (v1 + v0) * T + (a1 - a0) * T ** 2) / (2 * T ** 5)
    return torch.stack((p0, v0, a0 / 2, c3, c4, c5), -1)


def poly(c, t):
    """c [N, 4, 6], t [N, K] -> p, v, a, j, each [N, K, 4] (analytic derivatives)."""
    t, c = t[:, None], c[..., None]
    c0, c1, c2, c3, c4, c5 = (c[:, :, i] for i in range(6))
    p = c0 + t * (c1 + t * (c2 + t * (c3 + t * (c4 + t * c5))))
    v = c1 + t * (2 * c2 + t * (3 * c3 + t * (4 * c4 + t * 5 * c5)))
    a = 2 * c2 + t * (6 * c3 + t * (12 * c4 + t * 20 * c5))
    j = 6 * c3 + t * (24 * c4 + t * 60 * c5)
    return tuple(x.transpose(1, 2) for x in (p, v, a, j))


def group_norms(x):
    """[..., 4] -> [..., 3]: horizontal norm, |z|, |yaw|."""
    return torch.stack((x[..., :2].norm(dim=-1), x[..., 2].abs(), x[..., 3].abs()), -1)


class Planner:
    def __init__(self, cfg, device):
        self.cfg, self.device = cfg, device
        f = lambda x: torch.tensor(x, device=device, dtype=torch.float32)
        self.lim = f([cfg.v_lim, cfg.a_lim, cfg.j_lim])                         # order, group
        self.fac = f(cfg.stretch)
        self.u = torch.linspace(0, 1, cfg.plan_samples, device=device)

    def ratio(self, c, T):
        """Largest value / limit over samples and groups for velocity, acceleration, jerk [N, 3]."""
        _, *d = poly(c, self.u[None] * T[:, None])
        return torch.stack([(group_norms(x) / self.lim[i]).amax((1, 2)) for i, x in enumerate(d)], -1)

    def stretch(self, s0, s1, T, cap=None):
        """Shortest duration factor keeping the limits; -> T used, ratios [N, 3] at the requested T
        and at the used T. cap [N]: no duration beyond it is tried."""
        N, F = T.shape[0], len(self.fac)
        rep = lambda x: x.repeat_interleave(F, 0)
        Ts = (T[:, None] * self.fac).clamp_max(self.cfg.t_max)
        if cap is not None:
            Ts = torch.minimum(Ts, cap[:, None])
        r = self.ratio(quintic(*(rep(x) for x in s0), *(rep(x) for x in s1), Ts.flatten()), Ts.flatten()).view(N, F, 3)
        w = r.amax(-1)
        ok = w <= 1.0
        i = torch.where(ok.any(-1), ok.float().argmax(-1), w.argmin(-1))
        ar = torch.arange(N, device=self.device)
        return Ts[ar, i], r[:, 0], r[ar, i]

    def plan(self, p0, v0, a0, tg):
        """tg: single [N] bool (skip the first segment), Tm, pm, vm (waypoint, zero acceleration), Te, pe (exit, rest),
        optional cap: longest first segment. in_cap: the first segment keeps the limits (within the cap)."""
        z = torch.zeros_like(p0)
        one = tg['single']
        o4 = one[:, None]
        cap = tg.get('cap')
        Tm = tg['Tm'] if cap is None else torch.minimum(tg['Tm'], cap)
        T1, r1, u1 = self.stretch((p0, v0, a0), (tg['pm'], tg['vm'], z), Tm, cap)
        s = [torch.where(o4, x, y) for x, y in ((p0, tg['pm']), (v0, tg['vm']), (a0, z))]
        T2, r2, u2 = self.stretch(s, (tg['pe'], z, z), tg['Te'])
        c1 = quintic(p0, v0, a0, tg['pm'], tg['vm'], z, T1)
        c2 = quintic(*s, tg['pe'], z, z, T2)
        T1 = torch.where(one, 0., T1)
        raw = torch.where(o4, r2, torch.maximum(r1, r2))                       # [N, 3]: velocity, acceleration, jerk
        used = torch.where(o4, u2, torch.maximum(u1, u2))
        req = torch.where(one, 0., Tm) + tg['Te']
        return dict(c1=c1, c2=c2, T1=T1, T2=T2, single=one, pm=tg['pm'], pe=tg['pe'], raw_ratio=raw.amax(-1), ratio=used.amax(-1),
                    raw_orders=raw, orders=used, in_cap=one | (u1.amax(-1) <= 1.001),
                    corrected=(T1 + T2 > req + 1e-4), correction=T1 + T2 - req)

    def brake(self, p0, v0, a0, Ts=(0.2, 0.3, 0.45, 0.65, 0.9, 1.2, 1.6, 2.2, 3.0)):
        """Shortest stop within the limits, else the least violating one (free end position, quartic). -> target, ratio [N]."""
        best = None
        for T in Ts:
            t = torch.full_like(p0[:, 0], T)
            pe = p0 + v0 * T / 2 + a0 * T * T / 12
            r = self.ratio(quintic(p0, v0, a0, pe, 0 * v0, 0 * a0, t), t).amax(-1)
            if best is None:
                best = [r, t, pe]
            else:
                new = (best[0] > 1.0) & (r < best[0])
                best = [torch.where(new if x.dim() == 1 else new[:, None], y, x) for x, y in zip(best, (r, t, pe))]
        return best

    @staticmethod
    def rest_of(plan, dt):
        """The same plan seen dt later (identical curve)."""
        def shift(c, h):                                                    # Taylor shift of the powers
            out = [sum(math.comb(j, i) * c[..., j] * h[:, None] ** (j - i) for j in range(i, 6)) for i in range(6)]
            return torch.stack(out, -1)
        T1, T2 = plan['T1'], plan['T2']
        in1 = T1 > dt + 1e-6
        h = (dt - T1).clamp_min(0)
        done = T2 - h <= 1e-3                                               # rest at the exit
        c2 = torch.where(in1[:, None, None], plan['c2'], shift(plan['c2'], torch.minimum(h, T2)))
        c2 = torch.where((done & ~in1)[:, None, None], torch.nn.functional.pad(plan['pe'][..., None], (0, 5)), c2)
        return {**plan, 'c1': torch.where(in1[:, None, None], shift(plan['c1'], torch.full_like(T1, dt)), plan['c1']), 'c2': c2,
                'T1': torch.where(in1, T1 - dt, 0.), 'T2': torch.where(in1, T2, (T2 - h).clamp_min(1e-2)), 'single': ~in1}

    @staticmethod
    def sample(plan, t):
        """States at times t [N, K] from the start of the plan (rest at the exit pose afterwards)."""
        T1, T2 = plan['T1'][:, None], plan['T2'][:, None]
        first = (t < T1)[..., None]
        s1 = poly(plan['c1'], torch.minimum(t, T1))
        s2 = poly(plan['c2'], (t - T1).clamp_min(0).minimum(T2))
        end = (t > T1 + T2)[..., None]
        return tuple(torch.where(first, x, y.masked_fill(end, 0.) if i else y) for i, (x, y) in enumerate(zip(s1, s2)))


def jerk_integral(plan):
    """Exact integral of the squared jerk over the whole plan: translation [m2/s5], yaw [rad2/s5], each [N]."""
    def seg(c, T):
        a, b, d, T = 6 * c[..., 3], 24 * c[..., 4], 60 * c[..., 5], T[:, None]
        return a * a * T + a * b * T ** 2 + (b * b + 2 * a * d) * T ** 3 / 3 + b * d * T ** 4 / 2 + d * d * T ** 5 / 5
    x = seg(plan['c1'], plan['T1']) + seg(plan['c2'], plan['T2'])
    return x[:, :3].sum(-1), x[:, 3]


def savgol(x, dt, window, order, deriv):
    """Savitzky-Golay derivative along dim 1 of x [N, K, D] -> [N, K - window + 1, D] (only complete windows, the
    result belongs to the window centres; no padding at the ends)."""
    m = window // 2
    t = torch.arange(-m, m + 1, dtype=torch.float64, device=x.device)
    w = torch.linalg.pinv(torch.stack([t ** k for k in range(order + 1)], -1))[deriv] * math.factorial(deriv) / dt ** deriv
    N, K, D = x.shape
    y = x.double().transpose(1, 2).reshape(N * D, 1, K)
    return torch.nn.functional.conv1d(y, w[None, None]).view(N, D, -1).transpose(1, 2).to(x.dtype)


def jerk_cost_rate(j, cfg):
    """Normalised squared jerk [..]: |j_xyz|^2 / j_ref^2 + lambda j_yaw^2 / j_yaw_ref^2."""
    return (j[..., :3] ** 2).sum(-1) / cfg.j_lim[0] ** 2 + cfg.lam_yaw_jerk * j[..., 3] ** 2 / cfg.j_lim[2] ** 2


def rot2(yaw, x):
    """Rotate the horizontal part of x [..., >=2] by yaw (body -> world); other components kept."""
    c, s = torch.cos(yaw), torch.sin(yaw)
    return torch.cat((torch.stack((c * x[..., 0] - s * x[..., 1], s * x[..., 0] + c * x[..., 1]), -1), x[..., 2:]), -1)


def logmap(a, lo_hi):
    """[-1, 1] -> [lo, hi] on a log scale."""
    lo, hi = math.log(lo_hi[0]), math.log(lo_hi[1])
    return torch.exp(lo + (a.clamp(-1, 1) + 1) / 2 * (hi - lo))


OPEN, CLOSING, HOLDING = 0, 1, 2


def decode(cfg, action, p, state, grasp_p, yaw_latched):
    """Policy action -> waypoint targets. One network, one action layout; the meaning depends on the gripper state.

    index 0 grasp yaw | 1 time to the waypoint | 2:5 exit displacement | 5 exit time |
    D05: 6 speed at the waypoint along the grasp yaw, 0..vg_max |
    D1: 6:9 waypoint velocity | 9 waypoint yaw rate | 10 exit yaw change
    OPEN     current -> grasp waypoint (known object position, yaw chosen by the policy) -> exit
    CLOSING  current -> point between here (a0 = -1) and the grasp waypoint (a0 = 1), latched yaw -> exit
    HOLDING  current -> exit
    Components without a meaning in a state are ignored by the environment only; the Gaussian log probability and
    entropy still cover all of them, which keeps PPO's ratio exact (they add variance, not bias).
    """
    a = action.clamp(-1, 1)
    is_open, closing, single = state == OPEN, state == CLOSING, state == HOLDING
    yaw = p[:, 3]
    yg = torch.where(is_open, yaw + math.pi * a[:, 0], yaw_latched)
    s = ((a[:, 0:1] + 1) / 2)
    pm = torch.where(is_open[:, None], grasp_p, p[:, :3] + s * (grasp_p - p[:, :3]))
    pm = torch.cat((pm, yg[:, None]), -1)
    Tm = torch.where(closing, logmap(a[:, 1], cfg.t_close), logmap(a[:, 1], cfg.t_grasp))
    lo, hi = cfg.exit_z
    disp = torch.stack((a[:, 2] * cfg.exit_xy, a[:, 3] * cfg.exit_xy, lo + (a[:, 4] + 1) / 2 * (hi - lo)), -1)
    base = torch.where(single[:, None], p[:, :3], pm[:, :3])
    pe = base + rot2(yaw, disp)
    vm, ye = torch.zeros_like(p), yg
    if cfg.method == 'D05':                                                 # along the approach axis of the gripper (TCP x)
        vg = (a[:, 6] + 1) / 2 * cfg.vg_max
        vm = torch.stack((vg * torch.cos(yg), vg * torch.sin(yg), torch.zeros_like(yg), torch.zeros_like(yg)), -1)
    if cfg.method == 'D1':
        vm = torch.cat((rot2(yg, torch.stack((a[:, 6] * cfg.vg_xy, a[:, 7] * cfg.vg_xy, a[:, 8] * cfg.vg_z), -1)),
                        a[:, 9:10] * cfg.vg_yaw), -1)
        ye = yg + a[:, 10] * cfg.exit_yaw
    return dict(single=single, Tm=Tm, pm=pm, vm=vm, Te=logmap(a[:, 5], cfg.t_exit), pe=torch.cat((pe, ye[:, None]), -1))


def interface(plan, K=100, t0=0.0, state=None):
    """Whole-body controller format. World frame, z up, SI units, times in s from the replanning instant (+ t0);
    quaternions (w, x, y, z) of the TCP frame (x forward, y left, z up). orientation of Gripper_Base_Link:
    q * (0, 1, 0, 0) (its y, z axes point the other way). angular quantities are yaw rates about world z."""
    N, dev = plan['T2'].shape[0], plan['T2'].device
    total = plan['T1'] + plan['T2']
    t = torch.linspace(0, 1, K, device=dev)[None] * total.max()
    t = t.expand(N, K)
    p, v, a, j = Planner.sample(plan, t)
    z = torch.zeros_like(p[..., :1])
    ang = lambda x: torch.cat((z, z, x[..., 3:]), -1)
    h = p[..., 3:] / 2
    out = dict(time=t + t0, position=p[..., :3], orientation_quaternion=torch.cat((torch.cos(h), z, z, torch.sin(h)), -1),
               linear_velocity=v[..., :3], angular_velocity=ang(v), linear_acceleration=a[..., :3],
               angular_acceleration=ang(a), linear_jerk=j[..., :3], angular_jerk=ang(j),
               valid_mask=t <= total[:, None] + 1e-6, grasp_pose=plan['pm'], grasp_eta=plan['T1'], exit_pose=plan['pe'],
               trajectory_duration=total)
    if state is not None:
        out['gripper_state'] = state
    return out
