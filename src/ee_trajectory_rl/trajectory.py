"""Trajectory representations, limits and the whole-body interface (batched, GPU or CPU).

State of the TCP: q = (x, y, z, yaw) with yaw unwrapped, and its first and second derivatives; tensors [N, 4].
Groups for the limits: horizontal = norm of (x, y), vertical z, yaw.

A  constant acceleration over one policy period (no predicted trajectory). Its jerk is the discrete change of
   acceleration at the replanning instants, (a - a_prev) / replan: not a continuous-time jerk.
B  quintic per axis from the current (q, dq, ddq) to the actor's terminal state at the horizon.
C  piecewise-constant jerk over `jerk_segments` equal segments of the horizon (C2 by construction).
   C0 (c_mode 'single'): one jerk u for the policy period; the rest of the horizon (segments of one policy
   period) follows the linear braking law j = (-v / brake_tau - a) / C0_GAIN_T from the state reached, so the
   whole predicted trajectory is affine in u (the blending below stays exact). The tail is a prediction, not an
   action of the policy.
B variants (b_mode): full (B0: p, v, a at the horizon; p as an offset of at most v_max*T from the current p),
   zero_acc (B1: terminal a = 0), dynamic (B2: v_T = v0 + x a_max T clipped to v_max, p_T = p0 + (v0 + v_T)T/2 +
   x a_max T^2/8, a_T = x a_max/2), residual (B3: terminal state of a feasible minimum-jerk reference to the goal
   + x * (v_max T/4, v_max/2, a_max/2); action 0 = the reference alone).

Limits: every representation is linear in its parameters for a fixed current state. The trajectory used is
  params = safe + lam * (actor - safe),   lam in [0, 1] the largest value that keeps every checked sample within
the limits. With u = safe value and w = actor - safe value at a sample, |u + lam w| <= c is a quadratic
inequality in lam, solved in closed form, so lam is exact for the checked samples (no bisection, no clipping
of single samples, derivatives stay consistent). The samples are the trajectory samples (sample_dt) of the
whole horizon (A: the executed period): a violation between samples can be missed (B: velocity is quartic,
acceleration cubic, jerk quadratic in time; C: velocity is quadratic within a segment, acceleration and jerk
are exact at the segment ends). `safe` is the fallback (decelerate within the jerk limits); when even safe
violates a limit the fallback is used as it is and counted (fallback_rate).
lam_mode 'group' (default from the third version): one lam per group (horizontal, vertical, yaw). The limits and
the representations are separable by group, so this stays exact; 'common' (earlier versions): one lam for all axes.
"""
import math

import torch


# ------------------------------------------------------------------ limits
def limit_table(cfg):
    """(derivative order, group) -> limit; order 1 velocity, 2 acceleration, 3 jerk."""
    return {1: (cfg.v_h, cfg.v_z, cfg.w_yaw), 2: (cfg.a_h, cfg.a_z, cfg.al_yaw), 3: (cfg.j_h, cfg.j_z, cfg.j_yaw)}


def scale_vec(cfg, order, device, dtype=torch.float32):
    h, z, y = limit_table(cfg)[order]
    return torch.tensor([h, h, z, y], device=device, dtype=dtype)


def group_norms(x):
    """x [..., 4] -> horizontal norm, |z|, |yaw| [..., 3]."""
    return torch.stack((x[..., :2].norm(dim=-1), x[..., 2].abs(), x[..., 3].abs()), -1)


def clip_groups(x, lim):
    """Scale each group of x [..., 4] into its limit (horizontal by norm): used only for safe values."""
    h = x[..., :2]
    n = h.norm(dim=-1, keepdim=True)
    h = torch.where(n > lim[0], h / n.clamp_min(1e-12) * lim[0], h)
    return torch.cat((h, x[..., 2:3].clamp(-lim[1], lim[1]), x[..., 3:4].clamp(-lim[2], lim[2])), -1)


def max_lambda_groups(u, w, lim, tol=1e-5):
    """Per group (horizontal norm, vertical, yaw): largest lam in [0, 1] with |u + lam w| <= lim at every sample;
    u, w [N, S, 4] -> lam [N, 3], ok [N, 3] (ok False: u itself violates the limit, the fallback is not feasible)."""
    lams, oks = [], []
    for sl, c in ((slice(0, 2), lim[0]), (slice(2, 3), lim[1]), (slice(3, 4), lim[2])):
        ug, wg = u[..., sl], w[..., sl]
        uu, uw, ww = (ug * ug).sum(-1), (ug * wg).sum(-1), (wg * wg).sum(-1)
        oks.append((uu <= (c * (1 + tol)) ** 2).all(-1))
        c2 = (c * (1 - 1e-6)) ** 2                  # aim just inside the limit (float rounding)
        disc = (uw * uw - ww * (uu - c2)).clamp_min(0)
        root = (-uw + disc.sqrt()) / ww.clamp_min(1e-12)
        root = torch.where(ww > 1e-12, root, torch.ones_like(root))
        lams.append(root.clamp(0, 1).amin(-1))
    return torch.stack(lams, -1), torch.stack(oks, -1)


def max_lambda(u, w, lim, tol=1e-5):
    """One lam for all groups: [N], ok [N]."""
    lam, ok = max_lambda_groups(u, w, lim, tol)
    return lam.amin(-1), ok.all(-1)


# ------------------------------------------------------------------ quintic (B)
def quintic_bases(T, t):
    """Inverse boundary matrix for the duration T and basis rows of p, v, a, j at times t [K]."""
    M = torch.tensor([[T ** 3, T ** 4, T ** 5], [3 * T ** 2, 4 * T ** 3, 5 * T ** 4], [6 * T, 12 * T ** 2, 20 * T ** 3]],
                     dtype=torch.float64)
    t = t.double()
    one, z = torch.ones_like(t), torch.zeros_like(t)
    P = torch.stack((one, t, t ** 2, t ** 3, t ** 4, t ** 5), -1)
    V = torch.stack((z, one, 2 * t, 3 * t ** 2, 4 * t ** 3, 5 * t ** 4), -1)
    A = torch.stack((z, z, 2 * one, 6 * t, 12 * t ** 2, 20 * t ** 3), -1)
    J = torch.stack((z, z, z, 6 * one, 24 * t, 60 * t ** 2), -1)
    return torch.linalg.inv(M), P, V, A, J


def quintic_coeffs(Minv, T, p0, v0, a0, pT, vT, aT):
    """Coefficients [N, 4, 6] of the quintic per axis meeting both boundaries (all [N, 4])."""
    rest = torch.stack((pT - (p0 + v0 * T + 0.5 * a0 * T * T), vT - (v0 + a0 * T), aT - a0), -1)   # N, 4, 3
    high = rest @ Minv.T
    return torch.cat((torch.stack((p0, v0, 0.5 * a0), -1), high), -1)


def jerk_sq_integral_quintic(c, T):
    """Integral over [0, T] of j(t)^2 per axis, j = 6 c3 + 24 c4 t + 60 c5 t^2 (exact); c [N, 4, 6], T [N]."""
    al, be, ga = 6 * c[..., 3], 24 * c[..., 4], 60 * c[..., 5]
    T = T[:, None]
    return (al * al * T + al * be * T ** 2 + (be * be + 2 * al * ga) * T ** 3 / 3 + be * ga * T ** 4 / 2
            + ga * ga * T ** 5 / 5)


# ------------------------------------------------------------------ jerk sequence (C)
def jerk_rollout(p0, v0, a0, jerk, Tseg, t):
    """State at times t [K] (within [0, S*Tseg]) under constant jerk per segment; jerk [N, S, 4] -> p, v, a, j
    [N, K, 4]. Exact (q + v dt + a dt^2/2 + j dt^3/6 within a segment)."""
    S = jerk.shape[1]
    starts = [(p0, v0, a0)]
    for s in range(S - 1):
        p, v, a = starts[-1]
        j = jerk[:, s]
        starts.append((p + v * Tseg + a * Tseg ** 2 / 2 + j * Tseg ** 3 / 6, v + a * Tseg + j * Tseg ** 2 / 2,
                       a + j * Tseg))
    seg = torch.clamp((t / Tseg - 1e-4).floor().long(), 0, S - 1)    # K (a sample on a segment end: earlier one)
    tau = (t - seg * Tseg)[None, :, None]
    P = torch.stack([s[0] for s in starts], 1)[:, seg]
    V = torch.stack([s[1] for s in starts], 1)[:, seg]
    A = torch.stack([s[2] for s in starts], 1)[:, seg]
    J = jerk[:, seg]
    return (P + V * tau + A * tau ** 2 / 2 + J * tau ** 3 / 6, V + A * tau + J * tau ** 2 / 2, A + J * tau, J)


def safe_jerk(cfg, v0, a0, S, Tseg):
    """Fallback jerk sequence [N, S, 4]: drive the acceleration towards -v / brake_tau within the limits."""
    jl, al = limit_table(cfg)[3], limit_table(cfg)[2]
    v, a, out = v0, a0, []
    for _ in range(S):
        target = clip_groups(-v / cfg.brake_tau, al)
        j = clip_groups((target - a) / Tseg, jl)
        out.append(j)
        v, a = v + a * Tseg + j * Tseg ** 2 / 2, a + j * Tseg
    return torch.stack(out, 1)


# ------------------------------------------------------------------ minimum jerk with a free duration
def quintic_free(p0, v0, a0, pT, vT, aT, T):
    """Coefficients [N, 4, 6] for per-lane durations T [N] (closed form)."""
    T = T[:, None]
    dp = pT - p0
    c3 = (20 * dp - (8 * vT + 12 * v0) * T - (3 * a0 - aT) * T ** 2) / (2 * T ** 3)
    c4 = (-30 * dp + (14 * vT + 16 * v0) * T + (3 * a0 - 2 * aT) * T ** 2) / (2 * T ** 4)
    c5 = (12 * dp - 6 * (vT + v0) * T + (aT - a0) * T ** 2) / (2 * T ** 5)
    return torch.stack((p0, v0, a0 / 2, c3, c4, c5), -1)


def poly_eval(c, t):
    """c [N, 4, 6], t [N, K] -> p, v, a, j [N, K, 4]."""
    t = t[:, None]
    c = c[..., None]
    p = c[:, :, 0] + t * (c[:, :, 1] + t * (c[:, :, 2] + t * (c[:, :, 3] + t * (c[:, :, 4] + t * c[:, :, 5]))))
    v = c[:, :, 1] + t * (2 * c[:, :, 2] + t * (3 * c[:, :, 3] + t * (4 * c[:, :, 4] + t * 5 * c[:, :, 5])))
    a = 2 * c[:, :, 2] + t * (6 * c[:, :, 3] + t * (12 * c[:, :, 4] + t * 20 * c[:, :, 5]))
    j = 6 * c[:, :, 3] + t * (24 * c[:, :, 4] + t * 60 * c[:, :, 5])
    return tuple(x.transpose(1, 2) for x in (p, v, a, j))


def min_feasible_T(cfg, p0, v0, a0, pT, vT, aT, grid_n=48, samples=150, margin=0.98):
    """Shortest T of a log grid (0.2..15 s) whose quintic keeps every limit (x margin) at `samples` samples;
    if none does (possible with an initial velocity away from the goal), the T with the smallest worst ratio."""
    dev = p0.device
    grid = torch.logspace(math.log10(0.2), math.log10(15.0), grid_n, device=dev)
    N, G = p0.shape[0], grid_n
    rep = lambda x: x.repeat_interleave(G, 0)
    T = grid.repeat(N)
    c = quintic_free(rep(p0), rep(v0), rep(a0), rep(pT), rep(vT), rep(aT), T)
    t = torch.linspace(0, 1, samples + 1, device=dev)[1:][None] * T[:, None]
    _, V, A, J = poly_eval(c, t)
    lim = limit_table(cfg)
    worst = torch.zeros(N * G, device=dev)
    for x, o in ((V, 1), (A, 2), (J, 3)):
        worst = torch.maximum(worst, (group_norms(x) / torch.tensor(lim[o], device=dev)).amax(-1).amax(-1))
    worst = worst.view(N, G)
    ok = worst <= margin
    first = torch.where(ok.any(-1), ok.float().argmax(-1), worst.argmin(-1))
    return grid[first]


def reference_terminal(cfg, p0, v0, a0, pT, vT, aT, H, grid_n=24, samples=60):
    """State at time H of the minimum-jerk reference to (pT, vT, aT) with the shortest feasible duration T*
    (after T*: constant goal velocity). Used by B3; the goal is the same information the policy observes."""
    T = min_feasible_T(cfg, p0, v0, a0, pT, vT, aT, grid_n, samples)
    c = quintic_free(p0, v0, a0, pT, vT, aT, T)
    P, V, A, _ = poly_eval(c, torch.minimum(T, torch.full_like(T, H))[:, None])
    after = (H > T)[:, None]
    P = torch.where(after, pT + vT * (H - T)[:, None], P[:, 0])
    return P, torch.where(after, vT, V[:, 0]), torch.where(after, torch.zeros_like(aT), A[:, 0])


C0_GAIN_T = 0.3


# ------------------------------------------------------------------ planner
class Planner:
    """Builds one plan per policy step for the configured method (all lanes at once)."""

    def __init__(self, cfg, device):
        self.cfg, self.device = cfg, torch.device(device)
        f = dict(dtype=torch.float32, device=self.device)
        self.f = f
        self.K, self.M = cfg.samples, cfg.executed
        self.t = torch.arange(1, self.K + 1, **f) * cfg.sample_dt              # sample times after now
        self.lim = {k: v for k, v in limit_table(cfg).items()}
        Minv, P, V, A, J = quintic_bases(cfg.horizon, self.t)
        self.Minv = Minv.float().to(self.device)
        self.basis = [b.float().to(self.device) for b in (P, V, A, J)]
        self.single = cfg.method == 'C' and cfg.c_mode == 'single'
        self.Tseg = cfg.replan if self.single else cfg.horizon / cfg.jerk_segments
        self.nseg = round(cfg.horizon / self.Tseg)
        self.scale = {k: scale_vec(cfg, k, self.device) for k in (1, 2, 3)}
        self.disp = torch.tensor([cfg.v_h, cfg.v_h, cfg.v_z, cfg.w_yaw], **f) * cfg.horizon

    # parameters -> samples (p, v, a, j at self.t, each [N, K, 4])
    def _samples(self, kind, params, p0, v0, a0):
        if kind == 'B':
            c = quintic_coeffs(self.Minv, self.cfg.horizon, p0, v0, a0, *params)
            P, V, A, J = (c @ b.T for b in self.basis)                            # N, 4, K
            return tuple(x.transpose(1, 2) for x in (P, V, A, J)), c
        if kind == 'C':
            if self.single:
                params = self.c0_sequence(params, v0, a0)
            return jerk_rollout(p0, v0, a0, params, self.Tseg, self.t), None
        # A: constant acceleration over the executed period only
        t = self.t[:self.M][None, :, None]
        a = params[:, None]
        return (p0[:, None] + v0[:, None] * t + a * t * t / 2, v0[:, None] + a * t, a.expand(-1, self.M, -1),
                None), None

    def c0_sequence(self, u, v0, a0):
        """C0: jerk u [N, 4] for the first segment, then the linear (unclipped, affine) braking law."""
        T, out, v, a = self.Tseg, [u], v0, a0
        v, a = v + a * T + u * T * T / 2, a + u * T
        for _ in range(self.nseg - 1):
            j = (-v / self.cfg.brake_tau - a) / C0_GAIN_T
            out.append(j)
            v, a = v + a * T + j * T * T / 2, a + j * T
        return torch.stack(out, 1)

    def actor_params(self, action, p0, v0, a0, ref=None):
        cfg = self.cfg
        x = action.clamp(-1, 1)
        if cfg.method == 'A':
            return x * self.scale[2]
        if cfg.method == 'C':
            return x * self.scale[3] if self.single else x.view(-1, cfg.jerk_segments, 4) * self.scale[3]
        H, m = cfg.horizon, cfg.b_mode
        if m == 'full':
            return (p0 + x[:, :4] * self.disp, x[:, 4:8] * self.scale[1], x[:, 8:] * self.scale[2])
        if m == 'zero_acc':
            return (p0 + x[:, :4] * self.disp, x[:, 4:8] * self.scale[1], torch.zeros_like(p0))
        if m == 'dynamic':
            vT = clip_groups(v0 + x[:, 4:8] * self.scale[2] * H, self.lim[1])
            return (p0 + (v0 + vT) * H / 2 + x[:, :4] * self.scale[2] * H * H / 8, vT, x[:, 8:] * self.scale[2] / 2)
        pr, vr, ar = ref                                                           # residual
        return (pr + x[:, :4] * self.disp / 4, vr + x[:, 4:8] * self.scale[1] / 2, ar + x[:, 8:] * self.scale[2] / 2)

    def safe_params(self, p0, v0, a0, a_prev):
        cfg = self.cfg
        if cfg.method == 'A':                    # brake, with the acceleration change within the jerk limit
            target = clip_groups(-v0 / cfg.brake_tau, self.lim[2])
            return a_prev + clip_groups(target - a_prev, tuple(l * cfg.replan for l in self.lim[3]))
        js = safe_jerk(cfg, v0, a0, self.nseg if not self.single else 1, self.Tseg)
        if cfg.method == 'C':
            return js[:, 0] if self.single else js
        js = safe_jerk(cfg, v0, a0, cfg.jerk_segments, cfg.horizon / cfg.jerk_segments)
        return self._safe_quintic(js, p0, v0, a0)

    def _safe_quintic(self, js, p0, v0, a0):
        """B: terminal state of the least limit-violating quintic among candidates (the braking jerk
        sequence's end state; stop at p0 + s v0 T; half speed), so that the fallback is itself a quintic."""
        T_ = self.cfg.horizon
        P, V, A, _ = jerk_rollout(p0, v0, a0, js, T_ / js.shape[1], self.t)
        z = torch.zeros_like(p0)
        cands = [(P[:, -1], V[:, -1], A[:, -1])]
        cands += [(p0 + s * v0 * T_, z, z) for s in (0.3, 0.4, 0.5, 0.6, 0.75)]
        cands += [(p0 + s * v0 * T_, 0.5 * v0, z) for s in (0.6, 0.75, 0.9)]
        best, worst_best = None, None
        for cand in cands:
            (_, Vc, Ac, Jc), _ = self._samples('B', cand, p0, v0, a0)
            w = torch.zeros(p0.shape[0], **self.f)
            for x, o in ((Vc, 1), (Ac, 2), (Jc, 3)):
                w = torch.maximum(w, (group_norms(x) / torch.tensor(self.lim[o], **self.f)).amax(-1).amax(-1))
            if best is None:
                best, worst_best = list(cand), w
            else:
                better = w < worst_best
                best = [torch.where(better[:, None], c, b) for c, b in zip(cand, best)]
                worst_best = torch.minimum(w, worst_best)
        return tuple(best)

    def _checks(self, kind, safe, act, p0, v0, a0, a_prev):
        (sp, sv, sa, sj), _ = self._samples(kind, safe, p0, v0, a0)
        (ap, av, aa, aj), _ = self._samples(kind, act, p0, v0, a0)
        checks = [(sv, av, self.lim[1]), (sa, aa, self.lim[2])]
        if kind == 'A':                          # discrete jerk at the replanning instant
            sj_, aj_ = ((safe - a_prev) / self.cfg.replan)[:, None], ((act - a_prev) / self.cfg.replan)[:, None]
            checks.append((sj_, aj_, self.lim[3]))
        else:
            checks.append((sj, aj, self.lim[3]))
        return checks

    def diagnose(self, action, p0, v0, a0, a_prev, ref=None):
        """Which limit sets lam (lam of each order x group alone) and, for B, which output does (lam with only the
        position, velocity or acceleration output of the actor, the others taken from the safe plan)."""
        kind = self.cfg.method
        act = self.actor_params(action, p0, v0, a0, ref)
        safe = self.safe_params(p0, v0, a0, a_prev)
        out = {}
        for (u, a_, lim), order in zip(self._checks(kind, safe, act, p0, v0, a0, a_prev), ('v', 'a', 'j')):
            for g, name in enumerate(('h', 'z', 'yaw')):
                l3 = [float('inf')] * 3
                l3[g] = lim[g]
                out[f'lam_{order}_{name}'] = max_lambda(u, a_ - u, tuple(l3))[0]
        if kind == 'B':
            for i, name in enumerate(('pos', 'vel', 'acc')):
                mixed = tuple(a if k == i else s for k, (s, a) in enumerate(zip(safe, act)))
                lam = torch.ones(p0.shape[0], **self.f)
                for u, a_, lim in self._checks(kind, safe, mixed, p0, v0, a0, a_prev):
                    lam = torch.minimum(lam, max_lambda(u, a_ - u, lim)[0])
                out[f'lam_only_{name}'] = lam
        return out

    def plan(self, action, p0, v0, a0, a_prev, ref=None, yaw_free=None):
        """-> dict: samples p, v, a, j [N, K or M, 4], lam, fallback, raw/after violation flags, params."""
        cfg, kind = self.cfg, self.cfg.method
        act = self.actor_params(action, p0, v0, a0, ref)
        safe = self.safe_params(p0, v0, a0, a_prev)
        checks = self._checks(kind, safe, act, p0, v0, a0, a_prev)
        N = p0.shape[0]
        lam_g = torch.ones(N, 3, **self.f)
        ok_g = torch.ones(N, 3, dtype=torch.bool, device=self.device)
        raw_violation = torch.zeros(N, dtype=torch.bool, device=self.device)
        for u, a_, lim in checks:
            l, o = max_lambda_groups(u, a_ - u, lim)
            lam_g, ok_g = torch.minimum(lam_g, l), ok_g & o
            raw_violation |= (group_norms(a_) > torch.tensor(lim, **self.f) * (1 + 1e-6)).any(-1).any(-1)
        if cfg.lam_mode == 'common':                     # one lam for all axes (earlier versions)
            ok_g = ok_g.all(-1, keepdim=True).expand(-1, 3)
            lam_g = lam_g.amin(-1, keepdim=True).expand(-1, 3)
        if yaw_free is not None and cfg.lam_mode == 'group':  # lanes without a yaw goal: yaw follows the safe plan
            lam_g = torch.cat((lam_g[:, :2], lam_g[:, 2:] * yaw_free[:, None].to(lam_g.dtype)), -1)
        lam_g = torch.where(ok_g, lam_g, torch.zeros_like(lam_g))
        ok = ok_g.all(-1)
        L = lam_g[:, [0, 0, 1, 2]]                       # per axis: x, y share the horizontal group
        if kind == 'B':
            params = tuple(s + L * (a - s) for s, a in zip(safe, act))
        elif kind == 'C' and not self.single:
            params = safe + L[:, None] * (act - safe)
        else:
            params = safe + L * (act - safe)
        lam = lam_g.amin(-1)
        (P, V, A, J), coeffs = self._samples(kind, params, p0, v0, a0)
        if kind == 'A':
            J = ((params - a_prev) / cfg.replan)[:, None].expand(-1, self.M, -1)
        after = torch.zeros_like(ok)
        for x, o in ((V, 1), (A, 2), (J, 3)):
            after |= (group_norms(x) > torch.tensor(self.lim[o], **self.f) * (1 + 1e-4)).any(-1).any(-1)
        raw = act if kind != 'B' else torch.cat(act, -1)
        used = params if kind != 'B' else torch.cat(params, -1)
        if self.single:
            params = self.c0_sequence(params, v0, a0)                              # stored as the full sequence
        return dict(p=P, v=V, a=A, j=J, lam=lam, lam_groups=lam_g, fallback=~ok, raw_violation=raw_violation, violation=after,
                    correction=(used - raw).flatten(1).norm(dim=-1), raw=raw, params=params, coeffs=coeffs)

    def jerk_cost(self, plan, a_prev, t_end):
        """Integral of |j_lin|^2 / j_lin_ref^2 + j_yaw^2 / j_yaw_ref^2 over [0, t_end] of the executed part.
        B exact (analytic), C exact (constant jerk), A discrete: one change of acceleration per replanning,
        ((a - a_prev) / replan)^2 * replan, independent of t_end."""
        cfg = self.cfg
        w = torch.tensor([1 / cfg.j_lin_ref ** 2] * 3 + [1 / cfg.j_yaw_ref ** 2], **self.f)
        if cfg.method == 'B':
            return (jerk_sq_integral_quintic(plan['coeffs'], t_end) * w).sum(-1)
        if cfg.method == 'C':
            return (plan['params'][:, 0] ** 2 * w).sum(-1) * t_end
        j = (plan['params'] - a_prev) / cfg.replan
        return (j ** 2 * w).sum(-1) * cfg.replan


# ------------------------------------------------------------------ whole-body interface
def yaw_quaternion(yaw, roll, pitch):
    """Quaternion (w, x, y, z) of Rz(yaw) Ry(pitch) Rx(roll) (TCP/G frame in the world frame)."""
    cy, sy = torch.cos(yaw / 2), torch.sin(yaw / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    return torch.stack((cy * cp * cr + sy * sp * sr, cy * cp * sr - sy * sp * cr,
                        cy * sp * cr + sy * cp * sr, sy * cp * cr - cy * sp * sr), -1)


def interface(cfg, plan, p0, v0, a0, j0=None):
    """Plan of lane 0.. as the whole-body controller format. World frame (z up, yaw about z), times in s from
    the current state (row 0 = the current state, equal to the executed state), quaternion (w, x, y, z), SI
    units. Angular quantities are about world z only (roll and pitch are fixed)."""
    def ang(x):
        return torch.cat((torch.zeros_like(x[..., :2]), x[..., 3:4]), -1)
    j0 = plan['j'][:, :1] if j0 is None else j0[:, None]
    P = torch.cat((p0[:, None], plan['p']), 1)
    V = torch.cat((v0[:, None], plan['v']), 1)
    A = torch.cat((a0[:, None], plan['a']), 1)
    J = torch.cat((j0, plan['j']), 1)
    t = torch.arange(P.shape[1], device=P.device, dtype=P.dtype) * cfg.sample_dt
    return {'time': t, 'position': P[..., :3], 'orientation': yaw_quaternion(P[..., 3], cfg.roll, cfg.pitch),
            'linear_velocity': V[..., :3], 'angular_velocity': ang(V), 'linear_acceleration': A[..., :3],
            'angular_acceleration': ang(A), 'linear_jerk': J[..., :3], 'angular_jerk': ang(J)}
