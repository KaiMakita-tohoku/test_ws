"""Local EE trajectories in SE(2) for the receding-horizon generator.

Each representation turns the actor output a in [-1, 1]^D into a *reference* over the horizon, sampled every
sample_dt (K samples at t = dt, 2dt, ..., horizon). The same feasibility filter then turns every reference into
the generated trajectory, so the limits are identical for A, B and C:

  v_k = clip_ball(v_{k-1} + clip_ball(v_des_k - v_{k-1}, a_max dt), v_max)     (translation, norms)
  w_k = clip(w_{k-1} + clip(w_des_k - w_{k-1}, alpha_max dt), w_max)          (rotation)
  p_k = p_{k-1} + v_k dt                                                       (exact: constant velocity per interval)

with v_des_k = (ref_k - p_{k-1}) / dt for B and C (track the reference position) and v_des_k = the command for A.
Projection onto a ball is non-expansive, so |v_k - v_{k-1}| <= a_max dt holds after both clips. A reference
that already satisfies the limits passes unchanged (v_des_k equals its own velocity), so the filter changes
only infeasible references; the deviation is measured and can be penalised (aux_prediction).

  A  velocity command: (vx, vy, w) in the EE frame at planning time, held over the horizon.
  B  waypoints: W pose increments in the planning EE frame at t = horizon*k/W, joined by cubic Hermite
     segments; node velocities: the current velocity at t = 0, central differences inside, a backward
     difference at the last node.
  C  cubic Bezier over the horizon: P0 = current pose, P1 = P0 + v0*horizon/3 (so B'(0) = v0, velocity
     continuity by construction), P2 and P3 from the actor in the planning EE frame. Chosen over B-splines
     and polynomials because velocity continuity needs no extra constraint and 6 numbers define the curve.

Yaw is handled unwrapped along a trajectory (continuous); only state yaw is wrapped.
"""
import torch

from .geometry import rotate


def action_dim(cfg):
    return {'A': 3, 'B': 3 * cfg.waypoints, 'C': 6}[cfg.action_mode]


def _clip_norm(v, limit):
    n = v.norm(dim=-1, keepdim=True)
    return v * torch.where(n > limit, limit / n.clamp_min(1e-12), torch.ones_like(n))


def _local_offset(pose, a, reach_xy, reach_yaw):
    """Pose offset from actor numbers a[..., 3]: translation in the planning EE frame, norm <= reach_xy."""
    xy = rotate(pose[:, None, 2] if a.dim() == 3 else pose[:, 2], _clip_norm(a[..., :2], 1.) * reach_xy)
    return torch.cat((xy, a[..., 2:3] * reach_yaw), -1)


def reference(cfg, action, pose, vel):
    """Reference over the horizon: positions [N, K, 3] (B, C) or the velocity command [N, 3] (A)."""
    a = action.clamp(-1, 1)
    K, dt, H = cfg.samples, cfg.sample_dt, cfg.horizon
    t = torch.arange(1, K + 1, dtype=pose.dtype, device=pose.device) * dt
    if cfg.action_mode == 'A':
        return torch.cat((rotate(pose[:, 2], _clip_norm(a[:, :2], 1.) * cfg.v_max), a[:, 2:3] * cfg.w_max), -1)
    if cfg.action_mode == 'C':
        s = (t / H)[None, :, None]
        p0 = pose[:, None]
        p1 = p0 + vel[:, None] * (H / 3)
        off = _local_offset(pose, a.view(-1, 2, 3), cfg.v_max * H, cfg.w_max * H)
        p2, p3 = p0 + off[:, :1], p0 + off[:, 1:]
        return (1 - s) ** 3 * p0 + 3 * (1 - s) ** 2 * s * p1 + 3 * (1 - s) * s ** 2 * p2 + s ** 3 * p3
    W = cfg.waypoints
    Tw = H / W
    steps = _local_offset(pose, a.view(-1, W, 3), cfg.v_max * Tw, cfg.w_max * Tw)
    nodes = torch.cat((pose[:, None], pose[:, None] + steps.cumsum(1)), 1)          # N, W+1, 3
    vn = torch.empty_like(nodes)
    vn[:, 0] = vel
    vn[:, 1:W] = (nodes[:, 2:] - nodes[:, :-2]) / (2 * Tw)
    vn[:, W] = (nodes[:, W] - nodes[:, W - 1]) / Tw
    per = K // W
    s = (torch.arange(1, per + 1, dtype=pose.dtype, device=pose.device) / per)[None, None, :, None]
    h00, h10 = 2 * s ** 3 - 3 * s ** 2 + 1, s ** 3 - 2 * s ** 2 + s
    h01, h11 = -2 * s ** 3 + 3 * s ** 2, s ** 3 - s ** 2
    P0, P1 = nodes[:, :-1, None], nodes[:, 1:, None]
    V0, V1 = vn[:, :-1, None] * Tw, vn[:, 1:, None] * Tw
    return (h00 * P0 + h10 * V0 + h01 * P1 + h11 * V1).flatten(1, 2)


def feasible(cfg, ref, pose, vel):
    """Apply the shared limits. Returns positions and velocities [N, K, 3] at t = dt..horizon."""
    dt, K = cfg.sample_dt, cfg.samples
    p, v = pose, vel
    ps, vs = [], []
    for k in range(K):
        v_des = ref if ref.dim() == 2 else (ref[:, k] - p) / dt
        vt = _clip_norm(v[:, :2] + _clip_norm(v_des[:, :2] - v[:, :2], cfg.a_max * dt), cfg.v_max)
        w = (v[:, 2:] + (v_des[:, 2:] - v[:, 2:]).clamp(-cfg.alpha_max * dt, cfg.alpha_max * dt)
             ).clamp(-cfg.w_max, cfg.w_max)
        v = torch.cat((vt, w), -1)
        p = p + v * dt
        ps.append(p)
        vs.append(v)
    return torch.stack(ps, 1), torch.stack(vs, 1)


def plan(cfg, action, pose, vel, filter_fn=None):
    """Generate one local trajectory. pose yaw is the (wrapped) state yaw; the trajectory continues from it.
    filter_fn: optional compiled version of `feasible` with the signature (ref, pose, vel)."""
    ref = reference(cfg, action, pose, vel)
    pos, v = filter_fn(ref, pose, vel) if filter_fn is not None else feasible(cfg, ref, pose, vel)
    if ref.dim() == 2:      # A: the reference is the command held over the horizon from the current pose
        t = torch.arange(1, cfg.samples + 1, dtype=pose.dtype, device=pose.device)[None, :, None] * cfg.sample_dt
        ref = pose[:, None] + ref[:, None] * t
    return dict(reference=ref, position=pos, velocity=v)


def deviation(cfg, out):
    """Mean distance between reference and generated trajectory, normalised by the reachable distance."""
    d = out['reference'] - out['position']
    return (d[..., :2].norm(dim=-1) / (cfg.v_max * cfg.horizon) + d[..., 2].abs() / (cfg.w_max * cfg.horizon)).mean(-1)


def interface(cfg, out, pose, vel, t0=0.0):
    """Trajectory in the format for a whole-body controller (world frame, SI units, planar yaw, unwrapped).
    Samples k = 0..K at time t0 + k*dt; velocity k is the constant velocity of interval (k-1, k], acceleration k
    the constant acceleration of the same interval (both repeat sample 1 at k = 0)."""
    K, dt = cfg.samples, cfg.sample_dt
    pos = torch.cat((pose[:, None], out['position']), 1)
    v = torch.cat((vel[:, None], out['velocity']), 1)
    acc = torch.diff(v, dim=1) / dt
    acc = torch.cat((acc[:, :1], acc), 1)
    time = t0 + torch.arange(K + 1, dtype=pose.dtype, device=pose.device) * dt
    return dict(time=time, position=pos[..., :2], orientation=pos[..., 2], linear_velocity=v[..., :2],
                angular_velocity=v[..., 2], linear_acceleration=acc[..., :2], angular_acceleration=acc[..., 2],
                frame='world', units='m, s, rad', orientation_kind='planar yaw (rad), unwrapped')
