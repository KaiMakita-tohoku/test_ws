"""Inverse kinematics of the arm, batched, with joint limits and several beginnings.

Five joints cannot meet x, y, z, yaw AND a level gripper (six conditions) in general. The task is therefore position + yaw exactly and the tilt of the gripper (angle between its z axis and the vertical) at most tilt_max:
    r = (p - p_d) / l,  yaw error,  max(0, tilt - tilt_max)
Levenberg-Marquardt with projection on the limits. A target without a solution here is 'not found', never 'impossible'; proofs are in arm.py (closed form for the level gripper, radius bound)."""
import math

import torch

from model import level, log3, tilt  # noqa: F401


def seeds(robot, n, seed=0):
    g = torch.Generator(device=robot.device).manual_seed(seed)
    u = torch.rand(n, 5, generator=g, device=robot.device, dtype=robot.dtype)
    return robot.lo + u * (robot.hi - robot.lo)


def residual(R, p, pd, yaw, tilt_max, W=None, scale=.3, use_yaw=True):
    """[N, 6] and its derivative by a twist (linear, angular; frame of R and p). W: rotation of the frame of p into the world where 'vertical' and yaw are meant."""
    z = R[:, :, 2]
    up = torch.tensor([0., 0., 1.], device=p.device, dtype=p.dtype) if W is None else W[:, 2]      # vertical in this frame
    up = up.expand_as(z)
    s = torch.linalg.cross(z, -up)                                          # rotation vector that turns z down, sin(tilt) long
    sn, cs = s.norm(dim=-1), -(z * up).sum(-1)
    t = torch.atan2(sn, cs)
    over = (t - tilt_max).clamp_min(0)
    ax = s / sn.clamp_min(1e-9)[:, None]
    x = R[:, :, 0] if W is None else (W @ R[:, :, :1])[..., 0]
    e = torch.atan2(torch.sin(yaw - torch.atan2(x[:, 1], x[:, 0])), torch.cos(yaw - torch.atan2(x[:, 1], x[:, 0])))
    r = torch.cat(((pd - p) / scale, (e if use_yaw else 0 * e)[:, None], over[:, None] * ax), -1)
    J = torch.zeros(len(p), 7, 6, device=p.device, dtype=p.dtype)
    J[:, 0, 0] = J[:, 1, 1] = J[:, 2, 2] = 1 / scale
    if use_yaw:                                                             # d yaw = (x x dx)_z / |x_xy|^2, dx = w x x
        h = (x[:, 0] ** 2 + x[:, 1] ** 2).clamp_min(1e-6)
        w = torch.stack((-x[:, 0] * x[:, 2] / h, -x[:, 1] * x[:, 2] / h, torch.ones_like(h)), -1)
        J[:, 3, 3:] = w if W is None else (W.transpose(1, 2) @ w[..., None])[..., 0]
    J[:, 4:, 3:] = 0
    J[:, 4:7, 3:] = torch.eye(3, device=p.device, dtype=p.dtype)[None] * (over > 0)[:, None, None]
    return r, J, t, e


def solve(robot, pd, yaw, tilt_max=0., W=None, starts=32, iters=60, q0=None, use_yaw=True, tol=(1e-3, .01, .005), chunk=400_000, seed=0):
    """Targets in the frame of base_link (yaw and vertical: of the world if W = rotation of base_link is given). -> dict: q [N, S, 5], ok [N, S] all inside the tolerances (m, rad, rad of tilt above tilt_max) and the limits,
    position error, yaw error, tilt."""
    N, tm = len(pd), torch.as_tensor(tilt_max, device=pd.device, dtype=pd.dtype).expand(len(pd))
    Q0 = (seeds(robot, starts, seed)[None].expand(N, -1, -1) if q0 is None else q0)
    S = Q0.shape[1]
    big = [x.repeat_interleave(S, 0) for x in (pd, yaw, tm)] + [None if W is None else W.repeat_interleave(S, 0)]
    out = []
    for k in range(0, N * S, chunk):
        i = slice(k, k + chunk)
        out.append(_lm(robot, Q0.reshape(-1, 5)[i].clone(), *(None if x is None else x[i] for x in big), iters, use_yaw))
    q, pe, ye, t = (torch.cat(x).view(N, S, *x[0].shape[1:]) for x in zip(*out))
    ok = (pe <= tol[0]) & (ye.abs() <= tol[1]) & (t <= tm[:, None] + tol[2]) & robot.valid(q.view(-1, 5)).view(N, S)
    return dict(q=q, ok=ok, position=pe, yaw=ye, tilt=t)


def _lm(robot, q, pd, yaw, tm, W, iters, use_yaw):
    lam = torch.full((len(q),), 1e-2, device=q.device, dtype=q.dtype)
    I = torch.eye(5, device=q.device, dtype=q.dtype)

    def f(q, jac=False):
        T, J = robot.arm(q, True)
        r, D, t, e = residual(T[:, :3, :3], T[:, :3, 3], pd, yaw, tm, W, use_yaw=use_yaw)
        m = torch.stack((q[:, 2] + q[:, 3], q[:, 2] - q[:, 3]), -1)         # elbow motors
        ov = (m - robot.motor[1]).clamp_min(0) - (robot.motor[0] - m).clamp_min(0)
        r = torch.cat((r, -ov), -1)
        if not jac:
            return r.square().sum(-1)
        M = torch.zeros(len(q), 2, 5, device=q.device, dtype=q.dtype)
        on = (ov != 0).to(q.dtype)
        M[:, 0, 2], M[:, 0, 3], M[:, 1, 2], M[:, 1, 3] = on[:, 0], on[:, 0], on[:, 1], -on[:, 1]
        return r, torch.cat((D @ J, M), 1), r.square().sum(-1)
    for _ in range(iters):
        r, J, c = f(q, True)
        A = J.transpose(1, 2) @ J
        g = (J.transpose(1, 2) @ r[..., None])[..., 0]
        d = torch.linalg.solve(A + lam[:, None, None] * (I + torch.diag_embed(A.diagonal(dim1=1, dim2=2))), g)
        d = d * (.5 / d.norm(dim=-1).clamp_min(.5))[:, None]
        n = (q + d).clamp(robot.lo, robot.hi)
        better = f(n) < c
        q, lam = torch.where(better[:, None], n, q), torch.where(better, lam * .3, lam * 4).clamp(1e-9, 1e4)
    T = robot.arm(q)
    _, _, t, e = residual(T[:, :3, :3], T[:, :3, 3], pd, yaw, tm, W)
    return q, (T[:, :3, 3] - pd).norm(dim=-1), e if use_yaw else 0 * e, t


def distinct(q, ok, apart=.1):
    """Number of different solutions [N] (largest joint difference > apart, angles modulo 2 pi)."""
    N, S = ok.shape
    d = (q[:, :, None] - q[:, None])
    d = torch.atan2(torch.sin(d), torch.cos(d)).abs().amax(-1)
    first = ok & ~((d < apart) & ok[:, None] & ok[:, :, None] & torch.ones(S, S, device=q.device, dtype=torch.bool).tril(-1)).any(-1)
    return first.sum(1)
