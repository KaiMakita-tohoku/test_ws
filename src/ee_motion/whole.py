"""Whole-body motion behind a path of the TCP with pitch: ee_reachability/path.py (kinematic, geometric; continuous in time; not found is not 'impossible') with limits of pitch and roll of the gripper that may change with time.

  goal [N, K, 7]: x, y, z, yaw | smallest and largest pitch, largest |roll| (rad). A planned pitch is the narrow case lo = hi = pitch(t).
The old condition (cone of 5 deg around the vertical, pitch AND roll) is the old class itself."""
import math

import torch

from pose import HERE, angles, from_g  # noqa: F401  (sets the module path)
import library  # noqa: E402
import path as P_  # noqa: E402
import tables  # noqa: E402
from model import tilt  # noqa: E402

DEV, D = 'cuda:0', math.pi / 180


def pitched(r, n, cond, z, lo, hi, seed, steps=14, roll=0.):
    """library.poses with a pitch drawn evenly in lo .. hi and a roll in -roll .. roll (rad)."""
    g = library.generator(seed, r.device)
    s = library.slides(cond, n, g, r.device, r.dtype)
    q = r.lo + torch.rand(n, 5, generator=g, device=r.device, dtype=r.dtype) * (r.hi - r.lo)
    W = r.stand(torch.zeros(n, 3, device=r.device, dtype=r.dtype), s)
    th = lo + (hi - lo) * torch.rand(n, generator=g, device=r.device, dtype=r.dtype)
    ph = roll * (2 * torch.rand(n, generator=g, device=r.device, dtype=r.dtype) - 1)
    I = 1e-4 * torch.eye(5, device=r.device, dtype=r.dtype)
    zd = torch.full((n,), z, device=r.device, dtype=r.dtype)
    for _ in range(steps):
        T, J = r.arm(q, True)
        R = W[:, :3, :3]
        x, f = (R @ T[:, :3, 2:3])[..., 0], (R @ T[:, :3, :1])[..., 0]
        yaw = torch.atan2(f[:, 1], f[:, 0])
        c, s_, a_, b_ = torch.cos(yaw), torch.sin(yaw), torch.sin(th) * torch.cos(ph), torch.sin(ph)
        want = -torch.stack((a_ * c + b_ * s_, a_ * s_ - b_ * c, torch.cos(th) * torch.cos(ph)), -1)      # z axis of G for this pitch and roll
        e = torch.linalg.cross(x, want)
        back = (x * want).sum(-1) < 0
        e = torch.where(back[:, None], torch.nn.functional.normalize(e + 1e-6, dim=-1), e)
        A = torch.cat((R @ J[:, 3:], (R @ J[:, :3])[:, 2:3] / .3), 1)
        w = want[:, :, None] @ (want[:, None] @ A[:, :3])
        A = torch.cat((A[:, :3] - w, A[:, 3:]), 1)
        b = torch.cat((e, ((zd - (W @ T)[:, 2, 3]) / .3)[:, None]), 1)
        d = torch.linalg.solve(A.transpose(1, 2) @ A + I, (A.transpose(1, 2) @ b[..., None])[..., 0])
        q = q + d * (.6 / d.norm(dim=-1).clamp_min(.6))[:, None]
        q[:, [0, 3, 4]] = torch.atan2(torch.sin(q[:, [0, 3, 4]]), torch.cos(q[:, [0, 3, 4]]))
        q = q.clamp(r.lo, r.hi)
    T = W @ r.arm(q)
    _, p, ro = angles(from_g(T[:, :3, :3]))
    ok = (p >= lo - .02) & (p <= hi + .02) & (ro.abs() < roll + .02) & r.valid(q) & ((T[:, 2, 3] - z).abs() < 1e-3)
    return q[ok], s[ok], W[ok], T[ok]


class Reach5(tables.Reach):
    """Beginnings of the search: the level grasps of the old search and, for lo < hi beyond them, as many with pitch."""

    def __init__(self, lo=0., hi=0., more=False, **k):
        super().__init__(**k)
        self.lo5, self.hi5, self.more = lo, hi, more

    def library(self, cond, z, n=4000):
        k = cond, round(z, 4), n, 'both'
        if k not in self.lib:
            a = super().library(cond, z, 2 * n if self.more else n)
            if self.hi5 - self.lo5 > .02 and not self.more:
                q, s, W, T = pitched(self.r, 3 * n + 3000, cond, z, self.lo5, self.hi5, seed=int(1000 * z) + 7)
                o = self.own(q, s, W)
                i = (o > self.S.margin).nonzero()[:n, 0]
                a = tuple(torch.cat((x, y[i])) for x, y in zip(a, (q, s, W, T, o)))
            self.lib[k] = a
        return self.lib[k]


class Path5(P_.Path):
    """limits of pitch and roll from the goal; the cone of the old search is switched off."""

    def __init__(self, reach, slack=1.):
        super().__init__(reach)
        self.tol, self.slack = 9., slack * D

    def knot(self, x, goal, box, act, w):
        r = super().knot(x, goal[:, :4], box, act, w)
        b, s, q = self.split(x)
        R = from_g(self.r.stand(b, s)[:, :3, :3] @ self.r.arm(q)[:, :3, :3])
        _, p, ro = angles(R)
        over = torch.stack(((p - goal[:, 5]).clamp_min(0) - (goal[:, 4] - p).clamp_min(0), (ro.abs() - goal[:, 6]).clamp_min(0) * ro.sign()), 1)
        return torch.cat((r, over / .01 * w[0]), 1)

    def check(self, x, live, fine, box, dt, sub=5):
        out, y, e = super().check(x, live, fine[..., :4], box, dt, sub)
        N, F = y.shape[:2]
        b, s, q = self.split(y.reshape(-1, y.shape[-1]))
        A = []
        for k in range(0, len(b), 60_000):
            i = slice(k, k + 60_000)
            A.append(torch.stack(angles(from_g(self.r.stand(b[i], s[i].clamp(0, .252))[:, :3, :3] @ self.r.arm(q[i])[:, :3, :3])), 1))
        A = torch.cat(A).view(N, F, 3)
        on = torch.arange(F, device=DEV)[None] <= (live.sum(1) - 1)[:, None] * sub
        off = torch.stack((torch.maximum(A[..., 1] - fine[..., 5], fine[..., 4] - A[..., 1]), A[..., 2].abs() - fine[..., 6]), -1)
        bad = (torch.where(on[..., None], off, -9.).amax(1))
        out['pitch_off'], out['roll_off'] = bad[:, 0], bad[:, 1]
        out['kinds'][:, 2] = (bad <= self.slack).all(1)
        out['ok'] = out['kinds'].all(1)
        out['pitch'], out['roll'] = A[..., 1], A[..., 2]
        return out, y, e


class Goal(P_.Motions):
    """Recorded motions (ee_reachability/cache/motion_<name>.pt) with limits of pitch and roll. window: (seconds before the beam, seconds after the hold) in which `grasp` (lo, hi) holds instead."""

    def __init__(self, name, lanes, lo, hi, roll, grasp=None, window=(.3, .3)):
        super().__init__(name, lanes)
        self.beam = self.beam.to(DEV)
        lim = lambda x: torch.tensor((lo, hi, roll), device=DEV).expand(*x.shape[:2], 3).clone()
        for q, step in (('goal', 10), ('fine', 2)):
            x = getattr(self, q)
            l = lim(x)
            if grasp is not None:
                t = torch.arange(x.shape[1], device=DEV)[None] * step
                m = (t >= (self.beam - 100 * window[0])[:, None]) & (t <= (self.held.to(DEV) + 100 * window[1])[:, None])
                l[..., 0], l[..., 1] = torch.where(m, max(lo, grasp[0]), l[..., 0]), torch.where(m, min(hi, grasp[1]), l[..., 1])
            setattr(self, q, torch.cat((x, l), -1))


class Given(P_.Motions):
    """Paths that were not recorded: tensors at 0.01 s. pref [N, T, 5] (with pitch), ticks, held, beam [N] (tick), table: dict(centre, tyaw, half, top, thick). tol: allowed pitch beside the planned one and largest |roll|."""

    def __init__(self, name, pref, ticks, held, beam, scene, tol=(3 * D, 1 * D), stats=None, sub=5):
        N, self.name, self.lanes, self.stats, self.scene = len(pref), name, torch.arange(len(pref)), stats or {}, {k: v.to(DEV) for k, v in scene.items()}
        pref, n = pref.to(DEV), ticks.to(DEV)
        L = int(n.max())
        K = (L - 1) // 10 + 1
        F = (K - 1) * sub + 1
        last, g = (n - 1) // 10, torch.arange(N, device=DEV)[:, None]
        hold = lambda t, step: torch.minimum(t[None], last[:, None] * step)
        ext = lambda x: torch.cat((x[..., :4], x[..., 4:5] - tol[0], x[..., 4:5] + tol[0], torch.full_like(x[..., :1], tol[1])), -1)
        self.goal, self.fine = ext(pref[g, hold(torch.arange(K, device=DEV), 1) * 10]), ext(pref[g, hold(torch.arange(F, device=DEV), sub) * (10 // sub)])
        self.live = torch.arange(K, device=DEV)[None] <= last[:, None]
        self.held, self.beam = held, beam
        self.kh = torch.minimum(held.to(DEV) // 10, last)
        s = self.scene
        self.tab = dict(centre=s['centre'], tyaw=s['tyaw'], size=2 * s['half'], top=s['top'], thick=s['thick'])


def measures(r, M, A):
    """Per motion, from the best attempt (A: result of path.solve): what a controller would have to do, by section (approach until 0.3 s before the beam, grasp until 0.3 s after the hold, leaving)."""
    y, N, F = A['fine'], *A['fine'].shape[:2]
    on = torch.arange(F, device=DEV)[None] <= (M.live.sum(1) - 1)[:, None] * 5
    t, b0, h0 = torch.arange(F, device=DEV)[None] * 2, M.beam.to(DEV)[:, None], M.held.to(DEV)[:, None]
    sec = dict(approach=t < b0 - 30, grasp=(t >= b0 - 30) & (t <= h0 + 30), leave=t > h0 + 30)
    d = A['dist']
    names = list(P_.PARTS)
    o = dict(ok=A['ok'], clearance=torch.where(on[..., None], d, 9.).amin((1, 2)), joint_margin=A['limit'], base_speed=A['base_speed'])
    for k, m in sec.items():
        x = torch.where((on & m)[..., None], d, 9.)
        o[f'contact_{k}'] = (x < 0).any(-1).any(-1)
        o[f'clearance_{k}'] = x.amin((1, 2))
    low = torch.where(on[..., None], d, 9.).amin(1)
    for i, n in enumerate(names):
        o[f'contact_{n}'] = low[:, i] < 0
    h = (y[:, 1:, 2] + y[:, :-1, 2]) / 2
    v = (torch.cos(h) * (y[:, 1:, 0] - y[:, :-1, 0]) + torch.sin(h) * (y[:, 1:, 1] - y[:, :-1, 1])) / .02
    w = on[:, 1:] & sec['grasp'][:, 1:]
    o['base_slowest_in_grasp'] = torch.where((torch.where(w, v, 9.).amin(1) > 0) | (torch.where(w, v, -9.).amax(1) < 0), torch.where(w, v.abs(), 9.).amin(1), 0.)
    for i, n in enumerate(('base_v', 'base_w', 'slide', 'joint')):
        o[f'speed_{n}'], o[f'acceleration_{n}'] = A['speed'][:, i], A['acceleration'][:, i]
    s = y[..., 3:5].clamp(0, .252).reshape(-1, 2)
    z, p, ro = (torch.cat(x) for x in zip(*[r.attitude(s[k:k + 200_000]) for k in range(0, len(s), 200_000)]))
    for n, x in (('body_pitch_deg', p), ('body_roll_deg', ro)):
        o[n] = torch.where(on, x.view(N, F).abs(), 0.).amax(1) / D
    # singularity: smallest singular value of the arm's Jacobian for place (per 0.3 m), pitch and yaw rate, every 0.1 s
    q = y[:, ::5, 5:].reshape(-1, 5)
    J = torch.cat([r.arm(q[k:k + 200_000], True)[1] for k in range(0, len(q), 200_000)])
    J = torch.cat((J[:, :3] / .3, J[:, 3:]), 1)
    sv = torch.linalg.svdvals(J.cpu()).to(DEV)[:, -1].view(N, -1)
    o['singular_smallest'] = torch.where(on[:, ::5], sv, 9.).amin(1)
    if 'pitch' in A:
        for k, m in dict(sec, all=on).items():
            x = torch.where(on & m, A['pitch'], torch.nan)
            o[f'pitch_largest_{k}_deg'] = torch.nan_to_num(x.abs(), 0.).amax(1) / D
        i = (h0[:, 0] // 2).clamp_max(F - 1)
        o['pitch_at_hold_deg'] = A['pitch'][torch.arange(N, device=DEV), i] / D
    return {k: v.float().cpu() for k, v in o.items()}
