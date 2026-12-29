"""The leaving section behind a grasp candidate, computed in one place: used by the plans that are executed (far_nineteen), by the choice among candidates (diagnosis) and by the check of the learning signal.
Until stage 18 each had its own copy; that of the signal check read another output for the height (a[:, 11] instead of a[:, 2]) and left out the stretching by the limits (found by the user, 2026-12-29)."""
import torch

import far_fifteen as X
from trajectory import poly, quintic, rot2

GAP, LONGEST = .05, 80                                                      # cost every 0.05 s, at most 4 s


def level(speed, heading):
    z = torch.zeros_like(speed)
    return torch.stack((speed * torch.cos(heading), speed * torch.sin(heading), z, z), -1)


def height(cfg, x):
    """Output [-1, 1] -> height gained in the section."""
    return cfg.c_lift * (x.clamp(-1, 1) + 1) / 2


def section(planner, p1, v1, heading, speed, up, T):
    """From the candidate (pose p1, velocity v1) to the velocity (speed, heading) in the time T, stretched until the limits are kept. All [N, ..] or [N k, ..] with the k variants of a lane one behind the other."""
    zero, z = torch.zeros_like(p1), torch.zeros_like(speed)
    v2 = level(speed, heading)
    p2 = p1 + (v1 + v2) / 2 * T[:, None] + torch.stack((z, z, up, z), -1)
    T2, raw, used = planner.stretch((p1, v1, zero), (p2, v2, zero), T)
    return dict(p1=p1, v1=v1, p2=p2, v2=v2, T2=T2, raw=raw, used=used, c2=quintic(p1, v1, zero, p2, v2, zero, T2))


def poses(sec, extra, u):
    """Poses at the times u [K] behind the candidate, straight on with v2 after the section; which of them are planned (section + extra seconds)."""
    M, T2 = len(sec['T2']), sec['T2'][:, None]
    P = poly(sec['c2'], torch.minimum(u[None].expand(M, len(u)), T2))[0] + (u[None] - T2).clamp_min(0)[..., None] * sec['v2'][:, None]
    return P, u[None] <= T2 + extra[:, None] + 1e-4


def cost(env, sec, extra):
    """Points of F1 (weight x seconds of lack) along section + extra: [M], M a multiple of the lanes."""
    if env.f1 is None:
        env.ask(env.ref[0])
    n = min(LONGEST, int(torch.ceil((sec['T2'] + extra).max() / GAP)))
    P, on = poses(sec, extra, GAP * torch.arange(1, n + 1, device=extra.device))
    M, s = len(extra), env.scene
    r = lambda x: x.repeat_interleave(M // env.N * n, 0)
    q = P.reshape(-1, 4)
    f = env.f1(rot2(-r(s['tyaw']), q[:, :2] - r(s['centre'])), q[:, 3] - r(s['tyaw']), q[:, 2], r(2 * s['half']), r(s['top']))
    return X.WEIGHT * GAP * (((X.TAU - f) / X.TAU).clamp_min(0).square().view(M, n) * on).sum(1)


def until_free(env, sec, most, step=.25, far=.35):
    """Seconds straight on behind the section until the TCP is `far` outside of the outline of the table (map), at most `most`."""
    e = step * torch.arange(round(most / step) + 1, device=sec['T2'].device)
    P = sec['p2'][:, None, :2] + e[None, :, None] * sec['v2'][:, None, :2]
    M, k = len(P), len(P) // env.N
    s = {q: v.repeat_interleave(k, 0) for q, v in env.scene.items() if q in ('centre', 'tyaw', 'half')}
    d = rot2(-s['tyaw'].repeat_interleave(len(e)), (P - s['centre'][:, None]).reshape(-1, 2)).view(M, len(e), 2).abs() - s['half'][:, None]
    ok = d.clamp_min(0).norm(dim=-1) >= far
    return torch.where(ok.any(1), e[ok.float().argmax(1)], torch.full_like(e[:1], most).expand(M))
