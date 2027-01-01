"""How much longer than necessary is a motion? For any outline (outline.py), from the start conditions alone: nothing of the motion that is judged goes into the yardstick. Design and stored motions only, no policy was trained with it.

  around(a, b)   shortest way a -> b that never lies deeper over the board than the object does + SPARE (that much is needed to fetch it). Corners of the board are the only places where it bends; flying over the board is not forbidden, it is only not taken as a reference
  turning        the same way for something that cannot turn on the spot: circle of radius R at the object, then straight on. R = .3 m is 0.95 m/s at the 3 m/s2 of the limits; provisional
  yardstick      start -> object -> exit with the direction of travel at the object that makes the whole way shortest (36 tried; those that lead deep over the board right before or behind the object are left out). So going round the board and a smooth turn cost nothing
  excess         [m] way really made - yardstick. What a grasp in an unfavourable direction costs is in it"""
import math

import torch

from ee_geometry_rl import config as K

from . import outline as O

SPARE, R, HEADS = K.SPARE, .3, 36
FAR = 1e9
unit = lambda a: torch.stack((torch.cos(a), torch.sin(a)), -1)


def inner_corners(o, deep):
    """Corners of the outline moved inwards by deep [N] [m]. -> [N, V, 2], usable [N, V] (bends outwards and really lies that deep)"""
    n1 = torch.cat((o.n[:, -1:], o.n[:, :-1]), 1)
    k = torch.arange(o.a.shape[1], device=o.a.device)[None]
    last = o.n.gather(1, (o.count[:, None] - 1)[..., None].expand(-1, 1, 2))
    n1 = torch.where((k == 0)[..., None], last, n1)
    out = O.cross(n1, o.n) > 1e-6
    p = o.a - deep[:, None, None] * (n1 + o.n) / (1 + (n1 * o.n).sum(-1, keepdim=True)).clamp_min(1e-3)
    return p, out & o.real & ((o.sdf(p) + deep[:, None]).abs() < 1e-3)


def free(o, a, b, deep, n=48):
    """The straight line a b [N, M, 2] stays above the allowed depth."""
    u = torch.linspace(0, 1, n, device=a.device)[None, None, :, None]
    q = a[:, :, None] + u * (b - a)[:, :, None]
    return (o.sdf(q.flatten(1, 2)).view(*a.shape[:2], n) >= -deep[:, None, None] - 2e-3).all(-1)


def around(o, a, b, deep):
    """a, b [N, 2] -> length [N], first bend after a, last bend before b [N, 2] (b and a where the line is free)."""
    c, ok = inner_corners(o, deep)
    Q = torch.cat((a[:, None], b[:, None], c), 1)
    N, M = Q.shape[:2]
    i, j = torch.triu_indices(M, M, 1, device=a.device)
    use = torch.cat((torch.ones_like(ok[:, :2]), ok), 1)
    d = (Q[:, i] - Q[:, j]).norm(dim=-1)
    d = torch.where(use[:, i] & use[:, j] & free(o, Q[:, i], Q[:, j], deep), d, FAR)
    D = torch.full((N, M, M), FAR, device=a.device)
    D[:, i, j] = D[:, j, i] = d
    w, last, nxt = D[:, 0].clone(), torch.zeros(N, M, dtype=torch.long, device=a.device), torch.arange(M, device=a.device)[None].expand(N, -1).clone()
    for _ in range(M - 2):                                                   # Bellman: one more bend each time
        x = w[:, :, None] + D
        y, k = x.min(1)
        better = y < w - 1e-9
        nxt = torch.where(better, nxt.gather(1, k), nxt)
        last = torch.where(better, k, last)
        w = torch.where(better, y, w)
        if not bool(better.any()):
            break
    at = lambda k: Q.gather(1, k[:, None, None].expand(-1, 1, 2))[:, 0]
    straight = (b - a).norm(dim=-1)
    lost = w[:, 1] >= FAR / 2                                                # a start inside of the forbidden part: straight line
    return torch.where(lost, straight, w[:, 1]), torch.where(lost[:, None], b, at(nxt[:, 1])), torch.where(lost[:, None], a, at(last[:, 1]))


def curve_to(p, head, q, r=R):
    """Shortest way from p with the direction of travel head to the point q: circle, then straight."""
    d = q - p
    c, s = torch.cos(head), torch.sin(head)
    x, y = c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]
    best = torch.full_like(x, FAR)
    for z in (y, -y):                                                        # left, right (mirrored)
        h = torch.sqrt(x * x + (z - r) ** 2)
        a = torch.remainder(torch.atan2(z - r, x) - torch.acos((r / h.clamp_min(1e-9)).clamp(-1, 1)) + math.pi / 2, 2 * math.pi)
        a = torch.where(a > 2 * math.pi - 1e-4, 0., a)
        best = torch.where(h >= r, torch.minimum(best, r * a + torch.sqrt((h * h - r * r).clamp_min(0))), best)
    return best


def yardstick(s, outline=None, r=R):
    """-> dict [N]: total, into, out (ways of the best direction), direct (straight lines), around (without the turning), head"""
    o = O.rectangle(s) if outline is None else outline
    a, b, e = s['p0'][:, :2], s['obj'][:, :2], s['region']
    deep = (-o.sdf(b[:, None])[:, 0]).clamp_min(0) + SPARE
    w1, _, l1 = around(o, a, b, deep)
    w2, f2, _ = around(o, b, e, deep)
    h = 2 * math.pi * torch.arange(HEADS, device=a.device) / HEADS
    B, H = b[:, None].expand(-1, HEADS, 2), h[None].expand(len(a), -1)
    i = w1[:, None] + curve_to(B, H + math.pi, l1[:, None].expand_as(B), r) - (l1 - b).norm(dim=-1)[:, None]      # the approach read backwards
    u = w2[:, None] + curve_to(B, H, f2[:, None].expand_as(B), r) - (f2 - b).norm(dim=-1)[:, None]
    t = torch.tensor([-.3, -.2, -.1, .1, .2, .3], device=a.device)
    q = (B[:, :, None] + t[None, None, :, None] * unit(H)[:, :, None]).flatten(1, 2)
    fine = (o.sdf(q).view(len(a), HEADS, -1) >= -deep[:, None, None] - 2e-3).all(-1)
    x = i + u + torch.where(fine | ~fine.any(1, keepdim=True), 0., FAR)
    m, k = x.min(1)
    g = lambda y: y.gather(1, k[:, None])[:, 0]
    return dict(total=m, into=g(i), out=g(u), around=w1 + w2, around_in=w1, around_out=w2, direct=(a - b).norm(dim=-1) + (e - b).norm(dim=-1), head=h[k])


def measure(plan, s, outline=None, near=.15, y=None):
    """Plan (R, ticks, tg) against the yardstick. The way ends where the plan comes `near` the exit after the grasp. -> dict [N]"""
    y = yardstick(s, outline) if y is None else y
    p, v, a = (q[..., :2] for q in plan['R'][:3])
    t = torch.arange(1, p.shape[1] + 1, device=p.device)[None] * K.DT
    on, behind = t <= plan['ticks'][:, None] * K.DT, t > plan['tg'][:, None]
    there = ((p - s['region'][:, None]).norm(dim=-1) <= near) & behind & on
    end = torch.where(there.any(1), there.float().argmax(1), plan['ticks'] - 1)[:, None]
    on = on & (torch.arange(p.shape[1], device=p.device)[None] <= end)
    sp = v.norm(dim=-1)
    spin = (O.cross(v, a) / sp.clamp_min(.05).square()).abs()                # rate of the direction of travel [rad/s]
    I = lambda x, m: (x * (m & on)).sum(1) * K.DT
    reach = (p[torch.arange(len(p), device=p.device), end[:, 0]] - s['region']).norm(dim=-1)
    o = dict(into=I(sp, ~behind), out=I(sp, behind) + reach, seconds=I(torch.ones_like(sp), on), seconds_out=I(torch.ones_like(sp), behind), turned=I(spin, on), turned_out=I(spin, behind), reached=there.any(1))
    o['way'] = o['into'] + o['out']
    return o | dict(excess=o['way'] - y['total'], excess_in=o['into'] - y['into'], excess_out=o['out'] - y['out'], yardstick=y['total'])


def cost(x, half=1.):
    """0 .. 1 of the excess [m], saturating like the other costs."""
    x = x.clamp_min(0)
    return x / (x + half)
