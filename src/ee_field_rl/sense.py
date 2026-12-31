"""What the policy may know, apart from where it comes from. An own setting: V0, V1, V3, V4 observe as before (trajectory.observe, 52 numbers, true rectangle).

  cloud of the base LiDAR -> common frame -> board top and outline -> Known -> observe() -> policy
  Until the board is really estimated, `truth` fills Known from the simulation; the estimate later fills the same fields. No sensor sits on the gripper: rays around the gripper are read from the map.
  Not measured is not free: every piece of the outline says whether it was seen, and every number that rests on an unseen piece is 0 with its flag `known` 0. `Nothing in reach` is another case: known 1, nearness 0.

Known: outline (outline.Outline, common frame; unseen pieces only close it), top [N]; from the wrist camera or the task: obj [N, 2], d, h [N]; own motion p0, v0, a0 [N, 4]; region [N, 2], v_max [N]."""
import dataclasses
import math

import torch

from . import outline as O

REACH = 3.                                                                   # m: rays from the gripper
OWN = 20


@dataclasses.dataclass
class Known:
    outline: O.Outline
    top: torch.Tensor
    obj: torch.Tensor
    d: torch.Tensor
    h: torch.Tensor
    p0: torch.Tensor
    v0: torch.Tensor
    a0: torch.Tensor
    region: torch.Tensor
    v_max: torch.Tensor


def truth(s, outline=None):
    """From the simulation. outline None: the rectangle of the scene."""
    return Known(O.rectangle(s) if outline is None else outline, s['top'], s['obj'][:, :2], *(s[k] for k in ('d', 'h', 'p0', 'v0', 'a0', 'region', 'v_max')))


def measured(k, points, seen, top, count=None):
    """What an estimator hands over: corners [N, V, 2], which pieces were seen [N, V], height."""
    return dataclasses.replace(k, outline=O.Outline(points, count, seen), top=top)


def one_view(k, eye):
    """For tests: seen from `eye` [N, 2] outside of the board only the pieces that no other piece hides (edge of the board looked at from about its height)."""
    o = k.outline
    m = (o.a + o.b) / 2
    r = m - eye[:, None]
    t, _, _ = o.rays(eye, torch.atan2(r[..., 1], r[..., 0]), 1)
    seen = o.real & (t[..., 0] >= r.norm(dim=-1) - 1e-4)
    return dataclasses.replace(k, outline=O.Outline(o.a, o.count, seen))


def size(rays):
    return OWN + 5 * rays + 7


def observe(k, rays=32):
    """[N, size(rays)] in the frame object -> gripper. 20 numbers as before (own motion, exit, limits, sizes) | from the object: log and distance of the first edge (up to 2 m), known | from the gripper: nearness of the first edge (1 at 0 m, 0 from 3 m on), known | signed distance of the gripper, known | room of the object to the edge, outward normal there (2), single normal, known"""
    o, p, v, a, w = k.obj, k.p0, k.v0, k.a0, k.outline
    r_ = p[:, :2] - o
    b, r = torch.atan2(r_[:, 1], r_[:, 0]), r_.norm(dim=-1)
    turn, one = lambda q: O.turn(-b, q), lambda q: q[:, None]
    y, e = p[:, 3] - b, turn(k.region - o)
    own = (one(torch.log(r / 2)), one(r / 3), one(torch.cos(y)), one(torch.sin(y)), turn(v[:, :2]), v[:, 2:3] * 2, v[:, 3:4], turn(a[:, :2]) / 2, a[:, 2:3], a[:, 3:4] / 3, one(p[:, 2] - k.top) / .3, e / 2, one(torch.log(e.norm(dim=-1) / 1.5)), one(k.v_max / 2), one((k.top - .775) / .1), one((k.d - .04) / .01), one((k.h - .08) / .02))
    i = torch.arange(len(p), device=p.device)[:, None]
    ang = b[:, None] + 2 * math.pi * torch.arange(rays, device=b.device) / rays
    t, _, q = w.rays(o, ang, 1)
    on = (torch.isfinite(t[..., 0]) & w.seen[i, q[..., 0]]).float()
    t = torch.nan_to_num(t[..., 0], posinf=0.).clamp(0, 2.)
    t2, _, q2 = w.rays(p[:, :2], ang, 1)
    hit = torch.isfinite(t2[..., 0])
    on2 = (~hit | w.seen[i, q2[..., 0]]).float()
    near = torch.where(hit, 1 - t2[..., 0] / REACH, 0.).clamp(0, 1)
    g, c = w.nearest(p[:, None, :2]), w.nearest(o[:, None])
    kg, kc = (w.seen[i, x['piece']].float() for x in (g, c))
    return torch.cat((*own, torch.log(t + .05) * on, t * on, on, near * on2, on2, g['d'].clamp(-2, 2) * kg, kg, 10 * (-c['d'] - one(k.d) / 2).clamp(-.05, .3) * kc, turn(c['normal'][:, 0]) * kc, (c['one'].float() * kc), kc), 1).clamp(-6, 6)
