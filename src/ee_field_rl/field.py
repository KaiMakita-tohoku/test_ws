"""The field of grasps (ee_grasp_field/explore, 6,903 numbers, used as it is) asked about a planned curve: the curve is replaced by the straight pass that it resembles while the beam trips and the fingers close.

  moment    where the TCP passes the axis of the object along its direction of travel (within 0.3 s of the planned grasp)
  numbers   pitch, travel - yaw, speed, vertical speed, distance beside the axis (left of travel > 0), lowest point of the open gripper above the board; diameter, height (what the policy knows about them)
            hidden or fixed: 110 g, frictions as in the training, 0.40 m/s, 1.3 N m, one tick; edge and depth do not count
  trusted   inside of the searched ranges and nearly a straight pass from the beam to the end of the closing; elsewhere the field says nothing (no cost)"""
import math

import torch

from ee_grasp_field import HERE as GF
from ee_grasp_field.explore.model import read_json
from ee_grasp_field.explore.space import lowest

import gripper as G

from . import config as F

D = math.pi / 180
CLOSE = .09                                                                  # s: beam to both fingers at 0.40 m/s, slowest case (30 mm) and one tick
BEND = dict(heading=15., yaw=15., pitch=3., speed=.25)                       # largest change (deg, deg, deg, share) over that stretch
FIXED = dict(m=.11, mu_f=.8, mu_t=.8, edge=0., depth=.15, close=.4, delay=.01, torque=1.3)


class Field:
    def __init__(self, dev=F.DEV, file=GF / 'results/explore_main/function.json'):
        self.m = read_json(file, dev)
        self.sp = self.m.sp

    def local(self, p, v, tg, s):
        """p, v [N, T, 5] at .01, .02 .. s, tg [N] -> dict of [N] in the units of the search, trusted."""
        N, L, dev = len(p), p.shape[1], p.device
        t = K_T(L, dev)
        o, w = s['obj'][:, None, :2], v[..., :2].norm(dim=-1).clamp_min(1e-3)
        e = v[..., :2] / w[..., None]
        ahead = ((p[..., :2] - o) * e).sum(-1)
        i = torch.where((t - tg[:, None]).abs() <= .3, ahead.abs(), 9.).argmin(1)
        n = torch.arange(N, device=dev)
        P, V, E = p[n, i], v[n, i], e[n, i]
        head, sp = torch.atan2(E[:, 1], E[:, 0]), w[n, i]
        wrap = lambda a: torch.remainder(a + math.pi, 2 * math.pi) - math.pi
        al = wrap(head - P[:, 3])
        side = -(P[:, 0] - o[:, 0, 0]) * E[:, 1] + (P[:, 1] - o[:, 0, 1]) * E[:, 0]
        first = t[0, i] - (G.IR_X + s['d'] / 2) / (sp * torch.cos(al).clamp_min(.3))      # about where the beam trips
        on = (t >= first[:, None] - .01) & (t <= first[:, None] + CLOSE)
        most = lambda x: torch.where(on, x, 0.).amax(1)
        low = torch.where(on, p[..., 2] - lowest(p[..., 4]), 9.).amin(1) - s['top']
        bend = dict(heading=most(wrap(torch.atan2(e[..., 1], e[..., 0]) - head[:, None]).abs()) / D, yaw=most(wrap(p[..., 3] - P[:, 3:4]).abs()) / D, pitch=most((p[..., 4] - P[:, 4:5]).abs()) / D, speed=most((w / sp[:, None] - 1).abs()))
        q = dict(pitch=P[:, 4] / D, al=al / D, v=sp, vz=V[:, 2], clear=low, side=side, d=s['d'], h=s['h'])
        ok = torch.stack([bend[k] <= b for k, b in BEND.items()]).all(0)
        for k, x in q.items():
            a, b = self.sp.v[k]['range']
            ok = ok & (x >= a) & (x <= b)
        return q, ok, bend

    def inputs(self, q):
        X = torch.zeros(len(q['v']), len(self.sp.names), device=q['v'].device)
        for k, j in self.sp.i.items():
            X[:, j] = q[k] if k in q else FIXED[k]
        return X

    def __call__(self, plan, s):
        """-> probability [N], trusted [N], numbers."""
        q, ok, bend = self.local(plan['R'][0], plan['R'][1], plan['tg'], s)
        return self.m(self.inputs(q)), ok & plan['fine'], q, bend


def K_T(L, dev):
    return F.DT * torch.arange(1, L + 1, device=dev)[None]


def cost(p):
    return ((F.WANT - p) / F.WANT).clamp_min(0).square()
