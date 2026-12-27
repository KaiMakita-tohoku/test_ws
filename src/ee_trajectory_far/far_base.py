"""Methods without learning (comparison only: never a teacher, an observation or a fallback of the policy) and the D0.5 policy of
ee_trajectory_isaac in the new task.

B0 straight to the object, straight to the exit | B1 stops first, then B0 | B2 round the table, stops at every waypoint |
B3 the same waypoints passed in motion. All go through the planner and the fallback of the environment (same limits)."""
import json
import math
from pathlib import Path

import torch

from far_config import HERE
import gripper as G
from map_provider import to_local
from trajectory import HOLDING, OPEN, rot2, wrap


def _clear(a, b, half):
    """Segment a-b [N, 2] (table frame) does not enter the open rectangle half [N, 2]."""
    d = b - a
    d = torch.where(d.abs() < 1e-9, 1e-9, d)
    t1, t2 = (-half - a) / d, (half - a) / d
    return torch.minimum(t1, t2).amax(-1).clamp_min(0) >= torch.maximum(t1, t2).amin(-1).clamp_max(1) - 1e-6


def route(m, a, b, check=.28, corner=.33):
    """Shortest way a -> b [N, 2] round the inflated table over 0, 1 or 2 of its corners. -> points [N, 3, 2] (padded with b), number."""
    la, lb = (to_local(x[:, None], m.centre, m.yaw)[:, 0] for x in (a, b))
    mg = torch.minimum(torch.minimum(m.sdf(a[:, None])[:, 0], m.sdf(b[:, None])[:, 0]) - .02, torch.full_like(a[:, 0], check)).clamp_min(0)
    h = m.half + mg[:, None]
    sg = torch.tensor([[1., 1.], [-1., 1.], [-1., -1.], [1., -1.]], device=a.device)
    C = [(m.half + corner) * s for s in sg]
    cand = [[]] + [[c] for c in C] + [[C[i], C[(i + e) % 4]] for i in range(4) for e in (1, 3)]
    cost, pts, num = [], [], []
    for c in cand:
        way = [la, *c, lb]
        cost.append(sum((y - x).norm(dim=-1) + 1e3 * ~_clear(x, y, h) for x, y in zip(way, way[1:])))
        pts.append(torch.stack((c + [lb] * 3)[:3], 1))
        num.append(len(c) + 1)
    i = torch.stack(cost, 1).argmin(1)
    p = torch.stack(pts, 1)[torch.arange(len(a), device=a.device), i]
    return rot2(m.yaw.repeat_interleave(3), p.flatten(0, 1)).view(-1, 3, 2) + m.centre[:, None], torch.tensor(num, device=a.device)[i]


class Script:
    M = 7

    def __init__(self, env, kind, speed=.8, vg=0., margin=(.28, .33), jerk=.35, t_min=.6, off=(0., 0.), leave=True, replan=True):
        self.e, self.kind, self.speed, self.vg, self.margin, self.jerk, self.t_min = env, kind, speed, vg, margin, jerk, t_min
        N, z = env.N, lambda *s: torch.zeros(env.N, *s, device=env.device)
        self.W, self.V, self.T, self.i, self.eta, self.left = z(self.M, 4), z(self.M, 4), z(self.M), z().long(), z(), z().bool()
        self.n = z().long()
        self.off, self.leave = off, leave                                   # diagnosis: aims this far beside / above the grasp point; stays after the grasp
        self.replan, self.dep = replan, z().bool()                          # B0, B1 with departure F1: the straight line is laid once the departure is over (stage 4 laid it at the start)

    def _set(self, m, way, moving):
        """way: list of (pose [N, 4], valid [N]); moving: list of speeds [N] at the points. Valid points are packed to the front."""
        e, c = self.e, self.e.cfg
        N, ar = e.N, torch.arange(e.N, device=e.device)
        W, V, n = torch.zeros_like(self.W), torch.zeros_like(self.V), torch.zeros_like(self.n)
        S = torch.zeros_like(self.T)
        for (p, ok), s in zip(way, moving):
            j = n.clamp_max(self.M - 1)
            W[ar, j], S[ar, j] = torch.where(ok[:, None], p, W[ar, j]), torch.where(ok, s, S[ar, j])
            n = n + ok.long()
        last = W[ar, n - 1]
        k = torch.arange(self.M, device=e.device)[None]
        W = torch.where((k < n[:, None])[..., None], W, last[:, None])
        yaw = e.ref[0][:, 3]
        for j in range(self.M):                                             # continuous yaw
            yaw = yaw + wrap(W[:, j, 3] - yaw)
            W[:, j, 3] = yaw
        prev, nxt = torch.cat((e.ref[0][:, None], W[:, :-1]), 1), torch.cat((W[:, 1:], W[:, -1:]), 1)
        d = nxt[..., :3] - prev[..., :3]
        d = torch.where((k == n[:, None] - 2)[..., None], (nxt - W)[..., :3], d)      # the last point before the end: straight on to it
        V[..., :3] = d / d.norm(dim=-1, keepdim=True).clamp_min(1e-6) * S[..., None]
        D, L = (W - prev)[..., :3].norm(dim=-1), e.planner.L
        s0 = torch.cat((e.ref[1][:, :3].norm(dim=-1)[:, None], S[:, :-1]), 1)
        vm, u = L[:, None, 0, 0], self.speed
        rest = 1.875 * D / (u * vm)
        T = torch.where((S > 0) | (s0 > 0), 1.875 * D / (u * vm) * (1 - .15 * ((S > 0).float() + (s0 > 0).float())), rest)
        T = torch.maximum(T, (5.8 * D / (u * L[:, None, 1, 0])).sqrt()).maximum(1.875 * (W - prev)[..., 3].abs() / (u * L[:, None, 0, 2])).maximum((W - prev)[..., 2].abs() * 1.875 / (u * L[:, None, 0, 1]))
        T = torch.maximum(T, (60 * D / (self.jerk * L[:, None, 2, 0])) ** (1 / 3)).clamp_min(self.t_min)
        for x, y in ((self.W, W), (self.V, V), (self.T, T)):
            x[m] = y[m]
        self.n[m], self.i[m], self.eta[m] = n[m], 0, T[m, 0]

    def __call__(self, e):
        c, s, N = e.cfg, e.scene, e.N
        p, on = e.ref[0], torch.ones(e.N, dtype=torch.bool, device=e.device)
        zero, vc = p[:, 0] * 0, (.5 * s['v_max']).clamp_max(.8)
        pose = lambda xy, z, yaw: torch.cat((xy, z[:, None], yaw[:, None]), -1)
        head = lambda a, b: torch.atan2(b[:, 1] - a[:, 1], b[:, 0] - a[:, 0])
        o, gz = e.grasp_p[:, :2], e.grasp_p[:, 2]
        round_ = self.kind in ('B2', 'B3')
        moving = self.kind == 'B3'
        side = lambda yaw: torch.stack((-torch.sin(yaw), torch.cos(yaw)), -1) * self.off[0]
        aim = lambda yaw: (pose(o + side(yaw), gz + self.off[1], yaw), on)
        fresh = ~e.hist_ok
        if bool(fresh.any()):
            self.left[fresh] = False
            if round_:
                pre = o + s['edge_n'] * (e.obj_depth + .30)[:, None]
                R, n = route(e.map, p[:, :2], pre, *self.margin)
                yf = head(pre, o)
                skip = (p[:, :2] - pre).norm(dim=-1) < .3
                way = [(pose(R[:, j], gz + .03, torch.where(n > j + 1, head(R[:, j], R[:, min(j + 1, 2)]), yf)), (n > j) & ~skip) for j in range(3)] + [(pose(o, gz, yf), on)]
                spd = [torch.where(n > j + 1, vc, zero + .35) if moving else zero for j in range(3)] + [zero + self.vg]
            else:
                yf = head(p, o)
                way, spd = [aim(yf)], [zero + self.vg]
                if self.kind == 'B1':
                    _, Tb, pb = e.planner.brake(*e.ref)
                    way, spd = [(pb, e.ref[1].abs().amax(-1) > 1e-3)] + way, [zero] + spd
            self._set(fresh, way, spd)
        now = e.departing if c.depart == 'front' else self.dep & False
        free = self.dep & ~now & ~fresh & (e.grip.state == OPEN) & self.replan
        self.dep = now.clone()
        if bool(free.any()) and not round_:
            if self.kind == 'B1':                                           # stops, then straight
                _, _, pb = e.planner.brake(*e.ref)
                yf = head(pb, o)
                self._set(free, [(torch.cat((pb[:, :3], yf[:, None]), -1), on), aim(yf)], [zero, zero + self.vg])
            else:                                                           # keeps its speed: the curve bends, the fingers point along its end
                yf = head(p, o)
                for _ in range(2):
                    self._set(free, [aim(yf)], [zero + self.vg])
                    T = self.T[:, 0:1]
                    yf = torch.where(free, torch.atan2(*(10 * (o - p[:, :2]) - 4 * T * e.ref[1][:, :2] - .5 * T ** 2 * e.ref[2][:, :2]).flip(-1).unbind(-1)), yf)
                self._set(free, [aim(yf)], [zero + self.vg])
        go = (e.grip.state == HOLDING) & ~self.left & self.leave
        if bool(go.any()):
            self.left |= go
            up, g, yaw = gz + .12, s['region'], p[:, 3]
            if round_:
                pre = o + s['edge_n'] * (e.obj_depth + .30)[:, None]
                R, n = route(e.map, pre, g, *self.margin)
                way = [(pose(pre, up, yaw), on)] + [(pose(R[:, j], up, yaw), n > j) for j in range(3)]
                prev = torch.where((n > 1)[:, None], R[torch.arange(N, device=e.device), (n - 2).clamp_min(0)], pre)
                spd = [vc * .7 if moving else zero] + [vc if moving else zero for _ in range(3)]
                if moving:                                                  # through the disc, rest 0.6 m behind it
                    way.append((pose(g + .6 * torch.nn.functional.normalize(g - prev, dim=-1), up, yaw), on))
                    spd.append(zero)
            else:
                way, spd = [(pose(g, up, yaw), on)], [zero]
            self._set(go, way, spd)
        ar, L = torch.arange(N, device=e.device), e.last_plan
        if L is not None:                                                   # time left of the plan that was really executed (it may have been the previous one)
            run = e.hist_ok & ~go & ~fresh & (self.i < self.n)
            left = torch.where(L['single'], self.eta, L['T1'] - c.dt)
            nxt = run & (left <= 1e-3)
            self.i = self.i + nxt.long()
            self.eta = torch.where(nxt, (self.T[ar, self.i.clamp_max(self.M - 1)] + left).clamp_min(.1), torch.where(run, left, self.eta))
        end = self.i >= self.n
        i, j = self.i.clamp_max(self.M - 1), (self.i + 1).clamp_max(self.M - 1)
        near = lambda w: torch.cat((w[:, :3], (p[:, 3] + wrap(w[:, 3] - p[:, 3]))[:, None]), -1)      # the yaw count of the environment may have been moved by a turn
        tg = dict(single=end, Tm=self.eta.clamp_min(.02), pm=near(self.W[ar, i]), vm=self.V[ar, i], Te=torch.where(end, zero + .5, self.T[ar, j].clamp_min(self.t_min)), pe=near(self.W[ar, j]))
        return e.plan(tg)


class Old:
    """The D0.5 policy of stage 3 (trained 0.3 - 0.65 m away, up to 0.5 m/s): its own observation and decoder on the state of the new task."""

    def __init__(self, env, path):
        from config import make as old_make
        from env import GraspEnv
        from train import load_policy
        self.path = Path(path)
        c = old_make(**{**json.load(open(self.path.parent / 'config.json')), 'num_envs': env.N, 'mode': 'geometric'})
        self.o = GraspEnv(c, env.device)
        self.act = load_policy(path, self.o, c)

    def __call__(self, e):
        o, s = self.o, e.scene
        for k in ('ref', 'v_prev', 'a_est', 'grasp_p', 'ir', 'grip', 'map', 'obj_depth', 'hist_ok'):
            setattr(o, k, getattr(e, k))
        o.back = e.back
        o.scene = {**o.scene, **{k: s[k] for k in ('centre', 'tyaw', 'half', 'top', 'thick', 'd', 'h', 'obj', 'region', 'edge_n')}, 'demand': torch.ones(e.N, device=e.device)}
        if e.last_plan is None or 'eta5' not in e.last_plan:
            o.eta, o.prev_yaw, o.hist, o.yaw_l = 0 * e.t, e.ref[0][:, 3], torch.zeros_like(e.hist), e.ref[0][:, 3]
        else:
            q = e.last_plan
            o.eta, o.prev_yaw, o.hist = torch.where(e.hist_ok & ~q['single'], (q['T1'] - .1).clamp_min(0), 0.), torch.where(e.hist_ok, q['pm'][:, 3], e.ref[0][:, 3]), e.hist
            o.yaw_l = torch.where(e.grip.state == OPEN, o.prev_yaw, o.yaw_l)
        from trajectory import decode
        pl = e.plan(decode(o.cfg, self.act(o), e.ref[0], e.grip.state, e.grasp_p, o.yaw_l))
        pl['eta5'] = pl['T1']
        return pl
