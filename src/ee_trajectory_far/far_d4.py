"""D4: one policy, two time scales. A global head decides now and then about the way (no via state, one or two), the heads of D3-G plan at 10 Hz as before.

Global action g = (kind, turn, 11 numbers). kind: 0 keep the via states, 1 none, 2 one, 3 two; turn: side on which the way goes round the object. Per via state: distance and
angle around the object (0: on the line from the object to the gripper at the time of the decision; with two, the second angle counts on from the first), passing
speed, deviation of the passing direction from the smooth one; the pace; and on the way in how the object is taken: direction of the grasp (counted from the line last via
state - object) and the turn of the leaving direction against it. The latter two replace yaw and exit direction of the D3-G candidate as long as this way is followed (a first
version without them came in shallow, then grasped across the table as before: README, stage 6). Nothing in it knows the table: no corner, no edge, no side is given. The state is kept in the
world. Height and yaw at the passage come from the 10 Hz head.

While a via state is held, the horizontal motion IS the quintic from the reference state through it (the via state cannot be ignored); the 10 Hz head may shift it a little.
The same curve is found again at every replanning, so holding a via state costs no jerk. Candidates of D3-G take effect again after the last via state.

Decisions: at the start; every g_check seconds without via states; with via states only after g_hold seconds (then 'keep' is one of the choices); when they turn out to be out
of reach; and anew when the object is held: via states for the way out (same numbers, angles counted from the line object - exit, the exit is the next goal after the
last one). Not once the plan runs through a grasp candidate, not while the fingers close. Learning: far below, Learner."""
import json
import math
from dataclasses import dataclass, fields
from pathlib import Path

import torch
import torch.nn as nn
from rsl_rl.models import MLPModel
from rsl_rl.modules import MLP

from far_config import Far, LEVELS  # noqa: F401
from far_env import FarEnv
from far_policy import HORIZONTAL, CandidateActor
from trajectory import HOLDING, OPEN, Planner, logmap, poly, quintic, rot2, wrap

KEEP, NONE, ONE, TWO = range(4)
CONT = 11                                                                   # (distance, angle, speed, deviation) x 2, pace, grasp direction, turn of the exit
G_DIM = 2 + CONT
HELD = .5                                                                   # [s] evaluation: 'just after the grasp'
FAC = (1., 1.03, 1.06, 1.1, 1.15, 1.22, 1.3, 1.4, 1.55, 1.75, 2., 2.4, 3., 4., 6., 9.)


@dataclass(frozen=True)
class Far4(Far):
    method: str = 'D3G'                  # observation 'policy', local plan and candidate as in D3-G
    g_check: float = 1.0                 # a decision at most this often [s]
    g_hold: float = 2.0                  # via states are held at least this long (or until they are passed)
    g_radius: tuple = (0.3, 2.0)         # distance of a via state from the object [m], log scale
    g_speed: float = 1.5                 # largest passing speed [m/s] (and 0.9 v_max)
    g_pace: tuple = (0.3, 0.95)          # mean-speed request, share of v_max
    g_prior: str = 'turn'                # 'turn': angles 0 .. 180 deg to a drawn side | 'free': any angle, no side
    g_res: tuple = (0.05, 0.10)          # largest shift of a via state by the 10 Hz head: position [m], velocity [m/s]
    g_lam: float = 0.95                  # GAE over decisions
    g_std: tuple = (.5, .5, .5, .15, .5, .5, .5, .15, .4, .08, .25)
    g_first: tuple = (.34, .33, .33)     # first decision before any training: none, one, two; later ones: mostly none, or keep
    g_out: tuple = (.8, .1, .1)          # the same when the object has just been taken
    g_floor: float = 0.0                 # stage 8: share of the exploring distribution q = (one .5, two .5) in the first decision of the way in: (1 - f) pi + f q
    g_split: bool = False                # stage 8: kind and numbers learn from different advantages, G - V(s) and G - Q(s, kind)
    g_first_head: bool = False           # stage 9: the kind of the first decision of the way in has a head of its own (can be begun anew without touching any other output)
    g_q_lr: float = 1e-3                 # learning rate of Q(s, kind) (a head of its own, shares nothing with the policy)


def make4(**kw):
    names = {f.name for f in fields(Far4)}
    assert not set(kw) - names, set(kw) - names
    return Far4(**{k: tuple(v) if isinstance(v, list) else v for k, v in kw.items()})


def flat(x):
    return torch.cat((x[:, :2], torch.zeros_like(x[:, :2])), -1)


def shift(c, h):
    """Polynomials [N, 4, 6] seen h [N] later."""
    return torch.stack([sum(math.comb(j, i) * c[..., j] * h[:, None] ** (j - i) for j in range(i, 6)) for i in range(6)], -1)


class GlobalEnv(FarEnv):
    RINGS, DIRS = (.25, .5, 1.), 24

    def _via_state(self):
        N, z = self.N, lambda *s: torch.zeros(self.N, *s, device=self.device)
        self.via_p, self.via_v, self.via_T, self.via_n, self.via_i = z(2, 2), z(2, 2), z(2), z().long(), z().long()
        self.via_on, self.via_eta, self.via_t, self.since, self.first, self.decide, self.lost, self.via_prev = z().bool(), z(), z(), z(), z().bool(), z().bool(), z().bool(), z().bool()
        self.way, self.way_yaw, self.way_exit = z().bool(), z(), z()         # grasp and exit direction of the way chosen (world)

    def reset(self, m):
        if not hasattr(self, 'via_p'):
            self._via_state()
        super().reset(m)
        self._ir0 = getattr(self, '_ir0', m) | m
        self.via_on, self.decide, self.first, self.lost = self.via_on & ~m, self.decide | m, self.first | m, self.lost & ~m
        self.way = self.way & ~m
        for k in ('via_eta', 'via_t', 'since'):
            setattr(self, k, torch.where(m, 0., getattr(self, k)))
        for k in ('via_n', 'via_i'):
            setattr(self, k, torch.where(m, 0, getattr(self, k)))

    # ------------------------------------------------------------------ observation
    def bearing(self):
        """Zero direction of the angles, seen from the (initial) place of the object: to the gripper on the way in, to the exit on the way out."""
        d = torch.where(self.was_held[:, None], self.scene['region'], self.back.p[:, :2]) - self.grasp_p[:, :2]
        return torch.atan2(d[:, 1], d[:, 0])

    def phase(self):
        """Where via states may be held: before the beam reacts, and with the object until the exit is passed."""
        st = self.grip.state
        return ((st == OPEN) & ~self.was_held & (self.first_ir < 0)) | ((st == HOLDING) & self.was_held & ~self.passed)

    def via_obs(self):
        """Input of the global head, the critic and the correction of the local plan. Map: signed distances to the table outline on rings around the object, from the same
        map as everywhere (oracle condition). First part in the gripper frame, second in the frame of the line object - gripper."""
        b, s, o = self.back, self.scene, self.grasp_p[:, :2]
        p, yaw, on, B = b.p, b.p[:, 3], self.via_on, self.bearing()
        val = (torch.arange(2, device=self.device)[None] >= self.via_i[:, None]) & (torch.arange(2, device=self.device)[None] < self.via_n[:, None]) & on[:, None]
        one, R = lambda x: x[:, None].float(), lambda a, x: rot2(-a, x)
        near = [torch.cat((one(val[:, i]), (R(yaw, self.via_p[:, i] - p[:, :2]) / 2).clamp(-2.5, 2.5) * val[:, i:i + 1], R(yaw, self.via_v[:, i]) / 1.5 * val[:, i:i + 1]), -1) for i in range(2)]
        around = [torch.cat((one(val[:, i]), R(B, self.via_p[:, i] - o) / 2 * val[:, i:i + 1]), -1) for i in range(2)]
        a = B[:, None] + torch.arange(self.DIRS, device=self.device) * 2 * math.pi / self.DIRS
        ring = torch.stack((torch.cos(a), torch.sin(a)), -1)
        pts = torch.cat([o[:, None] + r * ring for r in self.RINGS], 1)
        return torch.cat([one(on), *near, one(self.via_eta * on) / 3, one(self.via_t * on).clamp(max=6) / 3, one(self.decide), one(self.first), one(on & self.decide),
                          one((p[:, :2] - o).norm(dim=-1)) / 5, R(B, b.v[:, :2]) / 3, torch.sin(yaw - B)[:, None], torch.cos(yaw - B)[:, None], R(B, s['region'] - o) / 3, *around, (self.map.sdf(pts) / .5).clamp(-2, 2), one(self.was_held), one(self.way),
                          *(f(x - yaw)[:, None] * one(self.way) for x in (self.way_yaw, self.way_exit) for f in (torch.sin, torch.cos))], -1)

    def get_observations(self):
        o = super().get_observations()
        o['via'] = self.via_obs()
        self._gain = o['noise'][:, 5:].clone() if 'noise' in o.keys() else None
        return self._quiet(o)

    def _quiet(self, o):
        if 'noise' in o.keys():                                             # the global head explores the way: no extra gain on the small shift of a via state
            o['noise'] = torch.cat((o['noise'][:, :5], torch.where(self.via_on[:, None], self._gain.clamp_max(1.), self._gain)), -1)
        return o

    def after_decision(self, o):
        """The observation of the same moment with the via states just chosen."""
        o = o.clone()
        o['via'] = self.via_obs()
        return self._quiet(o)

    # ------------------------------------------------------------------ global action
    def decode_global(self, g):
        """-> positions, velocities [N, 2, 2] in the world, number, pace."""
        c, o, a = self.cfg, self.grasp_p[:, :2], g[:, 2:]
        B, u = self.bearing(), lambda t: torch.stack((torch.cos(t), torch.sin(t)), -1)
        n = (g[:, 0].round().long() - 1).clamp_min(0)
        if c.g_prior == 'turn':
            t = [g[:, 1] * math.pi * (a[:, i].clamp(-1, 1) + 1) / 2 for i in (1, 5)]
        else:
            t = [math.pi * a[:, i] for i in (1, 5)]
        P = torch.stack((o + logmap(a[:, 0], c.g_radius)[:, None] * u(B + t[0]), o + logmap(a[:, 4], c.g_radius)[:, None] * u(B + t[0] + t[1])), 1)
        goal = torch.where(self.was_held[:, None], self.scene['region'], o)
        nxt = torch.stack((torch.where((n > 1)[:, None], P[:, 1], goal), goal), 1)
        prev = torch.stack((self.ref[0][:, :2], P[:, 0]), 1)
        un = lambda x: x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        d = un(un(nxt - P) + un(P - prev) + 1e-3 * un(nxt - P))            # smooth passage: between the way in and the way out
        top = torch.minimum(torch.full_like(B, c.g_speed), .9 * self.scene['v_max'])
        V = torch.stack([rot2(math.pi * a[:, i + 3], d[:, i // 4]) * (top * (a[:, i + 2].clamp(-1, 1) + 1) / 2)[:, None] for i in (0, 4)], 1)
        d = o - P[torch.arange(self.N, device=self.device), (n - 1).clamp_min(0)]
        yaw = torch.atan2(d[:, 1], d[:, 0]) + math.pi * a[:, 9]
        return P, V, n, logmap(a[:, 8], c.g_pace), yaw, yaw + math.pi * a[:, 10]

    def set_global(self, g, where=None):
        """Applies the global action where a decision is due."""
        due = self.decide if where is None else where
        k = g[:, 0].round().long()
        P, V, n, pace, yaw, leave = self.decode_global(g)
        keep = due & (k == KEEP) & self.via_on
        self._add('g_decisions', due.float()), self._add('g_keep', keep.float()), self._add('g_none', (due & (k <= NONE) & ~keep).float())
        self.via_on = self.via_on & (~due | keep)
        self.set_via(due & (k >= ONE), P, V, n, pace, yaw, leave)
        self.way = self.way & ~(due & (k == NONE))
        self.since = torch.where(due, 0., self.since)
        self.decide, self.first = self.decide & ~due, self.first & ~due

    def set_via(self, m, P, V, n, pace, yaw=None, leave=None):
        """New via states (world) for the lanes m; a state that no duration can reach within the limits is not taken."""
        if not bool(m.any()):
            return
        z = torch.zeros(self.N, device=self.device)
        s = [(flat(torch.nn.functional.pad(P[:, i], (0, 2))), flat(torch.nn.functional.pad(V[:, i], (0, 2))), torch.zeros(self.N, 4, device=self.device)) for i in range(2)]
        now = (flat(self.ref[0]), flat(self.ref[1]), flat(self.ref[2]))
        T, ok = [], torch.ones_like(m)
        for i, (x, y) in enumerate(((now, s[0]), (s[0], s[1]))):
            L = (y[0] - x[0]).norm(dim=-1)
            want = (1.875 * L / (pace * self.scene['v_max']) * (1 - .15 * ((x[1].norm(dim=-1) > .1).float() + (y[1].norm(dim=-1) > .1).float()))).clamp_min(.3)
            t, r = self._reach(x, y, want, .97)
            ok &= (r <= .97) | (n <= i)
            T.append(t)
        new = m & ok & (n > 0)
        self._add('g_new', new.float()), self._add('g_new_out', (new & self.was_held).float()), self._add('g_changed', (new & self.via_on).float()), self._add('g_out_of_reach', (m & ~ok).float())
        if self.record:
            self._add('g_moved', torch.where(new & self.via_on, (P[:, 0] - self.via_p[torch.arange(self.N, device=self.device), self.via_i.clamp_max(1)]).norm(dim=-1), z))
        w = lambda a, b: torch.where(new.view(-1, *([1] * (a.dim() - 1))), a, b)
        self.via_p, self.via_v, self.via_T = w(P, self.via_p), w(V, self.via_v), w(torch.stack(T, 1), self.via_T)
        self.via_n, self.via_i = torch.where(new, n, self.via_n), torch.where(new, 0, self.via_i)
        self.via_eta, self.via_t, self.via_on = torch.where(new, T[0], self.via_eta), torch.where(new, 0., self.via_t), (self.via_on & ~m) | new
        self.commit = self.commit & ~new
        self.way = torch.where(m, new & (yaw is not None) & ~self.was_held, self.way)
        if yaw is not None:
            self.way_yaw, self.way_exit = torch.where(new, yaw, self.way_yaw), torch.where(new, leave, self.way_exit)

    def _reach(self, s0, s1, T, lim=1.0005):
        """Shortest of the durations T x FAC within lim of the limits, else the least violating one. -> T, ratio."""
        F = len(FAC)
        rep = lambda x: x.repeat_interleave(F, 0)
        Ts = (T[:, None] * torch.tensor(FAC, device=self.device)).flatten()
        r = self.planner.ratio(quintic(*(rep(x) for x in s0), *(rep(x) for x in s1), Ts), Ts).amax(-1).view(-1, F)
        ok = r <= lim
        i = torch.where(ok.any(-1), ok.float().argmax(-1), r.argmin(-1))
        ar = torch.arange(len(T), device=self.device)
        return Ts.view(-1, F)[ar, i], r[ar, i]

    # ------------------------------------------------------------------ plans
    def make_plan(self, action):
        on = self.via_on & self.phase()
        res = action[:, HORIZONTAL].clamp(-1, 1)
        if bool(on.any()):                                                  # horizontal outputs: shift of the via state; no grasp candidate now
            action = action.clone()
            action[:, HORIZONTAL], action[:, 16] = torch.where(on[:, None], 0., action[:, HORIZONTAL]), torch.where(on, -1., action[:, 16])
        way = self.way & (self.grip.state == OPEN) & ~self.was_held
        if bool(way.any()):                                                 # the candidate of D3-G keeps its offsets, speeds and times, its directions are those of the way
            y, action = self.ref[0][:, 3], action.clone()
            action[:, 12], action[:, 14] = (torch.where(way, wrap(x - y) / math.pi, action[:, i]) for x, i in ((self.way_yaw, 12), (self.way_exit, 14)))
        pl = super().make_plan(action)
        self.via_used, self.via_eta0 = on, self.via_eta.clone()
        if not bool(on.any()):
            return pl
        c, ar, yaw = self.cfg, torch.arange(self.N, device=self.device), self.ref[0][:, 3]
        i, two = self.via_i.clamp_max(1), self.via_i + 1 < self.via_n
        fade = self.via_eta.clamp(0, 1).square()[:, None]                   # no late corrections: they would cost acceleration
        P, V, Z = self.via_p[ar, i] + fade * c.g_res[0] * rot2(yaw, res[:, :2]), self.via_v[ar, i] + fade * c.g_res[1] * rot2(yaw, res[:, 2:]), torch.zeros(self.N, 4, device=self.device)
        pad = lambda x: torch.nn.functional.pad(x, (0, 2))
        now, via = (flat(self.ref[0]), flat(self.ref[1]), flat(self.ref[2])), (pad(P), pad(V), Z)
        T, r = self._reach(now, via, self.via_eta.clamp_min(.02))
        cxy = quintic(*now, *via, T)
        if self.last_plan is not None:                                      # last moments: the curve is not solved again (rounding errors / T^3), the previous one goes on
            old = Planner.rest_of(self.last_plan, c.dt)
            late = on & self.hist_ok & self.via_prev & ~self.last_plan['single'] & (old['T1'] > 1e-3) & ((old['T1'] - self.via_eta).abs() < 1e-3) & (self.via_eta < .3)
            cxy, T, r = torch.where(late[:, None, None], old['c1'], cxy), torch.where(late, old['T1'], T), torch.where(late, 0., r)
        go = torch.stack((pad(P), pad(V), Z, Z, Z, Z), -1)                    # behind the last via state: straight on (never executed for more than one step)
        nxt = torch.where(two[:, None, None], quintic(*via, pad(self.via_p[:, 1]), pad(self.via_v[:, 1]), Z, self.via_T[:, 1].clamp_min(.1)), go)
        Tl, far = pl['T2'], T >= pl['T2'] - 1e-4                            # duration of the local plan: how far ahead the plan looks
        mix = lambda xy, zy: torch.cat((xy[:, :2], zy[:, 2:]), 1)
        T1, T2 = torch.where(far, 0., T), torch.where(far, Tl, (Tl - T).clamp_min(.1))
        f = far[:, None, None]
        c1, c2 = mix(cxy, pl['c2']), torch.where(f, mix(cxy, pl['c2']), mix(nxt, shift(pl['c2'], T)))
        order = torch.maximum(self.planner.ratio(c2, T2), torch.where(far[:, None], 0., self.planner.ratio(c1, T1.clamp_min(.02))))
        end = poly(c2, T2[:, None])[0][:, 0]
        new = dict(c1=torch.where(f, 0., c1), c2=c2, T1=T1, T2=T2, single=far, pm=torch.where(far[:, None], end, poly(c1, T[:, None])[0][:, 0]), pe=end, raw_ratio=order.amax(-1), ratio=order.amax(-1), raw_orders=order, orders=order, corrected=T > self.via_eta + 1e-4, correction=T - self.via_eta)
        self.via_lost = on & (r > 1.001)                                    # disturbed so far that no duration keeps the limits: given up
        take = on & ~self.via_lost
        self.via_eta = torch.where(take, T, self.via_eta)
        return {k: torch.where(take.view(-1, *([1] * (x.dim() - 1))), new[k], x) if k in new else x for k, x in pl.items()}

    def step_plan(self, plan):
        if not hasattr(self, 'via_used') or self.via_used.shape[0] != self.N:
            self.via_used, self.via_eta0 = self.via_on & False, self.via_eta.clone()
        dep, dt, held = self.departing.clone(), self.cfg.dt, self.was_held.clone()
        used = self.via_used & ~getattr(self, 'via_lost', self.via_used & False)
        out = super().step_plan(plan)
        self.via_eta = torch.where(used & ~dep, torch.where(self.kept, self.via_eta0, self.via_eta) - dt, self.via_eta)
        now = used & self.via_on & (self.via_eta <= 1e-3)                   # passed during this step
        if self.record:
            sp = self.back.v[:, :2].norm(dim=-1)
            ar = torch.arange(self.N, device=self.device)
            self._add('via_passed', now.float()), self._add('via_speed', now * sp), self._add('via_miss', now * (self.back.p[:, :2] - self.via_p[ar, self.via_i.clamp_max(1)]).norm(dim=-1)), self._add('via_steps', used.float())
            for f in out[3]['frames']:                                      # evaluation only: largest intrusion on the way in, while closing, on the way out
                for q, x in dict(depth_in=self._ir0, depth_close=~self._ir0 & (f['state'] != 2), depth_out=f['state'] == 2).items():
                    self._add(q, f['depth'] * f['live'] * x, 'max')
                self._held_t = torch.where(f['state'] == 2, self._held_t + self.cfg.tick, 0.) if hasattr(self, '_held_t') else 0. * self.t      # the way out in two parts: just after the grasp, later
                for q, x in dict(depth_held=self._held_t <= HELD, depth_leave=self._held_t > HELD).items():
                    self._add(q, f['depth'] * f['live'] * (f['state'] == 2) * x, 'max')
                self._ir0 = self._ir0 & ~(f['ir'] & f['live'])
            self._add('via_slow', torch.where(used & (self.t > .5), (2. - sp).clamp_min(0), 0.), 'max')      # 2 - lowest speed under way
        self.via_i = self.via_i + now.long()
        more = self.via_i < self.via_n
        self.via_eta = torch.where(now & more, self.via_eta + self.via_T[:, 1], self.via_eta)
        lost = getattr(self, 'via_lost', now & False)
        self.via_t, self.since = self.via_t + dt, torch.where(now & ~more, 0., self.since + dt)
        ready, fresh = self.phase(), self.was_held & ~held
        self.first = self.first | fresh                                      # the object is held: the way out is chosen anew
        self.via_on = self.via_on & ~(now & ~more) & ~lost & ready
        due = (self.since >= self.cfg.g_check - 1e-4) & (~self.via_on | (self.via_t >= self.cfg.g_hold - 1e-4))
        self.decide = ready & ~self.commit & (due | lost | self.first)
        self.via_prev = used & ~self.braked & ~dep             # the plan just executed runs through a via state
        self.via_lost, self.via_used, self.via_now = lost & False, now & False, now
        return out


# ------------------------------------------------------------------ networks
class GlobalDist:
    """Categorical kind (keep only where via states are held), side, Gaussian numbers. Only what takes effect counts: no numbers for keep and none, those of the second
    via state only with two, no side with the 'free' prior."""

    def __init__(self, logits, side, mean, std, keep_ok, turn=True, held=None, floor=None):
        self.pi = torch.log_softmax(torch.cat((logits[:, :1].masked_fill(~keep_ok[:, None], -30.), logits[:, 1:]), -1), -1)      # what is learned
        self.lk = self.pi                                                   # what is drawn from; probabilities, entropy and KL all belong to this one
        if floor is not None:                                               # [N] share of q
            q = torch.tensor([0., 0., .5, .5], device=mean.device)
            self.lk = ((1 - floor)[:, None] * self.pi.exp() + floor[:, None] * q).clamp_min(1e-30).log()
            self.lk = torch.where(floor[:, None] > 0, self.lk, self.pi)
        self.side, self.mean, self.std, self.turn = side, mean, std.expand_as(mean), turn
        self.held = torch.zeros_like(keep_ok) if held is None else held      # on the way out there is no grasp direction to choose
        self.use = self.USE.to(mean.device)[None].repeat(len(mean), 1, 1)       # [N, kind, number]
        self.use[..., 9:] *= 1 - self.held[:, None, None].float()

    USE = torch.tensor([[0.] * CONT, [0.] * CONT, [1.] * 4 + [0.] * 4 + [1.] * 3, [1.] * CONT])

    def sample(self, mode=False):
        k = self.pi.argmax(-1) if mode else torch.distributions.Categorical(logits=self.lk).sample()
        p = torch.sigmoid(self.side)
        s = torch.where((p >= .5) if mode else (torch.rand_like(p) < p), 1., -1.)
        x = self.mean if mode else self.mean + self.std * torch.randn_like(self.mean)
        return torch.cat((k[:, None].float(), s[:, None], x), -1)

    def log_prob(self, g):
        return sum(self.log_probs(g))

    def log_probs(self, g):
        """-> log P(kind), log p(side, numbers | kind) (0 without a way)."""
        k = g[:, 0].round().long()
        use = self.use[torch.arange(len(g), device=g.device), k]
        l = -((g[:, 2:] - self.mean) / self.std).square() / 2 - self.std.log() - .5 * math.log(2 * math.pi)
        side = nn.functional.logsigmoid(g[:, 1] * self.side) * (k >= ONE) * self.turn
        return self.lk.gather(1, k[:, None])[:, 0], side + (l * use).sum(-1)

    def entropy(self):
        p, use = self.lk.exp(), self.use
        q = torch.sigmoid(self.side)
        hs = -(q * nn.functional.logsigmoid(self.side) + (1 - q) * nn.functional.logsigmoid(-self.side))
        h = (.5 + .5 * math.log(2 * math.pi) + self.std.log())[:, None] * use
        return -(p * self.lk).sum(-1) + p[:, ONE:].sum(-1) * hs * self.turn + (p[..., None] * h).sum((1, 2))

    def params(self):
        return torch.cat((self.lk, self.side[:, None], self.mean, self.std), -1).detach()

    def kl_from(self, old):
        """KL(old || self) of the joint distribution."""
        return sum(self.kl_parts(old))

    def kl_parts(self, old):
        """-> of the kind, of side and numbers (weighted with the probability of the kinds that use them)."""
        lk, side, m, s = old[:, :4], old[:, 4], old[:, 5:5 + CONT], old[:, 5 + CONT:]
        p, q, ls = lk.exp(), torch.sigmoid(side), nn.functional.logsigmoid
        ks = q * (ls(side) - ls(self.side)) + (1 - q) * (ls(-side) - ls(-self.side))
        kn = (self.std / s).log() + (s ** 2 + (m - self.mean) ** 2) / (2 * self.std ** 2) - .5
        return (p * (lk - self.lk)).sum(-1), p[:, ONE:].sum(-1) * ks * self.turn + (p[..., None] * kn[:, None] * self.use).sum((1, 2))


class D4Actor(CandidateActor):
    """D3-G plus the global head. Weights of D3-G load unchanged; the new parts start at 0: without via states the policy is D3-G."""
    TURN, FIRST, OUT, STD, FLOOR, OWN = True, Far4.g_first, Far4.g_out, Far4.g_std, 0., False                         # set by build4

    def __init__(self, obs, *a, **k):
        super().__init__(obs, *a, **k)
        n, f = obs['via'].shape[1], self.head_c.in_features
        self.head_g, self.head_v = MLP(f + n, 5 + CONT, [256, 128], 'elu'), MLP(f + n, 9, [128], 'elu')
        last = lambda net: [m for m in net if isinstance(m, nn.Linear)][-1]
        with torch.no_grad():
            for net, s in ((self.head_g, .01), (self.head_v, 0.)):
                last(net).weight.mul_(s), last(net).bias.zero_()
        self.g_log_std = nn.Parameter(torch.tensor(self.STD).log())
        self.later = nn.Parameter(torch.tensor([3., 3., 0., 0.]))              # after the first decision: keep while via states are held, else none (first setting: both at once, so that a quarter of the ways was given up after g_hold)
        self.start = nn.Parameter(torch.tensor((0., *self.FIRST)).clamp_min(1e-6).log())
        self.out = nn.Parameter(torch.tensor((0., *self.OUT)).clamp_min(1e-6).log())
        self.OWN, self.FLOOR = self.OWN, self.FLOOR                          # settings of this network, not of the last one built
        if self.OWN:
            self.head_k = MLP(f + n, 4, [128], 'elu')
            with torch.no_grad():
                last(self.head_k).weight.zero_(), last(self.head_k).bias.copy_(torch.tensor((0., *self.FIRST)).clamp_min(1e-6).log().clamp_min(-5.) * torch.tensor([0., 1., 1., 1.]))
        self.via = None

    def global_dist(self, obs):
        h, v = self.mlp(self.get_latent(obs)), obs['via']
        x = self.head_g(torch.cat((h, v), -1))
        first, held = v[:, 14:15], v[:, -6:-5]
        one0 = torch.zeros_like(first)
        start = self.start * (1 - held) + self.out * held
        kind = x[:, :4] + start.clamp_min(-5.) * torch.tensor([0., 1., 1., 1.], device=v.device) + (1 - first) * self.later * torch.cat((v[:, 15:16], 1 - v[:, 15:16], one0, one0), -1)
        if self.OWN:                                                        # 'start' also belongs to the later decisions on the way in: the new head brings its own
            kind = torch.where((first > .5) & (held < .5), self.head_k(torch.cat((h, v), -1)), kind)
        return GlobalDist(kind, x[:, 4], x[:, 5:], self.g_log_std.exp(), v[:, 15] > .5, self.TURN, held[:, 0] > .5, self.FLOOR * ((first > .5) & (held < .5))[:, 0].float() if self.FLOOR else None)

    def forward(self, obs, masks=None, hidden_state=None, stochastic_output=False):
        self.via = obs['via']
        return super().forward(obs, masks, hidden_state, stochastic_output)

    def _local(self, h, c):
        x, on = super()._local(h, c), self.via[:, :1]
        w = torch.ones_like(x)
        w[:, HORIZONTAL] = 1 - on
        return x * w + self.head_v(torch.cat((h, self.via), -1)) * on


class D4Critic(MLPModel):
    """Critic of D3-G plus a correction that sees the via states (0 at the start). SPLIT: also Q(s, kind) - V(s), which knows the kind but not the numbers."""
    SPLIT = False

    def __init__(self, obs, *a, **k):
        super().__init__(obs, *a, **k)
        self.extra = MLP(self.obs_dim + obs['via'].shape[1], 1, [256, 128], 'elu')
        l = [m for m in self.extra if isinstance(m, nn.Linear)][-1]
        with torch.no_grad():
            l.weight.zero_(), l.bias.zero_()
        if self.SPLIT:
            self.kinds = MLP(self.obs_dim + obs['via'].shape[1], 4, [256, 128], 'elu')
            l = [m for m in self.kinds if isinstance(m, nn.Linear)][-1]
            with torch.no_grad():
                l.weight.zero_(), l.bias.zero_()

    def over_v(self, obs, k):
        """Q(s, k) - V(s)."""
        return self.kinds(torch.cat((self.get_latent(obs), obs['via']), -1)).gather(1, k[:, None])[:, 0]

    def forward(self, obs, masks=None, hidden_state=None, stochastic_output=False):
        x = self.get_latent(obs)
        return self.mlp(x) + self.extra(torch.cat((x, obs['via']), -1))


# ------------------------------------------------------------------ learning
def advantages(r, done, on, pre, post, last, gamma, lam, lam_g):
    """Two time scales, all [T, N]. post: value once the global action is known (every step), pre: before a decision (used where on), last [N]: value after the rollout.
    Local, every 0.1 s: ordinary GAE with post. Global: a decision k owns the N_k steps until the next one,
        delta_k = sum_i gamma^i r_(t_k + i) + gamma^N_k V(s_(k+1)) - V(s_k),   A_k = delta_k + gamma^N_k lam_g A_(k+1),
    nothing beyond the end of an episode; the last, unfinished section ends with the value of the state reached. -> local, global advantages, N_k (0 where no decision)."""
    T, d = len(r), done.to(r.dtype)
    al, ag, n = torch.zeros_like(r), torch.zeros_like(r), torch.zeros_like(r)
    a, nv = torch.zeros_like(last), last
    acc, g, cnt, V, A = torch.zeros_like(last), torch.ones_like(last), torch.zeros_like(last), last, torch.zeros_like(last)
    for t in reversed(range(T)):
        a = r[t] + gamma * (1 - d[t]) * (nv + lam * a) - post[t]
        al[t], nv = a, post[t]
        acc, g, cnt = r[t] + gamma * (1 - d[t]) * acc, gamma * (1 - d[t]) * g, 1 + (1 - d[t]) * cnt
        o = on[t]
        x = acc + g * V - pre[t] + g * lam_g * A
        ag[t], n[t] = torch.where(o, x, 0.), torch.where(o, cnt, 0.)
        V, A = torch.where(o, pre[t], V), torch.where(o, x, A)
        acc, g, cnt = torch.where(o, 0., acc), torch.where(o, 1., g), torch.where(o, 0., cnt)
    return al, ag, n


class Learner:
    """PPO with a separate ratio, advantage, entropy and KL for the two kinds of action. The probability of a global action enters once, at its decision, never at the
    10 Hz steps in between; its advantage covers the whole section. One critic, asked before and after a decision. With the networks of D3-G (no global head) it is
    the PPO of RSL-RL (test_d3g_is_the_ppo_of_rsl_rl), so that both methods are trained by the same code.
    The normalisers stand still from the first step of a rollout to the last step of its update, then see its observations: stored and recomputed probabilities belong to
    the same function.
    split (stage 8): the joint action (k, x) has pi(k, x | s) = P(k | s) p(x | s, k). Instead of one clipped surrogate of the joint ratio there are two, each with the
    ratio of its own factor: P with A_type = G - V(s) over all decisions, p with A_param = G - Q(s, k) over the decisions that chose a way (mean over these, so that the
    numbers learn at the same pace when ways are rare). In exact policy gradients any baseline without x leaves the direction for p unchanged; what differs from the
    joint PPO is the clipping per factor, the weight of the second term and the normalisation. The KL that sets the learning rate is that of the joint distribution.
    The observation before a decision is stored whole: the noise state in it depends on the via states as well."""

    def __init__(self, alg, cfg, lr=None):
        self.actor, self.critic, self.c = alg.actor, alg.critic, cfg
        self.two = hasattr(self.actor, 'global_dist')
        self.lr = lr or cfg.lr
        self.split = self.two and cfg.g_split
        own = [*self.critic.kinds.parameters()] if self.split else []
        self.vpar = [p for p in self.critic.parameters() if not any(p is q for q in own)]
        self.opt = torch.optim.Adam([*self.actor.parameters(), *self.vpar], lr=self.lr)
        self.opt_q = torch.optim.Adam(own, lr=cfg.g_q_lr) if self.split else None
        self.trace = None                                                   # a list: every step of the update is written into it (diagnosis)
        self.buf = []

    def act(self, env, learn=True, o=None):
        """o: the observation env.step() returned (the same as env.get_observations(), not computed twice)."""
        o = env.get_observations() if o is None else o
        row = dict(on=env.decide & self.two)
        if self.two:
            D = self.actor.global_dist(o)
            g = D.sample()
            row.update(g=g, g_logp=D.log_prob(g), g_two=torch.stack(D.log_probs(g), -1), pi=D.pi, g_par=D.params(), pre=self.critic(o)[:, 0], obs_pre=o, first=env.first & ~env.was_held, out=env.first & env.was_held)
            if self.split:
                row.update(dq=self.critic.over_v(o, g[:, 0].round().long()))
            env.set_global(g)
            o = env.after_decision(o)
        a = self.actor(o, stochastic_output=True)
        row.update(obs=o, a=a, logp=self.actor.get_output_log_prob(a).view(-1), par=torch.cat(self.actor.output_distribution_params, -1), post=self.critic(o)[:, 0])
        row.setdefault('pre', row['post'])
        if 'noise' in o.keys():
            env.keep_noise(self.actor.drawn)
        if learn:
            self.buf.append({k: x.detach().clone() for k, x in row.items()})
        return a

    def result(self, r, done):
        self.buf[-1].update(r=r.clone(), done=done.bool().clone())

    def finish(self, env):
        """Advantages of the rollout; env stands after its last step."""
        c, st = self.c, lambda k: torch.stack([b[k] for b in self.buf])
        last = self.critic(env.get_observations())[:, 0].detach()
        self.al, self.ag, self.n = advantages(st('r'), st('done'), st('on'), st('pre'), st('post'), last, c.gamma, c.lam, c.g_lam)
        self.cut = unfinished(st('done'), st('on'))

    def local(self, o, a):
        self.actor(o, stochastic_output=True)
        lp = self.actor.get_output_log_prob(a).view(-1)
        return lp, *self.actor.output_distribution_params, self.actor.output_entropy

    def update(self):
        c, B = self.c, {k: torch.cat([b[k] for b in self.buf]) for k in self.buf[0]}
        al, ag, on = self.al.flatten(), self.ag.flatten(), B['on'].clone()
        rl, rg = al + B['post'], ag + B['pre']
        ex = lambda v, r: float(1 - (r - v).var() / r.var().clamp_min(1e-6)) if len(r) > 1 else 0.
        info = dict(value_explained=ex(B['post'], rl), adv_std=float(al.std()), adv_mean=float(al.mean()), value_rmse=float(al.square().mean().sqrt()), value_mean=float(B['post'].mean()))
        if self.two:
            K, U = B['g'][:, 0].round().long(), self.cut.flatten()
            fr = lambda m, k: float((K[m] == k).float().mean()) if m.any() else 0.
            info.update(value_explained_global=ex(B['pre'][on], rg[on]), adv_global_std=float(ag[on].std()), adv_global_mean=float(ag[on].mean()), global_samples=int(on.sum()), pi_none=float(B['pi'][B['first'] & on][:, NONE].exp().mean()) if (B['first'] & on).any() else 0., global_unfinished=float(U[on].float().mean()), section_steps=float(self.n.flatten()[on].mean()),
                        **{f'{w}_{q}': fr(on & m, k) for w, m in dict(first=B['first'], out=B['out'], later=~B['first'] & ~B['out']).items() for q, k in dict(keep=KEEP, none=NONE, one=ONE, two=TWO).items() if w == 'later' or k})
            if self.split:
                way, ap = on & (K >= ONE), ag - B['dq']
                info.update(by_kind(B, K, on, ag, rg, ap))
                for k in (ONE, TWO):                                        # what Q misses of the mean of a kind is no property of the numbers
                    m = way & (K == k)
                    ap = torch.where(m, ap - (ap[m].mean() if m.any() else 0.), ap)
                ap = ap / (ap[way].std() + 1e-8) if way.sum() > 1 else 0 * ap
                rq = ag                                                     # target of Q - V
        al = (al - al.mean()) / (al.std() + 1e-8)
        ag = (ag - ag[on].mean()) / (ag[on].std() + 1e-8) if on.sum() > 1 else 0 * ag
        M, stat, cnt = len(al), {}, 0
        with torch.no_grad():                                               # before the first step both ratios have to be 1
            i = torch.arange(0, M, max(1, M // 20000), device=al.device)
            info['ratio0_local'] = float((self.local(B['obs'][i], B['a'][i])[0] - B['logp'][i]).abs().max())
            if self.two:
                j = on.nonzero()[:, 0]
                info['ratio0_global'] = float((self.actor.global_dist(B['obs_pre'][j]).log_prob(B['g'][j]) - B['g_logp'][j]).abs().max())
                info['value0_global'] = float((self.critic(B['obs_pre'][j])[:, 0] - B['pre'][j]).abs().max())
        for _ in range(c.epochs):
            for i in torch.randperm(M, device=al.device).chunk(c.minibatches):
                o, u = B['obs'][i], on[i]
                lp, mu, sd, en = self.local(o, B['a'][i])
                m0, s0 = B['par'][i].chunk(2, -1)
                kl = ((sd / s0).log() + (s0 ** 2 + (m0 - mu) ** 2) / (2 * sd ** 2) - .5).sum(-1).mean()
                ent = en.mean()
                clip = lambda q, a: torch.maximum(-a * q, -a * q.clamp(1 - c.clip, 1 + c.clip))
                v = self.critic(o)[:, 0]
                vc = B['post'][i] + (v - B['post'][i]).clamp(-c.clip, c.clip)
                moved = lambda q: ((q - 1).abs() > c.clip).float().mean()
                sl, vl = clip((lp - B['logp'][i]).exp(), al[i]).mean(), torch.maximum((v - rl[i]) ** 2, (vc - rl[i]) ** 2).mean()
                loss = sl + vl - c.entropy * ent
                kg, more, glob = torch.zeros_like(kl), dict(clip_local=moved((lp - B['logp'][i]).exp())), None
                if u.any():
                    j = i[u]
                    q = B['obs_pre'][j]
                    D = self.actor.global_dist(q)
                    kk, kn = D.kl_parts(B['g_par'][j])
                    kg = (kk + kn).mean()
                    if self.split:
                        (tn, xn), (to, xo) = D.log_probs(B['g'][j]), B['g_two'][j].unbind(-1)
                        w, rt, rx = way[j].float(), (tn - to).exp(), (xn - xo).exp()
                        st, sx = clip(rt, ag[j]).mean(), (clip(rx, ap[j]) * w).sum() / w.sum().clamp_min(1)
                        sg = st + sx
                        more.update(surrogate_type=st, surrogate_param=sx, clip_type=moved(rt), clip_param=(((rx - 1).abs() > c.clip).float() * w).sum() / w.sum().clamp_min(1), kl_param_given_way=(kn * 1.).sum() / B['g_par'][j][:, ONE:TWO + 1].exp().sum().clamp_min(1e-6))
                        ql = (self.critic.over_v(q, K[j]) - rq[j]).square().mean()
                        self.opt_q.zero_grad()
                        ql.backward()
                        self.opt_q.step()
                        more.update(value_kind=ql)
                    else:
                        sg = clip((D.log_prob(B['g'][j]) - B['g_logp'][j]).exp(), ag[j]).mean()
                    glob = sg - c.entropy * D.entropy().mean()
                    vg, eg = (self.critic(q)[:, 0] - rg[j]).square().mean(), D.entropy().mean()
                    loss = loss + sg + vg * len(j) / len(i) - c.entropy * eg
                    more.update(kl_global=kg, kl_type=kk.mean(), surrogate_global=sg, value_global=vg, entropy_global=eg)
                k = float(torch.maximum(kl, kg))
                assert math.isfinite(k) and math.isfinite(float(loss)), 'not finite'
                self.lr = max(1e-5, self.lr / 1.5) if k > 2 * c.kl else min(1e-2, self.lr * 1.5) if 0 < k < c.kl / 2 else self.lr
                for p in self.opt.param_groups:
                    p['lr'] = self.lr
                if self.trace is not None or cnt == 0:                      # norms of the two parts of the gradient of the policy
                    nrm = lambda x: float(torch.stack([g.norm() for g in torch.autograd.grad(x, list(self.actor.parameters()), retain_graph=True, allow_unused=True) if g is not None]).norm())
                    G = dict(grad_local=nrm(sl - c.entropy * ent), grad_global=nrm(glob) if glob is not None else 0.)
                    info.update(G) if cnt == 0 else None
                self.opt.zero_grad()
                loss.backward()
                norms = [float(nn.utils.clip_grad_norm_(P, c.max_grad_norm)) for P in (list(self.actor.parameters()), self.vpar)]
                if self.trace is not None:
                    one = ((sd / s0).log() + (s0 ** 2 + (m0 - mu) ** 2) / (2 * sd ** 2) - .5).detach()
                    self.trace.append(dict(step=cnt, kl=float(kl), kl_median=float(one.sum(-1).median()), kl_largest=float(one.sum(-1).max()), kl_share_over_1=float((one.sum(-1) > 1).float().mean()), kl_by_output=[round(float(x), 5) for x in one.mean(0)], std=[round(float(x), 4) for x in sd.mean(0)], ratio_max=float((lp - B['logp'][i]).exp().max()), lr_next=self.lr, grad_actor=norms[0], grad_critic=norms[1], **G, **{q: float(x) for q, x in more.items()}))
                self.opt.step()
                info['kl_max'] = max(info.get('kl_max', 0.), float(kl))
                cnt += 1
                for n, x in dict(loss=loss, kl=kl, surrogate=sl, value=vl, entropy=ent, **more).items():
                    stat[n] = stat.get(n, 0.) + float(x.detach())
        for b in self.buf:                                                  # now the normalisers see the rollout
            for m in (self.actor, self.critic):
                m.update_normalization(b['obs'])
        self.buf = []
        return {**info, **{k: x / cnt for k, x in stat.items()}}


def by_kind(B, K, on, ag, rg, ap):
    """Per kind of the first decision of the way in, and over all: number, return, both advantages, what V and Q explain of the return."""
    ex = lambda v, r: float(1 - (r - v).square().mean() / r.var().clamp_min(1e-6)) if len(r) > 1 else 0.
    out = dict(q_explained=ex((B['pre'] + B['dq'])[on], rg[on]))
    f = on & B['first']
    for q, k in dict(none=NONE, one=ONE, two=TWO).items():
        m = f & (K == k)
        n = int(m.sum())
        x = lambda v: float(v[m].mean()) if n else 0.
        out.update({f'n_{q}': n, f'return_{q}': x(rg), f'adv_type_{q}': x(ag), f'adv_param_{q}': x(ap), f'adv_param_std_{q}': float(ap[m].std()) if n > 1 else 0., f'q_explained_{q}': ex((B['pre'] + B['dq'])[m], rg[m]), f'v_explained_{q}': ex(B['pre'][m], rg[m])})
    return out


def unfinished(done, on):
    """[T, N] decisions whose section is cut by the end of the rollout (neither a next decision nor the end of the episode inside it)."""
    cut, live = torch.zeros_like(on), torch.ones_like(on[0])
    for t in reversed(range(len(on))):
        live = live & ~done[t]
        cut[t] = on[t] & live
        live = live & ~on[t]
    return cut


# ------------------------------------------------------------------ building, loading
def build4(env, c, d3g=None):
    """Networks of D4; d3g: checkpoint of a D3-G policy taken over (nothing is frozen)."""
    from rsl_rl.runners import OnPolicyRunner
    from far_train import runner_cfg
    d = runner_cfg(c)
    d['actor']['class_name'], d['critic']['class_name'] = 'far_d4:D4Actor', 'far_d4:D4Critic'
    import far_d4 as own                                                     # the class the runner resolves by name
    own.D4Actor.TURN, own.D4Actor.FIRST, own.D4Actor.OUT, own.D4Actor.STD = c.g_prior == 'turn', c.g_first, c.g_out, c.g_std if c.g_prior == 'turn' else (.5, .6, .5, .15, .5, .6, *c.g_std[6:])
    own.D4Actor.FLOOR, own.D4Critic.SPLIT, own.D4Actor.OWN = c.g_floor, c.g_split, c.g_first_head
    alg = OnPolicyRunner(env, d, log_dir=None, device=str(env.device)).alg
    if d3g:
        ck = torch.load(d3g, map_location=env.device, weights_only=False)['alg']
        for net, k, new in ((alg.actor, 'actor_state_dict', ('head_g', 'head_v', 'g_log_std', 'later', 'start', 'out')), (alg.critic, 'critic_state_dict', ('extra', 'kinds'))):
            miss, more = net.load_state_dict(ck[k], strict=False)
            assert not more and all(m.startswith(new) for m in miss), (miss, more)
    return alg


def cfg4(d3g, **over):
    """Settings of the D3-G run with those of D4 on top."""
    return make4(**{**json.load(open(Path(d3g).parent / 'config.json')), **over})


def policy4(actor, explore=False, choose=None, local_noise=True, change=None):
    """fn(env) -> plan. explore: global (and local) actions are drawn. choose(env): sets via states itself (diagnosis) instead of the global head;
    change(env, action): edits the 10 Hz action (diagnosis)."""
    def fn(e):
        o = e.get_observations()
        if choose is not None:
            choose(e)
        else:
            e.set_global(actor.global_dist(o).sample(mode=not explore))
        o = e.after_decision(o)
        noisy = explore and local_noise
        a = actor(o, stochastic_output=noisy)
        if noisy and 'noise' in o.keys():
            e.keep_noise(actor.drawn)
        return e.make_plan(a if change is None else change(e, a))
    return fn


__all__ = ['Far4', 'GlobalEnv', 'D4Actor', 'D4Critic', 'GlobalDist', 'Learner', 'advantages', 'build4', 'cfg4', 'make4', 'policy4', 'wrap']
