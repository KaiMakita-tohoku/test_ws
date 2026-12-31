"""Method C: the policy decides twice. First, at the start: approach and grasp. Second, at the moment the gripper HOLDS something: the leaving, from what is measured then. One network for both; between the decisions nothing is planned anew. Rules: knowledge/tasks/ee_event.md.

  reference   approach (motion.py, to the planned grasp, acceleration 0 there) -> goes on straight with the speed of the grasp for GLIDE s, then slows down smoothly and stands: it neither stops at the planned grasp nor runs on for ever -> TIMEOUT: failure
              at the hold (earlier or later than planned) the leaving begins from place, speed and ACCELERATION of the reference of that very tick (C2). What is measured goes to the policy only, never into the reference
  hold        beam, fingers that stand still, opening that fits the object: gripper.GripperControl and the numbers of far_config. Never the true hold
  numbers     the 37 of motion.py: the first decision uses kind, approach, grasp; the second the via state of the leaving and the exit. The others are in no probability, entropy or KL (kind 3 = second decision)
  reward      of the whole episode as in reward.py for the first decision; for the second the same minus what was settled before it: saturated costs as C(all) - C(before), so that both add up to the same reward"""
import math

import torch

from . import config as K
from . import geometry as G
from . import trajectory as T
from .reward import reward

import actor5 as A
import motion as M
import train5 as T5

DEV, C = K.DEV, T.C
GLIDE, SLOW, TIMEOUT = .5, .6, 1.3                                           # s behind the planned grasp: straight on; slowing down; end without a hold
LEAVE = [*range(2 * M.VIA, T.G0), *range(T.E0, M.SIZE)]
EXTRA = 6
WORST = K.WORST


# ------------------------------------------------------------------ policy
def uses():
    """[4, SIZE]: numbers of kind 0, 1, 2 (first decision) and of the second decision (3)."""
    u = A.used(False, 'cpu').clone()
    leave = torch.zeros(M.SIZE, dtype=torch.bool)
    leave[LEAVE] = True
    second = u[0] & leave
    return torch.cat((u & ~leave, second[None]))


class Head(A.Mixture):
    """One Gaussian (actor5.Mixture with one component). k = 0, 1, 2: first decision, the number of via states is a choice; k = 3: second decision, no choice."""

    def __init__(self, width, pitch=False, std=.5):
        super().__init__(width, pitch, std, parts=1)
        self.register_buffer('use4', uses())

    def _of(self, d, k):
        i, h = torch.arange(len(k), device=k.device), torch.where(k == 3, 0, k)
        return d['mean'][i, h, 0], d['log_std'][i, h, 0], torch.where(k == 3, 0., d['kind'][i, h])

    def draw(self, d, gen=None, second=False):
        n, dev = len(d['kind']), d['kind'].device
        k = torch.full((n,), 3, device=dev) if second else torch.multinomial(d['kind'].exp(), 1, generator=gen)[:, 0]
        m, s, _ = self._of(d, k)
        return k, torch.zeros_like(k), m + s.exp() * torch.randn(n, M.SIZE, device=dev, generator=gen)

    def most_likely(self, d, second=False):
        k = torch.full((len(d['kind']),), 3, device=d['kind'].device) if second else d['kind'].argmax(1)
        return k, torch.zeros_like(k), self._of(d, k)[0]

    def log_prob(self, d, k, c, x):
        m, s, q = self._of(d, k)
        return q + ((-.5 * ((x - m) / s.exp()).square() - s - .5 * math.log(2 * math.pi)) * self.use4[k]).sum(-1)

    def entropies(self, d, a):
        g = (d['log_std'][:, :, 0] + .5 * math.log(2 * math.pi * math.e))
        p, two = d['kind'].exp(), a[0] == 3
        first = (p * (g * self.use4[None, :3]).sum(-1)).sum(-1)
        return torch.where(two, 0., -(p * d['kind']).sum(-1)), torch.where(two, (g[:, 0] * self.use4[3]).sum(-1), first)

    def kl(self, a, b, act):
        v = (2 * a['log_std'][:, :, 0]).exp()
        e = b['log_std'][:, :, 0] - a['log_std'][:, :, 0] + (v + (a['mean'][:, :, 0] - b['mean'][:, :, 0]).square()) / (2 * (2 * b['log_std'][:, :, 0]).exp()) - .5
        p, two = a['kind'].exp(), act[0] == 3
        choice = torch.where(two, 0., (p * (a['kind'] - b['kind'])).sum(-1))
        return choice + torch.where(two, (e[:, 0] * self.use4[3]).sum(-1), (p * (e * self.use4[None, :3]).sum(-1)).sum(-1)), choice


A.HEADS.setdefault('event', lambda width, pitch=False, std=.5: Head(width, pitch, std))


class Actor(A.Actor):
    def __init__(self, seed=0):
        super().__init__(52 + EXTRA, seed=seed, head='event')

    use = property(lambda self: self.head.use4)

    def draw(self, obs, gen=None, second=False):
        return self.head.draw(self.dist(obs), gen, second)

    def most_likely(self, obs, second=False):
        return self.head.most_likely(self.dist(obs), second)


def observe(s, second, ir, opening, state, left, p=None, v=None, a=None):
    """The same numbers for both decisions: actor5.observe (own pose, speed, acceleration, object, exit, outline of the board, limits) and phase, beam, opening, state of the fingers, time left.
    Second decision: p, v, a [N, 4] as measured; the object is where the gripper is (5 cm ahead of the TCP: gives the frame the direction it has in the approach, object -> gripper = backwards)."""
    if second:
        o = torch.cat((p[:, :2] + .05 * T.unit(p[:, 3]), s['obj'][:, 2:]), 1)
        s = s | dict(p0=p, v0=v, a0=a, obj=o)
    n = len(s['top'])
    f = lambda x: torch.as_tensor(x, device=s['top'].device, dtype=torch.float32).expand(n)
    return torch.cat((A.observe(s), torch.stack((f(float(second)), f(ir), f(opening), f(state) / 2, f(left) / K.LONGEST, f(left) * float(second) / K.LONGEST), 1)), 1)


# ------------------------------------------------------------------ the two curves
def first_curve(s, kind, x):
    """-> reference p, v, a, j [N, TT, 5] at .01, .02 .. s for the case that nothing is ever held, planned grasp tg [N], fine [N], end without a hold [N] (ticks)."""
    N, y, dev = len(x), T.to_plan(x), x.device
    still = s['v0'][:, :2].norm(dim=-1) < K.STILL
    TT = int(K.LONGEST * 100) + 100
    R, tg, fine = [torch.zeros(N, TT, 5, device=dev) for _ in range(4)], torch.ones(N, device=dev), torch.zeros(N, dtype=torch.bool, device=dev)
    t = K.DT * torch.arange(1, TT + 1, device=dev)[None]
    for k in range(3):
        for st in (False, True):
            i = ((kind == k) & (still == st)).nonzero()[:, 0]
            if not len(i):
                continue
            q, was = C.tile(s, i), K.SPLINE
            K.SPLINE = 'cut'                                                 # acceleration 0 at the planned grasp; the leaving part of the curve is thrown away
            try:
                m, g, *_ = T.curve(k, y[i], q, st)
            finally:
                K.SPLINE = was
            ok = (m.r[:, :g].amax(1) <= 1.001) & torch.isfinite(m.c[:, :g]).flatten(1).all(1) & (m.t[:, g] < K.LONGEST - 4.)
            P, V, tq = m.P[:, g], m.V[:, g], m.t[:, g:g + 1]
            tt = t.expand(len(i), TT)
            z = list(m.sample(torch.minimum(tt, tq)))
            late, u = tt > tq, (tt - tq).clamp_min(0)
            w = (u - GLIDE).clamp(0, SLOW)[..., None]
            c = M.quintic(0 * P, V, 0 * V, V * SLOW / 2, 0 * V, 0 * V, torch.full_like(tq[:, 0], SLOW))
            b = M.poly(c, w[..., 0])
            on, end = (u <= GLIDE)[..., None], (u >= GLIDE + SLOW)[..., None]
            f = [P[:, None] + V[:, None] * u.clamp_max(GLIDE)[..., None] + torch.where(on, 0., b[0]), torch.where(on, V[:, None], torch.where(end, 0., b[1])), torch.where(on | end, 0., b[2]), torch.where(on | end, 0., b[3])]
            for r, a_, b_ in zip(R, z, f):
                r[i] = torch.where(late[..., None], b_, a_)
            tg[i], fine[i] = tq[:, 0], ok
    p0 = torch.nn.functional.pad(s['p0'], (0, 1))
    R[0] = torch.where(fine[:, None, None], R[0], p0[:, None])
    for r in R[1:]:
        r *= fine[:, None, None]
    tg = torch.where(fine, tg, 1.)
    return R, tg, fine, torch.where(fine, ((tg + TIMEOUT) * 100).round().long(), 2)


def second_curve(s, x, p, v, a, t0):
    """Leaving from the reference state p, v, a [N, 5] at the time t0 [N] s. -> Motion (time 0 = t0), end [N] s from t0, ok."""
    y, N = T.to_plan_free(x), len(x)
    lin, log = lambda q, r: r[0] + (r[1] - r[0]) * (q + 1) / 2, lambda q, r: r[0] * (r[1] / r[0]) ** ((q + 1) / 2)
    norm = lambda d: d / d.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    via, e, c, ex, vm = y[:, 2 * M.VIA:3 * M.VIA], y[:, T.E0:], p[:, :2], s['region'], s['v_max']
    cap, zero = torch.minimum(torch.full_like(vm, M.TOP), .9 * vm), torch.zeros_like(vm)
    lp = c + log(via[:, 0], M.RADIUS_OUT)[:, None] * T.unit(T.angle(ex - c) + math.pi * via[:, 1])
    P, V, prev = [p], [v], p[:, 3]
    for place, way, q, i, half in ((lp, norm(norm(lp - c) + norm(ex - lp)), via, (3, 4, 5, 2), .5), (ex, norm(ex - lp), e, (0, 1, 2, 4), 1.)):
        head = T.angle(way) + math.pi / 2 * q[:, i[1]]
        prev = prev + T.wrap(p[:, 3] + math.pi * q[:, i[2]] * half - prev)
        P.append(torch.cat((place, (s['top'] + lin(q[:, i[3]], (.12, .45)))[:, None], prev[:, None], zero[:, None]), 1))
        V.append(torch.cat(((lin(q[:, i[0]], (.15, 1.)) * cap)[:, None] * T.unit(head), torch.zeros(N, 3, device=x.device)), 1))
    slow = torch.stack([1 + (M.SLOWEST - 1) * (q + 1) / 2 for q in (via[:, 7], e[:, 5])], 1)
    m = M.build(torch.stack(P, 1), torch.stack(V, 1), a, M.limits(vm), slow)
    te = C.over(m, s, zero)
    return m, te, m.ok & torch.isfinite(m.c).flatten(1).all(1) & (t0 + te < K.LONGEST)


class Episode:
    """References and decisions of N episodes; knows nothing of the simulator. tick n = 0, 1 ..: the reference of tick n is R[..][:, n]; `hold` is asked behind the tick."""

    def __init__(self, s, actor, gen=None, sure=False, first=None):
        self.s, self.actor, self.gen, self.sure, self.N = s, actor, gen, sure, len(s['top'])
        z = torch.zeros(self.N, device=s['top'].device)
        self.o1 = observe(s, False, z, z + 1, z, z + K.LONGEST)
        with torch.no_grad():
            self.k, _, self.x1 = first or (actor.most_likely(self.o1) if sure else actor.draw(self.o1, gen))
            self.R, self.tg, self.fine, self.end = first_curve(s, self.k, self.x1)
        self.hold = torch.full_like(self.end, -1)                            # tick behind which the leaving begins
        self.good = torch.ones_like(self.fine)                               # the leaving could be planned
        self.o2, self.x2 = torch.zeros(self.N, 52 + EXTRA, device=z.device), torch.zeros(self.N, M.SIZE, device=z.device)
        self.calls = 0

    def behind(self, n, event, measured):
        """event [N]: held now. measured: p, v, a [N, 4], ir, opening (share of the open one), state of the fingers."""
        i = (event & self.fine & (self.hold < 0) & (n < self.end - 1)).nonzero()[:, 0]
        if not len(i):
            return
        q, t0 = C.tile(self.s, i), torch.full((len(i),), (n + 1) * K.DT, device=i.device)
        with torch.no_grad():
            o = observe(q, True, *(measured[h][i] for h in ('ir', 'opening', 'state')), K.LONGEST - t0, *(measured[h][i] for h in ('p', 'v', 'a')))
            _, _, x = self.actor.most_likely(o, True) if self.sure else self.actor.draw(o, self.gen, True)
            p, v, a = (r[i, n] for r in self.R[:3])
            m, te, ok = second_curve(q, x, p, v, a, t0)
        self.o2[i], self.x2[i], self.hold[i], self.good[i] = o, x, n, ok
        self.calls += 1
        L = self.R[0].shape[1] - n - 1
        z = m.sample(K.DT * torch.arange(1, L + 1, device=i.device)[None].expand(len(i), L))
        for r, u in zip(self.R, z):                                          # where no leaving fits, the gripper slows down as without a hold
            r[i, n + 1:] = torch.where(ok[:, None, None], u, r[i, n + 1:])
        self.end[i] = torch.where(ok, n + 1 + (te * 100).round().long(), self.end[i])

    def plan(self):
        """As trajectory.plans, for geometry.costs: the sections end and begin at the hold (planned grasp + 0.3 s without one)."""
        th = torch.where(self.hold >= 0, (self.hold + 1) * K.DT, self.tg + .3)
        T_ = int(self.end.max())
        return dict(R=[r[:, :T_] for r in self.R], ticks=self.end, fine=self.fine, tg=th - .3, hold=th)


# ------------------------------------------------------------------ reward of both decisions
def rewards(ep, j):
    """j: judge5 of the executed references. -> total [N] (first decision), second [N], reached [N], parts, geometry."""
    P, W = ep.plan(), K.W
    geo = G.costs(P, ep.s)
    r, part = reward(j, P, geo)
    reached = ep.hold >= 0
    never = ep.fine & ~reached                                               # nothing is saved by not holding: time and jerk as for the longest and roughest
    part = dict(part)
    for k, v in dict(time=-W['time'] * K.LONGEST, jerk=-W['jerk'], yaw=-W['yaw']).items():
        part[k] = torch.where(never, v, part[k])
    bad = ep.fine & reached & ~ep.good                                        # held, but the leaving breaks the limits: as bad as an approach that does
    for k in part:
        part[k] = torch.where(bad, 0., part[k])
    part['not_allowed'] = torch.where(ep.fine & ~bad, 0., WORST)
    total = sum(part.values())
    # what was settled when the second decision was made
    B = dict(P, ticks=torch.where(reached, ep.hold + 1, 1))
    g0 = G.costs(B, ep.s)
    J, on = P['R'][3].square(), torch.arange(P['R'][3].shape[1], device=DEV)[None] < B['ticks'][:, None]
    sat = lambda x, k: -W[k] * x / (x + W[k + '_half'])
    before = sat(g0['rear'], 'rear') + sat(g0['deep'], 'deep') + sat(g0['back_approach'] + g0['back_grasp'], 'back') + sat((J[..., :3].sum(-1) * on).sum(1) * K.DT, 'jerk') + sat((J[..., 3] * on).sum(1) * K.DT, 'yaw') - W['time'] * B['ticks'] * K.DT
    second = torch.where(reached, total - before, 0.)
    return total, second, reached, part, geo


def batch(ep, total, second, reached, group=K.GROUP):
    """Rows for actor5.update: first decisions of all, second ones of those that held. Advantage: minus the mean of the other motions of the start (second: of those that held; alone: of all)."""
    n = len(total)
    a1 = A.advantage(total.view(-1, group)).reshape(-1)
    m, r2 = reached.float().view(-1, group), (second * reached).view(-1, group)
    others = (m.sum(1, keepdim=True) - m)
    a2 = second - torch.where(others > 0, (r2.sum(1, keepdim=True) - r2) / others.clamp_min(1), second[reached].mean() if reached.any() else 0.).reshape(-1)
    i = reached.nonzero()[:, 0]
    return dict(o=torch.cat((ep.o1, ep.o2[i])), k=torch.cat((ep.k, torch.full((len(i),), 3, device=DEV))), c=torch.zeros(n + len(i), dtype=torch.long, device=DEV), x=torch.cat((ep.x1, ep.x2[i])), a=torch.cat((a1, a2[i])))


# ------------------------------------------------------------------ physics
class World(T5.World):
    """The simulator of all trainings before; only the loop differs: behind every tick those that hold are asked for the leaving. Nothing is reset."""

    def play(self, s, ep):
        import gripper as Q
        import judge5
        import pose as Po
        from map_provider import OracleMap
        N, back, five, c = self.N, self.back, lambda x: torch.nn.functional.pad(x, (0, 5 - x.shape[-1])), self.cfg
        grip, z = Q.GripperControl(c, N, DEV), torch.zeros(N, device=DEV)
        m = OracleMap(s['centre'], s['tyaw'], s['half'], s['top'], s['thick'])
        back.reset(torch.ones(N, dtype=torch.bool, device=DEV), five(s['p0']), five(s['v0']), s)
        ir, prev, S, V = z.bool(), (back.p.clone(), back.q.clone()), [], []
        n, L, cut = 0, 0, torch.tensor([1., 1., 0., 0., 0.], device=DEV)
        with torch.no_grad():
            while n < int(ep.end.max()) + 100:
                late = (n - (ep.end - 1)).clamp_min(0)[:, None]                # behind the end: straight on for one more second (judge5)
                r, i = torch.arange(N, device=DEV), (ep.end - 1).clamp_max(ep.R[0].shape[1] - 1)
                now = min(n, ep.R[0].shape[1] - 1)
                pe, ve = ep.R[0][r, i], ep.R[1][r, i] * cut
                Pr = torch.where(late > 0, pe + .01 * late * ve, ep.R[0][:, now])
                Ve, Ac, Je = torch.where(late > 0, ve, ep.R[1][:, now]), torch.where(late > 0, 0., ep.R[2][:, now]), torch.where(late > 0, 0., ep.R[3][:, now])
                back.advance(Pr, Ve, Ac, grip.tick(ir, back.q.mean(-1)))
                ir = z.bool()
                for pp, qq in ((back.p, back.q), ((back.p + prev[0]) / 2, (back.q + prev[1]) / 2)):
                    a, b = Po.ir_segment(pp, qq)
                    ir = ir | Q.segment_cylinder(a, b, back.obj_p, back.obj_axis, s['d'] / 2, s['h']) | Q.segment_board(a, b, m)
                prev = back.p.clone(), back.q.clone()
                V.append(back.v[:, :4].clone())
                S.append([q.clone() for q in (back.p, back.v, back.q, ir, grip.state.to(torch.uint8), back.obj_p, back.held(), back.contact_max, Pr, Je)])
                op = Q.opening(back.q.mean(-1))
                fits = (op - s['d'] > -c.open_tol) & (op - s['d'] < c.open_tol_hi)
                acc = (V[-1] - V[max(0, len(V) - 6)]) / (.01 * max(1, min(5, len(V) - 1)))      # mean of 0.05 s
                ep.behind(n, (grip.state == 2) & fits, dict(p=back.p[:, :4], v=V[-1], a=acc.clamp(-10, 10), ir=ir.float(), opening=op / Q.opening(torch.tensor(Q.TRAVEL, device=DEV)), state=grip.state.float()))
                n += 1
        O = {q: torch.stack([x[i] for x in S], 1) for i, q in enumerate(('p', 'v', 'q', 'ir', 'state', 'obj', 'held', 'contact', 'pref', 'jref'))}
        return {q: v.to(DEV) for q, v in judge5.judge(dict(O, end=ep.end), s, c).items()}, O
