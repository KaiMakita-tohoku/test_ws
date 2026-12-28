"""Stage 13: shallow without slowing down. Both begin with G2 of stage 12.

  R1  both costs of the intrusion (time, depth) doubled
  R2  R1 + up to 2 for the speed kept through the grasp, paid once with the success of the proxies

  python far_flow.py train         # R1, then R2, in one process: 8,192 lanes = 1,024 starts x 8 -> results/stage13/{R1,R2}
  python far_flow.py validate; python far_flow.py final        # or: pipeline
  python far_flow.py wide          # diagnosis from behind: ways drawn from a wide range against those of G2, the best ones repeated in other lanes -> results/stage13/wide.json

Speed kept (v_flow, from the gripper's own motion, 0.01 s): three sections, 0.3 s before the beam reacts | until the hold is confirmed by the opening | 0.5 s after. u: direction of (mean velocity of the first +
mean velocity of the last section). Value of a section: the lowest mean velocity over 0.1 s along u; v_flow: the lowest of the three. So a short acceleration at the hold earns nothing, a stop or a turn back earns
nothing, a curve costs the cosine of half its angle. No penalty for slow grasps: the least is 0."""
import argparse
import copy
import json
import subprocess
import sys
import math
import time
from dataclasses import replace

import torch
import torch.nn as nn

import far_d4 as D4
import far_d5 as D5
import far_eval as FE
import far_g as S
import far_train4 as F
from far_config import HERE, run_info
from far_d4 import CONT, NONE, ONE, TWO, GlobalEnv  # noqa: F401
from trajectory import rot2, wrap

DEV = F.DEV
OUT, EP, START = HERE / 'results/stage13', HERE / 'results/ep/stage13', HERE / 'results/stage12/G2/model_5M.pt'
PRE, POST, BLOCK, RING = 30, 50, 10, 300                                    # ticks of 0.01 s
W_FLOW, V_FLOW = 2., .5
REWARD = dict(R0=({}, 0.), R1=(dict(w_in_t=1., w_in_d=1.5), 0.), R2=(dict(w_in_t=1., w_in_d=1.5), W_FLOW))
STOP = 180                                                                  # steps: no episode of stage 12 that ended in success took longer


# ------------------------------------------------------------------ speed kept through the grasp
def kept(P, s, ir, got, e):
    """P [n, L, 2] positions every 0.01 s; indices [n] of the beginning, the beam, the hold, the end. -> v_flow [n]."""
    n, L = P.shape[:2]
    a, t = torch.arange(n, device=P.device), torch.arange(L - BLOCK, device=P.device)[None]
    mean = lambda i, j: (P[a, j] - P[a, i]) / (.01 * (j - i).clamp_min(1))[:, None]
    u = mean(s, ir) + mean(got, e)
    u = u / u.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    v = ((P[:, BLOCK:] - P[:, :-BLOCK]) / (.01 * BLOCK) * u[:, None]).sum(-1)
    low = lambda i, j: v.masked_fill((t < i[:, None]) | (t + BLOCK > j[:, None]), 9.).amin(1)
    x = torch.stack((low(s, ir), low(ir, got), low(got, e)), 1)
    x = torch.where(x > 8, 0., x)                                           # a section shorter than 0.1 s
    return x.amin(1)


def flowing(n):
    """GlobalEnv in n blocks with the same starts that measures v_flow; w_flow: weight of the bonus (0: only measured)."""
    class Flow(D5.tiled(n)):
        w_flow = 0.
        stay = False                                                        # True: a way in is kept until its via states are passed (or cannot be reached any more); no later decision about it
        behind = False                                                      # diagnosis: starts within 45 deg of straight behind the table

        def _start(self, s, K=32):
            if not self.behind:
                return super()._start(s, K)
            keep, self.cfg, s['edge_n'] = (self.cfg, s['edge_n']), replace(self.cfg, fan0=45.), -s['edge_n']
            out = super()._start(s, K)
            self.cfg, s['edge_n'] = keep
            return out

        def bound(self):
            """Lanes whose way in may not be given up now."""
            return self.via_on & ~self.was_held & ~self.first & self.stay        # stay: True, False or one value per lane

        def set_global(self, g, where=None):
            super().set_global(torch.cat((torch.where(self.bound()[:, None], float(D4.KEEP), g[:, :1]), g[:, 1:]), -1), where)

        def reset(self, m):
            super().reset(m)
            z = lambda: torch.full((self.N,), -1, dtype=torch.long, device=self.device)
            if not hasattr(self, 'ring'):
                self.ring, self.clock, self.born, self.at_ir, self.at_got, self.flow = torch.zeros(RING, self.N, 2, device=self.device), 0, z(), z(), z(), torch.zeros(self.N, device=self.device)
            self.born, self.at_ir, self.at_got, self.flow = torch.where(m, self.clock, self.born), torch.where(m, -1, self.at_ir), torch.where(m, -1, self.at_got), torch.where(m, 0., self.flow)

        def _tick(self, p, now_ir, got):
            k = self.clock
            self.ring[k % RING] = p[:, :2]
            self.at_ir, self.at_got = torch.where(now_ir, k, self.at_ir), torch.where(got, k, self.at_got)
            due = (self.at_got >= 0) & (self.at_got + POST == k) & (self.at_ir >= 0)
            i = due.nonzero()[:, 0]
            if len(i):
                s = torch.maximum(self.at_ir[i] - PRE, self.born[i])
                fits = k - s < RING
                j = (s[:, None] + torch.arange(RING, device=self.device)).clamp_max(k) % RING
                self.flow[i] = torch.where(fits, kept(self.ring[j, i[:, None]], 0 * s, *((x - s).clamp(0, RING - 1) for x in (self.at_ir[i], self.at_got[i], torch.full_like(s, k)))).clamp_min(0), 0.)      # more than 2 s between beam and hold: nothing kept (the first run of R1 stopped here, index out of range)
            if self.record:                                                 # evaluation only: directions at the beam against the normal of the nearest edge, pointing into the table
                self.S['v_flow'] = self.flow.clone()
                if bool(now_ir.any()):
                    d = p[:, :2] - self.ring[(torch.maximum(torch.full_like(self.born, k - BLOCK), self.born)) % RING, torch.arange(self.N, device=self.device)]
                    n = -self.scene['edge_n']
                    ang = lambda a: wrap(a - torch.atan2(n[:, 1], n[:, 0])).abs() * 180 / math.pi
                    for q, x in dict(move_in=ang(torch.atan2(d[:, 1], d[:, 0])), grip_in=ang(p[:, 3])).items():
                        self.S[q] = torch.where(now_ir, x, self.S.get(q, torch.zeros(self.N, device=self.device)))
            self.clock += 1

        def step_plan(self, plan):
            r, te, tr, info = super().step_plan(plan)
            pay = self.w_flow * (self.flow / V_FLOW).clamp(0, 1) * (info['reason'] == 1)
            info['parts']['flow'] = pay
            return r + pay, te, tr, info
    return Flow


def env_of(c, back, tiles, reward='R0', record=True, behind=False, stay=False):
    w, f = REWARD[reward]
    cls = flowing(tiles)
    cls.w_flow, cls.behind, cls.stay = f, behind, stay
    return cls(replace(c, **w), DEV, back, record=record)


# ------------------------------------------------------------------ diagnosis: wide ways from behind
def wide(n, k, seed):
    """[n, k, 13] global actions: one or two via states, both sides alike, 0.3 .. 2 m from the object and 0 .. 180 deg around it, speed 0 .. the limit in any direction within 90 deg of the smooth passage, all paces,
    grasp yaw and leaving direction within 90 deg of their zero. Nothing depends on the table."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    u = lambda *s: torch.rand(n, k, *s, generator=g, device=DEV)
    x = 2 * u(CONT) - 1
    x[..., [3, 7, 9, 10]] *= .5
    return torch.cat((torch.where(u(1) < .5, float(ONE), float(TWO)), torch.where(u(1) < .5, 1., -1.), x), -1)


def fluent(k):
    return (k['true_success'] > 0) & ~(k['turn_grasp'] > 90) & (k['v_min_grasp'] >= .05)


def rollout(env, seed, P):
    """far_g.run with an end at STOP and the simulated transitions."""
    env.gen.manual_seed(seed), torch.manual_seed(0)
    keep, count = {}, [0]
    f = S.blocks(env, P, keep)

    def fn(e):
        count[0] += e.N
        return f(e)
    with torch.inference_mode():
        X = FE.rollout(env, fn, stop=STOP)
    n = env.N // env.tiles
    B = [{**{k: x[i * n:(i + 1) * n].clone() for k, x in X.items() if x.dim() <= 2 or k in ('track', 'table')}, 'first_kind': keep['g'].view(env.tiles, n, -1)[i, :, 0].cpu()} for i in range(env.tiles)]
    assert all(torch.equal(b['i_key'], B[0]['i_key']) for b in B)
    return B, keep['g'].view(env.tiles, n, -1).cpu(), count[0]


def order(B):
    """Per start the candidates from the best: fluent successes by their depth, then the rest."""
    d = torch.stack([b['depth_max'] + 10. * ~fluent(b) for b in B], 1)
    return d.argsort(1), d


def wide_(a):
    t0, n, T = time.time(), 256, 16
    c = D5.settings(n, T, 13)
    back = FE.backend(c, tiles=T)
    env = env_of(c, back, T, behind=True)
    W = S.frozen(*S.load(env, START)[:2])
    z, g = S.numbers(n, 21), wide(n, 8, 22)
    B, G, n1 = rollout(env, 140001, [*((W, ('draw', i, z)) for i in range(8)), *((W, ('take', g[:, i])) for i in range(8))])
    EP.mkdir(parents=True, exist_ok=True)
    torch.save(dict(B=B, G=G, transitions=n1), EP / 'wide.pt')
    print('WIDE first', n1, round(time.time() - t0), 's', flush=True)
    ar, pick = torch.arange(n), []
    for h in (0, 8):
        o, _ = order(B[h:h + 8])
        pick += [o[:, 0] + h, o[:, 1] + h]                                  # block in which the candidate ran
    A, _, n2 = rollout(env, 140001, [(W, ('take', G[pick[j % 4], ar].to(DEV))) for j in range(T)])
    torch.save(dict(B=B, G=G, A=A, pick=pick, transitions=n1 + n2, seconds=round(time.time() - t0)), EP / 'wide.pt')
    look(a)


def held(a):
    """The candidates of the first run again, but every way kept until it is passed."""
    t0, x = time.time(), torch.load(EP / 'wide.pt', map_location='cpu', weights_only=False)
    c = D5.settings(256, 16, 13)
    env = env_of(c, FE.backend(c, tiles=16), 16, behind=True, stay=True)
    W = S.frozen(*S.load(env, START)[:2])
    H, _, n = rollout(env, 140001, [(W, ('take', x['G'][i].to(DEV))) for i in range(16)])
    torch.save(dict(H=H, transitions=n, seconds=round(time.time() - t0)), EP / 'held.pt')


def look(a=None):
    x = torch.load(EP / 'wide.pt', map_location='cpu', weights_only=False)
    B, A, pick, n = x['B'], x['A'], x['pick'], len(x['B'][0]['i_key'])
    assert float(S.sides(B[0]).min()) >= 134.9
    out = dict(run=run_info(), starts=n, transitions=x['transitions'], seconds=x['seconds'], drawn={}, found={})
    st = lambda C, q: torch.stack([b[q].float() for b in C], 1)
    for j, name in enumerate(('G2', 'wide')):
        C = B[8 * j:8 * j + 8]
        ok, way, fl = st(C, 'true_success') > 0, st(C, 'first_kind') >= ONE, torch.stack([fluent(b) for b in C], 1)
        d = st(C, 'depth_max')
        out['drawn'][name] = dict(success=round(float(ok.float().mean()), 3), fluent=round(float(fl.float().mean()), 3), depth=round(float(d[ok].mean()), 4), below_20=round(float((fl & (d <= .2)).float().mean()), 4), out_of_reach=round(float((st(C, 'g_out_of_reach') > 0)[way].float().mean()), 3), given_up_before_passing=round(float(((st(C, 'g_new') > 0) & (st(C, 'via_passed') == 0))[way].float().mean()), 3), passed=round(float((st(C, 'via_passed') > 0)[way].float().mean()), 3))
        R = {}
        for lim in (.20, .23):
            once = (fl & (d <= lim)).any(1)
            sure = torch.zeros(n, dtype=torch.bool)
            share = []
            for r in (0, 1):                                                # the two best, repeated in four lanes each; the lane of the first run repeats itself and does not count
                p, hit, cnt = pick[2 * j + r], torch.zeros(n), torch.zeros(n)
                for b in range(4 * 4):
                    if b % 4 == 2 * j + r:
                        use = (p != b).float()
                        hit, cnt = hit + use * (fluent(A[b]) & (A[b]['depth_max'] <= lim)).float(), cnt + use
                q = hit / cnt
                first = fl[torch.arange(n), p - 8 * j] & (d[torch.arange(n), p - 8 * j] <= lim)
                sure |= first & (q >= .75)
                share.append(float(q[first].mean()) if first.any() else 0.)
            R[f'{100 * lim:.0f} cm'] = dict(starts_with_one=round(float(once.float().mean()), 3), confirmed_in_other_lanes=round(float(sure.float().mean()), 3), repeats_that_hold=[round(q, 3) for q in share])
        E = [A[b] for b in range(16) if b % 4 == 2 * j]
        e_ok = torch.stack([fluent(b) for b in E], 1)
        out['found'][name] = dict(R, best_again={q: round(float(st(E, q)[e_ok].mean()), 3) for q in ('depth_max', 'depth_in', 'depth_held', 'jerk_int', 'v_at_hold', 'v_flow', 'move_in', 'side_ir', 'discounted', 'time')}, best_again_fluent=round(float(e_ok.float().mean()), 3))
    w, g = out['found']['wide']['20 cm']['confirmed_in_other_lanes'], out['found']['G2']['20 cm']['confirmed_in_other_lanes']
    out['rule'] = 'the first decision is learned with wide draws if they give a confirmed way of at most 20 cm in 10 % of the starts or more, and in more of them than the ways of G2 (fixed before the measurement)'
    out['learn_first'] = bool(w >= .10 and w > g)
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT / 'wide.json', 'w'), indent=1)
    print('WIDE', json.dumps(out, indent=1), flush=True)


# ------------------------------------------------------------------ before the training: what the rewards prefer
def order_(a, n=1024):
    """Scripted motions and G2 without physics (nothing of the budget), same starts, discount of the training. The three rewards come from the parts of one episode. Then G2 itself: pairs of episodes from the same
    start (8 drawn ways, physics, stage 13 diagnosis if there) that differ in one thing."""
    from far_base import Script
    s = lambda *x, **k: (lambda e: Script(e, *x, **k))
    M = {'smooth pass 0.3 m/s, round (B3)': s('B3', vg=.3), 'smooth pass 0.3 m/s, straight (B0)': s('B0', vg=.3), 'smooth pass 0.15 m/s, straight': s('B0', vg=.15), 'stops, then grasps, round (B2)': s('B2'), 'stops, then grasps, straight (B1)': s('B1'), 'straight in, grasps, stays': s('B1', leave=False),
         'round, grasps, stays': s('B3', leave=False), 'knocks the object': s('B1', off=(.045, 0.)), 'hits the table': s('B1', off=(0., -.12)), 'still': None}
    c = replace(D5.settings(n, 1, mode='geometric'), method='D2A')      # scripts plan by themselves
    out = dict(run=run_info(), scripted={}, pairs={})
    three = lambda k: dict(R0=k['discounted'] - k['d_flow'] - (k['d_in_time'] + k['d_in_depth']) / 2, R1=k['discounted'] - k['d_flow'], R2=k['discounted'])
    T = {}
    for m, f in M.items():
        e = env_of(c, None, 1, 'R2')
        e.gen.manual_seed(FE.SEED), torch.manual_seed(0)
        with torch.inference_mode():
            k = FE.rollout(e, f(e) if f else (lambda x: x.make_plan(torch.zeros(n, 9, device=DEV))))
        T[m] = (k, three(k))
        sd = S.sides(k)
        out['scripted'][m] = dict(success=round(float((k['true_success'] > 0).float().mean()), 3), depth=round(float(k['depth_max'].mean()), 3), v_flow=round(float(k['v_flow'].mean()), 3), turns_back=round(float((k['turn_grasp'] > 90).float().mean()), 3), **{q: {w: round(float(x[g].mean()), 2) for w, g in (('all', sd > -1), ('front', sd < 45), ('behind', sd >= 135))} for q, x in T[m][1].items()})
        print('ORDER', f'{m:38s}', out['scripted'][m], flush=True)
    good, bad = [m for m in M if 'smooth' in m], ['straight in, grasps, stays', 'round, grasps, stays', 'knocks the object', 'hits the table', 'still']
    v = lambda m, q: out['scripted'][m][q]['all']
    out['margin_leaving_above_staying_knocking_still'] = {q: round(min(v(m, q) for m in (*good, 'stops, then grasps, round (B2)', 'stops, then grasps, straight (B1)')) - max(v(m, q) for m in bad), 2) for q in ('R0', 'R1', 'R2')}
    if (EP / 'wide.pt').exists():
        x = torch.load(EP / 'wide.pt', map_location='cpu', weights_only=False)
        B = x['B'] + x['A']
        st = lambda q: torch.stack([b[q].float() for b in B], 1)
        ok, dep, vf, back, stop = st('true_success') > 0, st('depth_max'), st('v_flow'), st('turn_grasp') > 90, st('v_min_grasp') < .05
        extra = st('d_in_time') + st('d_in_depth')
        pay = W_FLOW * (vf / V_FLOW).clamp(0, 1) * (st('reason') == 1) * .998 ** (st('steps') - 1)
        R = dict(R0=st('discounted'), R1=st('discounted') + extra, R2=st('discounted') + extra + pay)

        def pair(A_, B_):
            """Mean over the starts that have both: mean return of A_ - mean return of B_."""
            both = A_.any(1) & B_.any(1)
            mean = lambda r, m: (r * m).sum(1) / m.sum(1).clamp_min(1)
            D = {q: (mean(r, A_) - mean(r, B_))[both] for q, r in R.items()}
            return dict(starts=int(both.sum()), **{q: [round(float(d.mean()), 2), round(float(d.std() / max(len(d), 1) ** .5), 2)] for q, d in D.items()})
        flows = ok & ~back & ~stop
        out['pairs'] = {'keeps its speed (v_flow > .3) - nearly stops': pair(flows & (vf > .3), ok & stop), 'keeps its speed - turns back': pair(flows & (vf > .3), ok & back), 'at most 23 cm - more than 30 cm (both flow)': pair(flows & (dep <= .23), flows & (dep > .30)),
                        'keeps its speed - slow (v_flow < .15, no stop), equal depth +- 3 cm': pair(flows & (vf > .3), flows & (vf < .15) & ((dep - (dep * (flows & (vf > .3))).sum(1, keepdim=True) / (flows & (vf > .3)).sum(1, keepdim=True).clamp_min(1)).abs() < .03)), 'success - failure': pair(ok, ~ok)}
        for q, r in out['pairs'].items():
            print('ORDER pair', q, r, flush=True)
    print('ORDER margin', out['margin_leaving_above_staying_knocking_still'], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT / 'order.json', 'w'), indent=1)


# ------------------------------------------------------------------ training
SIZES, SEED = 14, 150001
BUDGET, HALFWAY, ROLLOUT, LANES = 3_950_000, 2_359_296, 24, 8192            # per method. Of the 11 M the diagnosis took 2.07, the first run of R1 (4.4 M planned) stopped at 2.95 by an error and went on from 2.36. 8,192 lanes x 24 steps = as many samples per update as 4,096 x 48
KLS, OLD = dict(A=.02, B=.06), dict(A=.1, B=.3)                             # first decision, usual and wide: KL of one update; KL since the drawing above which a sample is no longer used
WIDE_STD, HALF = (.5, .5, .5, .25, .5, .5, .5, .25, .5, .25, .25), S.K // 2


def widened(first):
    """The wide distribution: begins with the same means, larger deviations (.2 -> .5 for distances, angles, speeds), both sides nearly alike. Learned like the other."""
    b = S.own_first(first)
    with torch.no_grad():
        b.g_log_std.copy_(torch.tensor(WIDE_STD, device=DEV).log())
        last = [m for m in b.head_g if isinstance(m, nn.Linear)][-1]
        last.weight[4] *= .25
        last.bias[4] *= .25
    return b


class Half(S.Groups):
    """Lanes 0 - 3 of a group draw from A, 4 - 7 from B: exactly half each. The probability that is stored and learned with is that of the distribution the lane was drawn from."""

    def __init__(self, env, A, B, gamma, spread):
        self.B = B
        super().__init__(env, A, gamma, spread)

    def decide(self, o, g):
        due = S.at_first(self.env)
        if not bool(due.any()):
            return g
        wide = torch.arange(self.env.N, device=DEV) >= HALF * self.n
        d = [q.global_dist(o) for q in (self.first, self.B)]
        g2 = [q.sample() for q in d]
        x, lp, par = [torch.where(wide.view(-1, *([1] * (y.dim() - 1))), z, y) for y, z in (g2, [q.log_prob(v) for q, v in zip(d, g2)], [q.params() for q in d])]
        f = self.fresh
        if bool(f.any()):
            assert bool(due[f].all())
            for q, v in dict(policy=o['policy'], via=o['via'], g=x, logp=lp, par=par).items():
                self.slot[q] = v.clone() if q not in self.slot else torch.where(f.view(-1, *([1] * (v.dim() - 1))), v, self.slot[q])
        self.fresh = f & False
        return torch.where(due[:, None], x, g)


class Better(S.Improve):
    """PPO of one of the two distributions on its 4 lanes of every group. A_i = G_i - mean of its other 3 (the same distribution: the mean depends on it, not on the draw).
    A sample was drawn up to four updates ago by pi_old. The clipped ratio is that against the policy at the beginning of this update, pi_0, so that it starts at 1; what lies between is corrected by the weight
    pi_0 / pi_old, at most 2, and a sample whose KL(pi_old || pi_0) is above `old` is left out."""

    def __init__(self, first, clip, entropy, kl, old):
        super().__init__(first, clip, entropy)
        self.kl, self.old = kl, old

    def __call__(self, D):
        from tensordict import TensorDict
        A = S.others(D['G'])
        o = TensorDict(dict(policy=D['policy'], via=D['via']), batch_size=A.shape, device=DEV).flatten(0, 1)
        D = {k: v.flatten(0, 1) for k, v in D.items()}
        with torch.no_grad():
            d = self.first.global_dist(o)
            p0, l0, since = d.params(), d.log_prob(D['g']), d.kl_from(D['par'])
        w = (l0 - D['logp']).exp()
        use = since <= self.old
        w = w.clamp_max(2.) * use
        spread = A.std()
        a, stat, c, refused = A.flatten() / spread.clamp_min(1e-6), {}, 0, 0
        n = len(a) // HALF
        lanes = torch.arange(HALF, device=DEV)
        for i in (x for _ in range(S.EPOCHS) for x in torch.randperm(n, device=DEV).chunk(S.PARTS)):
            i = (i[:, None] * HALF + lanes).flatten()
            d = self.first.global_dist(o[i])
            q = (d.log_prob(D['g'][i]) - l0[i]).exp()
            loss = (w[i] * torch.maximum(-a[i] * q, -a[i] * q.clamp(1 - self.clip, 1 + self.clip))).sum() / w[i].sum().clamp_min(1) - self.entropy * d.entropy().mean()
            assert math.isfinite(float(loss.detach())), 'not finite'
            for z in self.opt.param_groups:
                z['lr'] = self.lr
            old = [p.detach().clone() for p in self.par], copy.deepcopy(self.opt.state_dict())
            self.opt.zero_grad(), loss.backward()
            nn.utils.clip_grad_norm_(self.par, 1.)
            self.opt.step()
            with torch.no_grad():
                k = float(self.first.global_dist(o).kl_from(p0).mean())
                if not k <= 1.5 * self.kl:
                    [p.copy_(z) for p, z in zip(self.par, old[0])]
                    self.opt.load_state_dict(old[1])
                    self.lr, refused = max(1e-7, self.lr / 2), refused + 1
                    if refused == 6:
                        break
                    continue
            self.lr = min(1e-3, self.lr * 1.2) if k < self.kl / 2 else self.lr
            c, self.steps = c + 1, self.steps + 1
            stat['clipped'] = stat.get('clipped', 0.) + float(((q.detach() - 1).abs() > self.clip).float().mean())
        self.updates += 1
        with torch.no_grad():
            kl = float(self.first.global_dist(o).kl_from(p0).mean())
        kind = D['g'][:, 0].round().long()
        return dict(kl=kl, lr=self.lr, steps=c, refused=refused, clipped=stat.get('clipped', 0.) / max(c, 1), kl_since_drawing=float(since.mean()), left_out=float(1 - use.float().mean()), weight=float(w[use].mean()) if bool(use.any()) else 0., effective=float(w.sum() ** 2 / w.square().sum().clamp_min(1e-6) / len(w)),
                    old_ratio_outside=float(((l0 - D['logp']).exp() - 1).abs().gt(self.clip).float().mean()), spread=float(spread), returned=float(D['G'].mean()), true=float(D['true'].float().mean()), none=float((kind == NONE).float().mean()), std=[round(float(x), 3) for x in self.first.g_log_std.exp()])


class Rest(S.Rest):
    """PPO of the 10 Hz part etc.; a decision that is bound to keep its way is no sample."""

    def act_with(self, env, o, groups):
        b = env.bound().clone()
        a = super().act_with(env, o, groups)
        self.buf[-1]['on'] = self.buf[-1]['on'] & ~b
        return a


def load(env, path):
    """-> dict(A=..., B=...): networks for far_g.blocks with the usual or the wide first decision."""
    alg, first, ck = S.load(env, path)
    b = widened(first)
    if 'wide' in ck:
        b.load_state_dict(ck['wide'])
    a = S.frozen(alg, first)
    b.eval().requires_grad_(False)
    return dict(A=a, B=dict(a, first=b))


def train(a):
    c = F.config(**{**F.STAGE9, 'seed': SIZES, 'num_envs': LANES, 'rollout': ROLLOUT})
    for m in ('R1', 'R2'):
        assert not (OUT / m).exists() or not any((OUT / m).iterdir()) or (OUT / m / 'model_half.pt').exists() and not (OUT / m / 'end.json').exists(), f'{m} is not empty'
    t0 = time.time()
    back = FE.backend(c, tiles=S.K)
    start_up = time.time() - t0
    for m in ('R1', 'R2'):
        learn(m, c, back, start_up)
        torch.cuda.empty_cache()


def learn(method, c, back, start_up):
    from types import SimpleNamespace
    out, n0 = OUT / method, c.num_envs // S.K
    out.mkdir(parents=True, exist_ok=True)
    env = env_of(replace(c, mix=(.2, .2)), back, S.K, method, record=False, stay=True)
    alg, A, ck = S.load(env, START)
    B = widened(A)
    L = Rest(alg, env.cfg, ck['learner']['lr'])
    L.opt.load_state_dict(ck['learner']['opt']), L.opt_q.load_state_dict(ck['learner']['opt_q'])
    twin = SimpleNamespace(actor=copy.deepcopy(A), critic=copy.deepcopy(alg.critic)), copy.deepcopy(A), copy.deepcopy(B)
    begin = lambda: dict(A=Better(A, c.clip, c.entropy, KLS['A'], OLD['A']), B=Better(B, c.clip, c.entropy, KLS['B'], OLD['B']))
    I = begin()
    env.cfg.save(out / 'config.json')
    json.dump(dict(**run_info(), method=method, reward=REWARD[method], v_flow=V_FLOW, start=str(START), starts=n0, usual=HALF, wide=S.K - HALF, wide_std=WIDE_STD, kl=KLS, left_out_above=OLD, keeps_its_way=True, mix=[.2, .2], sizes=SIZES, seed=SEED, start_up_s=round(start_up)), open(out / 'run.json', 'w'), indent=1)
    json.dump(dict(budget=BUDGET), open(out / 'settings.json', 'w'))
    n, it, used, stop, per, t0, checked = 0, 0, 0, 'budget', c.rollout * c.num_envs, time.time(), False
    first_run = None
    if (out / 'model_half.pt').exists():                                    # goes on from the middle, as every run does after its evaluation there: groups and the optimisers of the first decision begin anew
        rows = [json.loads(l) for l in open(out / 'log.jsonl')]
        (out / 'log.jsonl').rename(out / 'log_first_run.jsonl')
        first_run = [q for q in rows if q['transitions'] <= HALFWAY]
        ck = torch.load(out / 'model_half.pt', map_location=DEV, weights_only=False)
        alg.actor.load_state_dict(ck['alg']['actor_state_dict']), alg.critic.load_state_dict(ck['alg']['critic_state_dict']), A.load_state_dict(ck['first']), B.load_state_dict(ck['wide'])
        L.opt.load_state_dict(ck['learner']['opt']), L.opt_q.load_state_dict(ck['learner']['opt_q'])
        L.lr, n, it, used, checked = ck['learner']['lr'], ck['transitions'], len(first_run), first_run[-1]['transitions_used'], True
        assert n == HALFWAY
    log, ev = open(out / 'log.jsonl', 'w'), open(out / 'eval.jsonl', 'a')
    for q in first_run or []:
        log.write(json.dumps(q) + '\n')

    def save(name):
        torch.save(dict(alg=dict(actor_state_dict=alg.actor.state_dict(), critic_state_dict=alg.critic.state_dict()), first=A.state_dict(), wide=B.state_dict(), learner=dict(opt=L.opt.state_dict(), opt_q=L.opt_q.state_dict(), lr=L.lr), method=method, transitions=n), out / name)

    def check():
        """The policy alone (mean actions), both first decisions, 512 starts each."""
        rng = torch.cuda.get_rng_state()
        for x, y in ((twin[0].actor, alg.actor), (twin[0].critic, alg.critic), (twin[1], A), (twin[2], B)):
            x.load_state_dict(y.state_dict())
        w = S.frozen(twin[0], twin[1])
        twin[2].eval().requires_grad_(False)
        X, _, k = rollout(env_of(c, back, S.K, stay=True), S.SEED_VAL, [(w, 'mode')] * 4 + [(dict(w, first=twin[2]), 'mode')] * 4)
        torch.cuda.set_rng_state(rng)
        R = {q: S.show({z: v[:512] for z, v in X[i].items()}) for q, i in (('A', 0), ('B', 4))}
        ev.write(json.dumps(dict(transitions=n, level='L4', evaluated_transitions=k, **R, success=R['A']['all']['success'], grasp=R['A']['all']['success'])) + '\n'), ev.flush()
        for q, r in R.items():
            for w in ('all', 'front', 'behind'):
                print(f'EVAL {method} {n / 1e6:.2f}M {q} {w:6s}', {i: r[w][i] for i in ('success', 'depth', 'depth_held', 'jerk', 'hold_speed', 'turns_back', 'stops', 'fluent', 'from_the_side', 'ways')}, flush=True)
        return max(r['all']['success'] for r in R.values())
    env.gen.manual_seed(SEED + n), torch.manual_seed(SEED + n)
    with torch.inference_mode():
        Q = Half(env, A, B, c.gamma, c.rollout)
        Q.total, Q.used = n, used
    while n + per <= BUDGET:
        t1, acc, cnt, flow = time.time(), {}, torch.zeros(len(S.REASONS), dtype=torch.long, device=DEV), torch.zeros(3, device=DEV)
        with torch.inference_mode():
            for _ in range(c.rollout):
                act = L.act_with(env, env.get_observations(), Q)
                r, te, _, info = env.step_plan(env.make_plan(act))
                won = Q.active & (info['reason'] == 1)
                flow += torch.stack((won.sum(), (env.flow * won).sum(), (info['parts']['flow'] * won).sum()))
                ran = Q.active.clone()
                m = Q.after(r, te, info)
                L.result(r, te, m)
                cnt += torch.bincount(info['reason'][ran & te], minlength=len(S.REASONS))
                for k, x in info['parts'].items():
                    acc['r_' + k] = acc.get('r_' + k, 0) + float((x * m).sum() / m.sum().clamp_min(1)) / c.rollout
            L.finish(env)
        torch.cuda.synchronize()
        t2 = time.time()
        assert len(L.al) == Q.used - used
        rest, used, D = {k: float(v) for k, v in L.update().items()}, Q.used, Q.take()
        mine = {}
        if D is not None and len(D['G']) >= 64:
            for q, s in (('A', slice(0, HALF)), ('B', slice(HALF, S.K))):
                mine.update({f'{q}_{k}': v for k, v in I[q]({k: v[:, s].clone() for k, v in D.items()}).items()})
            mine['groups'] = len(D['G'])
        torch.cuda.synchronize()
        n, it, cnt, flow = n + per, it + 1, cnt.tolist(), flow.tolist()
        tot, sec = max(sum(cnt[1:]), 1), time.time() - t1
        row = dict(transitions=n, transitions_used=Q.used, level='L4', seconds=round(time.time() - t0, 1), episodes=tot, **{q: cnt[j] / tot for j, q in enumerate(S.REASONS) if j}, true_success=mine.get('A_true', 0.), episode_discounted=mine.get('A_returned', 0.), v_flow=flow[1] / max(flow[0], 1), bonus=flow[2] / max(flow[0], 1), updates_first=I['A'].updates, updates_rest=it,
                   throughput=per / sec, collect_s=t2 - t1, update_s=time.time() - t2, vram_mb=torch.cuda.memory_reserved() / 2 ** 20, gpu_used_mb=(torch.cuda.mem_get_info()[1] - torch.cuda.mem_get_info()[0]) / 2 ** 20, **acc, **mine, **{'rest_' + k: v for k, v in rest.items()}, lr=L.lr)
        log.write(json.dumps(row) + '\n'), log.flush()
        print(method, n, {q: round(row[q], 3) for q in ('success', 'v_flow', 'groups', 'A_returned', 'B_returned', 'A_kl', 'B_kl', 'A_clipped', 'B_clipped', 'A_old_ratio_outside', 'A_kl_since_drawing', 'B_kl_since_drawing', 'A_left_out', 'B_left_out', 'A_effective', 'rest_kl', 'rest_value_explained', 'throughput', 'gpu_used_mb') if q in row}, flush=True)
        if not checked and n >= HALFWAY:
            checked = True
            save('model_half.pt')
            s = check()
            if s < .93:
                stop = f'success {s} on the validation starts'
                break
            with torch.inference_mode():                                    # the simulator was shared: groups begin anew
                t, u = Q.total, Q.used
                Q = Half(env, A, B, c.gamma, c.rollout)
                Q.total, Q.used = t, u
            I = begin()
            env.gen.manual_seed(SEED + n), torch.manual_seed(SEED + n)
    save('model.pt')
    json.dump(dict(transitions=n, transitions_used=Q.used, seconds=round(time.time() - t0), stopped_by=stop, updates_rest=it, steps_rest=it * c.epochs * c.minibatches), open(out / 'end.json', 'w'))
    print('finished', method, open(out / 'end.json').read(), flush=True)


# ------------------------------------------------------------------ validation, final
GOAL = dict(S.GOAL, hold_speed_front=('front', '>=', .33))


def goals(s):
    r = {}
    for q, (w, op, x) in GOAL.items():
        v = s[w]['depth' if q.startswith('depth') else 'hold_speed' if q.startswith('hold') else q]
        r[q] = dict(value=v, goal=f'{op} {x}', reached=v >= x if op == '>=' else v <= x, short=round(max(0., (x - v) / x if op == '>=' else (v - x) / x), 4))
    return r


def show(k):
    s, sd, ok = S.show(k), S.sides(k), k['true_success'] > 0
    for w, m in (('all', sd > -1), ('front', sd < 45), ('side', (sd >= 45) & (sd < 135)), ('behind', sd >= 135)):
        q = m & ok
        way = m & (k['first_kind'] >= ONE)
        s[w].update(v_flow=round(float(k['v_flow'][q].mean()), 3), grip_in=round(float(k['grip_in'][q].mean()), 1), move_in=round(float(k['move_in'][q].mean()), 1), along_the_edge=round(float(((k['move_in'][q] > 60) & (k['move_in'][q] < 120)).float().mean()), 3), passed=round(float((k['via_passed'][way] > 0).float().mean()), 3))
    return s


def tables(X, ref):
    T = {q: show(k) for q, k in X.items()}
    return dict(table=T, goals={q: goals(s) for q, s in T.items()}, against={q: S.gain(k, X[ref]) for q, k in X.items() if q != ref and len(k['i_side']) == len(X[ref]['i_side'])}, against_note=f'minus {ref}; gain: the reward of stages 1 - 12, no goal of this training')


def prints(tag, out):
    for q, r in out['table'].items():
        for w in ('all', 'front', 'side', 'behind'):
            print(tag, f'{q:14s} {w:6s}', {i: r[w][i] for i in ('success', 'depth', 'depth_in', 'depth_held', 'jerk', 'hold_speed', 'v_flow', 'turns_back', 'stops', 'fluent', 'from_the_side', 'along_the_edge', 'ways', 'passed', 'discounted')}, flush=True)
        print(tag, 'GOALS', q, sum(v['reached'] for v in out['goals'][q].values()), 'of', len(GOAL), 'short', round(sum(v['short'] for v in out['goals'][q].values()), 4), [k for k, v in out['goals'][q].items() if not v['reached']], flush=True)


def validate(a):
    """1,024 starts of stage 12's validation, 8 blocks. Choice (fixed before the training): among R1, R2 with the usual or the wide first decision, success >= 95 %, the smallest sum of the relative shortfalls of the nine
    goals; no training reward enters."""
    t0, n = time.time(), 1024
    env = env_of(D5.settings(n, S.K, S.SIZES_VAL), FE.backend(D5.settings(n, S.K, S.SIZES_VAL), tiles=S.K), S.K)
    d4, g2 = S.frozen(*S.load(env, D5.MODEL)[:2]), S.frozen(*S.load(env, START)[:2])
    R = {m: load(env, OUT / m / 'model.pt') for m in ('R1', 'R2')}
    P = dict(G2=(g2, 'mode'), G2_keeps=(g2, 'mode'), R1_A=(R['R1']['A'], 'mode'), R1_B=(R['R1']['B'], 'mode'), R2_A=(R['R2']['A'], 'mode'), R2_B=(R['R2']['B'], 'mode'), D4=(d4, 'mode'), D5_E3=(d4, S.e3(n, 14)))
    env.stay = torch.tensor([q[0] == 'R' or q == 'G2_keeps' for q in P], device=DEV).repeat_interleave(n)
    B, _, k = rollout(env, S.SEED_VAL, list(P.values()))
    X = dict(zip(P, B))
    EP.mkdir(parents=True, exist_ok=True)
    torch.save(dict(X=X), EP / 'validate.pt')
    out = dict(run=run_info(), starts=n, rule=validate.__doc__, transitions=k, **tables(X, 'G2'))
    short = {q: round(sum(v['short'] for v in out['goals'][q].values()), 4) for q in P if q[0] == 'R' and out['table'][q]['all']['success'] >= .95}
    out.update(shortfall=short, choice=min(short, key=short.get) if short else None, seconds=round(time.time() - t0))
    json.dump(out, open(OUT / 'validate.json', 'w'), indent=1)
    prints('VALIDATE', out)
    print('CHOICE', out['choice'], short, round(time.time() - t0), 's', flush=True)


def final(a):
    """Common 2,048 starts, 4 blocks: D4, E3, G2, chosen; 8 drawn ways of the chosen model, the best one again in another lane. Those of G2: stage 12."""
    assert not (EP / 'final.pt').exists(), 'the common starts are run once'
    t0, n, name = time.time(), 2048, json.load(open(OUT / 'validate.json'))['choice']
    c = D5.settings(n, 4)
    env = env_of(c, FE.backend(c, tiles=4), 4)
    d4, g2, r = S.frozen(*S.load(env, D5.MODEL)[:2]), S.frozen(*S.load(env, START)[:2]), load(env, OUT / name[:2] / 'model.pt')[name[-1]]
    env.stay = torch.tensor([False, False, False, True], device=DEV).repeat_interleave(n)
    B, _, k = rollout(env, FE.SEED, [(d4, 'mode'), (d4, S.e3(n, None)), (g2, 'mode'), (r, 'mode')])
    X = dict(zip(('D4', 'D5_E3', 'G2', name), B))
    EP.mkdir(parents=True, exist_ok=True)
    torch.save(dict(X=X, name=name), EP / 'final_policies.pt')
    prints('FINAL', tables(X, 'G2'))
    print('FINAL policies', round(time.time() - t0), 's', flush=True)
    env.stay, z, C, g = True, S.numbers(n, 16), [], []
    for h in (0, 4):
        x, y, m = rollout(env, FE.SEED, [(r, ('draw', i, z)) for i in range(h, h + 4)])
        C, g, k = C + x, g + [y], k + m
    i = S.best_of(C)
    b = torch.cat(g)[i, torch.arange(n)].to(DEV)
    j, _ = order(C)
    s = torch.cat(g)[j[:, 0], torch.arange(n)].to(DEV)                      # second choice afterwards: the shallowest that neither stops nor turns back
    A, _, m = rollout(env, FE.SEED, [(r, ('take', q)) for q in (b, b, s, s)])
    two = lambda x, y, first: {q: torch.stack((x[q], y[q]))[first.long(), torch.arange(n)] for q in x}
    torch.save(dict(X=X, C=C, best=two(A[0], A[1], i % 4 == 0), shallow=two(A[2], A[3], j[:, 0] % 4 == 2), name=name, transitions=k + m, seconds=round(time.time() - t0)), EP / 'final.pt')
    compare(a)


def compare(a):
    x = torch.load(EP / 'final.pt', map_location='cpu', weights_only=False)
    old = torch.load(S.EP / 'final.pt', map_location='cpu', weights_only=False)
    X, name = dict(x['X']), x['name']
    X.update({f'{name} drawn': S.mean_of(x['C']), f'{name} best': x['best'], f'{name} shallow': x['shallow']})
    out = dict(run=run_info(), chosen=name, transitions=x['transitions'], seconds=x['seconds'], **tables(X, 'G2'), against_E3=S.gain(X[name], X['D5_E3']), G2_of_stage_12={q: S.show(k) for q, k in (('drawn', S.mean_of(old['R']['G2_5M'])), ('best', old['A']['G2_5M']))},
               as_in_stage_12={q: dict(other_success=round(float((X[q]['true_success'] != old['X'][p]['true_success']).float().mean()), 4), depth=round(float((X[q]['depth_max'] - old['X'][p]['depth_max']).mean()), 4)) for q, p in (('D4', 'D4'), ('D5_E3', 'D5_E3'), ('G2', 'G2_5M'))})
    json.dump(out, open(OUT / 'final.json', 'w'), indent=1)
    prints('FINAL', out)
    for q in ('against', 'against_E3', 'as_in_stage_12'):
        print('FINAL', q, json.dumps(out[q]), flush=True)


def film_policy(env, path, wide_first):
    """Mean action of R1 or R2 for far_film (2,048 lanes, env of flowing(1) with stay)."""
    return S.blocks(env, [(load(env, path)['B' if wide_first else 'A'], 'mode')], {})


def pipeline(a):
    t00, times = time.time(), []
    for x, f in (('train', 'R2/end.json'), ('validate', 'validate.json'), ('final', 'final.json')):
        t = time.time()
        code = subprocess.run([sys.executable, 'far_flow.py', x], stdout=open(OUT / f'{x}.log', 'w'), stderr=subprocess.STDOUT, cwd=HERE).returncode
        times.append(dict(part=x, seconds=round(time.time() - t)))
        print('PIPELINE', times[-1], 'exit', code, flush=True)
        json.dump(dict(parts=times, seconds=round(time.time() - t00)), open(OUT / 'pipeline.json', 'w'), indent=1)
        if code or not (OUT / f).exists():
            raise SystemExit(f'{x} failed')
    print('END', round(time.time() - t00), 's', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('what', choices=('wide', 'held', 'look', 'order', 'train', 'validate', 'final', 'compare', 'pipeline'))
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    globals()[{'wide': 'wide_', 'order': 'order_'}.get(a.what, a.what)](a)
    if a.what in ('wide', 'held', 'train', 'validate', 'final'):
        FE.leave()
