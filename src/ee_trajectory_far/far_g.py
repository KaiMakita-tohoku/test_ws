"""Stage 12: the generator of ways is trained by comparing 8 episodes from the same start. Reward, limits, physics: as before. Both begin with the D4 of stage 9.

  G1  only the first decision of the way in is learned; later decisions, grasp candidate and 10 Hz head stay as they are
  G2  the same + everything else of D4 by the ordinary PPO of far_d4.Learner (grasp candidate, 10 Hz head, later decisions, critic)

  python far_g.py train --method G1        # 5 M simulated transitions, 4,096 lanes = 512 starts x 8 -> results/stage12/G1
  python far_g.py validate                 # other starts than the training and the common 2,048: choice of the model, own candidates, best of 8 -> results/stage12/validate.json
  python far_g.py final                    # common 2,048 starts, chosen model -> results/stage12/final.json
  python far_g.py pipeline                 # all of it

First decision: a network of its own (`first`), a copy of the actor of which only head_g, head_k and the deviations are learned; its trunk and normaliser stand still. So the later decisions of G1 cannot move, and the
probability of a first decision does not depend on the updates of the rest in G2.
Group: 8 lanes with the same start, ways drawn from the distribution being learned (with the 30 % floor of stage 8 on the kinds, which belongs to the drawing distribution and its probability).
A_i = G_i - mean of the other 7, G: discounted return of the whole episode from the rewards of the training (proxies). A group is used once, when all 8 episodes are over; nothing is cut. Groups begin and end at
different times, so a decision may have been drawn one to three updates ago: the ratio is always against the stored probability of the drawing. Lanes that wait for the rest of their group belong to no sample."""
import argparse
import copy
import json
import math
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn as nn

import far_d5 as D5
import far_eval as FE
import far_train4 as F
from far_config import HERE, run_info
from far_d4 import CONT, NONE, ONE, TWO, Learner
from far_env import REASONS

DEV, K, START = F.DEV, 8, D5.MODEL
OUT, EP = HERE / 'results/stage12', HERE / 'results/ep/stage12'
SCENES, BUDGET, MARKS = 512, 5_000_000, (1.25, 2.5, 3.75, 5.)
SIZES, SEED = 12, 120001                                                    # training; validation: sizes 13, starts 130001
SIZES_VAL, SEED_VAL = 13, 130001
KL, EPOCHS, PARTS = .02, 5, 4                                               # first decision: KL of one update against its beginning, passes, minibatches
LEARNED = ('head_g', 'head_k', 'g_log_std')


# ------------------------------------------------------------------ first decision
def own_first(actor):
    """Network of the first decision: gives exactly what the actor gives; only LEARNED can move."""
    f = copy.deepcopy(actor).eval()
    for n, p in f.named_parameters():
        p.requires_grad_(n.startswith(LEARNED))
    return f


def others(G):
    """[groups, 8] -> G_i - mean of the other 7."""
    k = G.shape[1]
    return G - (G.sum(1, keepdim=True) - G) / (k - 1)


def at_first(env):
    return env.decide & env.first & ~env.was_held


class Groups:
    """Book-keeping of the groups while the lanes run. Lane = block * n + start (FarEnv.tiles)."""

    def __init__(self, env, first, gamma, spread=48):
        self.env, self.first, self.gamma = env, first, gamma
        self.n, N, z = env.N // K, env.N, lambda t=torch.float: torch.zeros(env.N, dtype=t, device=env.device)
        self.begin_at = torch.randint(0, spread, (self.n,), device=env.device) if spread else torch.zeros(self.n, dtype=torch.long, device=env.device)
        self.active, self.G, self.age, self.true, self.steps, self.reason = z(torch.bool), z(), z(), z(torch.bool), z(torch.long), z(torch.long)      # active: belongs to a group and its episode still runs
        self.on = torch.zeros(self.n, dtype=torch.bool, device=env.device)   # the group runs
        self.fresh = z(torch.bool)
        self.slot, self.ready, self.k, self.used, self.total = {}, [], 0, 0, 0
        env.reset(torch.ones(N, dtype=torch.bool, device=env.device))
        self._begin((self.begin_at == 0))

    def _begin(self, m):
        """Groups m start now (their lanes have just been reset together)."""
        r = m.repeat(K)
        self.on, self.active, self.fresh = self.on | m, self.active | r, r
        for k in ('G', 'age', 'steps'):
            setattr(self, k, torch.where(r, 0, getattr(self, k)))

    def decide(self, o, g):
        """First decisions of all lanes from `first` (those outside a group are not kept)."""
        due = at_first(self.env)
        if not bool(due.any()):
            return g
        d = self.first.global_dist(o)
        x = d.sample()
        f = self.fresh
        if bool(f.any()):
            assert bool(due[f].all())
            for q, v in dict(policy=o['policy'], via=o['via'], g=x, logp=d.log_prob(x), par=d.params()).items():
                self.slot[q] = v.clone() if q not in self.slot else torch.where(f.view(-1, *([1] * (v.dim() - 1))), v, self.slot[q])
        self.fresh = f & False
        return torch.where(due[:, None], x, g)

    def after(self, r, te, info):
        """After env.step_plan, before any reset. -> lanes whose step counts (for the 10 Hz PPO); resets the lanes that have ended and begins complete groups anew."""
        a = self.active.clone()
        self.G += r * a * self.gamma ** self.age
        self.age, self.steps = self.age + a, self.steps + a
        end = a & te
        self.true, self.reason = torch.where(end, info['true'], self.true), torch.where(end, info['reason'], self.reason)
        self.active = a & ~te
        self.used, self.total, self.k = self.used + int(a.sum()), self.total + self.env.N, self.k + 1
        full = self.on & ~self.active.view(K, self.n).any(0)
        if bool(full.any()):
            by = lambda x: x.view(K, self.n, *x.shape[1:]).transpose(0, 1)[full].clone()      # [group, 8, ...]
            self.ready.append({**{q: by(v) for q, v in self.slot.items()}, 'G': by(self.G), 'true': by(self.true), 'steps': by(self.steps), 'reason': by(self.reason)})
        self.on = self.on & ~full
        new = full | (self.begin_at == self.k)
        self.env.reset(te | new.repeat(K))
        self._begin(new)
        return a

    def take(self):
        S = {q: torch.cat([s[q] for s in self.ready]) for q in self.ready[0]} if self.ready else None
        self.ready = []
        return S


class Improve:
    """PPO of the first decision on complete groups."""

    def __init__(self, first, clip, entropy, lr=1e-5):
        self.first, self.clip, self.entropy, self.lr = first, clip, entropy, lr
        self.par = [p for p in first.parameters() if p.requires_grad]
        self.opt, self.updates, self.steps = torch.optim.Adam(self.par, lr=lr), 0, 0

    def __call__(self, S):
        from tensordict import TensorDict
        n = len(S['G'])
        A = others(S['G'])
        spread = A.std()
        A, o = A / spread.clamp_min(1e-6), TensorDict(dict(policy=S['policy'], via=S['via']), batch_size=[n, K], device=S['G'].device)
        flat = lambda i, x: x[i].flatten(0, 1)
        with torch.no_grad():
            d = self.first.global_dist(o.flatten(0, 1))
            p0 = d.params().view(n, K, -1)
            behind = (d.log_prob(S['g'].flatten(0, 1)).view(n, K) - S['logp']).abs()       # updates since the drawing
        kind, stat, c, refused = S['g'][..., 0].round().long(), {}, 0, 0
        for i in (x for _ in range(EPOCHS) for x in torch.randperm(n, device=A.device).chunk(PARTS)):
            d = self.first.global_dist(flat(i, o))
            r = (d.log_prob(flat(i, S['g'])) - flat(i, S['logp'])).exp()
            a = flat(i, A)
            loss = torch.maximum(-a * r, -a * r.clamp(1 - self.clip, 1 + self.clip)).mean() - self.entropy * d.entropy().mean()
            assert math.isfinite(float(loss)), 'not finite'
            for q in self.opt.param_groups:
                q['lr'] = self.lr
            old = [p.detach().clone() for p in self.par], copy.deepcopy(self.opt.state_dict())
            self.opt.zero_grad(), loss.backward()
            nn.utils.clip_grad_norm_(self.par, 1.)
            self.opt.step()
            with torch.no_grad():                                           # the whole update stays within 1.5 KL of its beginning: a step that leaves is taken back (one step of a new Adam at 1e-4 gave .22)
                k = float(self.first.global_dist(o.flatten(0, 1)).kl_from(p0.flatten(0, 1)).mean())
                if not k <= 1.5 * KL:
                    [p.copy_(q) for p, q in zip(self.par, old[0])]
                    self.opt.load_state_dict(old[1])
                    self.lr, refused = max(1e-7, self.lr / 2), refused + 1
                    if refused == 6:
                        break
                    continue
            self.lr = min(1e-3, self.lr * 1.2) if k < KL / 2 else self.lr
            c, self.steps = c + 1, self.steps + 1
            for q, x in dict(loss=loss, ratio_clipped=((r - 1).abs() > self.clip).float().mean()).items():
                stat[q] = stat.get(q, 0.) + float(x.detach())
        self.updates += 1
        with torch.no_grad():
            d = self.first.global_dist(o.flatten(0, 1))
            kl = float(d.kl_from(p0.flatten(0, 1)).mean())
        m = lambda q: float(A[kind == q].mean() * spread) if (kind == q).any() else 0.
        G, own = S['G'], S['true'].float()
        return dict(groups=n, kl_first=kl, first_lr=self.lr, first_steps=c, first_refused=refused, group_spread=float(spread), group_best=float((G.amax(1) - G.mean(1)).mean()), return_mean=float(G.mean()), true=float(own.mean()), groups_with_failure=float((own.min(1).values < 1).float().mean()), logp_moved_since_drawing=float(behind.mean()),
                    logp_unmoved_share=float((behind < 1e-4).float().mean()), adv_none=m(NONE), adv_one=m(ONE), adv_two=m(TWO), **{f'share_{q}': float((kind == i).float().mean()) for q, i in (('none', NONE), ('one', ONE), ('two', TWO))}, **{q: x / max(c, 1) for q, x in stat.items()},
                    std_first=[round(float(x), 4) for x in self.first.g_log_std.exp()])


# ------------------------------------------------------------------ the rest of G2: PPO of far_d4 without the first decisions and without waiting lanes
class Rest(Learner):
    def act_with(self, env, o, groups):
        """Learner.act; the first decision of the way in comes from `groups` and is no sample here."""
        D = self.actor.global_dist(o)
        first = at_first(env)
        g = groups.decide(o, D.sample())
        row = dict(on=env.decide & ~first, g=g, g_logp=D.log_prob(g), g_two=torch.stack(D.log_probs(g), -1), pi=D.pi, g_par=D.params(), pre=self.critic(o)[:, 0], obs_pre=o, first=env.first & ~env.was_held, out=env.first & env.was_held, dq=self.critic.over_v(o, g[:, 0].round().long()))
        env.set_global(g)
        o = env.after_decision(o)
        a = self.actor(o, stochastic_output=True)
        row.update(obs=o, a=a, logp=self.actor.get_output_log_prob(a).view(-1), par=torch.cat(self.actor.output_distribution_params, -1), post=self.critic(o)[:, 0])
        env.keep_noise(self.actor.drawn)
        self.buf.append({k: x.detach().clone() for k, x in row.items()})
        return a

    def result(self, r, done, counts):
        super().result(r, done)
        self.buf[-1]['counts'] = counts.clone()

    def finish(self, env):
        """Advantages over all lanes (they stop at the end of an episode), then only the steps that count."""
        super().finish(env)
        m = torch.cat([b['counts'] for b in self.buf])
        self.buf = [{k: torch.cat([b[k] for b in self.buf])[m] for k in self.buf[0]}]
        self.al, self.ag, self.n, self.cut = (x.flatten()[m] for x in (self.al, self.ag, self.n, self.cut))


# ------------------------------------------------------------------ models
def load(env, path, c=None):
    """-> actor (later decisions, 10 Hz), critic, network of the first decision."""
    alg, ck = F.networks(env, c or replace(env.cfg, num_envs=4096), 'D4', path)
    first = own_first(alg.actor)
    if 'first' in ck:
        first.load_state_dict(ck['first'])
    return alg, first, ck


def frozen(alg, first):
    for m in (alg.actor, alg.critic, first):
        m.eval().requires_grad_(False)
    return dict(actor=alg.actor, critic=alg.critic, first=first)


# ------------------------------------------------------------------ evaluation: one policy and one way to choose per block
def draw(d, z, us, uk):
    """Global action from the drawing distribution with given random numbers."""
    k = (d.lk.exp().cumsum(-1) < uk[:, None]).sum(-1).clamp_max(3)
    s = torch.where(us < torch.sigmoid(d.side), 1., -1.)
    return torch.cat((k[:, None].float(), s[:, None], d.mean + d.std * z), -1)


def numbers(n, seed, k=K):
    g = torch.Generator(device=DEV).manual_seed(seed)
    return torch.randn(n, k, CONT, generator=g, device=DEV), torch.rand(n, k, generator=g, device=DEV), torch.rand(n, k, generator=g, device=DEV)


def part(d, s):
    """The lanes s of a distribution."""
    d = copy.copy(d)
    for q in ('pi', 'lk', 'side', 'mean', 'std', 'held', 'use'):
        setattr(d, q, getattr(d, q)[s])
    return d


def blocks(e, P, keep):
    """P: per block (networks, choice). choice: 'mode', 'Q' (kind by Q(s, kind) of D4), ('draw', i, numbers), ('take', actions [n, 13]), ('E3', evaluator, z, u, factor)."""
    n = e.N // e.tiles
    assert len(P) == e.tiles
    sl = [slice(i * n, (i + 1) * n) for i in range(len(P))]

    def every(f, nets):
        """Each network over all lanes, then every block takes its own: another size of the batch rounds differently (1e-7), which is enough for another episode."""
        out = {id(m): f(m) for m in nets}
        return torch.cat([out[id(m)][s] for m, s in zip(nets, sl)])

    def one(w, how, o, s):
        d = part(w['first'].global_dist(o), s)
        if how == 'mode':
            return d.sample(mode=True)
        if how == 'Q':
            g = d.sample(mode=True)
            q = torch.stack([w['critic'].over_v(o, torch.full((e.N,), k, device=DEV))[s] for k in (NONE, ONE, TWO)], -1)
            return torch.cat((q.argmax(-1, True).float() + NONE, g[:, 1:]), -1)
        if how[0] == 'draw':
            return draw(d, *(x[:, how[1]] for x in how[2]))
        if how[0] == 'take':
            return how[1]
        _, net, z, u, f = how
        full = w['first'].global_dist(o)                                    # describe() reads the state of all lanes
        T = e.tiles
        C = D5.propose(full, D5.KINDS, D5.MEAN, z.repeat(T, 1, 1), u.repeat(T, 1), f)
        X = torch.stack([D5.describe(e, C[:, i])[s] for i in range(D5.K)], 1)
        return C[s][torch.arange(n, device=DEV), net(torch.cat((o['policy'], o['via']), -1)[s], X).argmax(-1)]

    def fn(e):
        o = e.get_observations()
        due = at_first(e)
        A = [w['actor'] for w, _ in P]
        g = every(lambda m: m.global_dist(o).sample(mode=True), A)
        if bool(due.any()):
            x = torch.cat([one(w, how, o, s) for (w, how), s in zip(P, sl)])
            g = torch.where(due[:, None], x, g)
            if 'g' not in keep:
                keep.update(g=x.clone(), differ=D5.same_starts(e))
        e.set_global(g)
        o = e.after_decision(o)
        return e.make_plan(every(lambda m: m(o), A))
    return fn


def run(env, seed, P):
    """-> statistics per block (common evaluation of far_eval), first actions [block, start, 13], largest difference of the starts."""
    env.gen.manual_seed(seed), torch.manual_seed(0)
    keep = {}
    with torch.inference_mode():
        X = FE.rollout(env, blocks(env, P, keep))
    n = env.N // env.tiles
    g = keep['g'].view(env.tiles, n, -1).cpu()
    B = [{**{k: x[i * n:(i + 1) * n].clone() for k, x in X.items() if x.dim() <= 2 or k in ('track', 'table')}, 'first_kind': g[i, :, 0].clone()} for i in range(env.tiles)]
    assert all(torch.equal(b['i_key'], B[0]['i_key']) for b in B)
    return B, g, max(keep['differ'].values())


def sides(k):
    return k['i_side'].abs() * 180 / math.pi


def show(k):
    """The figures the instruction asks for, by direction of the start. Depths etc. over the successes; from_the_side: the gripper is within 100 deg of the outward normal when the beam reacts."""
    s, sd, ok = F.summary({q: v for q, v in k.items() if q != 'first_kind'}), sides(k), k['true_success'] > 0
    r = {}
    for w, m in (('all', sd > -1), ('front', sd < 45), ('side', (sd >= 45) & (sd < 135)), ('behind', sd >= 135)):
        q = m & ok
        r[w] = {**{i: s[w].get(i) for i in ('success', 'depth', 'below_20cm', 'depth_in', 'depth_held', 'depth_leave', 'jerk', 'hold_speed', 'turns_back', 'stops', 'fluent', 'time', 'discounted', 'violations', 'table_contact')},
                'from_the_side': round(float((k['side_ir'][q] < 100).float().mean()), 3), 'straight_from_behind': round(float((k['side_ir'][q] >= 140).float().mean()), 3), 'ways': round(float((k['first_kind'][m] >= ONE).float().mean()), 3)}
    return r


def gain(x, y):
    d, both, r = x['discounted'] - y['discounted'], (x['true_success'] > 0) & (y['true_success'] > 0), {}
    sd = sides(x)
    for w, m in (('all', sd > -1), ('front', sd < 45), ('side', (sd >= 45) & (sd < 135)), ('behind', sd >= 135)):
        e = lambda v: [round(float(v.mean()), 4), round(float(v.std() / len(v) ** .5), 4)]
        r[w] = dict(gain=e(d[m]), depth=e((x['depth_max'] - y['depth_max'])[m & both]), depth_held=e((x['depth_held'] - y['depth_held'])[m & both]), jerk=e((x['jerk_int'] - y['jerk_int'])[m & both]))
    return r


def mean_of(B):
    """The same starts, several episodes each: one table over all episodes."""
    return {k: torch.cat([b[k] for b in B]) for k in B[0] if k not in ('track', 'table')}


def best_of(B):
    return torch.stack([b['discounted'] for b in B], 1).argmax(1)


# ------------------------------------------------------------------ training
def train(a):
    c = F.config(**{**F.STAGE9, 'seed': SIZES, 'num_envs': SCENES * K})
    out = OUT / a.method
    assert not (out.exists() and any(out.iterdir())), f'{out} is not empty'
    back = FE.backend(c, tiles=K)                                           # may restart the process (self check)
    out.mkdir(parents=True, exist_ok=True)
    env = D5.tiled(K)(replace(c, mix=(.2, .2)), DEV, back)                  # starts as in the training of stages 7 - 9
    alg, first, ck = load(env, START)
    before = {k: v.clone() for k, v in alg.actor.state_dict().items()}
    G2 = a.method == 'G2'
    L = None
    if G2:
        L = Rest(alg, c, ck['learner']['lr'])
        L.opt.load_state_dict(ck['learner']['opt']), L.opt_q.load_state_dict(ck['learner']['opt_q'])
    else:
        frozen(alg, copy.deepcopy(first))
    from types import SimpleNamespace
    twin = SimpleNamespace(actor=copy.deepcopy(first), critic=copy.deepcopy(alg.critic)), copy.deepcopy(first)      # for the evaluations on the way
    I = Improve(first, c.clip, c.entropy)
    c.save(out / 'config.json')
    json.dump(dict(**run_info(), method=a.method, start=str(START), starts=SCENES, candidates=K, learned_first=LEARNED, kl_first=KL, epochs_first=EPOCHS, minibatches_first=PARTS, mix=[.2, .2], sizes=SIZES, seed=SEED), open(out / 'run.json', 'w'), indent=1)
    json.dump(dict(budget=BUDGET), open(out / 'settings.json', 'w'))
    log, ev, marks, stop = open(out / 'log.jsonl', 'w'), open(out / 'eval.jsonl', 'w'), list(MARKS), 'budget'

    def save(name):
        torch.save(dict(alg=dict(actor_state_dict=alg.actor.state_dict(), critic_state_dict=alg.critic.state_dict()), first=first.state_dict(), learner=dict(opt=L.opt.state_dict(), opt_q=L.opt_q.state_dict(), lr=L.lr) if L else ck['learner'], first_opt=I.opt.state_dict(), first_lr=I.lr, method=a.method, transitions=n), out / name)

    def check(m):
        """512 starts of the validation: block 0 by the mean, 7 drawn ones. Not in the budget of the training."""
        rng = torch.cuda.get_rng_state()
        for x, y in ((twin[0].actor, alg.actor), (twin[0].critic, alg.critic), (twin[1], first)):
            x.load_state_dict(y.state_dict())
        W = frozen(*twin)
        B, _, _ = run(D5.tiled(K)(replace(c), DEV, back, record=True), SEED_VAL, [(W, 'mode'), *((W, ('draw', i, numbers(SCENES, 5))) for i in range(1, K))])
        torch.cuda.set_rng_state(rng)
        r = dict(transitions=n, level='L4', policy=show(B[0]), drawn=show(mean_of(B[1:])))
        ev.write(json.dumps(dict(r, success=r['policy']['all']['success'], grasp=r['policy']['all']['success'])) + '\n'), ev.flush()
        for q in ('policy', 'drawn'):
            for w in ('all', 'front', 'behind'):
                print(f'EVAL {n / 1e6:.2f}M {q:6s} {w:6s}', {i: r[q][w][i] for i in ('success', 'depth', 'depth_held', 'jerk', 'hold_speed', 'turns_back', 'stops', 'fluent', 'from_the_side', 'ways', 'discounted')}, flush=True)
        return r
    n, it, t0, per = 0, 0, time.time(), c.rollout * c.num_envs
    env.gen.manual_seed(SEED), torch.manual_seed(SEED)
    used = 0
    with torch.inference_mode():
        Q = Groups(env, first, c.gamma)
    while n + per <= BUDGET:
        t1 = time.time()
        acc, cnt = {}, torch.zeros(len(REASONS), dtype=torch.long, device=DEV)
        with torch.inference_mode():
            for _ in range(c.rollout):
                o = env.get_observations()
                if G2:
                    act = L.act_with(env, o, Q)
                else:
                    g = Q.decide(o, alg.actor.global_dist(o).sample(mode=True))
                    env.set_global(g)
                    act = alg.actor(env.after_decision(o))
                r, te, _, info = env.step_plan(env.make_plan(act))
                m = Q.after(r, te, info)
                if G2:
                    L.result(r, te, m)
                cnt += torch.bincount(info['reason'][m & te], minlength=len(REASONS))
                for k, x in dict(reward=r, unsafe=env.unsafe, speed=env.back.v[:, :2].norm(dim=-1)).items():
                    acc[k] = acc.get(k, 0) + float((x * m).sum() / m.sum().clamp_min(1)) / c.rollout
                for k, x in info['parts'].items():
                    acc['r_' + k] = acc.get('r_' + k, 0) + float((x * m).sum() / m.sum().clamp_min(1)) / c.rollout
            if G2:
                L.finish(env)
        torch.cuda.synchronize()
        t2 = time.time()
        rest = {}
        if G2:
            assert len(L.al) == Q.used - used, (len(L.al), Q.used - used)
            rest = {k: float(v) for k, v in L.update().items()}
        used, S = Q.used, Q.take()
        mine = I({k: v.clone() for k, v in S.items()}) if S is not None and len(S['G']) >= 64 else {}
        torch.cuda.synchronize()
        n, it, cnt = n + per, it + 1, cnt.tolist()
        tot = max(sum(cnt[1:]), 1)
        row = dict(transitions=n, transitions_used=Q.used, level='L4', seconds=round(time.time() - t0, 1), episodes=tot, **{q: cnt[j] / tot for j, q in enumerate(REASONS) if j}, true_success=mine.get('true', 0.), episode_discounted=mine.get('return_mean', 0.), updates_first=I.updates, steps_first=I.steps, updates_rest=it if G2 else 0,
                   steps_rest=it * c.epochs * c.minibatches if G2 else 0, throughput=per / (time.time() - t1), collect_s=t2 - t1, update_s=time.time() - t2, vram_mb=torch.cuda.memory_reserved() / 2 ** 20, **acc, **{k: v for k, v in mine.items() if k not in ('true', 'return_mean')}, **{'rest_' + k: v for k, v in rest.items()}, lr=L.lr if G2 else I.lr)
        log.write(json.dumps(row) + '\n'), log.flush()
        print(n, {q: round(row[q], 4) for q in ('true_success', 'episode_discounted', 'groups', 'kl_first', 'first_lr', 'group_spread', 'logp_moved_since_drawing', 'share_none', 'adv_none', 'adv_one', 'adv_two', 'rest_kl', 'rest_ratio0_local', 'rest_ratio0_global', 'rest_value_explained', 'throughput') if q in row}, flush=True)
        if marks and n + per > marks[0] * 1e6:
            m = marks.pop(0)
            save(f'model_{m:g}M.pt')
            if marks:                                                       # the last one: validate()
                s = check(m)['policy']['all']['success']
                if s < .93:
                    stop = f'success {s} on the validation starts'
                    break
                with torch.inference_mode():                                # the simulator was shared: groups begin anew
                    t, u = Q.total, Q.used
                    Q = Groups(env, first, c.gamma)
                    Q.total, Q.used = t, u
    save('model.pt')
    same = {k: float((v.float() - before[k].float()).abs().max()) for k, v in alg.actor.state_dict().items() if not k.endswith('count')}
    if not G2:
        assert max(same.values()) == 0, 'the later decisions or the 10 Hz head have moved'
    json.dump(dict(transitions=n, transitions_used=Q.used, seconds=round(time.time() - t0), stopped_by=stop, updates_first=I.updates, steps_first=I.steps, updates_rest=it if G2 else 0, steps_rest=it * c.epochs * c.minibatches if G2 else 0, actor_moved=max(same.values())), open(out / 'end.json', 'w'))
    print('finished', open(out / 'end.json').read(), flush=True)
    FE.leave()


# ------------------------------------------------------------------ validation, final
def e3(n, seed):
    import far_eleven
    f = json.load(open(D5.OUT / 'oracle.json'))['factor']
    return ('E3', far_eleven.evaluator('E3'), *(D5.common_draws() if seed is None else D5.draws(n, D5.KINDS, seed)), f)


def study(env, seed, W, names, z):
    """Own candidates of the models `names`: 8 drawn ways, the best one by its return, and that one again in other lanes (the same lane repeats exactly). -> statistics"""
    T, n = env.tiles, env.N // env.tiles
    R, best = {}, {}
    for q in names:
        B, g = [], []
        for h in range(0, K, T):
            x, y, _ = run(env, seed, [(W[q], ('draw', i, z)) for i in range(h, h + T)])
            B, g = B + x, g + [y]
        g, i = torch.cat(g), best_of(B)
        R[q], best[q] = B, (i, g[i, torch.arange(n)].to(DEV))
    return R, best


def again(env, seed, W, best):
    """Best candidates in two blocks each; of a start the block in which it did not run before."""
    T, names, out = env.tiles, list(best), {}
    for h in range(0, len(names), T // 2):
        part = names[h:h + T // 2]
        P = [(W[q], ('take', best[q][1])) for q in part for _ in range(2)]
        P += [P[-1]] * (T - len(P))
        X, _, _ = run(env, seed, P)
        for j, q in enumerate(part):
            i = best[q][0]
            b = (i % T == 2 * j).long()                                     # candidate i ran in block i % T
            out[q] = {k: torch.stack((X[2 * j][k], X[2 * j + 1][k]))[b, torch.arange(len(i))] for k in X[0]}
    return out


GOAL = dict(success=('all', '>=', .95), depth_behind=('behind', '<=', .23), depth_front=('front', '<=', .22), jerk=('all', '<=', 180), turns_back=('all', '<=', .05), stops=('all', '<=', .10), hold_speed=('all', '>=', .3), fluent=('all', '>=', .88))


def goals(s):
    r = {}
    for q, (w, op, x) in GOAL.items():
        v = s[w]['depth' if q.startswith('depth') else q]
        r[q] = dict(value=v, goal=f'{op} {x}', reached=v >= x if op == '>=' else v <= x)
    return r


def models():
    M = dict(D4=START)
    for m in ('G1', 'G2'):
        for k in (2.5, 5.):
            if (OUT / m / f'model_{k:g}M.pt').exists():
                M[f'{m}_{k:g}M'] = OUT / m / f'model_{k:g}M.pt'
    return M


def tables(X, ref):
    return dict(table={q: show(k) for q, k in X.items()}, goals={q: goals(show(k)) for q, k in X.items()}, gain={q: gain(k, X[ref]) for q, k in X.items() if q != ref and len(k['i_side']) == len(X[ref]['i_side'])})


def prints(tag, out):
    for q, r in out['table'].items():
        for w in ('all', 'front', 'side', 'behind'):
            print(tag, f'{q:16s} {w:6s}', {i: r[w][i] for i in ('success', 'depth', 'depth_in', 'depth_held', 'jerk', 'hold_speed', 'turns_back', 'stops', 'fluent', 'from_the_side', 'straight_from_behind', 'ways', 'discounted')}, flush=True)
    for q, r in out['gain'].items():
        print(tag, 'GAIN', q, json.dumps(r), flush=True)


def validate(a):
    """1,024 starts, 8 blocks. The model: largest mean discounted return of the policy among those with success >= 95 % (rule fixed before the training)."""
    t0, n = time.time(), 1024
    sim = D5.Sim(n, K, SIZES_VAL)
    env = sim.env()
    M = models()
    W = {q: frozen(*load(env, p)[:2]) for q, p in M.items()}
    P = [(W['D4'], 'mode'), (W['D4'], 'Q'), (W['D4'], e3(n, 14)), *((W[q], 'mode') for q in M if q != 'D4')]
    names = ['D4', 'D4_Q', 'D5_E3', *(q for q in M if q != 'D4')]
    last = [q for q in M if q.endswith('_5M')]
    if 'G2_5M' in W:                                                        # what comes from the rest: 10 Hz part of G2 behind the first decision of D4
        P, names = P + [(dict(W['G2_5M'], first=W['D4']['first']), 'mode')], names + ['G2_5M_first_D4']
    P += [(W['D4'], 'mode')] * (K - len(P))
    B, _, differ = run(env, SEED_VAL, P)
    X = dict(zip(names, B))
    print('VALIDATE policies', round(time.time() - t0), 's', flush=True)
    R, best = study(env, SEED_VAL, W, ['D4', *last], numbers(n, 15))
    A = again(env, SEED_VAL, W, best)
    EP.mkdir(parents=True, exist_ok=True)
    torch.save(dict(X=X, R=R, A=A, differ=differ), EP / 'validate.pt')
    ok = {q: float(X[q]['discounted'].mean()) for q in names if q in M and q != 'D4' and float(X[q]['true_success'].mean()) >= .95}
    for q in R:
        X[f'{q} drawn'], X[f'{q} best of 8'] = mean_of(R[q]), A[q]
    out = dict(run=run_info(), starts=n, rule='largest mean discounted return of the policy among success >= 95 %', returns=ok, choice=max(ok, key=ok.get) if ok else None, **tables(X, 'D4'), gain_best={q: gain(A[q], A['D4']) for q in last}, starts_differ=differ, seconds=round(time.time() - t0))
    json.dump(out, open(OUT / 'validate.json', 'w'), indent=1)
    prints('VALIDATE', out)
    print('VALIDATE best of 8 against that of D4', json.dumps(out['gain_best']), '\nCHOICE', out['choice'], ok, round(time.time() - t0), 's', flush=True)


def final(a):
    """Common 2,048 starts, 4 blocks: policies once, 8 candidates of D4 and of the chosen model, the best ones again."""
    assert not (EP / 'final.pt').exists(), 'the common starts are run once'
    t0, n, q = time.time(), 2048, json.load(open(OUT / 'validate.json'))['choice']
    env = D5.Sim(n, 4).env()
    W = {'D4': frozen(*load(env, START)[:2]), q: frozen(*load(env, models()[q])[:2])}
    B, _, differ = run(env, FE.SEED, [(W['D4'], 'mode'), (W['D4'], 'Q'), (W['D4'], e3(n, None)), (W[q], 'mode')])
    X = dict(zip(('D4', 'D4_Q', 'D5_E3', q), B))
    EP.mkdir(parents=True, exist_ok=True)
    torch.save(dict(X=X), EP / 'final_policies.pt')
    prints('FINAL', tables(X, 'D4'))
    print('FINAL policies', round(time.time() - t0), 's', flush=True)
    R, best = study(env, FE.SEED, W, ['D4', q], numbers(n, 16))
    A = again(env, FE.SEED, W, best)
    torch.save(dict(X=X, R=R, A=A, differ=differ, name=q), EP / 'final.pt')
    compare(a, round(time.time() - t0))


def compare(a, seconds=None):
    x = torch.load(EP / 'final.pt', map_location='cpu', weights_only=False)
    X, R, A, q = dict(x['X']), x['R'], x['A'], x['name']
    for m in R:
        X[f'{m} drawn'], X[f'{m} best of 8'] = mean_of(R[m]), A[m]
    old = torch.load(HERE / 'results/ep/stage11/final.pt', map_location='cpu', weights_only=False)['O']
    out = dict(run=run_info(), chosen=q, **tables(X, 'D4'), gain_over_Q_of_kind={m: gain(X[m], X['D4_Q']) for m in (q, 'D5_E3')}, gain_over_E3=gain(X[q], X['D5_E3']), gain_best=gain(A[q], A['D4']),
               as_in_stage_11={m: dict(other_success=round(float((X[m]['true_success'] != old[i]['true_success']).float().mean()), 4), mean_difference=round(float((X[m]['discounted'] - old[i]['discounted']).mean()), 4)) for i, m in enumerate(('D4', 'D4_Q', 'D5_E3'))}, starts_differ=x['differ'], seconds=seconds)
    json.dump(out, open(OUT / 'final.json', 'w'), indent=1)
    prints('FINAL', out)
    for k in ('gain_over_Q_of_kind', 'gain_over_E3', 'gain_best', 'as_in_stage_11', 'starts_differ'):
        print('FINAL', k, json.dumps(out[k]), flush=True)
    print('GOALS', q, json.dumps(out['goals'][q]), 'all', all(v['reached'] for v in out['goals'][q].values()), flush=True)


def film_policy(env, path):
    """Mean action of a model of far_g (or of D4) for far_film: 2,048 lanes."""
    return blocks(env, [(frozen(*load(env, path)[:2]), 'mode')], {})


def pipeline(a):
    t00, times = time.time(), []
    for x, f in ((['train', '--method', 'G1'], 'G1/end.json'), (['train', '--method', 'G2'], 'G2/end.json'), (['validate'], 'validate.json'), (['final'], 'final.json')):
        t = time.time()
        code = subprocess.run([sys.executable, 'far_g.py', *x], stdout=open(OUT / f'{"_".join(x).replace("--", "")}.log', 'w'), stderr=subprocess.STDOUT, cwd=HERE).returncode
        times.append(dict(part=' '.join(x), seconds=round(time.time() - t)))
        print('PIPELINE', times[-1], 'exit', code, flush=True)
        json.dump(dict(parts=times, seconds=round(time.time() - t00)), open(OUT / 'pipeline.json', 'w'), indent=1)
        if code or not (OUT / f).exists():
            raise SystemExit(f'{x} failed')
    print('END', round(time.time() - t00), 's', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('what', choices=('train', 'validate', 'final', 'compare', 'pipeline'))
    p.add_argument('--method', choices=('G1', 'G2'))
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    globals()[a.what](a)
    if a.what in ('validate', 'final'):
        FE.leave()
