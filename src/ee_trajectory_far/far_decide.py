"""Stage 19 B: one owner of the leaving. Where the object is taken along to (heading, speed, height gained) is ONE decision of its own network, made once per episode: with open fingers, no via state under way, TCP less than REGION from
the object. That moment depends on the state only, never on whether a candidate is then taken or refused (choosing the samples by an outcome of the action would bias the gradient).

  who decides      the leaving network alone. way_exit of the global decision and outputs 14, 15 (and 2, for the height) of the 10 Hz head no longer reach the plan
  global decision  its number `turn of the exit` is no longer drawn and no part of its probability, entropy and KL (it stays an input: the first mean of the leaving network is what was executed until now)
  10 Hz head       candidate entries 14, 15 are the leaving decided (before the decision: the own mean, without noise). They stay inputs of the local plan, as before; they are given, not drawn: no part of probability, entropy, KL
  joint probability  p(global) p(leaving | s) p(local | s, leaving): every factor from the observation stored before its own draw; the later ones see the earlier draws in their observation (`via`, `leave`)
  not masked       steps in which a candidate is refused: whether it is refused depends on the action itself. Closing and the last 0.3 s of a plan (4 % of the samples) could be left out without bias; they only add noise and stay
  learning         the leaving owns the whole rest of the episode: A = G - V(s at the decision), G: the real discounted return (complete episodes, also over the end of a rollout); probabilities kept from the draw, KL limited per update
  observation      group `leave` (actor, critic, leaving network; weights 0 at the start): decided?, the decision, is there a plan, does it lead away with the object, its real end (place, yaw, velocity), time left, new plan taken / older one goes on
                   / refused, corrected?

  python far_decide.py signal                   # short test, everything thrown away -> results/stage19/signal.json

RULE, fixed before any figure was seen: knowledge/tasks/ee_stage19_plan.md, part B."""
import argparse
import copy
import json
import math
import time
from dataclasses import replace

import torch
import torch.nn as nn
from rsl_rl.modules import MLP
from tensordict import TensorDict
from torch.distributions import Normal, kl_divergence

import far_d5 as D5
import far_eighteen as E
import far_eval as FE
import far_fifteen as X
import far_flow as W
import far_g as S
import far_leave as V
import far_nineteen as L19
import far_seventeen as Q
from far_config import run_info
from far_d4 import D4Actor, D4Critic, GlobalDist
from trajectory import OPEN, poly, rot2, wrap

DEV, OUT, REGION = X.DEV, L19.OUT, 1.1                                      # largest distance of a first plan through a candidate until now: 1.05 m
STD = (.17, .28, .3)                                                        # heading (x pi), speed (x v_max / 2): the deviations of outputs 14, 15 of R3; height
WAY, TURN = -5, 12                                                          # flag `way` in the group `via`; column of the turn of the exit in a global action


def decided(cls):
    class Decided(cls):
        def reset(self, m):
            super().reset(m)
            z = torch.zeros(self.N, device=self.device)
            if not hasattr(self, 'L_on'):
                self.L_on, self.L, self.L_raw = m & False, torch.zeros(self.N, 3, device=self.device), torch.zeros(self.N, 3, device=self.device)
                self.how, self.straight_s, self.leave_on, self.corrected_leave = z.long(), z, m & False, m & False
                self.took = torch.zeros(self.N, 11, device=self.device)
            self.L_on = self.L_on & ~m
            for k in ('L', 'L_raw', 'took', 'straight_s', 'how'):
                x = getattr(self, k)
                setattr(self, k, torch.where(m.view(-1, *([1] * (x.dim() - 1))), torch.zeros_like(x), x))
            self.leave_on, self.corrected_leave = self.leave_on & ~m, self.corrected_leave & ~m

        def leave_due(self):
            way = self.via_on & self.phase()
            return ~self.L_on & (self.grip.state == OPEN) & (self.first_ir < 0) & ~self.was_held & ~way & ((self.back.p[:, :2] - self.grasp_p[:, :2]).norm(dim=-1) < REGION)

        def set_leave(self, x, m):
            """x [N, 3]: heading relative to the gripper (x pi), speed and height as outputs in -1 .. 1. Kept in the world."""
            w = torch.stack((wrap(self.back.p[:, 3] + math.pi * x[:, 0]), self.scene['v_max'] * (x[:, 1].clamp(-1, 1) + 1) / 2, V.height(self.cfg, x[:, 2])), -1)
            self.L, self.L_on = torch.where(m[:, None], w, self.L), self.L_on | m

        def may(self):
            return self.L_on

        def leave(self, q, a):
            return self.L[:, 0], self.L[:, 1], self.L[:, 2]

        def _through_candidate(self, local, a, q):
            out = super()._through_candidate(local, a, q)
            t = self.how == 1                                               # what is needed to calculate the section again: candidate, velocity there, seconds straight on
            if bool(t.any()):
                self.took = torch.where(t[:, None], torch.cat((out['pm'], q[:, 4:5], self.straight_s[:, None], self.L, out['T2'][:, None], out['T1'][:, None]), -1), self.took)
            return out

        def leave_obs(self):
            b, one, yaw = self.back, lambda x: x[:, None].float(), self.back.p[:, 3]
            on, run = one(self.L_on), one(self.commit & self.hist_ok)
            rel, body = wrap(self.L[:, 0] - yaw), lambda x: rot2(-yaw, x)
            given = torch.stack((rel / math.pi, 2 * self.L[:, 1] / self.scene['v_max'] - 1, 2 * self.L[:, 2] / self.cfg.c_lift - 1), -1) * on
            if self.last_plan is None:
                p, v, T = b.p, 0 * b.p, 0 * yaw
            else:
                p, v, T = self.end()
            d = p - b.p
            return torch.cat((on, given, torch.sin(rel)[:, None] * on, torch.cos(rel)[:, None] * on, run, one(self.leave_on) * run, *(body(d[:, :2]) / s for s in (2., .5)), d[:, 2:3] / .2, torch.sin(d[:, 3:]), torch.cos(d[:, 3:]) - 1, body(v[:, :2]) / 1.5, v[:, 2:3] / .5, T[:, None] / 3), 1).clamp(-5, 5) * torch.cat((torch.ones(self.N, 8, device=self.device), run.expand(-1, 11)), 1)

        def states(self):
            return torch.cat((torch.nn.functional.one_hot(self.how, 4)[:, 1:].float(), self.corrected_leave[:, None].float()), 1)

        def get_observations(self):
            o = super().get_observations()
            o['leave'] = torch.cat((self.leave_obs(), self.states()), 1)
            return o

        def after_decision(self, o):
            o = super().after_decision(o)
            o['leave'] = torch.cat((self.leave_obs(), self.states()), 1)
            return o
    return Decided


# ------------------------------------------------------------------ networks
class OneOwner(GlobalDist):
    """The turn of the exit is no longer a choice of the global decision."""

    def sample(self, mode=False):
        g = super().sample(mode)
        return torch.cat((g[:, :TURN], self.mean[:, TURN - 2:TURN - 1].detach(), g[:, TURN + 1:]), -1)


class LeaveActor(D4Actor):
    def global_dist(self, obs):
        d = super().global_dist(obs)
        d.__class__ = OneOwner
        d.use[..., TURN - 2] = 0.
        return d

    def forward(self, obs, masks=None, hidden_state=None, stochastic_output=False):
        self.via, self.lv = obs['via'], obs['leave']
        h = self.h = self.mlp(self.get_latent(obs, masks, hidden_state))
        mc = self.head_c(h)
        given = torch.where(self.lv[:, :1] > .5, self.lv[:, 1:3], mc[:, 5:7]).detach()
        fill = lambda c: torch.cat((c[:, :5], given, c[:, 7:]), -1)
        if not stochastic_output:
            c = fill(mc)
            return torch.cat((self._local(h, c), c), -1)
        s, self.noise = torch.exp(self.distribution.log_std_param), obs['noise']
        c = fill(mc + s[9:] * torch.randn_like(mc)).detach()
        ml = self._local(h, c)
        self._draw_from(ml, mc, given)
        a = self.distribution.sample()
        self.drawn = ((a[:, :9] - ml) / s[:9])[:, [0, 1, 4, 5]].detach() / self.noise[:, 5:]
        return torch.cat((a[:, :9], c), -1)

    def _draw_from(self, ml, mc, given):
        self._update(ml, mc)
        d = self.distribution._distribution
        self.distribution._distribution = Normal(torch.cat((d.loc[:, :14], given, d.loc[:, 16:]), -1), torch.cat((d.scale[:, :14], torch.ones_like(given), d.scale[:, 16:]), -1))     # given, not drawn: no change of ratio, entropy, KL

    def _local(self, h, c):
        return super()._local(h, c) + self.head_p(torch.cat((h, self.lv), -1))

    def get_output_log_prob(self, outputs):
        c = outputs[:, 9:]
        self._draw_from(self._local(self.h, c), self.head_c(self.h), outputs[:, 14:16])
        return self.distribution.log_prob(outputs)


class LeaveCritic(D4Critic):
    def forward(self, obs, masks=None, hidden_state=None, stochastic_output=False):
        return super().forward(obs) + self.head_p(torch.cat((self.get_latent(obs), obs['leave']), -1))


def zeroed(net):
    last = [m for m in net if isinstance(m, nn.Linear)][-1]
    with torch.no_grad():
        last.weight.zero_(), last.bias.zero_()
    return net.to(DEV)


class Leaver(nn.Module):
    """p(leaving | s): Gaussian around what the networks it begins with would have executed (their frozen copy, or the way of the global decision) + a learned change."""

    def __init__(self, actor, n_leave):
        super().__init__()
        self.base = copy.deepcopy(actor).eval().requires_grad_(False)
        f, v = actor.head_c.in_features, actor.head_v[0].in_features - actor.head_c.in_features
        self.net = zeroed(MLP(f + v + n_leave, 3, [256, 128], 'elu'))
        self.log_std = nn.Parameter(torch.tensor(STD, device=DEV).log())

    def dist(self, obs):
        v = obs['via']
        with torch.no_grad():
            a = self.base(obs)
            x = torch.stack((torch.where(v[:, WAY] > .5, torch.atan2(v[:, -2], v[:, -1]) / math.pi, a[:, 14]), a[:, 15].clamp(-1, 1), a[:, 2].clamp(-1, 1)), -1)
        return Normal(x + self.net(torch.cat((self.base.h, v, obs['leave']), -1)), self.log_std.exp().expand_as(x))


def adopt(alg, firsts, n):
    """Networks of stage 14 with the new inputs (weights 0)."""
    act, cr = alg.actor, alg.critic
    leaver = Leaver(act, n)
    act.__class__, cr.__class__ = LeaveActor, LeaveCritic
    act.head_p = zeroed(MLP(act.head_c.in_features + n, 9, [128], 'elu'))
    cr.head_p = zeroed(MLP(cr.obs_dim + n, 1, [256, 128], 'elu'))
    for a in firsts:
        a.__class__ = LeaveActor                                            # only their global_dist is used
    return leaver


def begin(env, c):
    """As far_fifteen.begin, then the new parts."""
    with torch.no_grad():
        n = env.get_observations()['leave'].shape[1]
    alg, A, B, L, I = X.begin(env, c)
    leaver = adopt(alg, (A, B), n)
    new = [*alg.actor.head_p.parameters(), *alg.critic.head_p.parameters()]
    L.opt.add_param_group(dict(L.opt.param_groups[0], params=new))
    L.vpar += [*alg.critic.head_p.parameters()]
    L.__class__ = Rest
    return alg, A, B, L, I, leaver


# ------------------------------------------------------------------ learning
class Rest(W.Rest):
    """far_flow.Rest with the leaving between the global and the 10 Hz decision."""

    def act_with(self, env, o, groups):
        bound = env.bound().clone()
        D = self.actor.global_dist(o)
        first = S.at_first(env)
        g = groups.decide(o, D.sample())
        row = dict(on=env.decide & ~first & ~bound, g=g, g_logp=D.log_prob(g), g_two=torch.stack(D.log_probs(g), -1), pi=D.pi, g_par=D.params(), pre=self.critic(o)[:, 0], obs_pre=o, first=env.first & ~env.was_held, out=env.first & env.was_held, dq=self.critic.over_v(o, g[:, 0].round().long()))
        env.set_global(g)
        o = env.after_decision(o)
        due = env.leave_due()
        if bool(due.any()):
            d = self.leaver.dist(o)
            x = d.sample()
            self.book.begin(due & groups.active, o, x, d, self.critic(o)[:, 0])
            env.set_leave(x, due)
            o = env.after_decision(o)
        a = self.actor(o, stochastic_output=True)
        row.update(obs=o, a=a, logp=self.actor.get_output_log_prob(a).view(-1), par=torch.cat(self.actor.output_distribution_params, -1), post=self.critic(o)[:, 0])
        env.keep_noise(self.actor.drawn)
        self.buf.append({k: v.detach().clone() for k, v in row.items()})
        return a


class Book:
    """Decisions about the leaving with the whole return that followed."""

    def __init__(self, env):
        N, z = env.N, lambda *s, t=torch.float: torch.zeros(env.N, *s, dtype=t, device=DEV)
        self.env, self.on, self.G, self.age, self.slot, self.done = env, z(t=torch.bool), z(), z(), {}, []

    def begin(self, m, o, x, d, v):
        if not bool(m.any()):
            return
        new = dict(policy=o['policy'], via=o['via'], leave=o['leave'], x=x, logp=d.log_prob(x).sum(-1), mean=d.loc, std=d.scale, value=v)
        for k, y in new.items():
            self.slot[k] = y.clone() if k not in self.slot else torch.where(m.view(-1, *([1] * (y.dim() - 1))), y, self.slot[k])
        self.on, self.G, self.age = self.on | m, torch.where(m, 0., self.G), torch.where(m, 0., self.age)

    def after(self, r, te, info, gamma):
        """After env.step_plan, before the reset."""
        self.G += r * self.on * gamma ** self.age
        self.age += self.on
        e, m = self.env, self.on & te
        if bool(m.any()):
            s = {k: v[m].clone() for k, v in e.scene.items() if torch.is_tensor(v)}
            self.done.append({**{k: v[m].clone() for k, v in self.slot.items()}, 'G': self.G[m].clone(), 'steps': self.age[m].clone(), 'took': e.took[m].clone(), 'true': info['true'][m].clone(), 'start': (torch.arange(e.N, device=DEV) % (e.N // e.tiles))[m], 'limits': e.planner.L[m].clone(), 'world': e.L[m].clone(), **{'s_' + k: v for k, v in s.items()}})
        self.on = self.on & ~te

    def take(self):
        D = {k: torch.cat([d[k] for d in self.done]) for k in self.done[0]} if self.done else None
        self.done = []
        return D


class Learn:
    """PPO of the leaving network on complete decisions, KL of one update limited (far_flow.Better)."""

    def __init__(self, leaver, kl=.03, clip=.2, entropy=.003, lr=3e-4):
        self.net, self.kl, self.clip, self.entropy, self.lr = leaver, kl, clip, entropy, lr
        self.par = [p for p in leaver.parameters() if p.requires_grad]
        self.opt = torch.optim.Adam(self.par, lr=lr)

    def __call__(self, D, shuffled=False, epochs=5, parts=4):
        A = D['G'] - D['value']
        if shuffled:
            A = A[torch.randperm(len(A), device=DEV)]
        A = (A - A.mean()) / A.std().clamp_min(1e-6)
        o = TensorDict({k: D[k] for k in ('policy', 'via', 'leave')}, batch_size=[len(A)], device=DEV)
        with torch.no_grad():
            p0 = self.net.dist(o)
            l0 = p0.log_prob(D['x']).sum(-1)
            w = (l0 - D['logp']).exp().clamp_max(2.)                        # drawn from an older network
        c = refused = 0
        for i in (y for _ in range(epochs) for y in torch.randperm(len(A), device=DEV).chunk(parts)):
            d = self.net.dist(o[i])
            q = (d.log_prob(D['x'][i]).sum(-1) - l0[i]).exp()
            loss = (w[i] * torch.maximum(-A[i] * q, -A[i] * q.clamp(1 - self.clip, 1 + self.clip))).sum() / w[i].sum() - self.entropy * d.entropy().sum(-1).mean()
            keep = [p.detach().clone() for p in self.par], copy.deepcopy(self.opt.state_dict())
            for g in self.opt.param_groups:
                g['lr'] = self.lr
            self.opt.zero_grad(), loss.backward()
            nn.utils.clip_grad_norm_(self.par, 1.)
            self.opt.step()
            with torch.no_grad():
                k = float(kl_divergence(p0, self.net.dist(o)).sum(-1).mean())
                if not k <= 1.5 * self.kl:
                    [p.copy_(z) for p, z in zip(self.par, keep[0])]
                    self.opt.load_state_dict(keep[1])
                    self.lr, refused = max(1e-6, self.lr / 2), refused + 1
                    if refused == 6:
                        break
                    continue
            self.lr, c = min(3e-3, self.lr * 1.2) if k < self.kl / 2 else self.lr, c + 1
        with torch.no_grad():
            d = self.net.dist(o)
            return dict(decisions=len(A), steps=c, refused=refused, kl=round(float(kl_divergence(p0, d).sum(-1).mean()), 4), ratio0=float((l0 - D['logp']).abs().max()), mean_moved_deg=round(180 * float((d.loc - p0.loc)[:, 0].abs().mean()), 2), value_explained=round(float(1 - (D['G'] - D['value']).var() / D['G'].var()), 3))


# ------------------------------------------------------------------ test
class Shim:
    """What far_leave needs of an env, for stored decisions."""

    def __init__(self, env, D):
        self.N, self.scene, self.f1 = len(D['G']), {k[2:]: v for k, v in D.items() if k.startswith('s_')}, env.f1
        self.planner = copy.copy(env.planner)
        self.planner.L = D['limits']


def told(env, D, world):
    """Points of F1 of the leaving taken last in the episode with another decision [n, 3] (heading, speed, height): the calculation of the plan."""
    e, t = Shim(env, D), D['took']
    sec = V.section(e.planner, t[:, :4], V.level(t[:, 4], t[:, 3]), world[:, 0], world[:, 1], world[:, 2], torch.full_like(t[:, 0], env.cfg.c_exit_time))
    free = str(json.load(open(OUT / 'length.json'))['chosen']) == 'free'
    return V.cost(e, sec, V.until_free(e, sec, env.most) if free else t[:, 5])      # straight on as long as this leaving would have needed


def env_of(c, back, tiles, record=False, mix=False, length=None, watch=False):
    cls, w = L19.base_of(tiles)
    length = length or json.load(open(OUT / 'length.json'))['chosen']
    assert length is not None, 'no length has passed'
    cls = decided(L19.held(cls, L19.LENGTHS[str(length)]))
    if watch:
        cls = L19.look(cls)
    return cls(replace(c, **w, **(dict(mix=(.2, .2)) if mix else {})), DEV, back, record=record)


def acting(actor, first, leavers):
    """Mean actions; block i of the env uses leavers[i]."""
    seen = {}

    def fn(e):
        n = e.N // e.tiles
        o = e.get_observations()
        due = S.at_first(e)
        g = actor.global_dist(o).sample(mode=True)
        if bool(due.any()):
            g = torch.where(due[:, None], first.global_dist(o).sample(mode=True), g)
        e.set_global(g)
        o = e.after_decision(o)
        due = e.leave_due()
        if bool(due.any()):
            for w in {id(q): q for q in leavers}.values():                  # each network over all lanes (rounding does not depend on the block)
                seen[id(w)] = w.dist(o).loc
            x = torch.cat([seen[id(w)][i * n:(i + 1) * n] for i, w in enumerate(leavers)])
            e.set_leave(x, due)
            o = e.after_decision(o)
        return e.make_plan(actor(o))
    return fn


def signal(_):
    c = X.settings(0)
    back = FE.backend(c, tiles=S.K)
    torch.manual_seed(5)
    env = env_of(c, back, S.K, mix=True)
    alg, A, B, L, I, leaver = begin(env, c)
    start, wrong = copy.deepcopy(leaver), copy.deepcopy(leaver)
    L.leaver, L.book = leaver, Book(env)
    learn, control = Learn(leaver), Learn(wrong)
    with torch.inference_mode():
        G = W.Half(env, A, B, c.gamma, c.rollout)
    log, every, ends, t0, takes, same, plans = [], [], torch.zeros(8, dtype=torch.long, device=DEV), time.time(), torch.zeros(4, dtype=torch.long, device=DEV), 0., 0
    for it in range(10):                                                    # 2 M transitions: 4 rollouts for the critic, then the leaving network after every second one; the other networks stand still
        with torch.inference_mode():
            for _ in range(c.rollout):
                act = L.act_with(env, env.get_observations(), G)
                pl = env.make_plan(act)
                t = env.how == 1
                if bool(t.any()):                                           # the plan taken leaves as decided
                    end = poly(pl['c2'], pl['T2'][:, None])[1][:, 0, :2]
                    same, plans = max(same, float((end - V.level(env.L[:, 1], env.L[:, 0])[:, :2])[t].norm(dim=-1).max())), plans + int(t.sum())
                r, te, _, info = env.step_plan(pl)
                takes += torch.bincount(env.how[G.active], minlength=4)
                L.book.after(r, te, info, c.gamma)
                m = G.after(r, te, info)
                L.result(r, te, m)
                ends += torch.bincount(info['reason'][m & te], minlength=8)
            L.finish(env)
            G.take()
        i = X.value_only(L)
        row = dict(rollout=it, ratio0_local=float(i['ratio0_local']), ratio0_global=float(i['ratio0_global']), value_explained=round(float(i['value_explained']), 3))
        if it < 4:
            L.book.take()
        elif it % 2:
            D = {k: v.clone() for k, v in L.book.take().items()}
            every.append(D)
            row.update(leaving=learn(D), shuffled=control(D, shuffled=True))
        log.append(row)
        print('ROLLOUT', json.dumps(row), flush=True)
    D = {k: torch.cat([d[k] for d in every]) for k in every[0]}
    adv, took = D['G'] - D['value'], D['took'][:, 0] != 0
    own = told(env, D, D['took'][:, 6:9])
    out = dict(run=run_info(), rule='knowledge/tasks/ee_stage19_plan.md', transitions=10 * c.rollout * c.num_envs, seconds=round(time.time() - t0), log=log, decisions=len(adv), with_a_plan=round(float(took.float().mean()), 3), ends=dict(zip(S.REASONS, ends.tolist())), candidates_with_open_fingers=dict(zip(('no plan asked', 'new plan taken', 'refused, older plan goes on', 'refused, none'), takes.tolist())), leaving_of_the_plan_against_the_decision=dict(plans=plans, largest_difference_m_s=same))
    yaw = wrap(D['world'][:, 0] - math.pi * D['x'][:, 0])                   # of the gripper at the decision
    other = lambda j, z: torch.stack([D['world'][:, i] if i != j else (wrap(yaw + math.pi * z) if j == 0 else D['s_v_max'] * (z.clamp(-1, 1) + 1) / 2) for i in range(3)], -1)
    out['advantage_on_the_cost_of_the_leaving'] = {}
    for q, j in dict(direction=0, speed=1).items():
        d = own - told(env, D, other(j, D['mean'][:, j]))
        mix = d[took][torch.randperm(int(took.sum()), device=DEV)]
        out['advantage_on_the_cost_of_the_leaving'][q] = dict(n=int(took.sum()), changed=round(float((d[took].abs() > .05).float().mean()), 3), slope=E.slope(adv[took], -d[took], D['start'][took]), control_other_episodes=E.slope(adv[took], -mix, D['start'][took]))
    print('SIGNAL', json.dumps(out['advantage_on_the_cost_of_the_leaving']), flush=True)
    del env, G
    torch.cuda.empty_cache()
    # what three updates have changed: starts of the validation, no noise. Blocks: before | after | after with shuffled advantages | before, again (repeatability)
    first = B.eval()
    alg.actor.eval()
    out['effect'] = effect(c, back, alg.actor, first, dict(before=start, after=leaver, shuffled=wrong))
    e, s = out['effect'], out['advantage_on_the_cost_of_the_leaving']
    two = lambda x: x[0] > 2 * x[1]
    out['verdict'] = {'a probabilities': max(max(r['ratio0_local'], r['ratio0_global'], r.get('leaving', {}).get('ratio0', 0.) if r['rollout'] == 5 else 0.) for r in log) < .01, **{f'b signal, {q}': two(s[q]['slope']) and abs(s[q]['control_other_episodes'][0]) <= 3 * s[q]['control_other_episodes'][1] for q in s},
                      'c learns: return': two(e['after - before']['return']) and two(e['after - shuffled']['return']), 'd one owner': same < 1e-3 and plans > 1000, 'e starts as before: success': e['before']['success'] >= .96}
    out['passed'] = all(out['verdict'].values())
    json.dump(out, open(OUT / 'signal.json', 'w'), indent=1)
    print(json.dumps({k: out[k] for k in ('decisions', 'with_a_plan', 'candidates_with_open_fingers', 'leaving_of_the_plan_against_the_decision', 'effect', 'verdict', 'passed')}, indent=1), flush=True)


def effect(c, back, actor, first, nets):
    """The backend keeps the sizes of the tables of the training (seed 16): new starts (seed), not new tables."""
    env = env_of(c, back, S.K, record=True)
    order = ['before', 'after', 'shuffled', 'before', 'after', 'shuffled', 'before', 'after']
    env.gen.manual_seed(Q.SEED_CHECK), torch.manual_seed(0)
    with torch.inference_mode():
        k = {q: v.float() for q, v in FE.rollout(env, acting(actor, first, [nets[q] for q in order]), stop=W.STOP).items() if v.dim() == 1}
    n = env.N // S.K
    by = {q: v.view(S.K, n) for q, v in k.items()}
    F = dict(success='true_success', time='time', v_hold='v_at_hold', v_flow='v_flow', F1='d_reach', depth='depth_max')
    by['return'] = by['disc998'] if 'disc998' in by else by['discounted']
    F['return'] = 'return'
    pick = lambda q: {f: torch.stack([by[v][i] for i in range(S.K) if order[i] == q]).mean(0) for f, v in F.items()}
    Z = {q: pick(q) for q in nets}
    out = {q: {f: round(float(v.mean()), 4) for f, v in z.items()} for q, z in Z.items()}
    for a, b in (('after', 'before'), ('shuffled', 'before'), ('after', 'shuffled')):
        out[f'{a} - {b}'] = {f: (lambda d: [round(float(d.mean()), 4), round(float(d.std() / n ** .5), 4)])(Z[a][f] - Z[b][f]) for f in F}
    out['note'] = f'{n} starts not used for the learning, mean actions; differences: mean, standard error (starts as units); blocks of the same network averaged'
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('what', choices=('signal',))
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    globals()[a.what](a)
    FE.leave()
