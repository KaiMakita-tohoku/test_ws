"""Stage 10, D5: the D4 of stage 9 proposes ways (fixed: weights, normalisers, deviations), an evaluator Q(s, a) that sees the concrete way picks one. Only the first decision of the way in is
taken over; everything after it is decided by D4. No PPO here; the evaluator is a regression on the discounted return of whole episodes from the same starts.

  python far_d5.py oracle      # before any learning: the same candidate in all lanes, factors .5 / 1 / 2 on the deviations, repetition, 8 more candidates -> results/stage10/oracle.json + rule
  python far_d5.py collect     # at most 4 M transitions -> results/ep/stage10/data.pt
  python far_d5.py learn       # E1 (absolute), E2 (absolute + differences inside a start), each also without the map -> results/stage10/learn.json, models
  python far_d5.py final       # common 2,048 starts: 8 candidates, then D5 online -> results/stage10/final.json
  python far_d5.py pipeline    # all of it; stops after 'oracle' if the rule fails
  python far_d5.py report

Lanes: block i = candidate i, position in the block = start (FarEnv.tiles). Candidates: 0 no way, 1 one via state (mean action), 2 two (mean), 3 .. 7 drawn one, two, one, two, one."""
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

import far_eval as FE
import far_train4 as F
from far_config import HERE, run_info
from far_d4 import CONT, NONE, ONE, TWO, GlobalEnv
from far_nine import BEHIND, SHOW, gain
from trajectory import rot2, wrap

DEV = F.DEV
OUT, EP, MODEL = HERE / 'results/stage10', HERE / 'results/ep/stage10', HERE / 'results/stage9/D4/model_2.5M.pt'
KINDS, MEAN = (NONE, ONE, TWO, ONE, TWO, ONE, TWO, ONE), 3                  # the first MEAN use the mean action
MORE = (ONE, TWO, ONE, TWO, ONE, TWO, ONE, TWO)                             # 9 .. 16, all drawn
K, SCENES, CAP = len(KINDS), 1024, 4_000_000
SEED_ORACLE, SEED_DATA, SIZES = 90001, 91001, 10                            # other tables, objects and starts than the common 2,048 (seed 80000, sizes of seed 0)
RINGS = slice(-78, -6)                                                      # map in the observation 'via' (GlobalEnv.via_obs)
MAP = ('object_depth', 'depth_tcp', 'depth_max', 'sdf_tcp', 'sdf_far', 'normal', 'height', 'clearance', 'map_confidence', 'rays_far', 'rays_far_ok', 'rays_near', 'rays_near_ok')


# ------------------------------------------------------------------ simulation: the same start in several blocks
def tiled(n):
    """GlobalEnv whose n blocks have the same starts, also the state of the exploration noise (part of the observation of the critic)."""
    class Tiled(GlobalEnv):
        tiles = n

        def reset(self, m):
            super().reset(m)
            if self.cfg.noise_tau > 0:
                b0 = m & m[:self.N // n].repeat(n)                          # only lanes that begin now, together with their lane in block 0 (until stage 12 all lanes were overwritten at every call, running ones too)
                self.eps = torch.where(b0[:, None, None], self.eps[:self.N // n].repeat(n, 1, 1), self.eps)
    return Tiled


def settings(scenes, blocks, sizes=0, **k):
    return replace(F.config(**{**F.STAGE9, 'num_envs': 2048, 'minibatches': 4, 'seed': sizes, **k}), num_envs=scenes * blocks)


class Sim:
    def __init__(self, scenes, blocks, sizes=0):
        import os
        assert not os.environ.get('FAR_SLOW'), 'the slow backend does not repeat the sizes per block'
        self.c, self.blocks = settings(scenes, blocks, sizes), blocks
        self.back = FE.backend(self.c, tiles=blocks)

    def env(self, record=True):
        return tiled(self.blocks)(self.c, DEV, self.back, record=record)


def d4(env):
    """The fixed networks: actor (generator and everything after the first decision), critic with Q(s, kind)."""
    alg = F.networks(env, replace(env.cfg, num_envs=2048), 'D4', MODEL)[0]
    for m in (alg.actor, alg.critic):
        m.eval().requires_grad_(False)
    return alg.actor, alg.critic


def draws(n, kinds, seed):
    """Random numbers of the candidates, one row per start: z [n, k, CONT], u [n, k]. The same for every factor on the deviations."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    return torch.randn(n, len(kinds), CONT, generator=g, device=DEV), torch.rand(n, len(kinds), generator=g, device=DEV)


def propose(d, kinds, mean, z, u, scale=1.):
    """Candidates [N, k, 2 + CONT] from the distribution d of the generator; z, u [N, k]. The probability of the kinds plays no part."""
    N, k = z.shape[:2]
    p, dr = torch.sigmoid(d.side)[:, None], (torch.arange(k, device=z.device) >= mean)[None]
    side = torch.where(torch.where(dr, u < p, (p >= .5).expand(N, k)), 1., -1.)
    x = d.mean[:, None] + dr[..., None] * scale * d.std[:, None] * z
    return torch.cat((torch.tensor(kinds, device=z.device, dtype=x.dtype)[None, :, None].expand(N, k, 1), side[..., None], x), -1)


def describe(env, g):
    """Concrete meaning of a candidate [N, 13], in the frames of the observations: gripper; line object - gripper around the object (that of the map rings in 'via'). What a kind does not use is 0."""
    P, V, n, pace, yaw, leave = env.decode_global(g)
    p, B, o = env.back.p, env.bearing(), env.grasp_p[:, :2]
    on = torch.stack((n >= 1, n >= 2), 1).to(P.dtype)
    parts = [nn.functional.one_hot(n, 3).to(P.dtype)]
    for i in range(2):
        parts += [on[:, i:i + 1] * x for x in (rot2(-p[:, 3], P[:, i] - p[:, :2]) / 2, rot2(-B, P[:, i] - o) / 2, rot2(-B, V[:, i]) / 1.5)]
    ang = lambda a: torch.stack((torch.sin(a), torch.cos(a)), -1)
    parts += [on[:, :1] * x for x in (pace[:, None], ang(wrap(yaw - B)), ang(wrap(leave - B)), ang(wrap(yaw - p[:, 3])))]
    return torch.cat(parts, -1)


def acting(actor, choose):
    """fn(env) -> plan: D4 by its mean action; choose(env, observation, distribution) -> global action [N, 13] taken where a way in begins."""
    def fn(e):
        o = e.get_observations()
        d = actor.global_dist(o)
        g, start = d.sample(mode=True), e.first & ~e.was_held & e.decide
        if bool(start.any()):
            g = torch.where(start[:, None], choose(e, o, d, start), g)
        e.set_global(g)
        return e.make_plan(actor(e.after_decision(o)))
    return fn


class Candidates:
    """choose() that gives block i its candidate and keeps what the evaluator may see of the start (all before the decision), once per start."""

    def __init__(self, actor, critic, z, u, kinds=KINDS, mean=MEAN, scale=1., same=False):
        self.a, self.critic, self.z, self.u, self.kinds, self.mean, self.scale, self.same, self.seen = actor, critic, z, u, kinds, mean, scale, same, None

    def __call__(self, e, o, d, start):
        T, n = e.tiles, e.N // e.tiles
        assert T == len(self.kinds)
        block = torch.arange(T, device=DEV).repeat_interleave(n)
        C = propose(d, self.kinds, self.mean, self.z.repeat(T, 1, 1), self.u.repeat(T, 1), self.scale)
        g = C[torch.arange(e.N, device=DEV), torch.full_like(block, 1) if self.same else block]
        by = lambda x: x.view(T, n, *x.shape[1:]).transpose(0, 1).clone()   # [start, candidate, ...]
        q = torch.stack([self.critic.over_v(o, torch.full((e.N,), k, device=DEV)) for k in (NONE, ONE, TWO)], -1)
        self.seen = dict(policy=o['policy'][:n].clone(), via=o['via'][:n].clone(), raw=by(g), decoded=by(describe(e, g)), pi=d.pi[:n].exp().clone(), q=q[:n].clone())
        self.differ = {k: float((x.view(T, n, -1) - x.view(T, n, -1)[:1]).abs().max()) for k, x in dict(policy=o['policy'], via=o['via'], noise=o['noise'], mean=d.mean, side=d.side, kind=d.pi).items()}
        return g


def same_starts(e):
    """Largest difference between the blocks: sizes, poses, limits, state of the gripper, noise state."""
    f = lambda x: float((x.float().view(e.tiles, e.N // e.tiles, -1) - x.float().view(e.tiles, e.N // e.tiles, -1)[:1]).abs().max())
    return {**{'scene ' + k: f(x) for k, x in e.scene.items()}, **{f'dims {k}': f(x) for k, x in (e.dims or {}).items()}, **{f'ref {i}': f(x) for i, x in enumerate(e.ref)}, 'grasp_p': f(e.grasp_p), 'eps': f(e.eps)}


def run(sim, seed, make, record=True):
    """One episode per lane with the statistics of the common evaluation. make(actor, critic) -> choose. -> [statistics per block], choose, differences between the blocks at the start"""
    e = sim.env()
    actor, critic = d4(e)
    choose = make(actor, critic)
    e.gen.manual_seed(seed), torch.manual_seed(0)
    keep, inner = {}, choose

    def spy(env, o, d, start):
        g = inner(env, o, d, start)
        if not keep:
            keep.update(differ=same_starts(env), seen={k: x.clone() for k, x in (getattr(inner, 'seen', None) or {}).items()}, obs=dict(getattr(inner, 'differ', {})), kind=g[:, 0].clone())
        return g
    with torch.inference_mode():
        X = FE.rollout(e, acting(actor, spy))
    n = e.N // e.tiles
    B = [{k: x[i * n:(i + 1) * n].clone() for k, x in {**X, 'taken_kind': keep['kind'].cpu()}.items() if x.dim() <= 2 or k in ('track', 'table')} for i in range(e.tiles)]
    assert all(torch.equal(b['i_key'], B[0]['i_key']) for b in B)
    keep['steps'] = int(X['steps'].sum())
    del e
    torch.cuda.empty_cache()
    return B, keep


def pick(B, i):
    """Statistics of the starts, each from the block i [start]."""
    a = torch.arange(len(i))
    return {k: torch.stack([b[k] for b in B])[i, a] for k in B[0]}


G = lambda B: torch.stack([b['discounted'] for b in B], 1)                  # [start, candidate]
FLUENT = lambda b: (b['true_success'] > 0) & ~(b['turn_grasp'] > 90) & (b['v_min_grasp'] >= .05)


def by_d4(seen):
    """Candidate the learned choice of D4 and its Q(s, kind) would take: 0, 1, 2 are its mean actions."""
    return seen['pi'][:, NONE:].argmax(-1).cpu(), seen['q'].argmax(-1).cpu()


def brief(k):
    s = F.summary(k)
    r = {w: {q: s[w].get(q) for q in (*SHOW, 'below_20cm')} for w in ('all', 'front', 'side', 'behind')}
    b = BEHIND(k)
    r['depth_all_episodes'] = dict(all=round(float(k['depth_max'].mean()), 4), behind=round(float(k['depth_max'][b].mean()), 4))
    r['jerk_all_episodes'] = dict(all=round(float(k['jerk_int'].mean()), 1), behind=round(float(k['jerk_int'][b].mean()), 1))
    return r


# ------------------------------------------------------------------ before the learning
def may_learn(o):
    """Fixed before the measurement. All for the best of 8, chosen by the returns of the first run and judged by those of the second run (same candidates): success >= 95 %; from behind less than 25 cm; return from
    behind above that of D4's Q(s, kind) by more than two standard errors; not more than 1 % of the episodes with violations. Turning back above 5 % does not stop but is reported as a matter of the reward."""
    r, bad = o['chosen']['oracle_8_repeated'], []
    if r['all']['success'] < .95:
        bad.append(f"success {r['all']['success']}")
    if r['behind']['depth'] >= .25:
        bad.append(f"from behind {r['behind']['depth']} m")
    g = o['gain_over_Q_of_kind']['oracle_8_repeated']['behind']
    if g['gain'] <= 2 * g['error']:
        bad.append(f'no more than Q(s, kind) from behind: {g}')
    if r['all']['violations'] > .01 * o['scenes']:
        bad.append(f"{r['all']['violations']} episodes with violations")
    return bad


def oracle(a):
    """Six simulations -> results/ep/stage10/oracle.pt; what follows from them: study()."""
    t0, sim = time.time(), Sim(SCENES, K, SIZES)
    z, u = draws(SCENES, KINDS, 7)
    z2, u2 = draws(SCENES, MORE, 8)
    P, keep = {}, {}

    def go(name, **k):
        kw = dict(dict(z=z, u=u, scale=1.), **k)
        P[name], keep[name] = run(sim, SEED_ORACLE, lambda A, C: Candidates(A, C, **kw))
        print('ORACLE', name, 'differences between blocks', max([*keep[name]['differ'].values(), *keep[name]['obs'].values()]), 'transitions', keep[name]['steps'], round(time.time() - t0), 's', flush=True)
    go('same', same=True), go('S05', scale=.5), go('S10'), go('S20', scale=2.)
    best = {s: G(P[s]).amax(1) for s in ('S05', 'S10', 'S20')}
    s = max(best, key=lambda q: float(best[q].mean()))
    f = dict(S05=.5, S10=1., S20=2.)[s]
    go('again', scale=f), go('more', z=z2, u=u2, kinds=MORE, mean=0, scale=f)
    EP.mkdir(parents=True, exist_ok=True)
    torch.save(dict(P=P, keep=keep, s=s, f=f, seconds=round(time.time() - t0)), EP / 'oracle.pt')
    study(a)


def study(a):
    x = torch.load(EP / 'oracle.pt', map_location='cpu', weights_only=False)
    P, keep, s, f = (x[q] for q in ('P', 'keep', 's', 'f'))
    best = {q: G(P[q]).amax(1) for q in ('S05', 'S10', 'S20')}
    A, R, M = P[s], P['again'], P['more']
    d4c, qc = by_d4(keep[s]['seen'])
    b8, b16 = G(A).argmax(1), torch.cat((G(A), G(M)), 1).argmax(1)
    fl = torch.stack([FLUENT(b) for b in A], 1)
    good = torch.where(fl.any(1), G(A).masked_fill(~fl, -1e9).argmax(1), b8)
    ch = dict(D4=pick(A, d4c), D4_Q=pick(A, qc), none=A[0], one=A[1], two=A[2], oracle_3=pick(A[:3], G(A[:3]).argmax(1)), oracle_8=pick(A, b8), oracle_16=pick([*A, *M], b16), oracle_8_fluent=pick(A, good),
              D4_repeated=pick(R, d4c), D4_Q_repeated=pick(R, qc), oracle_3_repeated=pick(R, G(A[:3]).argmax(1)), oracle_8_repeated=pick(R, b8), oracle_8_fluent_repeated=pick(R, good))
    S, beh = G(P['same']), BEHIND(A[0])
    sp = lambda x: dict(all=round(float(x.mean()), 3), behind=round(float(x[beh].mean()), 3))
    out = dict(run=run_info(), model=str(MODEL), scenes=SCENES, factor=f, deviations=s,
               best_of_8_by_factor={q: dict(best=sp(v), mean_of_drawn=sp(G(P[q])[:, MEAN:].mean(1))) for q, v in best.items()},
               same_candidate=dict(note='one way (mean action) in all 8 blocks', best_minus_mean=sp(S.amax(1) - S.mean(1)), median_spread=sp((S.amax(1) - S.amin(1))), share_of_starts_with_another_success=round(float((torch.stack([b['true_success'] for b in P['same']], 1).std(1) > 0).float().mean()), 3), typical_difference=round(float((S[:, 1:] - S[:, :1]).abs().median()), 4)),
               starts_differ={q: dict(state=max(k['differ'].values()), observation=k['obs']) for q, k in keep.items()},
               chosen={q: brief(k) for q, k in ch.items()},
               gain_over_Q_of_kind={**{q: gain(k, ch['D4_Q_repeated' if 'repeated' in q else 'D4_Q']) for q, k in ch.items() if 'Q' not in q}},
               best_is={q: round(float((b8 == i).float().mean()), 3) for i, q in enumerate(('none', 'one', 'two', 'one a', 'two a', 'one b', 'two b', 'one c'))},
               transitions=dict(until_the_end_of_the_episodes=sum(k['steps'] for k in keep.values()), runs=len(keep)), seconds=x['seconds'])
    out['rule'] = may_learn(out) or 'go on'
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT / 'oracle.json', 'w'), indent=1)
    for q in ('best_of_8_by_factor', 'same_candidate', 'best_is', 'transitions', 'rule'):
        print('ORACLE', q, json.dumps(out[q]), flush=True)
    for q, r in out['chosen'].items():
        print('ORACLE', f'{q:25s}', {w: {i: r[w][i] for i in ('success', 'depth', 'jerk', 'turns_back', 'stops', 'fluent', 'discounted')} for w in ('all', 'behind')}, flush=True)
    print('ORACLE gains', json.dumps(out['gain_over_Q_of_kind']), flush=True)


# ------------------------------------------------------------------ data
STATS = ('depth_max', 'jerk_int', 'jerk_yaw_int', 'v_at_ir', 'v_at_hold', 'v_at_pass', 'exec_viol', 'contact_table', 'unsafe', 'via_passed')


def gather(e, actor, critic, seed, last_start, stop, scale=1., budget=None):
    """Groups of K lanes from the same start; a new start as soon as all K episodes (and the second after a success) are over. Returns as in far_eval.rollout (test_return). No start after step
    last_start; ends when all are over, at step `stop`, or before the budget of simulated transitions would be passed. -> data [start, candidate, ...] on the CPU, counts"""
    n, T, N, dev = e.N // e.tiles, e.tiles, e.N, e.device
    g, dt = torch.Generator(device=dev).manual_seed(seed + 1), e.cfg.tick
    C = Candidates(actor, critic, None, None, scale=scale)
    slot, begun, S, now = {}, torch.zeros(n, dtype=torch.bool, device=dev), [], dict()

    def choose(env, o, d, start):
        C.z, C.u = torch.randn(n, T, CONT, generator=g, device=dev), torch.rand(n, T, generator=g, device=dev)
        x = C(env, o, d, start)
        if bool(begun.any()):
            info = env.start_info()
            C.seen.update({q: info[q][:n] for q in ('i_side', 'i_yaw', 'i_dist', 'i_v_lim', 'i_key')})
            now['differ'] = max(now.get('differ', 0.), *(float((y.view(T, n, -1) - y.view(T, n, -1)[:1])[:, begun].abs().max()) for y in (o['policy'], o['via'], o['noise'], e.ref[0], e.ref[1], e.ref[2])))
            for q, v in C.seen.items():
                slot[q] = v.clone() if q not in slot else torch.where(begun.view(-1, *([1] * (v.dim() - 1))), v, slot[q])
        return x
    fn = acting(actor, choose)
    e.last_plan = None
    e.gen.manual_seed(seed)
    e.reset(torch.ones(N, dtype=torch.bool, device=dev))
    z = lambda t=torch.float: torch.zeros(N, dtype=t, device=dev)
    done, disc, left, intact, late, peak, age, active = z(torch.bool), z(), z(torch.long), z(torch.bool), z(torch.bool), z(), z(), torch.ones(n, dtype=torch.bool, device=dev)
    rec, V, L = {}, [], torch.ones(n, dtype=torch.long, device=dev) * 0
    begun[:] = True
    k, count = 0, 0
    while k < stop and bool(active.any()) and (budget is None or (k + 1) * N <= budget):
        plan = fn(e)
        begun = begun & False
        r, te, _, info = e.step_plan(plan)
        for f in info['frames'] if bool((left > 0).any()) else []:
            peak = torch.maximum(peak, f['contact'] * (left > 0))
            intact &= f['truep'] | (left == 0)
            late |= (left > 0) & intact & (f['pass_t'] >= e.cfg.pass_time - 1e-4) & (peak <= 2.)
        disc += r * ~done * e.cfg.gamma ** age
        count += int((~done & active.repeat(T)).sum())
        new = te & ~done
        sp = torch.stack([f['v'][:, :2] for f in info['frames']], 1)
        V.append(torch.cat((sp.mean(1), sp.norm(dim=-1).amin(1)[:, None]), -1))      # mean velocity and lowest speed of this 0.1 s
        ep = info['episode']
        for q, x in {**{q: ep.get(q, z()) for q in STATS}, 't_ir': ep['t_ir'], 't_hold': ep['t_hold'], 'time': ep['time'], 'steps': ep['steps'], 'reason': info['reason'].float(), 'true_at_end': info['true'].float(), 'first_step': L.repeat(T).float()}.items():
            rec[q] = torch.where(new, x.float(), rec.get(q, z()))
        over, left = left == 1, (left - 1).clamp_min(0)
        won = new & (info['reason'] == 1)
        if bool(won.any()):
            for f in info['frames']:
                past = won & ~f['live']
                intact = torch.where(won & f['live'], f['truep'], intact & (f['truep'] | ~past))
                peak = torch.where(won & f['live'], e.max_contact, torch.maximum(peak, f['contact'] * past))
                late |= past & intact & (f['pass_t'] >= e.cfg.pass_time - 1e-4) & (peak <= 2.)
            left = torch.where(won, FE.TAIL, left)
        done |= new
        age, k = age + 1, k + 1
        full = active & (done & (left == 0)).view(T, n).all(0)
        if bool(full.any()):
            true = (rec['true_at_end'] > 0) | ((rec['reason'] == 1) & late)
            by = lambda x: x.view(T, n).transpose(0, 1)[full].clone()
            W = torch.stack(V[-e.cfg.max_steps - 40:])                      # direction 0.3 s before the beam and after the hold, lowest speed from 0.5 s before to 0.5 s after
            o0 = k - len(W)
            ir, ho = ((rec[q] / e.cfg.dt).ceil().long() - 1 + rec['first_step'].long() - o0 for q in ('t_ir', 't_hold'))
            ar, at = torch.arange(N, device=dev), lambda i: W[i.clamp(0, len(W) - 1), ar]
            b0, a0 = sum(at(ir - j)[:, :2] for j in (1, 2, 3)) / 3, sum(at(ho + j)[:, :2] for j in (0, 1, 2)) / 3
            held = (rec['t_ir'] > 0) & (rec['t_hold'] > 0)
            turn = torch.where(held, torch.arccos((nn.functional.normalize(b0, dim=-1) * nn.functional.normalize(a0, dim=-1)).sum(-1).clamp(-1, 1)) * 180 / math.pi, math.nan)
            i = torch.arange(len(W), device=dev)[:, None]
            slow = torch.where(held, W[..., 2].masked_fill((i < ir - 5) | (i > ho + 5), 9.).amin(0), math.nan)
            S.append({**{q: v[full].clone() for q, v in slot.items()}, 'G': by(disc), 'true_success': by(true.float()), 'turn': by(turn), 'v_min': by(slow), 'place': full.nonzero()[:, 0], **{q: by(rec[q]) for q in (*STATS, 'time', 'steps', 'reason')}})
        begun = full & (k <= last_start)
        active = active & ~(full & ~begun)
        m = begun.repeat(T)
        e.reset((te & (left == 0)) | over | m)
        L = torch.where(begun, k, L)
        done, left, intact, late = done & ~m, torch.where(m, 0, left), intact & ~m, late & ~m
        disc, peak, age = disc * ~m, peak * ~m, age * ~m
        rec = {q: x * ~m for q, x in rec.items()}
    out = {q: torch.cat([s[q] for s in S]).cpu() for q in S[0]}
    out['scene_id'], out['candidate_id'] = torch.arange(len(out['G'])), torch.arange(T)
    return out, dict(starts=len(out['G']), episodes=len(out['G']) * T, transitions_of_episodes=count, simulated=k * N, steps=k, unfinished_starts_left_out=int(active.sum()), largest_difference_between_blocks=now.get('differ'))


def collect(a):
    t0, sim, f = time.time(), Sim(SCENES, K, SIZES), json.load(open(OUT / 'oracle.json'))['factor']
    e = sim.env()
    actor, critic = d4(e)
    before = [{k: v.clone() for k, v in m.state_dict().items()} for m in (actor, critic)]
    steps, t1 = CAP // e.N, time.time()
    with torch.inference_mode():
        D, info = gather(e, actor, critic, SEED_DATA, steps - 130, steps, f, CAP)
    assert all(torch.equal(v, b[k]) for m, b in zip((actor, critic), before) for k, v in m.state_dict().items()), 'D4 has changed'
    D['layout'] = e.layout
    info.update(factor=f, seconds=round(time.time() - t1), seconds_with_start=round(time.time() - t0), per_second=round(info['simulated'] / (time.time() - t1)), mean_return_by_candidate=[round(float(x), 2) for x in D['G'].mean(0)], success_by_candidate=[round(float(x), 3) for x in D['true_success'].mean(0)], run=run_info())
    EP.mkdir(parents=True, exist_ok=True)
    torch.save(dict(data=D, info=info), EP / 'data.pt')
    json.dump(info, open(OUT / 'data.json', 'w'), indent=1)
    print('DATA', json.dumps(info), flush=True)


# ------------------------------------------------------------------ evaluator
def map_columns(layout):
    """Columns of the map in the observation 'policy'."""
    i, out = 0, []
    for name, n in layout:
        out += range(i, i + n) if name in MAP else []
        i += n
    return out


class Evaluator(nn.Module):
    """Q(s, a): MLP on the observations before the decision and the described candidate -> discounted return."""

    def __init__(self, n_policy, n_via, n_cand, drop=(), no_map=False):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_policy + n_via + n_cand, 256), nn.ELU(), nn.Linear(256, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU(), nn.Linear(128, 1))
        keep_p, keep_v = torch.ones(n_policy), torch.ones(n_via)
        if no_map:
            keep_p[list(drop)], keep_v[RINGS] = 0., 0.
        for k, v in dict(use=torch.cat((keep_p, keep_v)), mean=torch.zeros(n_policy + n_via), std=torch.ones(n_policy + n_via), g_mean=torch.zeros(()), g_std=torch.ones(())).items():
            self.register_buffer(k, v)

    def fit(self, s, G):
        self.mean.copy_(s.mean(0)), self.g_mean.copy_(G.mean()), self.g_std.copy_(G.std())
        sd = s.std(0)
        self.std.copy_(torch.where(sd > 1e-4, sd, 1.))

    def forward(self, s, cand):
        """s [B, n] once per start, cand [B, k, m] -> [B, k], in units of the return."""
        x = ((s - self.mean) / self.std).clamp(-5, 5) * self.use
        return self.net(torch.cat((x[:, None].expand(-1, cand.shape[1], -1), cand), -1))[..., 0] * self.g_std + self.g_mean


def loss_of(q, G, alpha):
    """Mean squared error + alpha x mean squared error of all differences inside a start = 2 / (K - 1) x sum of the centred squared errors."""
    e = q - G
    k = e.shape[1]
    return e.square().mean() + alpha * 2 * (e - e.mean(1, keepdim=True)).square().sum(1).mean() / (k - 1)


def rank(x):
    return x.argsort(1).argsort(1).float()


def judge(q, G, base=None):
    """Choice by q [B, k] against the returns G. base: candidate of D4's Q(s, kind)."""
    a, i, best = torch.arange(len(G), device=G.device), q.argmax(1), G.amax(1)
    c = lambda x: x - x.mean(1, keepdim=True)
    r, s = c(rank(q)), c(rank(G))
    out = dict(rmse=(q - G).square().mean().sqrt(), regret=(best - G[a, i]).mean(), spearman=((r * s).sum(1) / (r.norm(dim=1) * s.norm(dim=1)).clamp_min(1e-6)).mean(), top1=(i == G.argmax(1)).float().mean(), better_than_none=(G[a, i] > G[:, 0]).float().mean(), chosen_return=G[a, i].mean(), gain_over_none=(G[a, i] - G[:, 0]).mean(), corr_of_differences=torch.corrcoef(torch.stack((c(q).flatten(), c(G).flatten())))[0, 1])
    if base is not None:
        b = G[a, base]
        out.update(gain_over_Q_of_kind=(G[a, i] - b).mean(), error=(G[a, i] - b).std() / len(G) ** .5, room=(best - b).mean())
        out['share_of_room'] = out['gain_over_Q_of_kind'] / out['room'] if out['room'] > .1 else torch.tensor(math.nan)
    return {k: round(float(v), 4) for k, v in out.items()}


def split(place):
    """By place in the block, i.e. by table and object size as well as by start: 80 / 10 / 10 %."""
    return place < int(.8 * SCENES), (place >= int(.8 * SCENES)) & (place < int(.9 * SCENES)), place >= int(.9 * SCENES)


def train_one(D, m, alpha, no_map, seed, epochs=400, patience=40, batch=256, lr=1e-3, part=1.):
    torch.manual_seed(seed)
    tr, va = m[0].nonzero()[:, 0], m[1].nonzero()[:, 0]
    tr = tr[torch.randperm(len(tr), device=tr.device)[:int(part * len(tr))]]
    net = Evaluator(D['policy'].shape[1], D['via'].shape[1], D['decoded'].shape[2], map_columns(D['layout']), no_map).to(DEV)
    net.fit(D['s'][tr], D['G'][tr])
    opt, best, wait, hist = torch.optim.Adam(net.parameters(), lr=lr), (1e9, 0, None), 0, []
    for ep in range(epochs):
        for i in tr[torch.randperm(len(tr), device=DEV)].split(batch):
            l = loss_of(net(D['s'][i], D['decoded'][i]), D['G'][i], alpha) / net.g_std ** 2
            opt.zero_grad(), l.backward(), opt.step()
        with torch.no_grad():
            r = judge(net(D['s'][va], D['decoded'][va]), D['G'][va])
        hist.append((round(float(l), 4), r['regret'], r['rmse']))
        if r['regret'] < best[0]:
            best, wait = (r['regret'], ep, copy.deepcopy(net.state_dict())), 0
        else:
            wait += 1
            if wait > patience:
                break
    net.load_state_dict(best[2])
    return net.eval(), dict(epoch=best[1], epochs=ep + 1, validation_regret=best[0], history=hist[::max(1, len(hist) // 40)])


def load_data(path=None):
    x = torch.load(path or EP / 'data.pt', map_location='cpu', weights_only=False)['data']
    D = {k: v.to(DEV) if torch.is_tensor(v) else v for k, v in x.items()}
    D['s'] = torch.cat((D['policy'], D['via']), -1)
    D['base'] = D['q'].argmax(-1)
    return D


VARIANTS = dict(E1=(0., False), E2=(1., False), E1_no_map=(0., True), E2_no_map=(1., True))


def learn(a):
    t0, D = time.time(), load_data()
    m = split(D['place'])
    side = D['i_side'].abs() * 180 / math.pi
    W = dict(all=side > -1, front=side < 45, side=(side >= 45) & (side < 135), behind=side >= 135)
    res = dict(run=run_info(), starts=[int(x.sum()) for x in m], variants={}, learning_curve={})
    te = m[2]
    with torch.no_grad():
        kq = D['q'][:, [k - 1 for k in KINDS]]                              # Q(s, kind) - V(s) of D4 as a value of the candidates
        res['Q_of_kind'] = {w: judge(kq[te & x] - 1e-4 * torch.arange(K, device=DEV), D['G'][te & x], D['base'][te & x]) for w, x in W.items()}
        pol = D['pi'][:, NONE:].argmax(-1)
        res['D4'] = {w: judge(nn.functional.one_hot(pol, K).float()[te & x], D['G'][te & x], D['base'][te & x]) for w, x in W.items()}
        for d in (res['D4'], res['Q_of_kind']):                             # no predictions of the return
            [v.pop('rmse') for v in d.values()]
    for name, (al, nm) in VARIANTS.items():
        runs = []
        for seed in range(5):
            net, info = train_one(D, m, al, nm, seed)
            with torch.no_grad():
                q = net(D['s'], D['decoded'])
            r = dict(seed=seed, **info, test={w: judge(q[te & x], D['G'][te & x], D['base'][te & x]) for w, x in W.items()}, train=judge(q[m[0]], D['G'][m[0]], D['base'][m[0]]), chosen_kinds={w: [round(float((q[te & x].argmax(1) == i).float().mean()), 3) for i in range(K)] for w, x in W.items()},
                     by_kind={n: dict(rmse=round(float((q - D['G'])[te][:, ix].square().mean().sqrt()), 3), bias=round(float((q - D['G'])[te][:, ix].mean()), 3)) for n, ix in dict(none=[0], one=[1, 3, 5, 7], two=[2, 4, 6]).items()})
            runs.append((r['validation_regret'], r, net))
        runs.sort(key=lambda x: x[0])                                       # the one used: smallest regret on the validation starts
        torch.save(dict(state=runs[0][2].state_dict(), sizes=(D['policy'].shape[1], D['via'].shape[1], D['decoded'].shape[2]), drop=map_columns(D['layout']), no_map=nm, seed=runs[0][1]['seed']), OUT / f'{name}.pt')
        t = lambda w, k: [round(float(f(torch.tensor([x[1]['test'][w][k] for x in runs]))), 3) for f in (torch.mean, torch.std)]
        res['variants'][name] = dict(used=runs[0][1], five_starts_of_the_network={w: {k: t(w, k) for k in ('regret', 'gain_over_Q_of_kind', 'spearman', 'top1', 'rmse')} for w in W}, seeds=[{k: v for k, v in x[1].items() if k != 'history'} for x in runs])
        print('LEARN', name, 'epoch', runs[0][1]['epoch'], 'test', {w: runs[0][1]['test'][w] for w in ('all', 'behind')}, 'mean, sd of five', res['variants'][name]['five_starts_of_the_network']['all'], res['variants'][name]['five_starts_of_the_network']['behind'], flush=True)
    for part in (.125, .25, .5, 1.):                                        # would more data help
        x = [train_one(D, m, 1., False, s, part=part)[0] for s in range(3)]
        with torch.no_grad():
            j = [judge(n(D['s'][te], D['decoded'][te]), D['G'][te], D['base'][te]) for n in x]
        res['learning_curve'][str(part)] = {k: round(sum(r[k] for r in j) / 3, 3) for k in ('regret', 'spearman', 'gain_over_Q_of_kind')}
    print('LEARN reference: Q(s, kind)', res['Q_of_kind']['all'], res['Q_of_kind']['behind'], 'D4', res['D4']['all'], 'curve', res['learning_curve'], round(time.time() - t0), 's', flush=True)
    res['seconds'] = round(time.time() - t0)
    json.dump(res, open(OUT / 'learn.json', 'w'), indent=1)


def evaluator(name, device=DEV):
    c = torch.load(OUT / f'{name}.pt', map_location=device, weights_only=False)
    n = Evaluator(*c['sizes'], c['drop'], c['no_map']).to(device)
    n.load_state_dict(c['state'])
    return n.eval()


class Online:
    """choose() of D5 while the robot moves: K candidates, one batch through the evaluator, the best one. No simulation. nets: one per block ('D4', 'D4_Q' or an Evaluator). z, u [starts, K]."""

    def __init__(self, actor, critic, z, u, nets, scale):
        self.critic, self.z, self.u, self.nets, self.scale, self.index = critic, z, u, nets, scale, None

    def __call__(self, e, o, d, start):
        T = len(self.nets)
        n = e.N // T
        C = propose(d, KINDS, MEAN, self.z.repeat(T, 1, 1), self.u.repeat(T, 1), self.scale)
        X, s = torch.stack([describe(e, C[:, i]) for i in range(K)], 1), torch.cat((o['policy'], o['via']), -1)
        q = torch.stack([self.critic.over_v(o, torch.full((e.N,), k, device=e.device)) for k in (NONE, ONE, TWO)], -1)
        v = []
        for i, net in enumerate(self.nets):
            b = slice(i * n, (i + 1) * n)
            v.append(d.pi[b, NONE:].argmax(-1) if net == 'D4' else q[b].argmax(-1) if net == 'D4_Q' else net(s[b], X[b]).argmax(-1))
        i = torch.cat(v)
        self.index = i.clone() if self.index is None else self.index        # of the first start of every lane
        return C[torch.arange(e.N, device=e.device), i]


def common_draws():
    return draws(2048, KINDS, 9)


def final(a):
    """Common 2,048 starts: 4 candidates per simulation, twice; then E1, E2 (and D4, D4_Q as a check) online."""
    t0, sim, f = time.time(), Sim(2048, 4), json.load(open(OUT / 'oracle.json'))['factor']
    z, u = common_draws()
    B, seen, differ = [], [], []
    for h in (slice(0, 4), slice(4, 8)):
        class Half(Candidates):
            def __call__(s, e, o, d, start):
                C, X = propose(d, KINDS, MEAN, z.repeat(4, 1, 1), u.repeat(4, 1), f), {}
                n, ar = e.N // 4, torch.arange(e.N, device=DEV)
                g = C[ar, (ar // n) + h.start]
                if s.seen is None:
                    q = torch.stack([s.critic.over_v(o, torch.full((e.N,), k, device=DEV)) for k in (NONE, ONE, TWO)], -1)
                    s.seen = dict(policy=o['policy'][:n].clone(), via=o['via'][:n].clone(), decoded=torch.stack([describe(e, C[:, i])[:n] for i in range(K)], 1), pi=d.pi[:n].exp().clone(), q=q[:n].clone(), raw=C[:n].clone())
                return g
        x, k = run(sim, FE.SEED, lambda A, C: Half(A, C, z, u))
        B, seen, differ = B + x, seen + [k['seen']], differ + [k['differ']]
        print('FINAL candidates', h, round(time.time() - t0), 's', flush=True)
    nets, box = ['D4', 'D4_Q', evaluator('E1'), evaluator('E2')], {}

    def make(A, C):
        box['on'] = Online(A, C, z, u, nets, f)
        return box['on']
    O, _ = run(sim, FE.SEED, make)
    torch.save(dict(B=B, seen=seen, differ=differ, O=O, idx=box['on'].index.view(4, -1).cpu(), f=f, seconds=round(time.time() - t0)), EP / 'common.pt')
    print('FINAL online', round(time.time() - t0), 's', flush=True)
    compare(a)


def compare(a):
    x = torch.load(EP / 'common.pt', map_location=DEV, weights_only=False)
    cpu = lambda B: [{k: v.cpu() for k, v in b.items()} for b in B]
    B, O, seen, differ, idx, f = cpu(x['B']), cpu(x['O']), x['seen'], x['differ'], x['idx'].cpu(), x['f']
    same = {k: float((seen[0][k] - seen[1][k]).abs().max()) for k in seen[0]}
    s0 = torch.cat((seen[0]['policy'], seen[0]['via']), -1)
    with torch.no_grad():
        q = {n: evaluator(n)(s0, seen[0]['decoded']).cpu() for n in VARIANTS}
    d4c, qc = by_d4(seen[0])
    off = dict(D4=d4c, D4_Q=qc, **{f'D5_{n}': v.argmax(1) for n, v in q.items()}, oracle_3=G(B[:3]).argmax(1), oracle_8=G(B).argmax(1))
    ref = torch.load(F.EP / 'D3G_4.92M.pt', weights_only=False, map_location='cpu')['k']
    old = torch.load(HERE / 'results/ep/stage9/D4_2.36M_policy.pt', weights_only=False, map_location='cpu')['k']
    assert all(torch.equal(x['i_key'], B[0]['i_key']) for x in (ref, old))
    X = {'D3G': ref, 'D4_stage9': old, 'none': B[0], 'one': B[1], 'two': B[2], **{n: pick(B, i) for n, i in off.items()}, 'D4_online': O[0], 'D4_Q_online': O[1], 'D5_E1_online': O[2], 'D5_E2_online': O[3]}
    side = B[0]['i_side'].abs() * 180 / math.pi
    W = dict(all=side > -1, front=side < 45, side=(side >= 45) & (side < 135), behind=side >= 135)
    g = G(B)
    out = dict(run=run_info(), factor=f, table={n: brief(k) for n, k in X.items()}, gain_over_Q_of_kind={n: gain(k, X['D4_Q_online' if 'online' in n else 'D4_Q']) for n, k in X.items() if 'Q' not in n}, gain_over_D3G={n: gain(k, ref) for n, k in X.items() if 'D5' in n or n.startswith('D4')},
               judge={n: {w: judge(v[m], g[m], qc[m]) for w, m in W.items()} for n, v in q.items()}, same_candidates_in_both_halves=same, starts_differ=[max(d.values()) for d in differ],
               online_picks_the_same=[round(float((idx[i] == off[n]).float().mean()), 4) for i, n in enumerate(('D4', 'D4_Q', 'D5_E1', 'D5_E2'))], online_against_collected={n: dict(return_typical_difference=round(float((O[i]['discounted'] - X[n]['discounted']).abs().median()), 4), mean=round(float((O[i]['discounted'] - X[n]['discounted']).mean()), 3), other_success=round(float((O[i]['true_success'] != X[n]['true_success']).float().mean()), 4)) for i, n in enumerate(('D4', 'D4_Q', 'D5_E1', 'D5_E2'))},
               chosen={n: {w: [round(float((i[m] == j).float().mean()), 3) for j in range(K)] for w, m in W.items()} for n, i in off.items()}, common_success=common(X, ('D3G', 'D4_online', 'D4_Q_online', 'D5_E1_online', 'D5_E2_online')))
    out['inference_ms'] = timing(seen[0])
    out['seconds'] = x['seconds']
    json.dump(out, open(OUT / 'final.json', 'w'), indent=1)
    torch.save(dict(X=X, index=off, q=q, G=g, seen=seen[0]), EP / 'final.pt')
    for n, r in out['table'].items():
        print('FINAL', f'{n:14s}', {w: {i: r[w][i] for i in ('success', 'depth', 'jerk', 'hold_speed', 'turns_back', 'stops', 'fluent', 'discounted')} for w in ('all', 'behind')}, flush=True)
    for n in ('gain_over_Q_of_kind', 'gain_over_D3G', 'judge', 'online_picks_the_same', 'online_against_collected', 'common_success', 'inference_ms', 'same_candidates_in_both_halves', 'chosen'):
        print('FINAL', n, json.dumps(out[n]), flush=True)


def repeat(a):
    """The best of 3 and of 8 on the common starts, run again in other lanes: the same lane gives the same episode again (oracle(): 'again' is therefore no independent repetition), another lane does not. What is
    left of the lead was a property of the candidate. -> results/stage10/repeat.json"""
    x = torch.load(EP / 'final.pt', map_location='cpu', weights_only=False)
    f, X, g, a_ = json.load(open(OUT / 'final.json'))['factor'], x['X'], x['G'], torch.arange(2048)
    sim, (z, u) = Sim(2048, 4), common_draws()
    i8, i3 = x['index']['oracle_8'], x['index']['oracle_3']                 # candidate j ran in block j % 4
    ix = torch.cat((i8, i8, i3, i3)).to(DEV)

    def make(A, C):
        return lambda e, o, d, start: propose(d, KINDS, MEAN, z.repeat(4, 1, 1), u.repeat(4, 1), f)[torch.arange(e.N, device=DEV), ix]
    O, _ = run(sim, FE.SEED, make)
    torch.save(O, EP / 'repeat.pt')
    two = lambda p, q, same: {k: torch.stack((p[k], q[k]))[same.long(), a_] for k in p}
    N = dict(oracle_8=two(O[0], O[1], i8 % 4 == 0), oracle_3=two(O[2], O[3], i3 % 4 == 2))
    Q = X['D4_Q']
    out = dict(run=run_info(), first={n: dict(brief(X[n]), gain_over_Q_of_kind=gain(X[n], Q)) for n in N}, other_lanes={n: dict(brief(k), gain_over_Q_of_kind=gain(k, Q)) for n, k in N.items()}, lead_lost={n: gain(k, X[n]) for n, k in N.items()})
    json.dump(out, open(OUT / 'repeat.json', 'w'), indent=1)
    for n in N:
        for w in ('first', 'other_lanes'):
            print('REPEAT', n, w, out[w][n]['gain_over_Q_of_kind'], {s: {i: out[w][n][s][i] for i in ('success', 'depth', 'jerk', 'turns_back', 'stops', 'fluent', 'discounted')} for s in ('all', 'behind')}, flush=True)


def common(X, names):
    """Depth and jerk over the starts where all of them succeed."""
    m, b = torch.stack([X[n]['true_success'] > 0 for n in names]).all(0), BEHIND(X[names[0]])
    return dict(starts=int(m.sum()), **{n: {w: dict(depth=round(float(X[n]['depth_max'][m & s].mean()), 4), jerk=round(float(X[n]['jerk_int'][m & s].mean()), 1)) for w, s in (('all', b | True), ('behind', b))} for n in names})


def timing(seen):
    """One state, K candidates, evaluator only."""
    out = {}
    for dev in ('cuda:0', 'cpu'):
        n, s, c = evaluator('E2', dev), torch.cat((seen['policy'], seen['via']), -1)[:1].to(dev), seen['decoded'][:1].to(dev)
        if dev == 'cpu':
            torch.set_num_threads(1)
        t = []
        with torch.no_grad():
            for _ in range(300):
                t0 = time.perf_counter()
                n(s, c).argmax(1).item()
                t.append(1000 * (time.perf_counter() - t0))
        t = torch.tensor(t[50:])
        out[dev] = dict(median=round(float(t.median()), 3), p99=round(float(t.quantile(.99)), 3))
    return out


def film_policy(env, which):
    """D5 ('E1', 'E2', 'E3' of stage 11), 'D4_Q' or 'D4' for far_film: 2,048 lanes, the candidates of final()."""
    A, C = d4(env)
    z, u = common_draws()
    return acting(A, Online(A, C, z, u, [which if which.startswith('D4') else __import__('far_eleven').evaluator(which) if which == 'E3' else evaluator(which)], json.load(open(OUT / 'oracle.json'))['factor']))


def report(a):
    """learning.png, ways.png from the saved results (no simulator)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    O, L, R = (json.load(open(OUT / f'{q}.json')) for q in ('oracle', 'learn', 'final'))
    S = torch.load(EP / 'final.pt', weights_only=False, map_location='cpu')
    X, C = S['X'], dict(D3G='#8a8a8a', D4_online='#257de0', D4_Q_online='#8a4fd0', D5_E1_online='#f47230', D5_E2_online='#c23a6b', oracle_3='#7fc8ae', oracle_8='#19a06e')
    name = dict(D3G='D3-G', D4_online='D4', D4_Q_online='D4, kind by Q', D5_E1_online='D5 E1', D5_E2_online='D5 E2', oracle_3='best of 3\nafterwards', oracle_8='best of 8\nafterwards')
    fig, ax = plt.subplots(2, 3, figsize=(19, 9))
    f = ('S05', 'S10', 'S20')
    for w, c in (('all', '#257de0'), ('behind', '#19a06e')):
        ax[0, 0].plot([.5, 1, 2], [O['best_of_8_by_factor'][q]['best'][w] for q in f], color=c, lw=2, marker='o', label=f'best of 8, {w}'), ax[0, 0].plot([.5, 1, 2], [O['best_of_8_by_factor'][q]['mean_of_drawn'][w] for q in f], color=c, lw=2, ls=':', marker='o', label=f'mean of the drawn ones, {w}')
    ax[0, 0].set(title='discounted return against the factor on the deviations', xlabel='factor')
    for n, c in (('E1', C['D5_E1_online']), ('E2', C['D5_E2_online'])):
        h = L['variants'][n]['used']['history']
        ax[0, 1].plot(range(len(h)), [x[1] for x in h], color=c, lw=2, label=f'{n}, validation')
    ax[0, 1].set(title='regret while learning', xlabel='epochs (thinned)', ylim=(0, None))
    k = [float(q) for q in L['learning_curve']]
    ax[0, 2].plot([q * L['starts'][0] for q in k], [L['learning_curve'][q]['gain_over_Q_of_kind'] for q in L['learning_curve']], color=C['D5_E2_online'], lw=2, marker='o', label='E2 on the test starts')
    ax[0, 2].axhline(0, color='#333', lw=1), ax[0, 2].set(title='gain over the kind by Q against the number of starts learned from', xlabel='starts')
    for q, key, sc, tt in ((ax[1, 0], 'depth', 100, 'from behind: mean largest intrusion [cm]'), (ax[1, 1], 'discounted', 1, 'from behind: discounted return'), (ax[1, 2], 'fluent', 100, 'all: success without stopping or turning back [%]')):
        v = [sc * R['table'][n]['all' if key == 'fluent' else 'behind'][key] for n in C]
        q.bar_label(q.bar(range(len(C)), v, .6, color=list(C.values())), fmt='%.1f', fontsize=9), q.set_xticks(range(len(C)), [name[n] for n in C], fontsize=8), q.set_title(tt), q.set_ylim(min(v) * .8, max(v) * 1.05)
    for q in ax.flat:
        q.spines[['top', 'right']].set_visible(False)
    for q in ax[0]:
        q.legend(frameon=False, fontsize=8)
    fig.tight_layout(), fig.savefig(OUT / 'learning.png', dpi=90)
    look = dict(D3G='#8a8a8a', D4_online='#257de0', D4_Q_online='#8a4fd0', D5_E2_online='#c23a6b')
    sd = X['D3G']['i_side'].abs() * 180 / math.pi
    ok = torch.stack([X[n]['true_success'] > 0 for n in look]).all(0) & (X['D3G']['i_dist'] > 2)
    lanes = [int(i) for m, z in ((sd > 150, 4), ((sd > 60) & (sd < 120), 2), (sd < 30, 2)) for i in (ok & m).nonzero()[:z, 0]]      # the first ones, not chosen by their outcome
    fig, ax = plt.subplots(2, 4, figsize=(20, 10))
    for q, i in zip(ax.flat, lanes):
        q.fill(*X['D3G']['table'][i].numpy().T, color='#8a6d3b', alpha=.2, lw=0)
        for n, c in look.items():
            q.plot(*X[n]['track'][i].numpy().T, color=c, lw=1.7, ls='--' if n == 'D4_online' else '-', label=f"{name[n]}: {100 * float(X[n]['depth_max'][i]):.0f} cm, return {float(X[n]['discounted'][i]):.1f}")
        q.set_aspect('equal'), q.set_title(f'episode {i}, start {float(sd[i]):.0f} deg from the open side', fontsize=9), q.legend(frameon=False, fontsize=7)
    fig.tight_layout(), fig.savefig(OUT / 'ways.png', dpi=90)


def pipeline(a):
    t00, times, log = time.time(), [], open(OUT / 'pipeline.log', 'a')
    for x in ('oracle', 'collect', 'learn', 'final'):
        if x == 'oracle' and (OUT / 'oracle.json').exists():
            continue
        t = time.time()
        code = subprocess.run([sys.executable, 'far_d5.py', x], stdout=log, stderr=subprocess.STDOUT, cwd=HERE).returncode
        times.append(dict(part=x, seconds=round(time.time() - t)))
        print('PIPELINE', times[-1], 'exit', code, flush=True)
        json.dump(dict(parts=times, seconds=round(time.time() - t00)), open(OUT / 'pipeline.json', 'w'), indent=1)
        if code or not (OUT / {'oracle': 'oracle.json', 'collect': 'data.json', 'learn': 'learn.json', 'final': 'final.json'}[x]).exists():      # Kit ends with 0 after an exception
            raise SystemExit(f'{x} failed')
        if x == 'oracle' and json.load(open(OUT / 'oracle.json'))['rule'] != 'go on':
            return print('END', json.load(open(OUT / 'oracle.json'))['rule'], flush=True)
    print('END', round(time.time() - t00), 's', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('what', choices=('oracle', 'study', 'collect', 'learn', 'final', 'compare', 'repeat', 'pipeline', 'report'))
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    globals()[a.what](a)
    if a.what in ('oracle', 'collect', 'final', 'repeat'):
        FE.leave()
