"""Stage 9: D4 of stage 8 goes on with less noise on the numbers of a way and a kind of the first decision that is begun anew. Reward, physics and tasks unchanged.

  python far_nine.py prepare       # results/stage9/start.pt from results/stage8/D4/model_5M.pt, and the proof that nothing else has changed (no simulator)
  python far_nine.py pipeline      # diagnosis of the noise + evaluation at 0 M - rule - training to 1.25 M - evaluation - rule - training to 2.5 M - evaluation - report
  python far_nine.py report

Deviations of the numbers (g_log_std): factor .4 on all eleven (.5 -> .2, .15 -> .06, .4 -> .16, .08 -> .032, .25 -> .1). Only the starting value is changed, they stay parameters. Drawing, probability, entropy
and KL all read the same parameter."""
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

import far_eval as FE
import far_train4 as F
from far_config import HERE, run_info
from far_d4 import KEEP, NONE, ONE, TWO, GlobalEnv, Learner  # noqa: F401
from far_fast import NINE, NOISY, evaluate_first

OUT, EP, OLD = HERE / 'results/stage9', HERE / 'results/ep/stage9', HERE / 'results/stage8/D4/model_5M.pt'
START, STD = OUT / 'start.pt', .4
ALL = (*NINE, *NOISY)
PASSES = (('policy', 'drawn', 'none', 'one_free'), ('two_free', 'value_free', 'none_drawn', 'one_drawn'))
assert sorted(sum(PASSES, ())) == sorted(ALL)
GAINS = dict(one_free='none', two_free='none', value_free='none', policy='none', one_drawn='none_drawn')


def names(L):
    """Parameters in the order of the optimiser."""
    own = {id(p) for p in L.vpar}
    return ['actor.' + n for n, _ in L.actor.named_parameters()] + ['critic.' + n for n, p in L.critic.named_parameters() if id(p) in own]


def prepare(src=OLD, dst=START, env=None, seed=0):
    """New: head_k (kind of the first decision, begins with g_first for every state); g_log_std x STD. Everything else, the critics and the moments of Adam are taken over by name; the changed deviations and
    the new head begin with empty moments; first step with the learning rate 1e-5 (stage 7: a new Adam at 1.1e-4 gave a KL of 10 in one step)."""
    c = F.config(**{**F.STAGE9, 'num_envs': 512, 'mode': 'geometric'})
    env = env or GlobalEnv(c, F.DEV, record=True)
    ck = torch.load(src, map_location=F.DEV, weights_only=False)
    A = Learner(F.networks(env, replace(c, g_first_head=False), 'D4', src)[0], c, 1e-5)
    A.opt.load_state_dict(ck['learner']['opt'])
    from far_d4 import build4
    B = Learner(build4(env, c), c, 1e-5)
    miss, more = B.actor.load_state_dict(ck['alg']['actor_state_dict'], strict=False)
    assert not more and all(m.startswith('head_k') for m in miss), (miss, more)
    B.critic.load_state_dict(ck['alg']['critic_state_dict'])
    with torch.no_grad():
        B.actor.g_log_std += math.log(STD)
    so, na, nb = A.opt.state_dict()['state'], names(A), names(B)
    fresh = lambda n: n.startswith('actor.head_k') or n == 'actor.g_log_std'
    sd = B.opt.state_dict()
    sd['state'] = {i: copy.deepcopy(so[na.index(n)]) for i, n in enumerate(nb) if not fresh(n) and na.index(n) in so}
    B.opt.load_state_dict(sd)
    for i, p in enumerate([*B.actor.parameters(), *B.vpar]):
        assert p not in B.opt.state or B.opt.state[p]['exp_avg'].shape == p.shape
    # what has changed? on observations of a real run of the policy
    env.gen.manual_seed(seed), torch.manual_seed(seed)
    out, d = dict(run=run_info(), source=str(src)), {}
    big = lambda k, x: d.__setitem__(k, max(d.get(k, 0.), float(x.abs().max()) if x.numel() else 0.))
    with torch.inference_mode():
        env.reset(torch.ones(env.N, dtype=torch.bool, device=F.DEV))
        for _ in range(60):
            o = env.get_observations()
            a, b = A.actor.global_dist(o), B.actor.global_dist(o)
            f = env.first & ~env.was_held
            big('numbers of the ways', a.mean - b.mean), big('side', a.side - b.side), big('kind, later decisions and way out', (a.lk - b.lk)[~f]), big('deviations / wanted', b.std / a.std / STD - 1)
            want = .7 * torch.tensor([0., *c.g_first], device=F.DEV) + .3 * torch.tensor([0., 0., .5, .5], device=F.DEV)
            big('kind, first decision, from .7 g_first + .3 q', (b.lk.exp() - want)[f])
            big('V', A.critic(o) - B.critic(o)), big('Q - V', A.critic.over_v(o, 0 * env.first.long() + ONE) - B.critic.over_v(o, 0 * env.first.long() + ONE))
            env.set_global(a.sample())
            o = env.after_decision(o)
            x, y = A.actor(o), B.actor(o)
            big('10 Hz action (candidate, local plan, leaving)', x - y)
            env.step(x)
    out['largest_difference'] = d
    out['optimizer'] = dict(taken_over=len(sd['state']), begun_anew=[n for n in nb if fresh(n)], lr=1e-5)
    assert all(v < 1e-5 for v in d.values()), d
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(alg=dict(actor_state_dict=B.actor.state_dict(), critic_state_dict=B.critic.state_dict()), learner=dict(opt=B.opt.state_dict(), opt_q=ck['learner']['opt_q'], lr=1e-5), method='D4', transitions=0, source=str(src)), dst)
    json.dump(out, open(dst.with_suffix('.json'), 'w'), indent=1)
    print('PREPARED', json.dumps(out), flush=True)
    return A, B


class Big:
    """Four blocks of the common 2,048 starts in one simulation."""

    def __init__(self):
        c = F.config(**{**F.STAGE9, 'num_envs': 2048, 'minibatches': 4})
        self.c = replace(c, num_envs=4 * 2048)
        self.back = FE.backend(self.c, tiles=4)

    def run(self, path, passes, scales=None, first_head=True):
        env = type('Tiled', (GlobalEnv,), dict(tiles=4))(self.c, F.DEV, self.back, record=True)
        alg = F.networks(env, replace(self.c, g_first_head=first_head), 'D4', path)[0]
        alg.actor.eval(), alg.critic.eval()
        X = [evaluate_first(env, alg.actor, alg.critic, FE.SEED, p, None if scales is None else scales[i]) for i, p in enumerate(passes)]
        del env
        torch.cuda.empty_cache()
        return X


BEHIND = lambda k: k['i_side'].abs() * 180 / math.pi >= 135


def gain(x, y):
    """Same starts: discounted return, mean difference and its error, over all and from behind; depth where both succeed."""
    d, both, r = x['discounted'] - y['discounted'], (x['true_success'] > 0) & (y['true_success'] > 0), {}
    for w, m in (('all', d > -1e9), ('behind', BEHIND(x))):
        r[w] = dict(gain=round(float(d[m].mean()), 3), error=round(float(d[m].std() / m.sum() ** .5), 3), better=round(float((d[m] > 0).float().mean()), 3), depth=round(float((x['depth_max'] - y['depth_max'])[m & both].mean()), 4))
    return r


def save(X, tag):
    EP.mkdir(parents=True, exist_ok=True)
    for q, k in X.items():
        torch.save(dict(k=k, name=f'{tag}_{q}', run=run_info()), EP / f'{tag}_{q}.pt')


SHOW = ('success', 'depth', 'jerk', 'hold_speed', 'turn', 'turn_p95', 'turns_back', 'stops', 'fluent', 'executed', 'time', 'discounted', 'violations', 'table_contact')


def evaluate(big, path, out):
    t, n = time.time(), torch.load(path, map_location='cpu', weights_only=False)['transitions']
    X = {}
    for x in big.run(path, PASSES):
        X.update(x)
    save(X, f'D4_{n / 1e6:.2f}M')
    row = dict(transitions=n, level='L4', model=str(path), **F.summary(X['policy']), conditions={q: F.summary(k) for q, k in X.items() if q != 'policy'}, gains={q: gain(X[q], X[b]) for q, b in GAINS.items()}, seconds=round(time.time() - t, 1))
    q = torch.stack([X['none'][f'first_q_{z}'] for z in ('none', 'one', 'two')], -1)
    r = X['one_free']['discounted'] - X['none']['discounted']
    row['q'] = dict(picks=[round(float((q.argmax(-1) == i).float().mean()), 3) for i in range(3)], correlation_with_gain_of_one=round(float(torch.corrcoef(torch.stack((q[:, 1] - q[:, 0], r)))[0, 1]), 3))
    row['first_by_side'] = {w: {z: row[w][f'first_{z}'] for z in ('none', 'one', 'two')} for w in ('all', 'front', 'side', 'behind')}
    open(out / 'eval.jsonl', 'a').write(json.dumps(dict(row, success=row['all']['success'], grasp=row['all']['grasp'])) + '\n')
    for z, k in X.items():
        s = F.summary(k)
        for w in ('all', 'behind'):
            print(f'EVAL {n / 1e6:.2f}M {z:10s} {w:6s}', {i: s[w].get(i) for i in SHOW}, flush=True)
    print('GAINS', json.dumps(row['gains']), 'Q', row['q'], 'FIRST', row['first_by_side'], round(row['seconds']), 's', flush=True)
    return row


def diagnose(big):
    """Model of stage 8, noise of the numbers of the way at the first decision x 0, .2, .4, .6, 1 (first number: 0, .1, .2, .3, .5), one via state set at the first decision only. Twice: everything else by
    the mean action; everything else drawn as in the training. -> results/stage9/noise.json"""
    S = {0.: 0., .1: .2, .2: .4, .3: .6, .5: 1.}
    P = [(('none', 0.), ('one', 0.), ('one', .1), ('one', .2)), (('one', .3), ('one', .5), ('none_drawn', 0.), ('one_drawn', .2)), (('one_drawn', 0.), ('one_drawn', .1), ('one_drawn', .3), ('one_drawn', .5))]
    X = {}
    # conditions of one pass need different names: the deviation is put behind them
    for p, x in zip(P, big.run(OLD, [tuple(f'{q}@{s}' for q, s in p) for p in P], [[S[s] for _, s in p] for p in P], first_head=False)):
        X.update(x)
    save(X, 'noise')
    out = dict(run=run_info(), model=str(OLD), table={q: {w: {z: v[w][z] for z in SHOW} for w in ('all', 'behind')} for q, v in ((q, F.summary(k)) for q, k in X.items())},
               gain_over_no_way={q: gain(k, X['none_drawn@0.0' if 'drawn' in q else 'none@0.0']) for q, k in X.items() if q.startswith('one')})
    json.dump(out, open(OUT / 'noise.json', 'w'), indent=1)
    for q, g in out['gain_over_no_way'].items():
        print('NOISE', q, g, {z: out['table'][q]['behind'][z] for z in ('success', 'depth', 'turns_back', 'stops')}, flush=True)
    return out


def part(a):
    """One process with the large simulation: diagnosis and evaluations. A checkpoint with a row in eval.jsonl is not evaluated again."""
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / 'eval.jsonl'
    have = [json.loads(l)['transitions'] for l in open(f)] if f.exists() else []
    big = Big()
    if a.noise and not (OUT / 'noise.json').exists():
        diagnose(big)
    for p in a.models:
        if torch.load(p, map_location='cpu', weights_only=False)['transitions'] not in have:
            evaluate(big, p, out)


def may_start(noise):
    """Fixed before the diagnosis: at the new deviation (.2) a drawn way from behind may cost at most 1 against no way, everything else drawn as in the training."""
    g = noise['gain_over_no_way']['one_drawn@0.2']['behind']
    return [] if g['gain'] >= -1 else [f'a drawn way still costs {g} from behind']


def review(now, start, recent):
    """At 1.25 M; fixed before the run. Stop if drawn ways are worse than no way from behind (as drawn in the training, same starts) and have not improved by more than two standard errors, or if
    success < 90 %, more than 1 % of the episodes with violations or table contact, or an unstable update."""
    g, h, a = now['gains']['one_drawn']['behind'], start['gains']['one_drawn']['behind'], now['all']
    bad = []
    if g['gain'] < 0 and g['gain'] - h['gain'] <= 2 * math.hypot(g['error'], h['error']):
        bad.append(f'drawn ways are worse than no way and do not improve: {h} -> {g}')
    if a['success'] < .90:
        bad.append(f"true success {a['success']}")
    if a['violations'] > 20 or a['table_contact'] > 20:
        bad.append(f"{a['violations']} violations, {a['table_contact']} table contacts")
    if any(r['ratio0_local'] > .01 or r['ratio0_global'] > .01 for r in recent) or sum(r['kl'] for r in recent) / len(recent) > .05:
        bad.append('update not stable')
    return bad


def pipeline(a):
    out, t00 = Path(a.out), time.time()
    log, times = open(str(out) + '.log', 'a'), []

    def do(script, *x):
        t = time.time()
        code = subprocess.run([sys.executable, script, *map(str, x), '--out', str(out)], stdout=log, stderr=subprocess.STDOUT, cwd=HERE).returncode
        times.append(dict(part=' '.join(map(str, x))[:60], seconds=round(time.time() - t)))
        print('PIPELINE', times[-1], 'exit', code, flush=True)
        if code:
            raise SystemExit(f'failed, see {out}.log')
    rows = lambda f: [json.loads(l) for l in open(out / f)]
    train = lambda init, to, *more: do('far_train4.py', 'train', '--stage', 9, '--method', 'D4', '--apart', '--init', init, '--total', 2_500_000, '--transitions', to, '--marks', to / 1e6, *more)

    def end(why):
        json.dump(dict(stopped_by=why, seconds=round(time.time() - t00), parts=times), open(out / 'pipeline.json', 'w'), indent=1)
        print('END', why, round(time.time() - t00), 's', flush=True)
    M = lambda m: out / f'model_{m:g}M.pt'
    do('far_nine.py', 'part', '--noise')
    bad = may_start(json.load(open(OUT / 'noise.json')))
    print('START', bad or 'yes', flush=True)
    if bad:
        return end(bad)
    train(START, 1_250_000, '--go-on')
    do('far_nine.py', 'part', '--models', START, M(1.25))
    E = rows('eval.jsonl')
    bad = review(E[1], E[0], rows('log.jsonl')[-10:])
    print('REVIEW at 1.25M', bad or 'go on', flush=True)
    if bad:
        return end(bad)
    train(M(1.25), 2_500_000, '--go-on')
    do('far_nine.py', 'part', '--models', M(2.5))
    end('budget')


def report(run='D4'):
    """results/stage9/final.json, learning.png, ways.png from the saved episodes (no simulator)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    E, R = ([json.loads(l) for l in open(OUT / run / f)] for f in ('eval.jsonl', 'log.jsonl'))
    L = lambda f: torch.load(f, weights_only=False, map_location='cpu')['k']
    at = [f"{e['transitions'] / 1e6:.2f}M" for e in E]
    end = {q: L(EP / f'{run}_{at[-1]}_{q}.pt') for q in ALL}
    ref = {'D3-G 4.92M (stage 7)': L(F.EP / 'D3G_4.92M.pt'), 'D4 4.92M (stage 8)': L(F.EP8 / 'D4_4.92M_policy.pt')}
    assert all(torch.equal(k['i_key'], end['policy']['i_key']) for k in ref.values())
    sd = end['policy']['i_side'].abs() * 180 / math.pi
    k = end['policy']
    chosen = k['first_kind'] >= ONE
    n = end['none']
    out = dict(run=run_info(), table={**{q: F.summary(x) for q, x in ref.items()}, **{f'stage 9 {at[-1]} {q}': F.summary(x) for q, x in end.items()}}, gains={**{q: gain(end[q], end[b]) for q, b in GAINS.items()}, **{f'policy - {q}': gain(k, x) for q, x in ref.items()}},
               course=[dict(transitions=e['transitions'], gains=e['gains'], q=e['q'], first_by_side=e['first_by_side']) for e in E],
               where_chosen={w: dict(n=int(m.sum()), share_from_behind=round(float((sd[m] >= 135).float().mean()), 3), gain=[round(float(x), 3) for x in ((k['discounted'] - n['discounted'])[m].mean(), (k['discounted'] - n['discounted'])[m].std() / m.sum() ** .5)], gain_of_one_there=round(float((end['one_free']['discounted'] - n['discounted'])[m].mean()), 3)) for w, m in (('a way', chosen), ('no way', ~chosen)) if m.sum() > 1})
    json.dump(out, open(OUT / 'final.json', 'w'), indent=1)
    for q, s in out['table'].items():
        for w in ('all', 'behind'):
            print('TABLE', q, w, {i: s[w].get(i) for i in (*SHOW, 'below_20cm', 'depth_in', 'depth_close', 'depth_held', 'depth_leave', 'jerk_yaw', 'v_min_grasp', 'first_none')})
    print(json.dumps(out['gains'])), print(json.dumps(out['where_chosen']))
    C = dict(policy='#257de0', none='#8a8a8a', one_free='#19a06e', two_free='#f47230', value_free='#8a4fd0')
    name = dict(policy='as learned', none='no way', one_free='one way at first', two_free='two ways at first', value_free='kind by Q')
    fig, ax = plt.subplots(2, 4, figsize=(21, 9))
    x, X, a = [r['transitions'] / 1e6 for r in R], [e['transitions'] / 1e6 for e in E], ax[0]
    a[0].plot(x, [100 * r['pi_none'] for r in R], color=C['policy'], lw=2, label='learned (without the floor)'), a[0].plot(x, [100 * r['first_none'] for r in R], color=C['none'], lw=2, label='drawn (with the floor)')
    a[0].set(title="first decision: 'no way' [%]", ylim=(0, 100))
    for q, i in dict(none='none', one_free='one', two_free='two').items():
        a[1].plot(x, [r[f'return_{i}'] for r in R], color=C[q], lw=2, label=i)
    a[1].set_title('return by drawn kind (exploring)')
    a[2].plot(x, [r['std_global'][0] for r in R], color=C['policy'], lw=2, label='distance'), a[2].plot(x, [r['std_global'][8] for r in R], color=C['one_free'], lw=2, label='pace'), a[2].plot(x, [r['std_global'][3] for r in R], color=C['two_free'], lw=2, label='passing direction')
    a[2].set(title='deviations of the numbers of a way', ylim=(0, .3))
    a[3].plot(x, [r['kl'] for r in R], color=C['two_free'], lw=2, label='10 Hz head'), a[3].plot(x, [r['kl_global'] for r in R], color=C['policy'], lw=2, label='global, joint'), a[3].plot(x, [r['kl_param_given_way'] for r in R], color=C['one_free'], lw=2, label='numbers of a way')
    a[3].set(title='KL per step of the update (target .01)', yscale='log')
    a, see = ax[1], lambda e, q, i: (e if q == 'policy' else e['conditions'][q])['behind'][i]
    for j, (i, s, tt) in enumerate((('depth', 100, 'from behind: mean largest intrusion [cm]'), ('discounted', 1, 'from behind: discounted return'))):
        for q in C:
            a[j].plot(X, [s * see(e, q, i) for e in E], color=C[q], lw=2, marker='o', label=name[q])
        a[j].set_title(tt)
    a[0].axhline(27, color='#555', ls=':', lw=1)
    for q, c, lb in (('one_free', C['one_free'], 'mean numbers'), ('one_drawn', '#c23a6b', 'drawn numbers, as in the training')):
        a[2].errorbar(X, [e['gains'][q]['behind']['gain'] for e in E], [2 * e['gains'][q]['behind']['error'] for e in E], color=c, lw=2, marker='o', capsize=3, label=lb)
    a[2].axhline(0, color='#333', lw=1), a[2].set_title('from behind: gain of one way over no way (+- 2 errors)')
    for w, c in (('front', '#8a8a8a'), ('side', '#19a06e'), ('behind', '#257de0')):
        a[3].plot(X, [100 * (1 - e['first_by_side'][w]['none']) for e in E], color=c, lw=2, marker='o', label=w)
    a[3].set(title='a way chosen by the policy itself, by start [%]', ylim=(0, 100))
    for q in ax.flat:
        q.legend(frameon=False, fontsize=8), q.spines[['top', 'right']].set_visible(False), q.set_xlabel('million transitions')
    fig.tight_layout(), fig.savefig(OUT / 'learning.png', dpi=90)
    show = {'D3-G 4.92M (stage 7)': (ref['D3-G 4.92M (stage 7)'], '#8a8a8a'), 'as learned': (k, C['policy']), 'one way at first': (end['one_free'], C['one_free'])}
    ok = torch.stack([z['true_success'] > 0 for z, _ in show.values()]).all(0) & (k['i_dist'] > 2)
    lanes = [int(i) for m, z in ((sd > 150, 4), ((sd > 60) & (sd < 120), 2), (sd < 30, 2)) for i in (ok & m).nonzero()[:z, 0]]      # the first ones, not chosen by their outcome
    fig, ax = plt.subplots(2, 4, figsize=(20, 10))
    for q, i in zip(ax.flat, lanes):
        q.fill(*k['table'][i].numpy().T, color='#8a6d3b', alpha=.2, lw=0)
        for lb, (z, c) in show.items():
            q.plot(*z['track'][i].numpy().T, color=c, lw=1.7, ls='--' if lb == 'as learned' else '-', label=f"{lb}: {100 * float(z['depth_max'][i]):.0f} cm")
        q.set_aspect('equal'), q.set_title(f"episode {i}, start {float(sd[i]):.0f} deg from the open side, policy: {('', 'no way', 'one', 'two')[int(k['first_kind'][i])]}", fontsize=9), q.legend(frameon=False, fontsize=7)
    fig.tight_layout(), fig.savefig(OUT / 'ways.png', dpi=90)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('what', choices=('prepare', 'part', 'pipeline', 'report'))
    p.add_argument('--out', default=str(OUT / 'D4'))
    p.add_argument('--noise', action='store_true')
    p.add_argument('--models', nargs='*', default=[])
    a = p.parse_args()
    if a.what == 'part':
        part(a), FE.leave()
    dict(prepare=lambda: prepare(), pipeline=lambda: pipeline(a), report=lambda: report())[a.what]()
