"""Stage 7: training of D4 and, by the same code, of D3-G (far_d4.Learner; without the global head it is the PPO of RSL-RL).

  python far_train4.py check                                         # before the training: rollout boundary, normaliser, observation before a decision, local noise
  python far_train4.py train --method D4  --out results/stage7/D4 --transitions 7500000
  python far_train4.py train --method D3G --out results/stage7/D3G --transitions 7500000

Both start from the D3-G of stage 5. Mean-action evaluation (common condition, 2,048 episodes) at the start, every --eval-every and at the marks; at the marks the rules
of the instruction are applied (review) and the run stops if one is broken. The count never exceeds --transitions."""
import argparse
import json
import math
import time
from dataclasses import replace
from pathlib import Path

import torch

import far_eval as FE
from far_config import HERE, LEVELS, run_info
from far_d4 import NONE, ONE, TWO, GlobalEnv, Learner, advantages, build4, cfg4, policy4, unfinished
from far_env import REASONS
from far_pre4 import table

DEV, D3G = 'cuda:0', HERE / 'results/stage5/D3G_g998/model.pt'
OUT, EP = HERE / 'results/stage7', HERE / 'results/ep/stage7'
OUT8, EP8 = HERE / 'results/stage8', HERE / 'results/ep/stage8'
STAGE8 = dict(g_floor=.3, g_split=True)                                     # --stage 8: ways are drawn with 30 % or more, kind and numbers have advantages of their own
STAGE9 = dict(STAGE8, g_first_head=True, g_first=(.34, .33, .33), num_envs=4096, minibatches=8)      # far_nine.py; twice the lanes in twice the minibatches: same size of a minibatch, same steps per transition
STAGE = {7: {}, 8: STAGE8, 9: STAGE9}
FORCED = dict(none=NONE, one=ONE, two=TWO)
STD = .5                                                                    # local exploration: factor on the deviations of the D3-G taken over (both methods), see check()
COMMON = dict(num_envs=2048, rollout=48, minibatches=4, seed=0, depart='front', noise_tau=2, noise_gain=1., gamma=.998, lam=.95, g_lam=.95, g_first=(.1, .45, .45))


def config(**over):
    return cfg4(D3G, **{**LEVELS['L4'], **COMMON, **over})


def networks(env, c, method, init=D3G, std=STD):
    """D4: shared parts from init, global head new. D3G: init. std: factor on the local deviations (parameters: sampling and probabilities use the same)."""
    ck = torch.load(init, map_location=DEV, weights_only=False)
    if method == 'D4':
        alg = build4(env, c, init if 'learner' not in ck else None)
    else:
        from far_train import build
        alg = build(env, c)
    if method == 'D3G' or 'learner' in ck:
        alg.actor.load_state_dict(ck['alg']['actor_state_dict']), alg.critic.load_state_dict(ck['alg']['critic_state_dict'])
    if 'learner' not in ck:
        with torch.no_grad():
            alg.actor.distribution.log_std_param += math.log(std)
    return alg, ck


def act_fn(actor, method, off=False, force=None, **k):
    """fn(env) -> plan. off: the global head is switched off (diagnosis); force: number of via states at the first decision (diagnosis), everything else by the policy."""
    if force == NONE:
        off = True
    elif force:
        return policy4(actor, choose=always_a_way(actor, kind=force), **k)
    return policy4(actor, choose=(lambda e: e.decide.zero_()) if method == 'D3G' or off else None, **k)


def evaluate(env, actor, method, name=None, off=False, seed=0, where=EP, **k):
    """Common evaluation. -> episode statistics; the first decision (kind, probability of 'none') is recorded beside them."""
    env.gen.manual_seed(FE.SEED), torch.manual_seed(seed)
    fn, first = act_fn(actor, method, off, **k), {}

    def spy(e):
        if not first and method == 'D4':
            d = actor.global_dist(e.get_observations())
            first.update(first_kind=d.pi.argmax(-1).float(), first_p_none=d.pi[:, NONE].exp(), first_p_one=d.pi[:, ONE].exp(), first_p_two=d.pi[:, TWO].exp())      # what is learned, without the floor
        return fn(e)
    with torch.inference_mode():
        K = FE.rollout(env, spy)
    K.update({q: x.cpu() for q, x in first.items()})
    for q in list(K):
        if K[q].dim() > 2 and q not in ('track', 'table'):
            del K[q]
    if name:
        where.mkdir(parents=True, exist_ok=True)
        torch.save(dict(k=K, name=name, run=run_info()), where / f'{name}.pt')
    return K


MOTION = ('v_min_grasp', 'reversals', 'stop_time', 'stop_after_grasp', 'depth_held', 'depth_leave', 'g_changed', 'g_new_out', 'v_at_ir', 'v_at_pass')


def summary(k):
    """far_pre4.table plus what stage 7 asks for."""
    T, ok, sd = table(k), k['true_success'] > 0, k['i_side'].abs() * 180 / math.pi
    f = lambda x: round(float(x.float().nanmean()), 4) if len(x) else None
    for w, m in (('all', sd > -1), ('front', sd < 45), ('side', (sd >= 45) & (sd < 135)), ('behind', sd >= 135)):
        s = m & ok
        T[w].update({q: f(k[q][s]) for q in MOTION if q in k})
        T[w].update(turns_back=f(k['turn_grasp'][s] > 90), stops=f(k['v_min_grasp'][s] < .05), turn_p95=round(float(k['turn_grasp'][s].nanquantile(.95)), 1) if s.any() else None, fluent=f(ok[m] & (k['turn_grasp'][m] <= 90) & (k['v_min_grasp'][m] >= .05)), executed=f(k['via_passed'][m] > 0) if 'via_passed' in k else 0., turn_mean=f(k['turn_grasp'][s]), away_20cm=f(k['away'][s] > .2) if 'away' in k else None)
        if 'first_kind' in k:
            T[w].update({f'first_{n}': f(k['first_kind'][m] == i) for i, n in ((NONE, 'none'), (ONE, 'one'), (TWO, 'two'))}, first_p_none=f(k['first_p_none'][m]))
    return T


def review(row, hist, mark, method='D4'):
    """Rules of the instruction, fixed before the run. Limits marked * are mine (the instruction names no number)."""
    b, a, s = row['behind'], row['all'], hist[0]                              # (in the runs of stage 7 the rule of 28 cm was applied to D3-G as well, by mistake: stopped at 4.92 M)
    bad = []
    if a['success'] < .90:
        bad.append(f"true success {a['success']:.3f} < 0.90")
    if method == 'D4' and mark >= 5 and b['depth'] > .28 and b['depth'] > min(x['behind']['depth'] for x in hist) - .01:                      # * 1 cm
        bad.append(f"from behind {b['depth']:.3f} m > 0.28 and not improving")
    if b.get('first_none', 0) > .90:
        bad.append(f"first decision from behind: none {b['first_none']:.2f} > 0.90")
    if a['turn'] > 60 or a['hold_speed'] < .2 or a['stops'] > s['all']['stops'] + .3:                                      # * 60 deg, 0.2 m/s, 30 points
        bad.append(f"grasp in motion lost: turn {a['turn']}, hold {a['hold_speed']}, stops {a['stops']}")
    if a['violations'] > 20:                                                                                              # * 1 % of the episodes
        bad.append(f"{a['violations']} episodes with violations")
    return bad


def forced_gain(K):
    """The policy made to take one or two via states against no way, same weights, same starts, from behind. -> per kind: (gain of the discounted return, its error), depth difference where both succeed."""
    b, out = K['none'], {}
    m = b['i_side'].abs() * 180 / math.pi >= 135
    for q in ('one', 'two'):
        d, s = (K[q]['discounted'] - b['discounted'])[m], m & (K[q]['true_success'] > 0) & (b['true_success'] > 0)
        out[q] = dict(gain=round(float(d.mean()), 3), error=round(float(d.std() / len(d) ** .5), 3), better=round(float((d > 0).float().mean()), 3), depth=round(float((K[q]['depth_max'] - b['depth_max'])[s].mean()), 4))
    return out


def review8(now, start, recent):
    """Stage 8, at 2.5 M; fixed before the run. now, start: rows of eval.jsonl; recent: last rows of the log. 'Improved' = for one or two via states, from behind: at least 1 cm shallower
    than no way, and the gain over no way higher than at the start by more than two standard errors (* numbers are mine)."""
    a, bad = now['all'], []
    better = [q for q in ('one', 'two') if now['forced'][q]['depth'] < -.01 and now['forced'][q]['gain'] - start['forced'][q]['gain'] > 2 * math.hypot(now['forced'][q]['error'], start['forced'][q]['error'])]
    if not better:
        bad.append(f"forced ways do not improve: {now['forced']}, start {start['forced']}")
    if a['success'] < .90:
        bad.append(f"true success {a['success']:.3f} < 0.90")
    if a['violations'] > 20 or a['table_contact'] > 20:                     # * 1 % of the episodes
        bad.append(f"{a['violations']} episodes with violations, {a['table_contact']} with table contact")
    if any(r['ratio0_local'] > .01 or r['ratio0_global'] > .01 for r in recent) or sum(r['kl'] for r in recent) / len(recent) > .05:          # * 5 x the desired KL
        bad.append('update not stable')
    return bad


def evalset(a):
    """Checkpoints of one run (--init, in the order of their transitions) under the five conditions, in one simulation. -> results/ep/stage8, rows of <out>/eval.jsonl.
    A checkpoint that has a row is not evaluated again."""
    import far_fast
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    c = config(**(STAGE8 if a.stage == 8 else {}))
    f = out / 'eval.jsonl'
    have = [json.loads(l)['transitions'] for l in open(f)] if f.exists() else []
    load = lambda p: torch.load(p, map_location='cpu', weights_only=False)
    todo = [(p, load(p).get('transitions', 0) if 'learner' in load(p) else 0) for p in a.models]
    todo = [(p, n) for p, n in todo if n not in have]
    if not todo:
        return print('EVALSET nothing to do', flush=True)
    t0, T = time.time(), len(far_fast.CONDITIONS)
    big = replace(c, num_envs=T * c.num_envs)
    back = FE.backend(big, tiles=T)
    t1 = time.time()
    Tiled = type('Tiled', (GlobalEnv,), dict(tiles=T))
    for p, n in todo:
        t2 = time.time()
        env = Tiled(big, DEV, back, record=True)
        actor = networks(env, big, 'D4', p)[0].actor.eval()
        X = far_fast.evaluate_together(env, actor, FE.SEED)
        EP8.mkdir(parents=True, exist_ok=True)
        for q, k in X.items():
            torch.save(dict(k=k, name=f'{out.name}_{n / 1e6:.2f}M_{q}', run=run_info()), EP8 / f'{out.name}_{n / 1e6:.2f}M_{q}.pt')
        row = dict(transitions=n, level='L4', model=str(p), **summary(X['policy']), conditions={q: summary(k) for q, k in X.items() if q != 'policy'}, forced=forced_gain(X), seconds=round(time.time() - t2, 1))
        s = row['all']
        open(f, 'a').write(json.dumps(dict(row, success=s['success'], grasp=s['grasp'])) + '\n')
        for q in X:
            show = summary(X[q])
            for w in ('all', 'behind'):
                print(f'EVAL {n / 1e6:.2f}M {q:6s} {w:6s}', {z: show[w].get(z) for z in ('success', 'depth', 'jerk', 'hold_speed', 'turn', 'turn_p95', 'turns_back', 'stops', 'fluent', 'executed', 'out_of_reach', 'time', 'discounted', 'violations', 'table_contact') + (('first_none', 'first_one', 'first_two', 'first_p_none') if q == 'policy' else ())}, flush=True)
        print('FORCED', row['forced'], flush=True)
        del env, X
        torch.cuda.empty_cache()
    print('EVALSET', len(todo), 'checkpoints x', T, 'conditions:', round(t1 - t0), 's start,', round(time.time() - t1), 's evaluation', flush=True)


def why8(a):
    """Stage 8, after the training, nothing is learned: far_fast.MORE for the checkpoints --models. -> results/ep/stage8/why_*, results/stage8/why.json"""
    import far_fast
    c, T = config(**STAGE8), len(far_fast.MORE)
    big = replace(c, num_envs=T * c.num_envs)
    back, out = FE.backend(big, tiles=T), dict(run=run_info())
    for p in a.models:
        env = type('Tiled', (GlobalEnv,), dict(tiles=T))(big, DEV, back, record=True)
        alg = networks(env, big, 'D4', p)[0]
        n = torch.load(p, map_location='cpu', weights_only=False)['transitions']
        X = far_fast.evaluate_together(env, alg.actor.eval(), FE.SEED, far_fast.MORE, alg.critic.eval())
        for q, k in X.items():
            torch.save(dict(k=k, name=q, run=run_info()), EP8 / f'why_{n / 1e6:.2f}M_{q}.pt')
        out[f'{n / 1e6:.2f}M'] = {q: summary(k) for q, k in X.items()}
        for q, k in out[f'{n / 1e6:.2f}M'].items():
            print('WHY', n, q, {w: {z: k[w].get(z) for z in ('success', 'depth', 'jerk', 'hold_speed', 'turns_back', 'stops', 'fluent', 'executed', 'time', 'discounted')} for w in ('all', 'behind')}, flush=True)
        del env, X
        torch.cuda.empty_cache()
    json.dump(out, open(OUT8 / 'why.json', 'w'), indent=1)


def pipeline(a):
    """Stage 8 without a hand in between: training to 2.5 M - evaluation of 0, 1.25, 2.5 M - rules (review8) - training to 5 M - evaluation of 3.75, 5 M. One simulator at a time, each part a
    process of its own (the lanes begin anew after an evaluation in any case)."""
    import subprocess
    import sys
    out = Path(a.out)
    log = open(str(out) + '.log', 'a')

    def do(*x):
        t = time.time()
        code = subprocess.run([sys.executable, 'far_train4.py', *map(str, x), '--stage', '8', '--out', str(out)], stdout=log, stderr=subprocess.STDOUT, cwd=HERE).returncode
        print('PIPELINE', x[0], 'exit', code, round(time.time() - t), 's', flush=True)
        if code:
            raise SystemExit(f'{x} failed, see {out}.log')
    M = lambda m: out / f'model_{m:g}M.pt'
    do('train', '--method', 'D4', '--apart', '--total', 5_000_000, '--transitions', 2_500_000, '--marks', 1.25, 2.5)
    do('evalset', '--models', D3G, M(1.25), M(2.5))
    E, R = ([json.loads(l) for l in open(out / f)] for f in ('eval.jsonl', 'log.jsonl'))
    bad = review8(E[2], E[0], R[-10:])
    print('REVIEW at 2.5M', bad or 'go on', flush=True)
    json.dump(dict(review_at_2_5M=bad or 'go on', forced=[(e['transitions'], e['forced']) for e in E]), open(out / 'review.json', 'w'), indent=1)
    if bad:
        return
    do('train', '--method', 'D4', '--apart', '--go-on', '--init', M(2.5), '--total', 5_000_000, '--transitions', 5_000_000, '--marks', 3.75, 5)
    do('evalset', '--models', M(3.75), M(5))


def due(n, per, marks):
    """Is an evaluation due after n transitions: the next rollout would step over the next mark."""
    return bool(marks) and n + per > marks[0] * 1e6


def train(a):
    s8 = a.stage >= 8
    c, out = config(**STAGE[a.stage]), Path(a.out)
    more = a.go_on and (out / 'log.jsonl').exists()
    assert more or not (out.exists() and any(out.iterdir())), f'{out} is not empty'
    torch.manual_seed(c.seed)
    back = FE.backend(c)                                                    # may restart the process (self check)
    env = GlobalEnv(c, DEV, back)
    out.mkdir(parents=True, exist_ok=True)
    alg, ck = networks(env, c, a.method, a.init)
    L = Learner(alg, c, ck['learner']['lr'] if 'learner' in ck else 1e-5 if s8 else ck['alg']['optimizer_state_dict']['param_groups'][0]['lr'])      # the first step of a new Adam moves every parameter by the full rate: at 1.1e-4 a KL of 10 in one step (probe)
    n = 0
    if 'learner' in ck:
        n = ck['transitions']
        L.opt.load_state_dict(ck['learner']['opt'])
        if L.opt_q:
            L.opt_q.load_state_dict(ck['learner']['opt_q'])
    c.save(out / 'config.json')
    json.dump(dict(**run_info(), method=a.method, init=str(a.init), local_std_factor=STD, start_lr=L.lr, optimizer='Adam, new', mix=[.2, .2], args=vars(a)), open(out / (f'run_{n / 1e6:.2f}M.json' if more else 'run.json'), 'w'), indent=1)
    json.dump(dict(budget=a.total or a.transitions), open(out / 'settings.json', 'w'))      # the dashboard: progress and time left
    torch.manual_seed(c.seed + n)
    tag, per = out.name, c.rollout * c.num_envs
    log, hist = open(out / 'log.jsonl', 'a' if more else 'w'), []
    ev = None if a.apart else open(out / 'eval.jsonl', 'w')

    def save(name):
        torch.save(dict(alg=dict(actor_state_dict=L.actor.state_dict(), critic_state_dict=L.critic.state_dict()), learner=dict(opt=L.opt.state_dict(), opt_q=L.opt_q and L.opt_q.state_dict(), lr=L.lr), method=a.method, transitions=n), out / name)

    def test():
        rng = torch.cuda.get_rng_state()
        L.actor.eval(), L.critic.eval()
        K = evaluate(GlobalEnv(c, DEV, back, record=True), L.actor, a.method, f'{tag}_{n / 1e6:.2f}M', where=EP8 if s8 else EP)
        row = dict(transitions=n, level='L4', **summary(K))
        if s8:                                                              # the drawing policy of the training; forced number of via states, their numbers by the policy
            X = {q: evaluate(GlobalEnv(c, DEV, back, record=True), L.actor, a.method, f'{tag}_{n / 1e6:.2f}M_{q}', where=EP8, **k) for q, k in dict(drawn=dict(explore=True), **{q: dict(force=i) for q, i in FORCED.items()}).items()}
            row['conditions'], row['forced'] = {q: summary(x) for q, x in X.items()}, forced_gain(X)
            for q, x in row['conditions'].items():
                print(f'EVAL {n / 1e6:.2f}M {q}', {w: {z: x[w].get(z) for z in ('success', 'depth', 'jerk', 'hold_speed', 'turns_back', 'stops', 'executed', 'out_of_reach', 'time', 'discounted')} for w in ('all', 'behind')}, flush=True)
            print('FORCED', row['forced'], flush=True)
        torch.cuda.set_rng_state(rng)
        L.actor.train(), L.critic.train()
        s = row['all']
        ev.write(json.dumps(dict(row, success=s['success'], grasp=s['grasp'])) + '\n'), ev.flush()
        for w in ('all', 'behind'):
            q = row[w]
            print(f"EVAL {n / 1e6:.2f}M {w:7s}", {k: q.get(k) for k in ('success', 'grasp', 'depth', 'depth_in', 'depth_close', 'depth_held', 'depth_leave', 'jerk', 'jerk_yaw', 'hold_speed', 'v_min_grasp', 'turn', 'turn_p95', 'turns_back', 'stops', 'fluent', 'executed', 'time', 'discounted', 'first_none', 'first_one', 'first_two', 'first_p_none', 'passed', 'g_changed', 'out_of_reach', 'g_new_out', 'violations', 'table_contact')}, flush=True)
        hist.append(row)
        return row

    def start():
        """The simulator is shared with the evaluation: all lanes begin again, not together."""
        nonlocal env
        gen = env.gen
        env = GlobalEnv(replace(c, mix=(.2, .2)), DEV, back)
        env.gen = gen
        with torch.inference_mode():
            env.reset(torch.ones(env.N, dtype=torch.bool, device=DEV))
            env.episode_length_buf = torch.randint(0, c.max_steps // 2, (env.N,), device=DEV)
            env.t = env.episode_length_buf * c.dt

    if not a.apart:
        test()
    env.gen.manual_seed(c.seed + n), torch.manual_seed(c.seed + n)
    start()
    marks, t0, it, stop, next_ev = [m for m in a.marks if m * 1e6 > n], time.time(), 0, 'budget', n + a.eval_every * 1e6
    G = [torch.zeros(env.N, device=DEV), torch.zeros(env.N, device=DEV), torch.ones(env.N, device=DEV)]
    last_rows, open_way = [], torch.zeros(env.N, dtype=torch.bool, device=DEV)
    while n + per <= a.transitions:
        t1, acc, parts, cnt = time.time(), {}, {}, 0
        ended, ways = torch.zeros(4, device=DEV), torch.zeros(4, device=DEV)      # ways of the first decision: chosen, taken (within the limits), passed at least once; first decisions
        obs = None                                                          # the normalisers have moved, the lanes may have begun again
        with torch.inference_mode():
            for _ in range(c.rollout):
                act = L.act(env, o=obs)
                held = env.was_true.clone()
                if a.method == 'D4':
                    b = L.buf[-1]
                    f = b['on'] & b['first']
                    w = f & (b['g'][:, 0] >= ONE)
                    open_way = (open_way & ~f) | (w & env.via_on)
                    ways += torch.stack([w.sum(), (w & env.via_on).sum(), w.sum() * 0, f.sum()])
                on = env.via_on.clone()
                obs, r, done, _ = env.step(act)
                L.result(r, done)
                if a.method == 'D4':
                    ways[2] += (open_way & env.via_now).sum()
                    open_way = open_way & ~env.via_now & ~done.bool()
                i, d = env.info, done.bool()
                G = [G[0] + r, G[1] + G[2] * r, G[2] * c.gamma]
                ended += torch.stack([((held | i['true']) & d).float().sum(), (i['true'] & d).float().sum(), (G[0] * d).sum(), (G[1] * d).sum()])
                G = [G[0] * ~d, G[1] * ~d, torch.where(d, 1., G[2])]
                cnt = cnt + torch.bincount(i['reason'], minlength=len(REASONS))
                for k, x in dict(reward=r, kept=env.kept, braked=env.braked, unsafe=env.unsafe, corrected=i['plan']['corrected'], plan_time=i['plan']['T2'], clipped=(act.abs() > 1).float().mean(-1), speed=env.back.v[:, :2].norm(dim=-1), held=env.was_held, committed=env.commit, asked=env.asked, refused=env.refused, via_on=on).items():
                    acc[k] = acc.get(k, 0) + x.float().mean() / c.rollout
                for k, x in i['parts'].items():
                    parts['r_' + k] = parts.get('r_' + k, 0) + x.mean() / c.rollout
            L.finish(env)
        torch.cuda.synchronize()
        t2 = time.time()
        L.trace = [] if s8 and it < 5 else None
        loss = L.update()
        if L.trace:
            with open(out / 'updates.jsonl', 'a') as h:
                h.writelines(json.dumps(dict(transitions=n + per, **x)) + '\n' for x in L.trace)
        t3, it, n, cnt, ended = time.time(), it + 1, n + per, cnt.tolist(), ended.tolist()
        tot = max(sum(cnt[1:]), 1)
        row = dict(transitions=n, level='L4', seconds=round(t3 - t0, 1), episodes=tot, **{q: cnt[j] / tot for j, q in enumerate(REASONS) if j}, true_grasp=ended[0] / tot, true_success=ended[1] / tot, episode_return=ended[2] / tot, episode_discounted=ended[3] / tot, ppo_updates=it * c.epochs * c.minibatches, **{k: float(v) for k, v in acc.items()}, std=float(L.actor.distribution.log_std_param.exp().mean()),
                   lr=L.lr, collect_s=t2 - t1, update_s=t3 - t2, throughput=per / (t3 - t1), vram_mb=torch.cuda.memory_reserved() / 2 ** 20, **{k: float(v) for k, v in parts.items()}, **loss)
        if a.method == 'D4':
            row['std_global'] = L.actor.g_log_std.exp().tolist()
            row.update({q: float(x) for q, x in zip(('ways_chosen', 'ways_taken', 'ways_passed', 'first_decisions'), ways)})
        log.write(json.dumps(row) + '\n'), log.flush()
        last_rows = [*last_rows, row][-10:]
        if it % 5 == 0:
            print(n, 'true success %.2f' % row['true_success'], {q: round(row[q], 5) for q in ('episode_discounted', 'std', 'lr', 'kl', 'kl_global', 'value_explained', 'value_explained_global', 'global_samples', 'first_none', 'pi_none', 'kl_max', 'q_explained', 'adv_param_std_two', 'ways_chosen', 'ways_taken', 'ways_passed', 'first_two', 'ratio0_local', 'ratio0_global', 'throughput') if q in row}, flush=True)
        mark = due(n, per, marks)
        if a.apart:
            if mark:
                save(f'model_{marks.pop(0):g}M.pt')
        elif mark or (not s8 and n >= next_ev):
            next_ev = n + a.eval_every * 1e6
            row = test()
            bad = [] if not mark else (review8(row, hist[0], last_rows) if marks[0] == 2.5 else []) if s8 else review(row, hist[:-1], marks[0], a.method)
            if mark:
                save(f'model_{marks[0]:g}M.pt')
                print('REVIEW', marks.pop(0), bad or 'go on', flush=True)
                if bad:
                    stop = '; '.join(bad)
                    break
            start()
            G = [0 * G[0], 0 * G[1], 0 * G[2] + 1]
        if it % 10 == 0:
            save('model.pt')
    save('model.pt')
    done_ev = [h['transitions'] for h in hist]
    assert a.apart or not s8 or (len(open(out / 'eval.jsonl').readlines()) == len(done_ev) and all((out / f'model_{m:g}M.pt').exists() for m in a.marks if m not in marks)), 'an evaluation or a checkpoint is missing'
    json.dump(dict(transitions=n, seconds=round(time.time() - t0), stopped_by=stop, evaluations=done_ev, marks_left=marks), open(out / 'end.json', 'w'))
    print('finished', n, 'transitions', round(time.time() - t0), 's, stopped by:', stop, flush=True)
    FE.leave()


# ------------------------------------------------------------------ before the training
def trace(env, L, steps):
    """Training-like stream (episodes restart) of `steps` steps with the sampling policy, nothing updated."""
    with torch.inference_mode():
        for _ in range(steps):
            _, r, d, _ = env.step(L.act(env))
            L.result(r, d)
            b = L.buf[-1]
            for k in ('par', 'g_par', 'a', 'logp'):
                b.pop(k, None)
        L.last = L.critic(env.get_observations())[:, 0]
    return {k: torch.stack([b[k] for b in L.buf]) for k in ('r', 'done', 'on', 'pre', 'post', 'first', 'out')}


def check():
    c, res = config(), dict(run=run_info())
    OUT.mkdir(parents=True, exist_ok=True)
    back = FE.backend(c)
    # local noise: what is left of the grasps, and of the shallow tries
    base = None
    for name, m, s in (('mean', 'D3G', None), ('D3G', 'D3G', 1.), ('D3G', 'D3G', .5), ('D4', 'D4', 1.), ('D4', 'D4', .5), ('D4', 'D4', .25)):
        e = GlobalEnv(c, DEV, back, record=True)
        alg, _ = networks(e, c, m, std=s or 1.)
        alg.actor.eval()
        K = evaluate(e, alg.actor, m, f"check_{name}_{s or 0}", seed=1, explore=s is not None)
        base = K if base is None else base
        t = table(K, base)
        res[f'noise {name} x{s}'] = {w: {q: t[w][q] for q in ('success', 'grasp', 'depth', 'jerk', 'table_contact', 'violations', 'shallower_10cm_of_reached', 'shallower_10cm_and_success', 'discounted')} for w in ('all', 'behind')}
        print('NOISE', name, s, json.dumps(res[f'noise {name} x{s}']), flush=True)
    # rollout boundary: the same stream cut into rollouts of 48 (and others) against whole episodes
    e = GlobalEnv(c, DEV, back)
    L = Learner(networks(e, c, 'D4')[0], c)
    L.actor.eval(), L.critic.eval()
    with torch.inference_mode():
        e.gen.manual_seed(7), torch.manual_seed(7)
        e.reset(torch.ones(e.N, dtype=torch.bool, device=DEV))
    n, H = 480, trace(e, L, 480)
    adv = lambda h, last: advantages(h['r'], h['done'], h['on'], h['pre'], h['post'], last, c.gamma, c.lam, c.g_lam)
    full = adv(H, L.last)
    use = torch.zeros_like(H['on'])
    use[:300] = True                                                        # what is behind reaches past the end of nearly every episode
    m = H['on'] & use
    res['boundary'] = {}
    for T in (24, 48, 96):
        A, U = torch.zeros_like(full[1]), torch.zeros_like(H['on'])
        for s in range(0, n, T):
            h = {k: x[s:s + T] for k, x in H.items()}
            A[s:s + T], U[s:s + T] = adv(h, H['pre'][s + T] if s + T < n else L.last)[1], unfinished(h['done'], h['on'])
        cor = lambda w: round(float(torch.corrcoef(torch.stack((A[w], full[1][w])))[0, 1]), 4)
        f = m & H['first']
        res['boundary'][T] = dict(decisions=int(m.sum()), unfinished=round(float(U[m].float().mean()), 4), first_unfinished=round(float(U[f].float().mean()), 4), correlation=cor(m), correlation_first=cor(f), correlation_unfinished=cor(m & U), std_ratio=round(float(A[m].std() / full[1][m].std()), 4), same_sign_first=round(float(((A - A[m].mean())[f].sign() == (full[1] - full[1][m].mean())[f].sign()).float().mean()), 4))
        print('BOUNDARY', T, res['boundary'][T], flush=True)
    # normaliser moving inside the rollout, as before: change of the log probabilities
    L.buf = []
    with torch.inference_mode():
        for _ in range(48):
            _, r, d, _ = e.step(L.act(e))
            L.result(r, d)
    L.actor.train()
    B = L.buf
    with torch.no_grad():
        for b in B:
            L.actor.update_normalization(b['obs'])
        dl = torch.cat([(L.local(b['obs'], b['a'])[0] - b['logp']) for b in B])
        dg = torch.cat([(L.actor.global_dist(b['obs_pre']).log_prob(b['g']) - b['g_logp'])[b['on']] for b in B])
        kl = torch.cat([L.actor.global_dist(b['obs_pre']).kl_from(b['g_par'])[b['on']] for b in B])
    res['normaliser moved by one rollout'] = {k: dict(mean_abs=float(x.abs().mean()), p99=float(x.abs().quantile(.99) if len(x) < 1e7 else 0), largest=float(x.abs().max())) for k, x in dict(log_ratio_local=dl, log_ratio_global=dg, kl_global=kl).items()}
    print('NORMALISER', res['normaliser moved by one rollout'], flush=True)
    # restoring only 'via' (before the fix), with the noise gain of stage 5
    e = GlobalEnv(replace(c, noise_gain=3.), DEV, back)
    L = Learner(networks(e, e.cfg, 'D4')[0], e.cfg)
    L.actor.eval(), L.critic.eval()
    dv = []
    with torch.inference_mode():
        e.reset(torch.ones(e.N, dtype=torch.bool, device=DEV))
        for _ in range(48):
            _, r, d, _ = e.step(L.act(e))
            L.result(r, d)
            b = L.buf[-1]
            x = b['obs'].clone()
            x['via'] = b['obs_pre']['via']
            dv.append((L.critic(x)[:, 0] - b['pre'])[b['on']])
    dv = torch.cat(dv)
    res["value error if only 'via' is restored (noise gain 3)"] = dict(share_wrong=float((dv.abs() > 1e-2).float().mean()), mean=float(dv.mean()), mean_abs=float(dv.abs().mean()), largest=float(dv.abs().max()))
    print('OBSERVATION', res["value error if only 'via' is restored (noise gain 3)"], flush=True)
    json.dump(res, open(OUT / 'check.json', 'w'), indent=1)
    FE.leave()


def probe():
    """Stage 8, before the training: one rollout each of D3-G and of the new D4 (2 x 98,304 transitions), then the first update again and again from the same state and data,
    every step written down: where does the large KL of the first 0.1 M of stage 7 come from. -> results/stage8/probe.json"""
    import copy
    res = dict(run=run_info())
    OUT8.mkdir(parents=True, exist_ok=True)
    c = config(**STAGE8)
    back = FE.backend(c)
    for method in ('D3G', 'D4'):
        env = GlobalEnv(replace(c, mix=(.2, .2)), DEV, back)
        torch.manual_seed(c.seed)
        env.gen.manual_seed(c.seed)
        alg, ck = networks(env, c, method)
        old = ck['alg']['optimizer_state_dict']
        L = Learner(alg, c, old['param_groups'][0]['lr'])
        L.actor.train(), L.critic.train()
        with torch.inference_mode():
            env.reset(torch.ones(env.N, dtype=torch.bool, device=DEV))
            env.episode_length_buf = torch.randint(0, c.max_steps // 2, (env.N,), device=DEV)
            env.t = env.episode_length_buf * c.dt
            for _ in range(c.rollout):
                act = L.act(env)
                _, r, d, _ = env.step(act)
                L.result(r, d)
            L.finish(env)
        S = [copy.deepcopy(x.state_dict()) for x in (L.actor, L.critic, L.opt)]
        buf, lr = L.buf, L.lr
        n = L.actor.obs_normalizer
        res[method] = dict(lr=lr, normaliser=dict(count=int(n.count), std_min=float(n._std.min()), largest_input=max(float(L.actor.get_latent(b['obs']).abs().max()) for b in buf[::6])), steps={})
        for name in ('as in stage 7', 'lr 1e-5', 'Adam state of stage 5') if method == 'D3G' else ('as in stage 7', 'lr 1e-5'):
            L.actor.load_state_dict(S[0]), L.critic.load_state_dict(S[1]), L.opt.load_state_dict(copy.deepcopy(S[2]))
            if name.startswith('Adam'):
                L.opt.load_state_dict(copy.deepcopy(old))
            L.lr, L.buf, L.trace = 1e-5 if name == 'lr 1e-5' else lr, list(buf), []
            torch.manual_seed(1)
            i = L.update()
            res[method]['steps'][name] = dict(ratio0_local=i['ratio0_local'], ratio0_global=i.get('ratio0_global'), kl=i['kl'], kl_max=i['kl_max'], lr_end=L.lr, trace=L.trace, info=i)
            print(method, name, 'ratio0', i['ratio0_local'], 'kl mean', round(i['kl'], 4), 'largest', round(i['kl_max'], 4), 'lr', L.lr, flush=True)
            for x in L.trace:
                print('   ', {q: (round(v, 5) if isinstance(v, float) else v) for q, v in x.items() if q not in ('kl_by_output', 'std')}, flush=True)
            print('    by output, worst step', max(L.trace, key=lambda x: x['kl'])['kl_by_output'], 'std', L.trace[0]['std'], flush=True)
    json.dump(res, open(OUT8 / 'probe.json', 'w'), indent=1)
    FE.leave()


# ------------------------------------------------------------------ after the training: why no way is chosen
def always_a_way(actor, mode=True, kind=None):
    """choose(env): the numbers of the global head, but one or two via states at the first decision and kept until they are passed (diagnosis)."""
    def choose(e):
        d = actor.global_dist(e.get_observations())
        g, k = d.sample(mode=mode), torch.where(torch.rand(e.N, device=DEV) < .5, ONE, TWO) if not mode else 2 + d.lk[:, ONE:].argmax(-1)
        k = torch.full_like(k, kind) if kind else k
        first = e.first & ~e.was_held
        g[:, 0] = torch.where(first, k.float(), torch.where(e.via_on & ~e.was_held, 0., g[:, 0]))
        e.set_global(g)
    return choose


def after(model, only=()):
    """No training. The trained D4 with its global head switched off, forced to take a way, with ways set by hand; and what the drawn ways of the untrained head are worth
    against no way from the same start (8 draws)."""
    from far_pre4 import hand
    c = config()
    back = FE.backend(c)

    def go(name, init, method, make, seed=0):
        if only and name not in only:
            return
        e = GlobalEnv(c, DEV, back, record=True)
        alg, _ = networks(e, c, method, init, 1.)
        alg.actor.eval()
        fn = make(alg.actor)
        e.gen.manual_seed(FE.SEED), torch.manual_seed(seed)
        with torch.inference_mode():
            K = FE.rollout(e, fn)
        K = {q: x for q, x in K.items() if x.dim() <= 2 or q in ('track', 'table')}
        torch.save(dict(k=K, name=name, run=run_info()), EP / f'{name}.pt')
        s = summary(K)
        print('AFTER', name, json.dumps({w: {q: s[w][q] for q in ('success', 'depth', 'jerk', 'hold_speed', 'turn', 'time', 'discounted')} for w in ('all', 'behind')}), flush=True)
    none = lambda e: e.decide.zero_()
    go('after_off', model, 'D4', lambda a: policy4(a, choose=none))
    go('after_forced', model, 'D4', lambda a: policy4(a, choose=always_a_way(a)))
    go('after_hand_two_75', model, 'D4', lambda a: policy4(a, choose=hand(angle=75., gap=.12, along=45.)))
    go('after_hand_two_0', model, 'D4', lambda a: policy4(a, choose=hand(angle=.1, gap=.25, along=45.)))
    go('start_none', D3G, 'D4', lambda a: policy4(a, choose=none))
    for i in range(1, 9):
        go(f'start_draw_{i}', D3G, 'D4', lambda a: policy4(a, choose=always_a_way(a, False)), i)
    FE.leave()


def report():
    """results/stage7/final.json, learning.png, ways.png from the saved episodes (no simulator)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    L = lambda n: torch.load(EP / f'{n}.pt', weights_only=False, map_location='cpu')['k']
    names = dict(D3G_start='D3G_0.00M', D3G='D3G_2.46M', D3G_later='D3G_4.92M', D4_start='D4_0.00M', D4='D4_2.46M', D4_off='after_off', D4_forced='after_forced', D4_hand_75='after_hand_two_75', D4_hand_0='after_hand_two_0')
    K = {q: L(n) for q, n in names.items()}
    key = K['D3G']['i_key']
    assert all(torch.equal(k['i_key'], key) for k in K.values())
    sd = K['D3G']['i_side'].abs() * 180 / math.pi
    W = dict(all=sd > -1, front=sd < 45, side=(sd >= 45) & (sd < 135), behind=sd >= 135)
    out = dict(run=run_info(), table={q: summary(k) for q, k in K.items()}, paired={}, gain_over_no_way={}, draws={})
    pair = lambda x, y, m, q: (lambda d: [round(float(d.mean()), 4), round(float(d.std() / len(d) ** .5), 4)])((x[q] - y[q])[m])
    for n, x, y in (('D4 - D3G, 2.46M', 'D4', 'D3G'), ('D3G 4.92M - start', 'D3G_later', 'D3G_start'), ('D3G 2.46M - start', 'D3G', 'D3G_start')):
        both = (K[x]['true_success'] > 0) & (K[y]['true_success'] > 0)
        out['paired'][n] = {w: dict({q: pair(K[x], K[y], m & both, q) for q in ('depth_max', 'jerk_int', 'v_at_hold', 'time')}, success=pair(K[x], K[y], m, 'true_success'), discounted=pair(K[x], K[y], m, 'discounted')) for w, m in W.items()}
    for q in ('D4_forced', 'D4_hand_75', 'D4_hand_0'):
        out['gain_over_no_way'][q] = {w: dict(gain=pair(K[q], K['D4_off'], m, 'discounted'), better=round(float((K[q]['discounted'] > K['D4_off']['discounted'])[m].float().mean()), 3)) for w, m in W.items()}
    b, D = L('start_none'), [L(f'start_draw_{i}') for i in range(1, 9)]
    cat = lambda q: torch.stack([k[q] for k in D])
    for w, m in W.items():
        g = (cat('discounted') - b['discounted'])[:, m]
        best, i = g.max(0)
        ar, c = torch.arange(int(m.sum())), best > 0
        out['draws'][w] = dict(starts=int(m.sum()), mean_gain=round(float(g.mean()), 2), share_better=round(float((g > 0).float().mean()), 3), success=round(float((cat('true_success') > 0)[:, m].float().mean()), 3), best_of_8=round(float(best.mean()), 2), starts_with_a_better_way=round(float(c.float().mean()), 3), best_way_or_none=round(float(best.clamp_min(0).mean()), 2),
                               where_better=dict(depth_none=round(float(b['depth_max'][m][c].mean()), 3), depth_way=round(float(cat('depth_max')[:, m][i, ar][c].mean()), 3), time_none=round(float(b['time'][m][c].mean()), 2), time_way=round(float(cat('time')[:, m][i, ar][c].mean()), 2), turn=round(float(cat('turn_grasp')[:, m][i, ar][c].nanmedian()), 1)),
                               mean_gain_by_part={q[2:]: round(float((cat(q) - b[q])[:, m].mean()), 2) for q in b if q.startswith('d_')})
        print('DRAWS', w, json.dumps(out['draws'][w]))
    json.dump(out, open(OUT / 'final.json', 'w'), indent=1)
    for q, s in out['table'].items():
        for w in ('all', 'behind'):
            print('TABLE', q, w, {k: s[w].get(k) for k in ('success', 'depth', 'depth_in', 'depth_close', 'depth_held', 'depth_leave', 'jerk', 'hold_speed', 'v_min_grasp', 'turn', 'turns_back', 'stops', 'time', 'discounted', 'violations', 'table_contact')})
    print(json.dumps(out['paired'], indent=0)[:3000]), print(json.dumps(out['gain_over_no_way']))
    R = {m: [json.loads(x) for x in open(OUT / m / 'log.jsonl')] for m in ('D4', 'D3G')}
    B, O, G = '#257de0', '#f47230', '#19a06e'
    fig, ax = plt.subplots(1, 4, figsize=(20, 4.4))
    x = lambda m: [r['transitions'] / 1e6 for r in R[m]]
    ax[0].plot(x('D4'), [100 * r['first_none'] for r in R['D4']], color=B, lw=2, label='first decision'), ax[0].plot(x('D4'), [100 * r['later_none'] for r in R['D4']], color=G, lw=2, label='later decisions')
    ax[0].set(title="D4: share of 'no way' while exploring [%]", xlabel='million transitions', ylim=(0, 103))
    for m, c_ in (('D4', B), ('D3G', O)):
        ax[1].plot(x(m), [r['episode_discounted'] for r in R[m]], color=c_, lw=2, label=m)
    ax[1].set(title='discounted return of exploring episodes', xlabel='million transitions')
    ax[2].plot(x('D4'), [r['value_explained_global'] for r in R['D4']], color=B, lw=2, label='D4, before a decision'), ax[2].plot(x('D4'), [r['value_explained'] for r in R['D4']], color=G, lw=2, label='D4, every step'), ax[2].plot(x('D3G'), [r['value_explained'] for r in R['D3G']], color=O, lw=2, label='D3G, every step')
    ax[2].set(title='share of the return explained by the critic', xlabel='million transitions', ylim=(0, 1))
    g, j = (cat('discounted') - b['discounted'])[:, W['behind']].flatten().numpy(), np.arange(-40, 15, 1.)
    ax[3].hist(g.clip(-39.5, 14), j, color=B), ax[3].axvline(0, color='#333', lw=1), ax[3].axvline(g.mean(), color=O, lw=2, ls='--', label=f'mean {g.mean():.1f}')
    ax[3].set(title='from behind, before the training: return of drawn ways\nminus no way, same start', xlabel='difference (discounted)', ylabel='episodes')
    for q in ax:
        q.legend(frameon=False, fontsize=8), q.spines[['top', 'right']].set_visible(False)
    fig.tight_layout(), fig.savefig(OUT / 'learning.png', dpi=100)
    look = dict(D3G=('D3-G, 2.46 M', O), D4=('D4, 2.46 M (as trained)', B), D4_forced=('D4, way forced', '#c23a6b'), D4_hand_75=('D4, way set by hand', G))
    fig, ax = plt.subplots(2, 4, figsize=(20, 9))
    ok = torch.stack([K[q]['true_success'] > 0 for q in look]).all(0)
    lanes = [int(i) for i in (ok & (sd > 150) & (K['D3G']['i_dist'] > 2)).nonzero()[:2, 0]] + [int(i) for i in (ok & W['side'] & (K['D3G']['i_dist'] > 2)).nonzero()[:1, 0]] + [int(i) for i in (ok & (sd < 30)).nonzero()[:1, 0]]
    for q, n in zip(ax[0], lanes):
        T = K['D3G']['table'][n].numpy()
        q.fill(*T.T, color='#8a6d3b', alpha=.2, lw=0)
        for m, (lb, c_) in look.items():
            q.plot(*K[m]['track'][n].numpy().T, color=c_, lw=1.6, ls='--' if m == 'D4' else '-', label=f"{lb}: {100 * float(K[m]['depth_max'][n]):.0f} cm")
        q.set_aspect('equal'), q.set_title(f"episode {n}, start {float(sd[n]):.0f} deg from the open side"), q.legend(frameon=False, fontsize=7)
    X = np.arange(4)
    S = {m: out['table'][m]['behind'] for m in look}
    for q, title, bars, sc in ((ax[1, 0], 'from behind: mean largest intrusion by phase [cm]', dict(depth_in='on the way in', depth_close='while closing', depth_held='0.5 s after the grasp', depth_leave='later'), 100), (ax[1, 1], 'from behind: squared jerk integral', dict(jerk_far='far', jerk_approach='last 0.6 m', jerk_leaving='leaving', jerk_yaw='yaw, whole episode'), 1)):
        for i, (z, lb) in enumerate(bars.items()):
            q.bar_label(q.bar(X + (i - 1.5) * .2, [sc * S[m][z] for m in look], .18, color=('#9cc3f0', '#257de0', '#17406e', '#9a9a9a')[i], label=lb), fmt='%.0f', fontsize=7)
        q.set_title(title), q.legend(frameon=False, fontsize=8, ncol=2), q.margins(y=.25)
    for q, z, title in ((ax[1, 2], 'hold_speed', 'from behind: speed when the grasp is confirmed [m/s]'), (ax[1, 3], 'discounted', 'from behind: discounted return')):
        q.bar_label(q.bar(X, [S[m][z] for m in look], .5, color=[c_ for _, c_ in look.values()]), fmt='%.2f', fontsize=8), q.set_title(title)
    for q in ax[1]:
        q.set_xticks(X, [lb.replace(', ', ',\n') for lb, _ in look.values()], fontsize=8), q.spines[['top', 'right']].set_visible(False)
    fig.tight_layout(), fig.savefig(OUT / 'ways.png', dpi=100)


def report8(run='D4'):
    """results/stage8/final.json, learning.png, ways.png from the saved episodes, against D3-G and D4 of stage 7 (same starts; no simulator)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    E, R = ([json.loads(l) for l in open(OUT8 / run / f)] for f in ('eval.jsonl', 'log.jsonl'))
    L = lambda f: torch.load(f, weights_only=False, map_location='cpu')['k']
    at = [f"{e['transitions'] / 1e6:.2f}M" for e in E]
    end = {q: L(EP8 / f'{run}_{at[-1]}_{q}.pt') for q in ('policy', 'drawn', 'none', 'one', 'two')}
    ref = {'D3-G 2.46M (stage 7)': 'D3G_2.46M', 'D3-G 4.92M (stage 7)': 'D3G_4.92M', 'D4 2.46M (stage 7)': 'D4_2.46M', 'ways set by hand (diagnosis, stage 7)': 'after_hand_two_75'}
    ref = {n: L(EP / f'{f}.pt') for n, f in ref.items()}
    key = end['policy']['i_key']
    same = {n: bool(torch.equal(k['i_key'], key)) for n, k in ref.items()}
    sd = end['policy']['i_side'].abs() * 180 / math.pi
    W = dict(all=sd > -1, front=sd < 45, side=(sd >= 45) & (sd < 135), behind=sd >= 135)
    pair = lambda x, y, m, q: (lambda d: [round(float(d.mean()), 4), round(float(d.std() / len(d) ** .5), 4)])((x[q] - y[q])[m])
    out = dict(run=run_info(), same_starts=same, table={**{n: summary(k) for n, k in ref.items()}, **{f'stage 8 {at[-1]} {q}': summary(k) for q, k in end.items()}}, paired={}, course=[dict(transitions=e['transitions'], policy={w: e[w] for w in W}, conditions=e['conditions'], forced=e['forced']) for e in E])
    A = {'policy - D3-G 4.92M': (end['policy'], ref['D3-G 4.92M (stage 7)']), 'policy - no way': (end['policy'], end['none']), 'one - no way': (end['one'], end['none']), 'two - no way': (end['two'], end['none'])}
    for n, (x, y) in A.items():
        both = (x['true_success'] > 0) & (y['true_success'] > 0)
        out['paired'][n] = {w: dict({q: pair(x, y, m & both, q) for q in ('depth_max', 'jerk_int', 'v_at_hold', 'time')}, success=pair(x, y, m, 'true_success'), discounted=pair(x, y, m, 'discounted'), better=round(float((x['discounted'] > y['discounted'])[m].float().mean()), 3)) for w, m in W.items()}
    json.dump(out, open(OUT8 / 'final.json', 'w'), indent=1)
    for n, s in out['table'].items():
        for w in ('all', 'behind'):
            print('TABLE', n, w, {k: s[w].get(k) for k in ('success', 'depth', 'below_20cm', 'depth_in', 'depth_close', 'depth_held', 'depth_leave', 'jerk', 'hold_speed', 'v_min_grasp', 'turn', 'turn_p95', 'turns_back', 'stops', 'fluent', 'executed', 'out_of_reach', 'time', 'discounted', 'violations', 'table_contact', 'first_none')})
    print(json.dumps(out['paired']))
    C = dict(policy='#257de0', none='#8a8a8a', one='#19a06e', two='#f47230')
    fig, ax = plt.subplots(2, 4, figsize=(21, 9))
    x, X = [r['transitions'] / 1e6 for r in R], [e['transitions'] / 1e6 for e in E]
    a = ax[0]
    a[0].plot(x, [100 * r['pi_none'] for r in R], color=C['policy'], lw=2, label='learned (without the floor)'), a[0].plot(x, [100 * r['first_none'] for r in R], color=C['none'], lw=2, label='drawn (with the floor)')
    a[0].set(title="first decision: 'no way' [%]", ylim=(0, 100))
    for q, k in dict(none='none', one='one', two='two').items():
        a[1].plot(x, [r[f'return_{k}'] for r in R], color=C[q], lw=2, label=q)
    a[1].set_title('return by drawn kind (exploring)')
    a[2].plot(x, [r['value_explained_global'] for r in R], color=C['policy'], lw=2, label='V(s)'), a[2].plot(x, [r['q_explained'] for r in R], color=C['two'], lw=2, label='Q(s, kind)')
    a[2].set(title='share of the return explained at decisions', ylim=(0, 1))
    a[3].plot(x, [r['kl'] for r in R], color=C['two'], lw=2, label='10 Hz head'), a[3].plot(x, [r['kl_global'] for r in R], color=C['policy'], lw=2, label='global, joint'), a[3].plot(x, [r['kl_param_given_way'] for r in R], color=C['one'], lw=2, label='global, numbers of a way')
    a[3].set(title='KL per step of the update (target .01)', yscale='log')
    a = ax[1]
    see = lambda e, q, k: (e if q == 'policy' else e['conditions'][q])['behind'][k]
    for i, (k, s, tt) in enumerate((('depth', 100, 'from behind: mean largest intrusion [cm]'), ('discounted', 1, 'from behind: discounted return'))):
        for q in C:
            a[i].plot(X, [s * see(e, q, k) for e in E], color=C[q], lw=2, marker='o', label={'policy': 'as learned', 'none': 'no way', 'one': 'one way forced', 'two': 'two ways forced'}[q])
        a[i].set_title(tt)
    a[0].axhline(25, color='#555', ls=':', lw=1)
    for q, z in (('one', 0), ('two', 1)):
        a[2].errorbar(X, [e['forced'][q]['gain'] for e in E], [2 * e['forced'][q]['error'] for e in E], color=C[q], lw=2, marker='o', capsize=3, label=q)
    a[2].axhline(0, color='#333', lw=1), a[2].set_title('from behind: gain of a forced way over no way (+- 2 errors)')
    for q in C:
        a[3].plot(X, [100 * see(e, q, 'turns_back') for e in E], color=C[q], lw=2, marker='o', label=q)
    a[3].set_title('from behind: turned back by more than 90 deg [%]')
    for q in ax.flat:
        q.legend(frameon=False, fontsize=8), q.spines[['top', 'right']].set_visible(False), q.set_xlabel('million transitions')
    fig.tight_layout(), fig.savefig(OUT8 / 'learning.png', dpi=90)
    show = {'D3-G 4.92M (stage 7)': (ref['D3-G 4.92M (stage 7)'], '#8a8a8a'), 'as learned': (end['policy'], C['policy']), 'one way forced': (end['one'], C['one']), 'two ways forced': (end['two'], C['two'])}
    ok = torch.stack([k['true_success'] > 0 for k, _ in show.values()]).all(0) & (end['policy']['i_dist'] > 2)
    lanes = [int(i) for m, n in ((sd > 150, 4), ((sd > 60) & (sd < 120), 2), (sd < 30, 2)) for i in (ok & m).nonzero()[:n, 0]]      # the first ones, not chosen by their outcome
    fig, ax = plt.subplots(2, 4, figsize=(20, 10))
    for q, n in zip(ax.flat, lanes):
        q.fill(*end['policy']['table'][n].numpy().T, color='#8a6d3b', alpha=.2, lw=0)
        for lb, (k, c_) in show.items():
            q.plot(*k['track'][n].numpy().T, color=c_, lw=1.7, ls='--' if lb == 'as learned' else '-', label=f"{lb}: {100 * float(k['depth_max'][n]):.0f} cm")
        q.set_aspect('equal'), q.set_title(f'episode {n}, start {float(sd[n]):.0f} deg from the open side', fontsize=9), q.legend(frameon=False, fontsize=7)
    fig.tight_layout(), fig.savefig(OUT8 / 'ways.png', dpi=90)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('what', choices=('check', 'probe', 'train', 'evalset', 'why8', 'pipeline', 'after', 'report'))
    ap.add_argument('--stage', type=int, default=7, help='8: floor for ways, two advantages, evaluation under five conditions at the marks')
    ap.add_argument('--method', choices=('D4', 'D3G'), default='D4')
    ap.add_argument('--out')
    ap.add_argument('--init', default=str(D3G))
    ap.add_argument('--transitions', type=int, default=7_500_000)
    ap.add_argument('--eval-every', type=float, default=1.25)
    ap.add_argument('--marks', type=float, nargs='*', default=[2.5, 5, 7.5])
    ap.add_argument('--only', nargs='*', default=[], help='after: these runs')
    ap.add_argument('--apart', action='store_true', help='train: only save at the marks; the evaluation (evalset) runs afterwards in one larger simulation')
    ap.add_argument('--total', type=int, help='train: budget of the whole run, if this is a part of it')
    ap.add_argument('--go-on', action='store_true', help='train: continue the run in --out from --init')
    ap.add_argument('--models', nargs='*', default=[], help='evalset: checkpoints')
    a = ap.parse_args()
    if a.what == 'evalset':
        evalset(a), FE.leave()
    if a.what == 'why8':
        why8(a), FE.leave()
    if a.what == 'pipeline':
        raise SystemExit(pipeline(a))
    check() if a.what == 'check' else probe() if a.what == 'probe' else after(a.init, a.only) if a.what == 'after' else (report8() if a.stage == 8 else report()) if a.what == 'report' else train(a)
