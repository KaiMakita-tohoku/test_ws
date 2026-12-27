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


def act_fn(actor, method, off=False, **k):
    """fn(env) -> plan. off: the global head is switched off (diagnosis)."""
    return policy4(actor, choose=(lambda e: e.decide.zero_()) if method == 'D3G' or off else None, **k)


def evaluate(env, actor, method, name=None, off=False, seed=0, **k):
    """Common evaluation. -> episode statistics; the first decision (kind, probability of 'none') is recorded beside them."""
    env.gen.manual_seed(FE.SEED), torch.manual_seed(seed)
    fn, first = act_fn(actor, method, off, **k), {}

    def spy(e):
        if not first and method == 'D4':
            d = actor.global_dist(e.get_observations())
            first.update(first_kind=d.lk.argmax(-1).float(), first_p_none=d.lk[:, NONE].exp(), first_p_one=d.lk[:, ONE].exp(), first_p_two=d.lk[:, TWO].exp())
        return fn(e)
    with torch.inference_mode():
        K = FE.rollout(env, spy)
    K.update({q: x.cpu() for q, x in first.items()})
    for q in list(K):
        if K[q].dim() > 2 and q not in ('track', 'table'):
            del K[q]
    if name:
        EP.mkdir(parents=True, exist_ok=True)
        torch.save(dict(k=K, name=name, run=run_info()), EP / f'{name}.pt')
    return K


MOTION = ('v_min_grasp', 'reversals', 'stop_time', 'stop_after_grasp', 'depth_held', 'depth_leave', 'g_changed', 'g_new_out', 'v_at_ir', 'v_at_pass')


def summary(k):
    """far_pre4.table plus what stage 7 asks for."""
    T, ok, sd = table(k), k['true_success'] > 0, k['i_side'].abs() * 180 / math.pi
    f = lambda x: round(float(x.float().nanmean()), 4) if len(x) else None
    for w, m in (('all', sd > -1), ('front', sd < 45), ('side', (sd >= 45) & (sd < 135)), ('behind', sd >= 135)):
        s = m & ok
        T[w].update({q: f(k[q][s]) for q in MOTION if q in k})
        T[w].update(turns_back=f(k['turn_grasp'][s] > 90), stops=f(k['v_min_grasp'][s] < .05), turn_mean=f(k['turn_grasp'][s]), away_20cm=f(k['away'][s] > .2) if 'away' in k else None)
        if 'first_kind' in k:
            T[w].update({f'first_{n}': f(k['first_kind'][m] == i) for i, n in ((NONE, 'none'), (ONE, 'one'), (TWO, 'two'))}, first_p_none=f(k['first_p_none'][m]))
    return T


def review(row, hist, mark):
    """Rules of the instruction, fixed before the run. Limits marked * are mine (the instruction names no number)."""
    b, a, s = row['behind'], row['all'], hist[0]
    bad = []
    if a['success'] < .90:
        bad.append(f"true success {a['success']:.3f} < 0.90")
    if mark >= 5 and b['depth'] > .28 and b['depth'] > min(x['behind']['depth'] for x in hist) - .01:                      # * 1 cm
        bad.append(f"from behind {b['depth']:.3f} m > 0.28 and not improving")
    if b.get('first_none', 0) > .90:
        bad.append(f"first decision from behind: none {b['first_none']:.2f} > 0.90")
    if a['turn'] > 60 or a['hold_speed'] < .2 or a['stops'] > s['all']['stops'] + .3:                                      # * 60 deg, 0.2 m/s, 30 points
        bad.append(f"grasp in motion lost: turn {a['turn']}, hold {a['hold_speed']}, stops {a['stops']}")
    if a['violations'] > 20:                                                                                              # * 1 % of the episodes
        bad.append(f"{a['violations']} episodes with violations")
    return bad


def train(a):
    c, out = config(), Path(a.out)
    assert not (out.exists() and any(out.iterdir())), f'{out} is not empty'
    torch.manual_seed(c.seed)
    back = FE.backend(c)                                                    # may restart the process (self check)
    env = GlobalEnv(c, DEV, back)
    out.mkdir(parents=True, exist_ok=True)
    alg, ck = networks(env, c, a.method, a.init)
    L = Learner(alg, c, ck['learner']['lr'] if 'learner' in ck else ck['alg']['optimizer_state_dict']['param_groups'][0]['lr'])
    n = 0
    if 'learner' in ck:
        n = ck['transitions']
        L.opt.load_state_dict(ck['learner']['opt'])
    c.save(out / 'config.json')
    json.dump(dict(**run_info(), method=a.method, init=str(a.init), local_std_factor=STD, start_lr=L.lr, optimizer='Adam, new', mix=[.2, .2], args=vars(a)), open(out / 'run.json', 'w'), indent=1)
    torch.manual_seed(c.seed + n)
    tag, per = out.name, c.rollout * c.num_envs
    log, ev, hist = open(out / 'log.jsonl', 'w'), open(out / 'eval.jsonl', 'w'), []

    def save(name):
        torch.save(dict(alg=dict(actor_state_dict=L.actor.state_dict(), critic_state_dict=L.critic.state_dict()), learner=dict(opt=L.opt.state_dict(), lr=L.lr), method=a.method, transitions=n), out / name)

    def test():
        rng = torch.cuda.get_rng_state()
        L.actor.eval(), L.critic.eval()
        K = evaluate(GlobalEnv(c, DEV, back, record=True), L.actor, a.method, f'{tag}_{n / 1e6:.2f}M')
        torch.cuda.set_rng_state(rng)
        L.actor.train(), L.critic.train()
        row = dict(transitions=n, level='L4', **summary(K))
        s = row['all']
        ev.write(json.dumps(dict(row, success=s['success'], grasp=s['grasp'])) + '\n'), ev.flush()
        for w in ('all', 'behind'):
            q = row[w]
            print(f"EVAL {n / 1e6:.2f}M {w:7s}", {k: q.get(k) for k in ('success', 'grasp', 'depth', 'depth_in', 'depth_close', 'depth_held', 'depth_leave', 'jerk', 'jerk_yaw', 'hold_speed', 'v_min_grasp', 'turn', 'turns_back', 'stops', 'time', 'discounted', 'first_none', 'first_one', 'first_two', 'first_p_none', 'passed', 'g_changed', 'out_of_reach', 'g_new_out', 'violations', 'table_contact')}, flush=True)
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

    test()
    env.gen.manual_seed(c.seed + n), torch.manual_seed(c.seed + n)
    start()
    marks, t0, it, stop, next_ev = [m for m in a.marks if m * 1e6 > n], time.time(), 0, 'budget', n + a.eval_every * 1e6
    G = [torch.zeros(env.N, device=DEV), torch.zeros(env.N, device=DEV), torch.ones(env.N, device=DEV)]
    while n + per <= a.transitions:
        t1, acc, parts, cnt = time.time(), {}, {}, 0
        ended = torch.zeros(4, device=DEV)
        with torch.inference_mode():
            for _ in range(c.rollout):
                act = L.act(env)
                held = env.was_true.clone()
                on = env.via_on.clone()
                _, r, done, _ = env.step(act)
                L.result(r, done)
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
        loss = L.update()
        t3, it, n, cnt, ended = time.time(), it + 1, n + per, cnt.tolist(), ended.tolist()
        tot = max(sum(cnt[1:]), 1)
        row = dict(transitions=n, level='L4', seconds=round(t3 - t0, 1), episodes=tot, **{q: cnt[j] / tot for j, q in enumerate(REASONS) if j}, true_grasp=ended[0] / tot, true_success=ended[1] / tot, episode_return=ended[2] / tot, episode_discounted=ended[3] / tot, ppo_updates=it * c.epochs * c.minibatches, **{k: float(v) for k, v in acc.items()}, std=float(L.actor.distribution.log_std_param.exp().mean()),
                   lr=L.lr, collect_s=t2 - t1, update_s=t3 - t2, throughput=per / (t3 - t1), vram_mb=torch.cuda.memory_reserved() / 2 ** 20, **{k: float(v) for k, v in parts.items()}, **loss)
        if a.method == 'D4':
            row['std_global'] = L.actor.g_log_std.exp().tolist()
        log.write(json.dumps(row) + '\n'), log.flush()
        if it % 5 == 0:
            print(n, 'true success %.2f' % row['true_success'], {q: round(row[q], 5) for q in ('episode_discounted', 'std', 'lr', 'kl', 'kl_global', 'value_explained', 'value_explained_global', 'global_samples', 'first_none', 'first_two', 'ratio0_local', 'ratio0_global', 'throughput') if q in row}, flush=True)
        mark = bool(marks) and n + per > marks[0] * 1e6
        if n >= next_ev or mark:
            next_ev = n + a.eval_every * 1e6
            bad = review(test(), hist[:-1], marks[0]) if mark else []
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
    json.dump(dict(transitions=n, seconds=round(time.time() - t0), stopped_by=stop), open(out / 'end.json', 'w'))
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


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('what', choices=('check', 'train'))
    ap.add_argument('--method', choices=('D4', 'D3G'), default='D4')
    ap.add_argument('--out')
    ap.add_argument('--init', default=str(D3G))
    ap.add_argument('--transitions', type=int, default=7_500_000)
    ap.add_argument('--eval-every', type=float, default=1.25)
    ap.add_argument('--marks', type=float, nargs='*', default=[2.5, 5, 7.5])
    a = ap.parse_args()
    check() if a.what == 'check' else train(a)
