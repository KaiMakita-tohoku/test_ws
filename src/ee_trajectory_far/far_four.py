"""Stage 14: the speed kept through the grasp weighs as much as the intrusion. R3 (intrusion x 1, bonus up to 8), R4 (x 2, up to 16); both begin with R2 of stage 13. Physics, limits, jerk cost, gripper: unchanged.

  python far_four.py before        # rewards computed again for episodes that exist (no simulation) -> results/stage14/before.json; decides which of the two may be trained
  python far_four.py train         # those, one after the other, in one process
  python far_four.py validate; python far_four.py final        # or: pipeline"""
import argparse
import copy
import json
import math
import subprocess
import sys
import time
from dataclasses import replace

import torch

import far_d5 as D5
import far_eval as FE
import far_flow as W
import far_g as S
import far_train4 as F
from far_config import HERE, run_info
from far_d4 import NONE, ONE  # noqa: F401

DEV = F.DEV
OUT, EP, START = HERE / 'results/stage14', HERE / 'results/ep/stage14', HERE / 'results/stage13/R2/model.pt'
W.REWARD.update(R3=({}, 8.), R4=(dict(w_in_t=1., w_in_d=1.5), 16.))
WEIGHTS = dict(R0=(1, 0), R1=(2, 0), R2=(2, 2), R3=(1, 8), R4=(2, 16))      # intrusion, bonus


# ------------------------------------------------------------------ before the training
def rewards(st):
    """Discounted return of every episode under the five rewards, from the parts of the reward R0. The bonus is paid as in the training: with the success of the proxies (reason 1), at the last step."""
    intr = st('d_in_time') + st('d_in_depth')
    pay = (st('v_flow') / W.V_FLOW).clamp(0, 1) * (st('reason') == 1) * .998 ** (st('steps') - 1)
    return {q: st('discounted') + (a - 1) * intr + b * pay for q, (a, b) in WEIGHTS.items()}


def kinds(st):
    """Kinds of motion, by what happened (evaluation only). fast: v_flow >= .2, slow: < .12 without a stop."""
    ok, back, stop = st('true_success') > 0, st('turn_grasp') > 90, st('v_min_grasp') < .05
    go = ok & ~back & ~stop
    d, v = st('depth_max'), st('v_flow')
    return {'shallow and fast': go & (d <= .22) & (v >= .2), 'shallow, slowed down': go & (d <= .22) & (v < .12), 'fast but deep': go & (d >= .28) & (v >= .2), 'stops': ok & stop, 'turns back': ok & back}


def pair(R, a, b, starts=None):
    """Mean of a - mean of b inside the starts that have both."""
    m = a.any(1) & b.any(1)
    if starts is not None:
        m &= starts
    mean = lambda x, k: (x * k).sum(1) / k.sum(1).clamp_min(1)
    D = {q: (mean(r, a) - mean(r, b))[m] for q, r in R.items()}
    return dict(starts=int(m.sum()), **{q: [round(float(d.mean()), 2), round(float(d.std() / max(len(d), 2) ** .5), 2)] for q, d in D.items()})


def slope(y, x, m):
    """Change of y with x inside the starts, over the episodes m."""
    n = m.sum(1, keepdim=True).clamp_min(1)
    c = lambda v: (v - (v * m).sum(1, keepdim=True) / n) * m
    return float((c(x) * c(y)).sum() / c(x).square().sum())


RULE = """Fixed before the figures were seen. A reward may be trained if, inside the same starts, (1) 'shallow and fast' is worth more than each of the four other kinds by more than two standard errors, (2) 'fast but deep'
is not worth more than 'shallow, slowed down' by more than two standard errors, (3) the whole return does not fall when the speed at the hold rises by 0.1 m/s (slope inside the starts, successes)."""


def before(a):
    X = torch.load(W.EP / 'validate.pt', map_location='cpu', weights_only=False)['X']
    w, h = (torch.load(W.EP / f'{q}.pt', map_location='cpu', weights_only=False) for q in ('wide', 'held'))
    sets = {'validation starts, 8 policies': list(X.values()), 'from behind, 32 ways': w['B'] + h['H']}
    out = dict(run=run_info(), rule=RULE, weights=WEIGHTS, note='no episode of the common 2,048 starts is used', sets={})
    M = []
    for name, B in sets.items():
        st = lambda q, B=B: torch.stack([b[q].float() for b in B], 1)
        R, C, ok = rewards(st), kinds(st), st('true_success') > 0
        r = dict(episodes={k: int(c.sum()) for k, c in C.items()}, mean_return={k: {q: round(float(x[c].mean()), 2) for q, x in R.items()} for k, c in C.items()})
        r['pairs'] = {f'shallow and fast - {k}': pair(R, C['shallow and fast'], C[k]) for k in C if k != 'shallow and fast'}
        r['pairs']['fast but deep - shallow, slowed down'] = pair(R, C['fast but deep'], C['shallow, slowed down'])
        r['true_success_without_the_proxies'], r['proxies_without_true_success'] = int((ok & (st('reason') != 1)).sum()), int((~ok & (st('reason') == 1)).sum())
        v, f, d = st('v_at_hold'), st('v_flow'), st('depth_max')
        r['per_0.1_m_s_at_the_hold'] = {q: round(.1 * slope(x, v, ok), 3) for q, x in R.items()}
        r['per_0.1_of_v_flow'] = {q: round(.1 * slope(x, f, ok), 3) for q, x in R.items()}
        r['per_cm_of_intrusion'] = {q: round(.01 * slope(x, d, ok), 3) for q, x in R.items()}
        parts = dict(grasp_and_success=sum(st(f'd_{q}') for q in ('grasp', 'lift', 'pass', 'success', 'exit', 'progress')), intrusion=st('d_in_time') + st('d_in_depth'), jerk=st('d_jerk') + st('d_jerk_yaw'), time=st('d_time'))
        r['size_of_the_parts'] = {k: round(float(p[ok].mean()), 2) for k, p in parts.items()} | {f'bonus {q}': round(float((R[q] - st('discounted') - (WEIGHTS[q][0] - 1) * parts['intrusion'])[ok].mean()), 2) for q in ('R2', 'R3', 'R4')}
        out['sets'][name] = r
        M.append((R, C, v, ok))
        print('BEFORE', name, json.dumps(r, indent=1), flush=True)
    n = max(m[2].shape[1] for m in M)                                       # both sets together, starts one below the other
    pad = lambda x: torch.nn.functional.pad(x.float(), (0, n - x.shape[1]))
    R = {q: torch.cat([pad(m[0][q]) for m in M]) for q in WEIGHTS}
    C = {k: torch.cat([pad(m[1][k]) for m in M]) > 0 for k in M[0][1]}
    v, ok = torch.cat([pad(m[2]) for m in M]), torch.cat([pad(m[3]) for m in M]) > 0
    out['together'], out['allowed'] = {}, {}
    for q in ('R2', 'R3', 'R4'):
        P = {k: pair(R, C['shallow and fast'], C[k])[q] for k in C if k != 'shallow and fast'}
        e, s = pair(R, C['fast but deep'], C['shallow, slowed down'])[q], round(.1 * slope(R[q], v, ok), 3)
        t = dict(shallow_and_fast_minus=P, fast_but_deep_minus_shallow_slowed_down=e, per_0_1_m_s=s, holds=[all(x[0] > 2 * x[1] for x in P.values()), e[0] <= 2 * e[1], s >= 0])
        out['together'][q], out['allowed'][q] = t, all(t['holds'])
        print('BEFORE together', q, json.dumps(t), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT / 'before.json', 'w'), indent=1)
    print('ALLOWED', out['allowed'], flush=True)


# ------------------------------------------------------------------ training
SIZES, SEED = 15, 160001
BUDGET, ROLLOUT, LANES = 4_000_000, 24, 8192
EVERY = 4                                                                   # rollouts (9.6 s, about one episode) between two updates of the first decision: a way was drawn at most about one update ago
KLS, OLD = dict(A=.03, B=.09), dict(A=.1, B=.3)                             # KL of one update; KL since the drawing above which a sample is left out (as in stage 13)
LEAST = 512                                                                 # effective number of samples below which an update is skipped; the groups wait for the next one


def effective(net, D):
    """Effective number of samples of the lanes D for the network now, share left out."""
    from tensordict import TensorDict
    o = TensorDict(dict(policy=D['policy'], via=D['via']), batch_size=D['G'].shape, device=DEV).flatten(0, 1)
    with torch.no_grad():
        d = net.first.global_dist(o)
        since = d.kl_from(D['par'].flatten(0, 1))
        w = (d.log_prob(D['g'].flatten(0, 1)) - D['logp'].flatten()).exp().clamp_max(2.) * (since <= net.old)
    return float(w.sum() ** 2 / w.square().sum().clamp_min(1e-6)), float((since > net.old).float().mean())


def train(a):
    names = [m for m, ok in json.load(open(OUT / 'before.json'))['allowed'].items() if ok and m in ('R3', 'R4')]
    assert names, 'no reward passed the check'
    c = F.config(**{**F.STAGE9, 'seed': SIZES, 'num_envs': LANES, 'rollout': ROLLOUT})
    for m in names:
        assert not (OUT / m).exists() or not any((OUT / m).iterdir()), f'{m} is not empty'
    back = FE.backend(c, tiles=S.K)
    for m in names:
        learn(m, c, back)
        torch.cuda.empty_cache()


def learn(method, c, back):
    out, n0, H = OUT / method, c.num_envs // S.K, W.HALF
    out.mkdir(parents=True, exist_ok=True)
    env = W.env_of(replace(c, mix=(.2, .2)), back, S.K, method, record=False, stay=True)
    alg, A, ck = S.load(env, START)
    B = W.widened(A)
    B.load_state_dict(ck['wide'])
    L = W.Rest(alg, env.cfg, ck['learner']['lr'])
    L.opt.load_state_dict(ck['learner']['opt']), L.opt_q.load_state_dict(ck['learner']['opt_q'])
    I = {q: W.Better(n, c.clip, c.entropy, KLS[q], OLD[q]) for q, n in (('A', A), ('B', B))}
    for x in I.values():
        x.lr = 5e-5
    env.cfg.save(out / 'config.json')
    json.dump(dict(**run_info(), method=method, intrusion_and_bonus=WEIGHTS[method], reward=W.REWARD[method], v_flow=W.V_FLOW, start=str(START), starts=n0, usual=H, wide=S.K - H, first_every=EVERY, kl=KLS, left_out_above=OLD, least=LEAST, keeps_its_way=True, mix=[.2, .2], sizes=SIZES, seed=SEED), open(out / 'run.json', 'w'), indent=1)
    json.dump(dict(budget=BUDGET), open(out / 'settings.json', 'w'))
    log = open(out / 'log.jsonl', 'w')
    n, it, used, stop, per, t0, wait, skipped, poor = 0, 0, 0, 'budget', c.rollout * c.num_envs, time.time(), [], 0, 0

    def save(name):
        torch.save(dict(alg=dict(actor_state_dict=alg.actor.state_dict(), critic_state_dict=alg.critic.state_dict()), first=A.state_dict(), wide=B.state_dict(), learner=dict(opt=L.opt.state_dict(), opt_q=L.opt_q.state_dict(), lr=L.lr), method=method, transitions=n), out / name)
    env.gen.manual_seed(SEED), torch.manual_seed(SEED)
    with torch.inference_mode():
        Q = W.Half(env, A, B, c.gamma, c.rollout)
    while n + per <= BUDGET:
        t1, acc, cnt, flow = time.time(), {}, torch.zeros(len(S.REASONS), dtype=torch.long, device=DEV), torch.zeros(3, device=DEV)
        with torch.inference_mode():
            for _ in range(c.rollout):
                act = L.act_with(env, env.get_observations(), Q)
                r, te, _, info = env.step_plan(env.make_plan(act))
                ran = Q.active.clone()
                won = ran & (info['reason'] == 1)
                flow += torch.stack((won.sum(), (env.flow * won).sum(), (info['parts']['flow'] * won).sum()))
                m = Q.after(r, te, info)
                L.result(r, te, m)
                cnt += torch.bincount(info['reason'][ran & te], minlength=len(S.REASONS))
                for k, x in info['parts'].items():
                    acc['r_' + k] = acc.get('r_' + k, 0) + float((x * m).sum() / m.sum().clamp_min(1)) / c.rollout
            L.finish(env)
        torch.cuda.synchronize()
        t2 = time.time()
        assert len(L.al) == Q.used - used
        rest, used = {k: float(v) for k, v in L.update().items()}, Q.used
        D, mine, it = Q.take(), {}, it + 1
        if D is not None:
            wait.append(D)
            mine = dict(finished=len(D['G']), A_returned=float(D['G'][:, :H].mean()), B_returned=float(D['G'][:, H:].mean()), A_true=float(D['true'][:, :H].float().mean()), B_true=float(D['true'][:, H:].float().mean()))
        if it % EVERY == 0 and wait:
            D = {k: torch.cat([x[k] for x in wait]).clone() for k in wait[0]}
            part = {q: {k: v[:, s] for k, v in D.items()} for q, s in (('A', slice(0, H)), ('B', slice(H, S.K)))}
            e = {q: effective(I[q], part[q]) for q in I}
            mine.update(groups=len(D['G']), **{f'{q}_effective_samples': x[0] for q, x in e.items()}, **{f'{q}_left_out': x[1] for q, x in e.items()})
            if min(x[0] for x in e.values()) < LEAST:
                skipped += 1
            else:
                for q in I:
                    mine.update({f'{q}_{k}': v for k, v in I[q](part[q]).items() if k not in ('returned', 'true')})
                wait = []
        torch.cuda.synchronize()
        n, cnt, flow = n + per, cnt.tolist(), flow.tolist()
        tot, sec = max(sum(cnt[1:]), 1), time.time() - t1
        row = dict(transitions=n, transitions_used=Q.used, level='L4', seconds=round(time.time() - t0, 1), episodes=tot, **{q: cnt[j] / tot for j, q in enumerate(S.REASONS) if j}, true_success=mine.get('A_true', 0.), episode_discounted=mine.get('A_returned', 0.), v_flow=flow[1] / max(flow[0], 1), bonus=flow[2] / max(flow[0], 1), updates_first=I['A'].updates,
                   skipped_first=skipped, updates_rest=it, throughput=per / sec, collect_s=t2 - t1, update_s=time.time() - t2, vram_mb=torch.cuda.memory_reserved() / 2 ** 20, gpu_used_mb=(torch.cuda.mem_get_info()[1] - torch.cuda.mem_get_info()[0]) / 2 ** 20, **acc, **mine, **{'rest_' + k: v for k, v in rest.items()}, lr=L.lr)
        log.write(json.dumps(row) + '\n'), log.flush()
        print(method, n, {q: round(row[q], 3) for q in ('success', 'v_flow', 'bonus', 'finished', 'A_returned', 'B_returned', 'groups', 'A_effective_samples', 'B_effective_samples', 'A_left_out', 'B_left_out', 'A_kl', 'B_kl', 'A_steps', 'B_steps', 'A_clipped', 'B_clipped', 'rest_kl', 'rest_value_explained', 'throughput') if q in row}, flush=True)
        poor = poor + 1 if tot > 1000 and row['success'] < .90 and it > 4 else 0
        if poor == 2:                                                       # drawn episodes, proxies; an evaluation on the way would cost the running episodes
            stop = f"success of the proxies {row['success']:.3f} in two rollouts"
            break
        if it == 10:
            save('model_half.pt')
    save('model.pt')
    json.dump(dict(transitions=n, transitions_used=Q.used, seconds=round(time.time() - t0), stopped_by=stop, updates_first={q: I[q].updates for q in I}, steps_first={q: I[q].steps for q in I}, skipped_first=skipped, groups_not_used=sum(len(x['G']) for x in wait), updates_rest=it, steps_rest=it * c.epochs * c.minibatches), open(out / 'end.json', 'w'))
    print('finished', method, open(out / 'end.json').read(), flush=True)


# ------------------------------------------------------------------ evaluation
AIM = """Fixed before the training. 'Shallow at speed': true success without stop (< 0.05 m/s) or turn back (> 90 deg), largest intrusion <= 23 cm, speed at the hold >= 0.33 m/s; from behind also 'from the side': gripper
within 100 deg of the outward normal when the beam reacts (as episode 833). The model: R3, R4 with the usual (A) or the wide (B) first decision, success >= 95 %, smallest sum of the relative shortfalls of the nine goals and
of v_flow >= 0.150. The weights of the reward are tuned further only if the chosen model has 5 points more starts 'shallow at speed' than both G2 and R2 (more than two standard errors) and a mean v_flow above 0.150."""


def at_speed(k):
    q = W.fluent(k) & (k['depth_max'] <= .23) & (k['v_at_hold'] >= .33)
    return q, q & ((S.sides(k) < 135) | (k['side_ir'] < 100))


def show(k):
    s, sd, ok = W.show(k), S.sides(k), k['true_success'] > 0
    q, l = at_speed(k)
    for w, m in (('all', sd > -1), ('front', sd < 45), ('side', (sd >= 45) & (sd < 135)), ('behind', sd >= 135)):
        v = k['v_flow'][m & ok]
        s[w].update(at_speed=round(float(q[m].float().mean()), 4), at_speed_side=round(float(l[m].float().mean()), 4), v_flow=round(float(v.mean()), 4), v_flow_quantiles=[round(float(x), 3) for x in v.quantile(torch.tensor([.1, .25, .5, .75, .9]))], v_flow_above={str(x): round(float((v >= x).float().mean()), 3) for x in (.1, .15, .2, .3)})
    return s


def tables(X):
    T = {q: show(k) for q, k in X.items()}
    G = {q: W.goals(s) for q, s in T.items()}
    for q, s in T.items():
        v = s['all']['v_flow']
        G[q]['v_flow'] = dict(value=v, goal='> 0.150 (aim, not one of the nine)', reached=v > .15, short=round(max(0., (.15 - v) / .15), 4))
    return dict(aim=AIM, table=T, goals=G)


def more(x, y):
    """Starts 'shallow at speed': x - y in points, with its error (same starts)."""
    r = {}
    for i, name in enumerate(('at_speed', 'at_speed_side')):
        d = at_speed(x)[i].float() - at_speed(y)[i].float()
        for w, m in (('all', d > -9), ('front', S.sides(x) < 45), ('behind', S.sides(x) >= 135)):
            r[f'{name} {w}'] = [round(100 * float(d[m].mean()), 2), round(100 * float(d[m].std() / m.sum() ** .5), 2)]
    f = (x['true_success'] > 0) & (y['true_success'] > 0)
    d = (x['v_flow'] - y['v_flow'])[f]
    return dict(r, v_flow=[round(float(d.mean()), 4), round(float(d.std() / len(d) ** .5), 4)])


def prints(tag, out):
    for q, r in out['table'].items():
        for w in ('all', 'front', 'side', 'behind'):
            print(tag, f'{q:12s} {w:6s}', {i: r[w][i] for i in ('success', 'depth', 'depth_in', 'depth_held', 'jerk', 'hold_speed', 'v_flow', 'turns_back', 'stops', 'fluent', 'from_the_side', 'along_the_edge', 'ways', 'passed', 'at_speed', 'at_speed_side')}, flush=True)
        g = out['goals'][q]
        print(tag, 'GOALS', q, sum(v['reached'] for k, v in g.items() if k != 'v_flow'), 'of 9, short', round(sum(v['short'] for v in g.values()), 4), [k for k, v in g.items() if not v['reached']], 'v_flow 10 25 50 75 90 %', r['all']['v_flow_quantiles'], flush=True)


def trained():
    return [m for m in ('R3', 'R4') if (OUT / m / 'end.json').exists()]


def validate(a):
    """1,024 starts of the earlier validations, 8 blocks."""
    t0, n = time.time(), 1024
    c = D5.settings(n, S.K, S.SIZES_VAL)
    env = W.env_of(c, FE.backend(c, tiles=S.K), S.K)
    g2, r2 = S.frozen(*S.load(env, W.START)[:2]), W.load(env, START)
    P = dict(G2=(g2, 'mode'), R2_A=(r2['A'], 'mode'), R2_B=(r2['B'], 'mode'))
    for m in trained():
        r = W.load(env, OUT / m / 'model.pt')
        P.update({f'{m}_{q}': (r[q], 'mode') for q in 'AB'})
    names = list(P)
    P = list(P.values()) + [(g2, 'mode')] * (S.K - len(P))
    env.stay = torch.tensor([i > 0 and i < len(names) for i in range(S.K)], device=DEV).repeat_interleave(n)
    B, _, k = W.rollout(env, S.SEED_VAL, P)
    X = dict(zip(names, B))
    EP.mkdir(parents=True, exist_ok=True)
    torch.save(dict(X=X), EP / 'validate.pt')
    out = dict(run=run_info(), starts=n, transitions=k, **tables(X))
    short = {q: round(sum(v['short'] for v in out['goals'][q].values()), 4) for q in names if q[:2] in ('R3', 'R4') and out['table'][q]['all']['success'] >= .95}
    best = min(short, key=short.get)
    other = {q: v for q, v in short.items() if q[:2] != best[:2]}
    out.update(shortfall=short, choice=best, other=min(other, key=other.get) if other else None, more={q: {y: more(X[q], X[y]) for y in ('G2', 'R2_B')} for q in short}, seconds=round(time.time() - t0))
    json.dump(out, open(OUT / 'validate.json', 'w'), indent=1)
    prints('VALIDATE', out)
    print('MORE', json.dumps(out['more']), '\nCHOICE', best, 'other', out['other'], short, round(time.time() - t0), 's', flush=True)


def final(a):
    """Common 2,048 starts, 4 blocks: G2, R2, the chosen model, the better one of the other reward. Then 8 drawn ways of the chosen model and two choices made afterwards, again in other lanes: the shallowest without stop or
    turn back, and the fastest of those 'shallow at speed' (the shallowest where there is none)."""
    assert not (EP / 'final.pt').exists(), 'the common starts are run once'
    v = json.load(open(OUT / 'validate.json'))
    t0, n, name, other = time.time(), 2048, v['choice'], v['other'] or v['choice']
    c = D5.settings(n, 4)
    env = W.env_of(c, FE.backend(c, tiles=4), 4)
    g2, r2 = S.frozen(*S.load(env, W.START)[:2]), W.load(env, START)
    r, o = (W.load(env, OUT / q[:2] / 'model.pt')[q[-1]] for q in (name, other))
    env.stay = torch.tensor([False, True, True, True], device=DEV).repeat_interleave(n)
    B, _, k = W.rollout(env, FE.SEED, [(g2, 'mode'), (r2['B'], 'mode'), (r, 'mode'), (o, 'mode')])
    X = dict(zip(('G2', 'R2_B', name, other), B))
    EP.mkdir(parents=True, exist_ok=True)
    torch.save(dict(X=X, name=name), EP / 'final_policies.pt')
    prints('FINAL', tables(X))
    print('FINAL policies', round(time.time() - t0), 's', flush=True)
    env.stay, z, C, g, ar = True, S.numbers(n, 16), [], [], torch.arange(n)
    for h in (0, 4):
        x, y, m = W.rollout(env, FE.SEED, [(r, ('draw', i, z)) for i in range(h, h + 4)])
        C, g, k = C + x, g + [y], k + m
    g, (i, _) = torch.cat(g), W.order(C)
    i = i[:, 0]
    q = torch.stack([at_speed(b)[1] for b in C], 1)
    v = torch.stack([b['v_at_hold'] for b in C], 1).masked_fill(~q, -1.)
    j = torch.where(q.any(1), v.argmax(1), i)
    s, f = (g[x, ar].to(DEV) for x in (i, j))
    A, _, m = W.rollout(env, FE.SEED, [(r, ('take', x)) for x in (s, s, f, f)])
    two = lambda x, y, first: {u: torch.stack((x[u], y[u]))[first.long(), ar] for u in x}
    torch.save(dict(X=X, C=C, shallow=two(A[0], A[1], i % 4 == 0), fast=two(A[2], A[3], j % 4 == 2), found=q.any(1), name=name, transitions=k + m, seconds=round(time.time() - t0)), EP / 'final.pt')
    compare(a)


def compare(a):
    x = torch.load(EP / 'final.pt', map_location='cpu', weights_only=False)
    old = torch.load(W.EP / 'final.pt', map_location='cpu', weights_only=False)
    X, name = dict(x['X']), x['name']
    ref = list(X)
    X.update({f'{name} drawn': S.mean_of(x['C']), f'{name} shallow': x['shallow'], f'{name} fast': x['fast'], 'D4': old['X']['D4'], 'D5_E3': old['X']['D5_E3'], 'R2_B drawn': S.mean_of(old['C']), 'R2_B shallow': old['shallow']})
    sd = S.sides(X['G2'])
    have = lambda C, i: {w: round(float(torch.stack([at_speed(b)[i] for b in C], 1).any(1)[m].float().mean()), 3) for w, m in (('all', sd > -1), ('front', sd < 45), ('behind', sd >= 135))}
    out = dict(run=run_info(), chosen=name, transitions=x['transitions'], seconds=x['seconds'], **tables(X), more={q: {y: more(X[q], X[y]) for y in ('G2', 'R2_B')} for q in ref if q[:2] in ('R3', 'R4')}, against_R2={q: S.gain(X[q], X['R2_B']) for q in ref if q != 'R2_B'},
               starts_with_such_a_way_among_8={q: dict(at_speed=have(C, 0), at_speed_side=have(C, 1)) for q, C in ((name, x['C']), ('R2_B', old['C']))}, found_again_in_another_lane=round(float(at_speed(x['fast'])[1][x['found']].float().mean()), 3),
               as_in_stage_13={q: dict(other_success=round(float((X[q]['true_success'] != old['X'][q]['true_success']).float().mean()), 4), depth=round(float((X[q]['depth_max'] - old['X'][q]['depth_max']).mean()), 4)) for q in ('G2', 'R2_B')})
    m = out['more'][name]
    out['go_on_with_the_weights'] = bool(all(m[y]['at_speed all'][0] >= 5 and m[y]['at_speed all'][0] > 2 * m[y]['at_speed all'][1] for y in ('G2', 'R2_B')) and out['table'][name]['all']['v_flow'] > .15)
    json.dump(out, open(OUT / 'final.json', 'w'), indent=1)
    prints('FINAL', out)
    for q in ('more', 'against_R2', 'starts_with_such_a_way_among_8', 'found_again_in_another_lane', 'as_in_stage_13', 'go_on_with_the_weights'):
        print('FINAL', q, json.dumps(out[q]), flush=True)


def pipeline(a):
    t00, times = time.time(), []
    for x, f in (('train', None), ('validate', 'validate.json'), ('final', 'final.json')):
        t = time.time()
        code = subprocess.run([sys.executable, 'far_four.py', x], stdout=open(OUT / f'{x}.log', 'w'), stderr=subprocess.STDOUT, cwd=HERE).returncode
        times.append(dict(part=x, seconds=round(time.time() - t)))
        print('PIPELINE', times[-1], 'exit', code, flush=True)
        json.dump(dict(parts=times, seconds=round(time.time() - t00)), open(OUT / 'pipeline.json', 'w'), indent=1)
        want = [m for m, ok in json.load(open(OUT / 'before.json'))['allowed'].items() if ok and m in ('R3', 'R4')]
        if code or (x == 'train' and trained() != want) or (f and not (OUT / f).exists()):
            raise SystemExit(f'{x} failed')
    print('END', round(time.time() - t00), 's', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('what', choices=('before', 'train', 'validate', 'final', 'compare', 'pipeline'))
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    globals()[a.what](a)
    if a.what in ('train', 'validate', 'final'):
        FE.leave()
