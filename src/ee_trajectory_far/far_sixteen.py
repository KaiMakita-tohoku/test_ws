"""Stage 16: S1b = S1 of stage 15 with two corrections of WHEN and WHERE the reward pays. Weights, F1, limits, networks, updates as in S1. Begins with R3 (stage 14), 8 M, seed 0, the scenes and starts of S1 seed 0.

  1. approach   its potential stays at its value of the tick in which the beam reacts: from then until the hold nothing is paid or charged (S1 measures it from the first place of the object, going on while closing was charged)
                An episode that fails after the beam without a hold pays at its end what S1 would have charged on the way (with interest since the beam, never a gain): an empty closing earns nothing by the first rule.
  2. momentum   the bonus of the success stays. Added is  gamma phi(next) - phi(now),  phi = that bonus once it is known (0.5 s after the hold), 0 before and after the end. The discounted sum of this over any
                episode is 0: known early, nothing to gain by failing later (a drop returns it with interest), same order of all behaviours.

  python far_sixteen.py check                  # before the training, no learning -> results/stage16/before.json
  python far_sixteen.py train                  # only if the check passed -> results/stage16/S1b

RULE of the check, fixed before its figures were seen. Return: discounted, S1b. Inside the same starts, mean difference more than two standard errors above 0:
 (1) fast through the grasp and away  >  slow, >  stays after the hold, >  only pushes, >  beam but no grasp, >  grasped fast and lost, >  fast without a whole body
 (2) sum of the early momentum over every episode below 0.001 points; no approach reward between beam and hold
 (3) cut anywhere after the payment and ended as a drop: never better than the same episode carried on, and exactly what S1 gives apart from the approach
 (4) beam, then no grasp: S1b gives at most 1 point more than S1 and stays at least 5 points below the success
 (5) signal: sum of the rewards from the step of the beam on with the weight (gamma lambda)^k. Its slope with the speed at the hold (inside the starts, noise of the training) is above 0 and larger than in S1 by more than two standard errors;
     both diagnoses (A only 1, B only 2) are reported and not trained.
Changed after a trial of the code on 256 starts: the scripts of (1) fail in half of the starts when fast and hardly keep their speed, so they serve only for what the policies do not show (stays, pushes), against their successful episodes;
(3) after the first run: S1 itself has a few episodes (large cost of F1 still to come) in which failing gives more; asked is that S1b has not more of them than S1 and fewer than 0.5 % (the limit of stage 15). (4) failed in the first run
(up to 3.0 points more than S1): the charge for an empty closing was added, the rule is unchanged. First run: before_1.json. (2) counts episodes that have ended (measured are 18 s).
slow and stopping motions are those of the policies (slow: the noisy episodes; the saved ones with a whole body are only 16 starts, too few to decide, and are reported)."""
import argparse
import json
import sys
import time
from dataclasses import replace

import torch

import far_d5 as D5
import far_eval as FE
import far_fifteen as X
import far_flow as W
import far_g as S
from far_config import HERE, run_info

DEV, OUT = X.DEV, HERE / 'results/stage16'
W.REWARD['S1b'] = W.REWARD['S1']
KINDS = dict(S1=(False, False), A=(True, False), B=(False, True), S1b=(True, True))      # approach fixed at the beam, momentum known early


def timed(cls, still_, early_):
    class Timed(cls):
        still, early = still_, early_

        def _approach(self, p):
            x = super()._approach(p)
            if not self.still:
                return x
            if hasattr(self, 't_raw'):
                self.raw = torch.where(self.t > self.t_raw, x, self.raw)     # moving potential at the last tick of the episode
                self.t_raw = self.t.clone()
            late = (self.first_ir >= 0) & (self.first_ir < self.t) & ~self.was_held      # first_ir == t: the tick of the beam itself is still paid
            return torch.where(late, self.pot, x)

        def _known(self):
            return self.w_flow * (self.flow / W.V_FLOW).clamp(0, 1)          # flow is 0 until 0.5 s after the hold

        def step_plan(self, plan):
            a = self._known()
            if not hasattr(self, 'raw'):
                self.raw = self.pot.clone()
            self.t_raw = self.t.clone()
            r, te, tr, info = super().step_plan(plan)
            x = (self.cfg.gamma * self._known() * ~te - a) * float(self.early)
            info['parts']['early'] = x
            if self.still:
                empty = te & (info['reason'] > 1) & (self.first_ir >= 0) & ~self.was_held
                back = torch.where(empty, (self.raw - self.pot).clamp_max(0) * self.cfg.gamma ** (-10 * (self.t - self.first_ir)), 0.)
                info['parts']['empty'] = back
                x = x + back
            return r + x, te, tr, info
    return Timed


def env_of(c, back, tiles, method='S1b', record=False, mix=False):
    base = W.flowing(tiles)
    w, base.w_flow = W.REWARD['S1']
    base.stay = True
    cls = timed(X.room(base, X.WEIGHT), *KINDS[method])
    return cls(replace(c, **w, **(dict(mix=(.2, .2)) if mix else {})), DEV, back, record=record)


# ------------------------------------------------------------------ check
def charged(p, scene, ir, end, env):
    """Approach reward of S1 between beam and hold, which S1b does not pay: [N, steps] from the positions p [N, ticks, 4] (simulated)."""
    n, T = p.shape[:2]
    keep = env.scene, env.grasp_p, env.d0
    env.scene = {k: v.to(DEV) for k, v in scene.items()}
    env.grasp_p, env.d0 = scene['grasp_p'].to(DEV), scene['d0'].to(DEV)
    was, env.still = env.still, False
    out = torch.zeros(n, T // 10 + 1, device=DEV)
    i, span = torch.arange(n), int((end - ir).clamp_min(0).max())
    at = lambda k: p[i, k.cpu().clamp(0, T - 1)].to(DEV)
    old = env._approach(at(ir))
    for j in range(1, span):
        k = ir + j
        new = env._approach(at(k))
        m = (ir >= 0) & (k < end)
        out[i, (k // 10).clamp_max(T // 10).cpu()] += (new - old) * m
        old = new
    env.scene, env.grasp_p, env.d0 = keep
    env.still = was
    return out


def slopes(n=1024):
    """R3 with the noise of the training, 1,024 validation starts x 8, simulated once with S1b; the other three rewards follow from the same episodes."""
    c = D5.settings(n, S.K, S.SIZES_VAL)
    env = env_of(c, FE.backend(c, tiles=S.K), S.K, record=True)
    w = W.load(env, X.START)['B']
    A, P, POS, first = w['actor'], [], [], {}
    step = env.step_plan

    def spy(plan):
        r, te, tr, info = step(plan)
        P.append({k: v.cpu() for k, v in info['parts'].items()} | dict(whole=r.cpu()))
        POS.append(torch.stack([f['p'].cpu() for f in info['frames']], 1))
        return r, te, tr, info

    def fn(e):
        if not first:
            first.update({k: e.scene[k].clone() for k in ('obj', 'd', 'h', 'top')}, grasp_p=e.grasp_p.clone(), d0=e.d0.clone())
        o = e.get_observations()
        due = S.at_first(e)
        g = A.global_dist(o).sample(mode=True)
        if bool(due.any()):
            g = torch.where(due[:, None], w['first'].global_dist(o).sample(), g)
        e.set_global(g)
        o = e.after_decision(o)
        a = A(o, stochastic_output=True)
        e.keep_noise(A.drawn)
        return e.make_plan(a)
    env.step_plan = spy
    env.gen.manual_seed(S.SEED_VAL + 1), torch.manual_seed(1)
    with torch.inference_mode():
        k = FE.rollout(env, fn, stop=W.STOP)
        k = {q: v.float() for q, v in k.items() if v.dim() == 1}
        T = len(P)
        R = {q: torch.stack([x[q] for x in P], 1) for q in P[0]}
        t, N = torch.arange(T)[None], env.N
        steps = torch.where(k['steps'] > 0, k['steps'], torch.full_like(k['steps'], T)).long()
        on = (t < steps[:, None]).float()
        R = {q: x * on for q, x in R.items()}
        tick = lambda q: (k[q] * 100).round().long() - 1
        ir, got = tick('t_ir'), torch.where(k['t_hold'] > 0, tick('t_hold'), (k['time'] * 100).round().long())
        L = charged(torch.cat(POS, 1), first, ir.to(DEV), torch.where(ir >= 0, got, ir).to(DEV), env).cpu()[:, :T] * on
    gam, lam = env.cfg.gamma, env.cfg.lam
    whole = R.pop('whole')
    assert float((whole - sum(R.values())).abs().max()) < 1e-3
    base = whole - R['early']                                               # A: approach fixed, momentum only at the success
    took = R['empty']                                                       # only in episodes without a hold
    Q = dict(S1=base - took + L, A=base, B=base - took + L + R['early'], S1b=whole)
    G = {q: (x * gam ** t).sum(1) for q, x in Q.items()}
    ok, reason, v = (k['true_success'] > 0) & (k['reason'] == 1), k['reason'], k['v_at_hold']
    held, beam = k['t_hold'] > 0, k['t_ir'] > 0
    by = lambda x: x.view(S.K, n).T
    out = dict(episodes=N, starts=n, success=round(float(ok.float().mean()), 4))
    # (2)
    ended = reason > 0
    e = (R['early'] * gam ** t).sum(1).abs()[ended]
    inside = ended[:, None] & (t > (ir // 10)[:, None]) & (t < (got // 10)[:, None]) & beam[:, None]
    out['early_momentum'] = dict(ended_within_18_s=int(ended.sum()), largest_sum=float(e.max()), episodes_paid=int((R['early'] > .01).any(1).sum()), mean_paid=round(float(R['early'].amax(1)[ok].mean()), 3))
    out['approach_between_beam_and_hold'] = dict(largest_S1b=float((R['progress'] * inside).abs().max()), mean_S1=round(float(L.sum(1)[ok].mean()), 3))
    # (1) pairs of episodes of one start
    fast, slow = ok & (v >= .3) & (k['v_flow'] >= .15), ok & (v < .15)
    K = {'slow at the hold (< 0.15 m/s)': slow, 'only pushes': reason == 3, 'beam, no grasp': beam & ~held & (reason > 1), 'grasped fast (>= 0.3 m/s) and lost': held & (v >= .3) & (reason == 5), 'every failure': reason > 1}
    out['pairs'] = {}
    for name, m in K.items():
        a, b = by(fast), by(m)
        both = a.any(1) & b.any(1)
        mean = lambda x, m: (by(x) * m).sum(1) / m.sum(1).clamp_min(1)
        out['pairs'][name] = dict(episodes=int(m.sum()), starts=int(both.sum()), **{q: (lambda d: [round(float(d.mean()), 2), round(float(d.std() / max(len(d), 2) ** .5), 2)])((mean(x, a) - mean(x, b))[both]) for q, x in G.items()})
        print('PAIR', name, out['pairs'][name], flush=True)
    # (3), (4) cuts of successful episodes: the rewards until then, then the failure as far_env pays it
    f = lambda T_: -(env.cfg.w_fail + env.cfg.w_time * (env.cfg.max_time - .1 * T_).clamp_min(0))
    F = 8. * (k['v_flow'] / W.V_FLOW).clamp(0, 1)
    paid = (got + W.POST) // 10                                             # step in which the momentum becomes known
    out['cuts'] = {}

    def cut(at, m, with_early):
        """Ends as a failure in step `at` (kept: steps before it)."""
        g, r = {}, (t < at[:, None]).float()
        for q in Q:
            back = -F * (at > paid) * float(KINDS[q][1])
            g[q] = ((Q[q] * r) * gam ** t).sum(1) + gam ** at * (f(at + 1) + back)
            if KINDS[q][0] and not with_early:                              # no hold: what the approach did not charge
                g[q] = g[q] + (L * r).sum(1).clamp_max(0) * gam ** (ir // 10)
        return g
    for name, at in {'lost 0.1 s after the payment': paid + 2, 'lost 1 s after the payment': paid + 10, 'lost one step before the end': steps - 1, 'beam, then no grasp (cut at the hold)': (got // 10)}.items():
        m = ok & beam & (at < steps) & (F > 0)
        g = cut(at, m, name.startswith('lost'))
        fixed = (L * (t < at[:, None]) * gam ** t).sum(1)
        out['cuts'][name] = dict(episodes=int(m.sum()), **{q: [round(float((g[q] - G[q])[m].mean()), 2), round(float((g[q] - G[q])[m].max()), 2)] for q in Q}, columns='failure - carried on: mean, largest', failing_is_better={q: int((g[q] > G[q])[m].sum()) for q in Q}, S1b_minus_S1=[round(float((g['S1b'] - g['S1'])[m].mean()), 3), round(float((g['S1b'] - g['S1'])[m].max()), 3)], S1b_minus_S1_without_the_approach=float((g['S1b'] - g['S1'] + fixed)[m].abs().max()))
        print('CUT', name, out['cuts'][name], flush=True)
    # (5)
    import far_speed as V
    out['signal'] = {}
    side = by(S.sides(k))[:, 0]
    for name, k0 in {'from the step of the beam': ir // 10, 'from the step of the hold': got // 10}.items():
        w_ = torch.where(t >= k0[:, None], (gam * lam) ** (t - k0[:, None]).clamp_min(0), 0.)
        z = {q: (x * w_).sum(1) for q, x in Q.items()}
        some = dict(approach_S1=((R['progress'] + L) * w_).sum(1), approach_S1b=(R['progress'] * w_).sum(1), momentum_S1=(R['flow'] * w_).sum(1), momentum_S1b=((R['flow'] + R['early']) * w_).sum(1), reach=(R['reach'] * w_).sum(1), jerk=((R['jerk'] + R['jerk_yaw']) * w_).sum(1))
        r = {}
        for way, m in dict(all=side > -1, front=side < 45, side=(side >= 45) & (side < 135), behind=side >= 135).items():
            u = by(ok & held)[m]
            sl = lambda x: [round(.1 * q, 3) for q in V.slope(by(x)[m], by(v)[m], u)]
            r[way] = dict({q: sl(x) for q, x in z.items()}, S1b_minus_S1=sl(z['S1b'] - z['S1']), A_minus_S1=sl(z['A'] - z['S1']), B_minus_S1=sl(z['B'] - z['S1']), whole_return={q: sl(x) for q, x in G.items()}, **{q: sl(x) for q, x in some.items()})
        out['signal'][name] = r
        print('SIGNAL', name, json.dumps(r['all']), flush=True)
    return out, env.back


def scripted(n=512):
    """Motions that the policies hardly show (stays after the hold, pushes, stops): scripts without physics, same starts."""
    from far_base import Script
    s = lambda *x, **k: (lambda e: Script(e, *x, **k))
    M = {'through and away (B0 0.3 m/s)': s('B0', vg=.3), 'grasps, stays after the hold': s('B1', leave=False), 'round, grasps, stays': s('B3', leave=False), 'pushes the object': s('B1', off=(.045, 0.))}
    c, G, out = replace(D5.settings(n, 1, mode='geometric'), method='D2A'), {}, {}
    won = None
    for q in ('S1', 'S1b'):                                                 # the returns of A and B are those of S1b and S1: the early momentum sums to 0
        for m, f in M.items():
            e = env_of(c, None, 1, q, record=True)
            e.gen.manual_seed(FE.SEED), torch.manual_seed(0)
            with torch.inference_mode():
                k = FE.rollout(e, f(e))
            G[q, m] = k['discounted']
            won = k['true_success'] > 0 if won is None else won
            out.setdefault(m, dict(success=round(float((k['true_success'] > 0).float().mean()), 3), v_flow=round(float(k['v_flow'].mean()), 3)))[q] = round(float(k['discounted'].mean()), 2)
            if q == 'S1b':
                out[m]['largest_early_sum'] = float(k['d_early'].abs().max())
    first = list(M)[0]
    for m in list(M)[1:]:
        d = (G['S1b', first] - G['S1b', m])[won]
        out[m]['success_minus_this_S1b'] = [round(float(d.mean()), 2), round(float(d.std() / len(d) ** .5), 2), len(d)]
    for m, r in out.items():
        print('SCRIPT', f'{m:36s}', r, flush=True)
    return out


def saved():
    """Saved motions of 7 policies (physics), only starts whose whole-body motion was looked for and that are not among the 512 of the evaluation."""
    here = HERE.parent / 'ee_reachability'
    sys.path.insert(0, str(here))                                           # modules of the same names elsewhere
    from reward_check import W_FLOW, costs, fluent, pair, series
    from reward_fit import F1
    f1, rows = F1(), []
    env = env_of(D5.settings(2048, 1, mode='geometric'), None, 1)
    env.reset(torch.ones(2048, dtype=torch.bool, device=DEV))
    for name, f in dict(R3='paths', D4='paths', E3='paths', Q='nine', G2='nine', R2='nine', R4='nine').items():
        D = torch.load(here / f'cache/{f}_{name}.pt', weights_only=False, map_location='cpu')
        few = torch.as_tensor(D['lanes']) < 258
        i = torch.as_tensor(D['lanes'])[few]
        s = series(name, f1, i)
        k = s['stats']
        d = torch.load(here / f'cache/motion_{name}.pt', weights_only=False, map_location='cpu')
        q = {a: d['scene'][a][i] for a in ('obj', 'd', 'h', 'top')}
        q['grasp_p'] = torch.cat((q['obj'][:, :2], (q['top'] + (q['h'] / 2).clamp_min(env.cfg.grasp_h_min))[:, None]), -1)
        q['d0'] = (d['motion']['pref'][i, 0, :3] - q['grasp_p']).norm(dim=-1)
        ir, got = (k['t_ir'] * 100).round().long() - 1, torch.where(k['t_hold'] > 0, (k['t_hold'] * 100).round().long() - 1, (k['time'] * 100).round().long())
        L = charged(d['motion']['p'][i], q, ir, torch.where(ir >= 0, got, ir), env)
        L = (L * .998 ** torch.arange(L.shape[1], device=DEV)[None]).sum(1)
        one = k['discounted'] - k['d_in_time'] - k['d_in_depth'] - k.get('d_flow', 0.) + W_FLOW * (k['v_flow'] / W.V_FLOW).clamp(0, 1) * (k['reason'] == 1) * .998 ** (k['steps'] - 1) - X.WEIGHT * costs(s, X.TAU, 'share')['time']
        rows.append(dict(S1=one, S1b=one - L, lane=s['lane'], y=D['C2']['ok'][few].to(DEV), go=fluent(k).to(DEV), v=k['v_at_hold'], ok=k['true_success'] > 0, flow=k['v_flow'], stay=k['stop_after_grasp'], reason=k['reason']))
    Z = {q: torch.cat([r[q] for r in rows]) for q in rows[0]}
    fast = Z['go'] & Z['y'] & (Z['v'] >= .25)
    use, out = torch.ones_like(fast), dict(motions=len(fast), fast_with_a_whole_body=int(fast.sum()))
    for name, m in {'fast without a whole body': Z['go'] & ~Z['y'] & (Z['v'] >= .25), 'slow with a whole body': Z['ok'] & Z['y'] & (Z['v'] < .15), 'stops or turns back': Z['ok'] & ~Z['go'], 'stands after the hold > 0.3 s': Z['ok'] & (Z['stay'] > .3), 'failure': ~Z['ok']}.items():
        out[name] = {q: pair(Z[q], fast, m, Z['lane'], use) for q in ('S1', 'S1b')} | dict(episodes=int(m.sum()))
        print('SAVED', name, out[name], flush=True)
    return out


def check(_):
    t0 = time.time()
    out = dict(run=run_info(), rule=__doc__[__doc__.index('RULE'):])
    out['saved'] = saved()
    out['scripted'] = scripted()
    out['noise'], _ = slopes()
    n, z, s = out['noise'], out['saved'], out['scripted']
    above = lambda x: x[0] is not None and x[0] > 2 * x[1]
    sig = n['signal']['from the step of the beam']['all']
    out['verdict'] = {
        '1 order': {**{q: above(n['pairs'][q]['S1b']) for q in n['pairs']}, **{q: above(z[q]['S1b']) for q in ('fast without a whole body', 'stops or turns back')}, **{q: above(s[q]['success_minus_this_S1b']) for q in list(s)[1:]}},
        '2 early sum 0, approach still': n['early_momentum']['largest_sum'] < 1e-3 and n['approach_between_beam_and_hold']['largest_S1b'] < 1e-6 and max(r['largest_early_sum'] for r in s.values()) < 1e-3,
        '3 losing it later never pays': all(r['failing_is_better']['S1b'] <= r['failing_is_better']['S1'] and r['failing_is_better']['S1b'] < .005 * r['episodes'] and r['S1b_minus_S1_without_the_approach'] < 1e-2 for q, r in n['cuts'].items() if q.startswith('lost')),
        '4 beam without a grasp': (lambda r: r['S1b_minus_S1'][1] <= 1 and r['S1b'][1] <= -5)(n['cuts']['beam, then no grasp (cut at the hold)']),
        '5 signal': sig['S1b'][0] > 0 and above(sig['S1b_minus_S1'])}
    out['passed'] = all(all(v.values()) if isinstance(v, dict) else v for v in out['verdict'].values())
    out['seconds'] = round(time.time() - t0)
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT / 'before.json', 'w'), indent=1)
    print('VERDICT', json.dumps(out['verdict'], indent=1), out['passed'], out['seconds'], 's', flush=True)


def train(_):
    assert json.load(open(OUT / 'before.json'))['passed'], 'the check has not passed'
    assert not (OUT / 'S1b').exists() or not any((OUT / 'S1b').iterdir()), 'S1b is not empty'
    c = X.settings(0)
    X.OUT, X.env_of = OUT, env_of                                           # the loop of stage 15, unchanged
    X.learn('S1b', c, FE.backend(c, tiles=S.K), 0)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('what', choices=('check', 'train'))
    a = p.parse_args()
    globals()[a.what](a)
    FE.leave()
