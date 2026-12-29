"""Stage 17, before the training: does the plan that the policy really makes tell the contacts of the way out? Rule: ee_trajectory_far/far_seventeen.py (fixed before the figures were seen).

  python ahead.py solve     # whole-body motion (C2) for validation starts 0 - 511 of R3 and S1b, and lane 312 of S1 and S1b on the common starts -> cache/ahead_<name>.pt
  python ahead.py why       # after the verdict: where plan and motion part, from the same data -> ../ee_trajectory_far/results/stage17/why.json, figures/stage17.png
  python ahead.py judge     # -> ../ee_trajectory_far/results/stage17/before.json

Three things are kept apart:  now: cost of F1 at the present pose | plan: cost along the plan of this moment, only as far as it reaches | true: cost along the motion that followed (known only afterwards, for diagnosis)."""
import json
import sys
import time

import torch

from evaluator import auc
from model import HERE

FAR = HERE.parent / 'ee_trajectory_far/results/stage17'
HORIZONS, GAP, N = (.5, 1., 1.5, 2.), .05, 512
LEADS = (2., 1.5, 1.2, 1., .8, .6, .5, .4, .3, .2, .1, 0., -.1, -.2, -.3, -.5)
W10 = 10.


def solve(_):
    import path as P_
    import tables
    from compare import Some
    from nine import cpu
    from stage15 import merge
    P = P_.Path(tables.Reach())
    for name, lanes in (('E_S1b', [312]), ('E_S1', [312]), ('V_S1b', list(range(N))), ('V_R3', list(range(N)))):
        t0, parts = time.time(), []
        for a in range(0, len(lanes), 128):
            torch.manual_seed(0)
            M = Some(name, lanes[a:a + 128])
            A = P_.solve(P, M, 'C2')
            parts.append(cpu(dict(name=name, lanes=M.lanes, stats=M.stats, C2=A, hold=M.kh, live=M.live)))
            torch.cuda.empty_cache()
        D = merge(parts)
        torch.save(D, HERE / f'cache/ahead_{name}.pt')
        print('SOLVED', name, 'found', round(float(D['C2']['ok'].float().mean()), 4), round(time.time() - t0), 's', flush=True)


def load(name, lanes):
    """Per episode the predictions at every step (state after step k: t = 0.1 (k + 1)), the cost of the motion that followed, the label."""
    from reward_check import lack
    from reward_check import series
    from reward_fit import F1
    m = torch.load(HERE / f'cache/motion_{name}.pt', weights_only=False, map_location='cpu')
    D = torch.load(HERE / f'cache/ahead_{name}.pt', weights_only=False, map_location='cpu')
    i = torch.as_tensor(lanes)
    assert D['lanes'].tolist() == list(lanes)
    A, k = {q: v[i] for q, v in m['ahead'].items()}, {q: v[i].float() for q, v in m['stats'].items()}
    n, T = len(i), A['c'].shape[1]
    s = series(name, F1(), i)
    c = (lack(s['f'], .10, 'share') * s['live']).cpu()                      # reference pose at ticks 0, 5, 10 .. (tick j: time 0.01 (j + 1))
    c = torch.nn.functional.pad(c, (0, 2 * T + 60 - c.shape[1])) if c.shape[1] < 2 * T + 60 else c
    live = torch.nn.functional.pad(s['live'].cpu(), (0, 2 * T + 60 - s['live'].shape[1])) if s['live'].shape[1] < 2 * T + 60 else s['live'].cpu()
    cum = torch.cat((torch.zeros(n, 1), c.cumsum(1)), 1) * GAP
    k0 = 2 * (torch.arange(T) + 1)                                          # points later than the state after step k: index k0 (0.01 s after it), k0 + 1 ..
    H = [round(h / GAP) for h in HORIZONS]
    true = {h: cum[:, (k0 + w).clamp_max(cum.shape[1] - 1)] - cum[:, k0.clamp_max(cum.shape[1] - 1)] for h, w in zip(HORIZONS, H)}
    p = (A['c'] * A['on']).cumsum(-1) * GAP
    plan = {h: p[..., w - 1] for h, w in zip(HORIZONS, H)}
    dist, late = D['C2']['dist'], torch.arange(D['C2']['dist'].shape[1])[None] > D['hold'][:, None] * 5
    bad = ((dist < 0).any(-1) & late)
    held = k['t_hold'] > 0
    j = torch.where(bad.any(1), bad.float().argmax(1) * .02 - D['hold'] * .1, torch.nan)      # first contact, seconds after the hold
    on = (torch.arange(T)[None] < k['steps'][:, None].long()) & (k['steps'][:, None] > 0)
    first = (A['commit'] & on & (A['t'] < k['t_hold'][:, None])).float()
    has = first.any(1)
    hold5 = (k['t_hold'] * 20).round().long()
    after = torch.stack([cum[a, -1] - cum[a, min(int(b), cum.shape[1] - 1)] for a, b in enumerate(hold5)])
    return dict(A=A, k=k, m=m, i=i, plan=plan, true=true, now=A['now'], y=bad.any(1), found=D['C2']['ok'], held=held, first=torch.where(has, first.argmax(1), -1), on=on, when=j, after=after, c=c)


def pick(X, step, name):
    """Values at step [N] (>= 0)."""
    return X.gather(1, step.clamp_min(0)[:, None])[:, 0]


def fmeasure(s, y):
    t = s.unique()
    P = s[None] >= t[:, None]
    tp = (P & y).sum(1).float()
    f = 2 * tp / (P.sum(1) + y.sum())
    return float(t[f.argmax()])


def pr(s, y, th):
    p = s >= th
    return dict(recall=round(float((p & y).sum() / y.sum().clamp_min(1)), 3), precision=round(float((p & y).sum() / p.sum().clamp_min(1)), 3), flagged=round(float(p.float().mean()), 3), contacts=round(float(y.float().mean()), 3), n=len(y))


def boot(a, b, y, lane, n=2000):
    """Difference of two AUC, starts drawn again."""
    g, u = torch.Generator().manual_seed(0), lane.unique()
    where = [(lane == q).nonzero()[:, 0] for q in u]
    d = []
    for _ in range(n):
        j = torch.cat([where[q] for q in torch.randint(len(u), (len(u),), generator=g)])
        d.append(auc(a[j], y[j]) - auc(b[j], y[j]))
    d = torch.tensor(d)
    return [round(float(d.quantile(q)), 3) for q in (.025, .975)]


def rank(a, b):
    r = lambda x: x.double().argsort().argsort().double()
    return round(float(torch.corrcoef(torch.stack((r(a), r(b))))[0, 1]), 3)


def judge(_):
    names = ('R3', 'S1b')
    X = {n: load(f'V_{n}', range(N)) for n in names}
    cat = lambda f: torch.cat([f(X[n]) for n in names])
    lane, pol = torch.arange(N).repeat(2), torch.arange(2).repeat_interleave(N)
    y, held, first = cat(lambda x: x['y']), cat(lambda x: x['held']), cat(lambda x: x['first'])
    even = lane % 2 == 0
    T = max(x['now'].shape[1] for x in X.values())
    wide = lambda v: torch.nn.functional.pad(v.float(), (0, T - v.shape[1]))
    now, plan, true = cat(lambda x: wide(x['now'])), {h: cat(lambda x: wide(x['plan'][h])) for h in HORIZONS}, {h: cat(lambda x: wide(x['true'][h])) for h in HORIZONS}
    use = held & (first >= 0)
    out = dict(rule=(HERE.parent / 'ee_trajectory_far/far_seventeen.py').read_text().split('"""')[1].split('RULE')[1], episodes={n: dict(episodes=N, held=int(x['held'].sum()), contact_after_hold=round(float(x['y'][x['held']].float().mean()), 3), whole_body=round(float(x['found'].float().mean()), 3), with_a_plan_through_a_candidate_before_the_hold=round(float((x['first'] >= 0)[x['held']].float().mean()), 3), first_contact_after_the_hold_s=[round(float(x['when'][x['held'] & x['y']].quantile(q)), 2) for q in (.1, .25, .5, .75, .9)]) for n, x in X.items()})

    # (1) is there a prediction
    def place(x, u):
        """Planned and real reference pose u seconds after the hold, seen from the first plan through a candidate; covered or not."""
        s, th, n = x['first'].clamp_min(0), x['k']['t_hold'], len(x['first'])
        a, t = torch.arange(n), .1 * (s + 1)
        j = th + u - t                                                      # seconds after this state
        end = x['A']['on'][a, s].sum(1) * GAP
        z = (j / .1 - 1).clamp(0, 18.999)
        q, w = z.floor().long(), (z - z.floor())[:, None]
        P = x['A']['P'][a, s]
        pred = P[a, q] * (1 - w) + P[a, (q + 1).clamp_max(19)] * w
        r = x['m']['motion']['pref'][x['i']]
        e = ((th + u) * 100).round().long() - 1
        fits = (end >= j - .026) & (j <= 2.) & (e < x['m']['ticks'][x['i']])
        real = r[a, e.clamp(0, r.shape[1] - 1)]
        d = pred - real
        return fits, d[:, :2].norm(dim=-1), torch.rad2deg(torch.atan2(torch.sin(d[:, 3]), torch.cos(d[:, 3]))).abs(), d[:, 2].abs(), end - (th - t)
    out['there_is_a_prediction'], out['plan_against_motion'] = {}, {}
    for w, sel in (('together', names), *((n, (n,)) for n in names)):
        g = lambda f: torch.cat([f(X[n])[X[n]['held'] & (X[n]['first'] >= 0)] for n in sel])
        lead = g(lambda x: x['k']['t_hold'] - .1 * (x['first'] + 1))
        reach = g(lambda x: place(x, 0.)[4])
        total = sum(int(X[n]['held'].sum()) for n in sel)
        out['there_is_a_prediction'][w] = dict(made_before_the_hold_s=[round(float(lead.quantile(q)), 2) for q in (.1, .25, .5, .75, .9)], reaches_beyond_the_hold_s=[round(float(reach.quantile(q)), 2) for q in (.1, .25, .5, .75, .9)], share_0_5_before_and_0_5_beyond=round(float(((lead >= .499) & (reach >= .499)).sum()) / total, 3))
        r = {}
        for u in (0., .25, .5, .75, 1.):
            f, d, yaw, z = (g(lambda x: place(x, u)[q]) for q in range(4))
            r[f'{u} s after the hold'] = dict(covered=round(float(f.float().mean()), 3), distance_cm=[round(100 * float(d[f].quantile(q)), 1) for q in (.5, .9)], yaw_deg=[round(float(yaw[f].quantile(q)), 1) for q in (.5, .9)], height_cm=[round(100 * float(z[f].quantile(q)), 1) for q in (.5, .9)]) if int(f.sum()) > 20 else dict(covered=round(float(f.float().mean()), 3))
        out['plan_against_motion'][w] = r

    # (3) tells the contacts
    at = {'first plan through a candidate': first}
    for l in LEADS:
        s = (((cat(lambda x: x['k']['t_hold']) - l) * 10).round().long() - 1)
        at[f'{l} s before the hold'] = s
    seen = cat(lambda x: wide(x['on']))
    out['auc'] = {}
    for q, s in at.items():
        r = {}
        for w, sel in dict(together=pol >= 0, odd=~even, R3=pol == 0, S1b=pol == 1).items():
            u = use & (s >= 0) & sel & (pick(seen, s, '') > 0)
            r[w] = dict(n=int(u.sum()), now=round(auc(pick(now, s, '')[u], y[u]), 3), **{f'plan {h}': round(auc(pick(plan[h], s, '')[u], y[u]), 3) for h in HORIZONS}, **{f'true {h}': round(auc(pick(true[h], s, '')[u], y[u]), 3) for h in HORIZONS})
        r['true, all after the hold'] = round(auc(cat(lambda x: x['after'])[use], y[use]), 3)
        com = cat(lambda x: wide(x['A']['commit']))
        r['share with a plan through the candidate'] = round(float((pick(com, s, '')[use & (s >= 0)] > 0).float().mean()), 3)
        out['auc'][q] = r
    s = first
    ev, od = use & even, use & ~even
    A = {h: auc(pick(plan[h], s, '')[ev], y[ev]) for h in HORIZONS}
    H = min(h for h in HORIZONS if A[h] >= max(A.values()) - .01)
    v, v0, tr = pick(plan[H], s, ''), pick(now, s, ''), pick(true[H], s, '')
    th = fmeasure(v[ev], y[ev])
    out['horizon_s'], out['chosen_on_even_starts'], out['threshold_s'] = H, {str(h): round(a, 3) for h, a in A.items()}, round(th, 5)
    out['odd_starts'] = dict(auc_plan=round(auc(v[od], y[od]), 3), auc_now=round(auc(v0[od], y[od]), 3), auc_true_same_horizon=round(auc(tr[od], y[od]), 3), plan_minus_now_95=boot(v[od], v0[od], y[od], lane[od]), **pr(v[od], y[od], th), now_with_its_own_threshold=pr(v0[od], y[od], fmeasure(v0[ev], y[ev])), true_with_its_own_threshold=pr(tr[od], y[od], fmeasure(tr[ev], y[ev])),
                             rank_correlation_with_the_cost_really_paid=rank(v[od], tr[od]), cost_planned_and_paid_points=[round(W10 * float(v[od].mean()), 2), round(W10 * float(tr[od].mean()), 2)])
    # threshold for every moment before the hold (chosen on even starts), judged on odd ones
    out['recall_and_precision_by_time'] = {}
    for q, s_ in at.items():
        u = use & (s_ >= 0) & (pick(seen, s_, '') > 0)
        z = pick(plan[H], s_, '')
        out['recall_and_precision_by_time'][q] = pr(z[u & ~even], y[u & ~even], fmeasure(z[u & even], y[u & even]))
    # the leaving section that belongs to the candidate, before it becomes a plan (diagnosis; not a plan that is executed)
    leave = cat(lambda x: wide(x['A']['leave']))
    out['auc_of_the_leaving_section_of_the_candidate_not_yet_a_plan'] = {q: round(auc(pick(leave, s_, '')[u], y[u]), 3) for q, s_ in at.items() for u in [use & (s_ >= 0)]}

    # (5) lane 312
    out['lane_312'] = {}
    for n in ('S1', 'S1b'):
        x = load(f'E_{n}', [312])
        f = int(x['first'][0])
        out['lane_312'][n] = dict(whole_body=bool(x['found'][0]), contact_after_hold=bool(x['y'][0]), t_hold=round(float(x['k']['t_hold'][0]), 2), first_plan_t=round(.1 * (f + 1), 1), plan_at_that_moment_s=round(float(x['plan'][H][0, f]), 4), now=round(float(x['now'][0, f]), 4), true_same_horizon=round(float(x['true'][H][0, f]), 4),
                                  course=[[round(float(.1 * (j + 1) - x['k']['t_hold'][0]), 1), round(float(x['now'][0, j]), 3), round(float(x['plan'][H][0, j]), 3), round(float(x['true'][H][0, j]), 3), bool(x['A']['commit'][0, j])] for j in range(max(f - 10, 0), min(f + 16, x['now'].shape[1]))], columns='time from the hold, now, plan, true, through the candidate')
    G = json.load(open(FAR / 'signal.json'))
    g = G['horizons'][str(H)]
    r1, o, l = out['there_is_a_prediction']['together'], out['odd_starts'], out['lane_312']
    late = lambda q: g[q]
    a, b = late('cost after the hold, from the first plan through a candidate')['S2_minus_S1b'], late('speed at the hold +0.1 m/s, from the beam')['S2']
    med = out['plan_against_motion']['together']['0.5 s after the hold'].get('distance_cm', [999.])[0]
    out['verdict'] = {'1 there is a prediction': r1['share_0_5_before_and_0_5_beyond'] >= .8, '2 it is what happens': med <= 10 and o['rank_correlation_with_the_cost_really_paid'] >= .7, '3 it tells the contacts': o['auc_plan'] >= .80 and o['plan_minus_now_95'][0] > 0, '4 usable': o['recall'] >= .6 and o['precision'] >= .5,
                      '5 lane 312': l['S1b']['plan_at_that_moment_s'] >= th and l['S1b']['plan_at_that_moment_s'] > l['S1']['plan_at_that_moment_s'], '6 reward': g['largest_sum'] < 1e-3 and a[0] < -2 * a[1] and b[0] > 0, '7 load': G['load']['share_of_a_training_step'] <= .10}
    out['passed'] = all(out['verdict'].values())
    json.dump(out, open(FAR / 'before.json', 'w'), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != 'rule'}, indent=1), flush=True)


def tied(a, b):
    """Rank correlation, equal values share their mean rank (rank() gives them the order of the list)."""
    from scipy.stats import spearmanr
    return round(float(spearmanr(a.numpy(), b.numpy()).statistic), 3)


def why(_):
    names, B = ('R3', 'S1b'), json.load(open(FAR / 'before.json'))
    H, out, keep = B['horizon_s'], dict(note='diagnosis after the verdict, decides nothing. First plan through a candidate; planned and real reference pose'), {}
    for n in names:
        x = load(f'V_{n}', range(N))
        s, th, a, u = x['first'].clamp_min(0), x['k']['t_hold'], torch.arange(N), x['held'] & (x['first'] >= 0)
        t = .1 * (s + 1)
        P, ref, V = x['A']['P'][a, s], x['m']['motion']['pref'][x['i']], x['m']['motion']['vref'][x['i']]
        T = x['m']['ticks'][x['i']]

        def plan(at):
            z = ((at - t) / .1 - 1).clamp(0, 18.999)
            q, w = z.floor().long(), (z - z.floor())[:, None]
            return P[a, q] * (1 - w) + P[a, (q + 1).clamp_max(19)] * w
        real = lambda at: ref[a, ((at * 100).round().long() - 1).clamp(0, ref.shape[1] - 1)]
        u &= (x['A']['on'][a, s].sum(1) * GAP >= th + .5 - t - .026) & ((th + .5) * 100 < T)
        dp, dr = (f(th + .5)[:, :2] - f(th)[:, :2] for f in (plan, real))
        lp, lr = dp.norm(dim=-1), dr.norm(dim=-1)
        turn = torch.rad2deg(torch.acos((torch.nn.functional.cosine_similarity(dp, dr, dim=-1)).clamp(-1, 1)))
        # the same length as really travelled in the planned direction: what is left is the direction
        side = (dp / lp[:, None].clamp_min(1e-6) * lr[:, None] - dr).norm(dim=-1)
        v, tr, y = x['plan'][H][a, s], x['true'][H][a, s], x['y']
        q = lambda z, m=u: [round(float(z[m].quantile(c)), 3) for c in (.1, .5, .9)]
        close = u & ((plan(th + .5) - real(th + .5))[:, :2].norm(dim=-1) <= .10)
        lead = x['k']['t_hold'][:, None] - .1 * (torch.arange(x['A']['commit'].shape[1])[None] + 1)
        com = x['A']['commit']
        out[n] = dict(episodes=int(u.sum()), planned_way_in_0_5_s_after_the_hold_m=q(lp), real_m=q(lr), angle_between_them_deg=q(turn), share_above_30_deg=round(float((turn[u] > 30).float().mean()), 3), distance_at_0_5_s_m=q((plan(th + .5) - real(th + .5))[:, :2].norm(dim=-1)), of_it_left_with_the_real_length_m=q(side),
                      rank_correlation_with_ties=tied(v[x['held']], tr[x['held']]), cost_zero_planned_and_paid=[round(float((z[u] < 1e-4).float().mean()), 3) for z in (v, tr)], contacts_missed=dict(n=int((u & y & (v < B['threshold_s'])).sum()), of=int((u & y).sum())), false_alarms=int((u & ~y & (v >= B['threshold_s'])).sum()),
                      plan_within_10_cm=dict(share=round(float(close.sum() / u.sum()), 3), auc=round(auc(v[close], y[close]), 3), auc_others=round(auc(v[u & ~close], y[u & ~close]), 3)), plan_through_the_candidate_0_2_s_after_the_hold=round(float((com & (lead < -.15) & (lead > -.25)).any(1)[u].float().mean()), 3), new_via_states_for_the_way_out=round(float((x['k']['g_new_out'][u] > 0).float().mean()), 3))
        out[n]['contact_begins_within_0_1_s_of_the_hold'] = round(float((x['when'][u & y] <= .1).float().mean()), 3)
        keep[n] = (lp[u], lr[u], y[u])
    json.dump(out, open(FAR / 'why.json', 'w'), indent=1)
    print(json.dumps(out, indent=1))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    L = [l for l in LEADS if -.31 < l <= 1.5]
    for k, c, w in (('true 2.0', '#6b7280', 'motion that followed, 2 s (known only afterwards)'), ('plan 2.0', '#2a78d6', 'plan of the policy, 2 s'), ('now', '#eb6834', 'present pose')):
        ax[0].plot([-l for l in L], [B['auc'][f'{l} s before the hold']['together'][k] for l in L], color=c, lw=2, marker='o', ms=5, label=w)
    ax[0].axhline(.8, color='#9ca3af', lw=1, ls=':')
    ax[0].axvline(0, color='#9ca3af', lw=1)
    ax[0].set(title='AUC for contacts after the hold (R3 + S1b)', xlabel='time from the hold [s]', ylabel='AUC', ylim=(.3, 1))
    ax[0].legend(frameon=False, fontsize=8, loc='lower right')
    r = B['plan_against_motion']['together']
    q = [0., .25, .5, .75]
    for j, c, w in ((0, '#2a78d6', 'median'), (1, '#93b7e8', '90 %')):
        b = ax[1].bar([i + .4 * (j - .5) for i in range(4)], [r[f'{z} s after the hold']['distance_cm'][j] for z in q], .37, color=c, label=w)
        ax[1].bar_label(b, fmt='%.0f', fontsize=8)
    ax[1].axhline(10, color='#9ca3af', lw=1, ls=':')
    ax[1].set_xticks(range(4), [f'{z} s' for z in q])
    ax[1].set(title='distance between plan and motion [cm]', xlabel='time after the hold')
    ax[1].legend(frameon=False, fontsize=8)
    lp, lr, y = (torch.cat([keep[n][i] for n in names]) for i in range(3))
    for m, c, w in ((~y, '#2a78d6', 'no contact after the hold'), (y, '#eb6834', 'contact')):
        ax[2].scatter(100 * lp[m], 100 * lr[m], s=9, color=c, alpha=.5, lw=0, label=w)
    ax[2].plot([0, 90], [0, 90], color='#9ca3af', lw=1)
    ax[2].set(title='way in the first 0.5 s after the hold [cm]', xlabel='planned', ylabel='real', xlim=(0, None), ylim=(0, None))
    ax[2].legend(frameon=False, fontsize=8)
    for z in ax:
        z.spines[['top', 'right']].set_visible(False)
    fig.tight_layout(), fig.savefig(HERE / 'figures/stage17.png', dpi=130)


if __name__ == '__main__':
    dict(solve=solve, judge=judge, why=why)[sys.argv[1]](sys.argv[2:])
