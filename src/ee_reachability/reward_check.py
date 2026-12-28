"""python reward_check.py    stage 15 before any training: the cost of missing room (F1) on motions that exist -> results/reward_check.json, cache/reward_check.pt

RULE, fixed before the figures were seen. Kinds by what happened (true success, whole-body solution found or not, v_flow, stop / turn back as in far_d5.FLUENT). Inside the same starts, mean difference more than two standard errors above 0:
 (1) fast with a whole body > fast without one                      (2) > slow with a whole body, but slow with a whole body > every failure
 (3) > shallow (< 20 cm) without a whole body                      (4) > whole body lost only after the hold (cuts of sections.py)
 (5) > stops or turns back with a whole body (B3 included)
 (6) deep (>= 25 cm) with a whole body: mean cost at most a tenth of the mean cost of motions without one
 (7) the return does not fall with the speed at the hold (slope inside the starts, successes)      (8) every kind of success > every kind of failure
 (9) lanes 104 and 993 cost more than 95 % of the motions with a whole body, 833 nothing
Form, threshold and weight are chosen on even starts, judged again on odd ones. Weight: the smallest that keeps the rule. Only starts 0 - 255 (those with whole-body solutions) are used; the final evaluation of the stage must leave them out."""
import json
import math
import sys

import torch

from chain import NAMES, load
from evaluator import auc
from fast import DEV, into_table
from flowing import fluent
from model import HERE
from reward_fit import F1

GAMMA, STEP, FLOOR = .998, 5, 2e-3                                          # per 0.1 s; ticks of 0.01 s between the values
W_FLOW, V_FLOW = 8., .5
TAUS = (.02, .05, .10, .20)


def series(name, f1, lanes=None, unknown=0., vary=None):
    """f along the reference motion every 0.05 s -> dict."""
    d = torch.load(HERE / f'cache/motion_{name}.pt', weights_only=False, map_location='cpu')
    i = torch.arange(len(d['ticks'])) if lanes is None else torch.as_tensor(lanes)
    m, s, n = d['motion'], {k: v[i].to(DEV) for k, v in d['scene'].items()}, d['ticks'][i].to(DEV)
    P = m['pref'][i, ::STEP].to(DEV)
    N, K = P.shape[:2]
    if vary:
        P = vary(P)
    r = lambda v: v[:, None].expand(N, K, *v.shape[1:]).reshape(N * K, *v.shape[1:])
    l, y = into_table(P[..., :2].reshape(-1, 2), P[..., 3].reshape(-1), dict(centre=r(s['centre']), tyaw=r(s['tyaw'])))
    f = f1(l, y, P[..., 2].reshape(-1), r(2 * s['half']), r(s['top']), unknown).view(N, K)
    t = torch.arange(K, device=DEV)[None] * STEP
    live = t < n[:, None]
    k = {q: v[i].to(DEV).float() for q, v in d['stats'].items()}
    if 'v_flow' not in k or name in ('B3', 'D3G'):                          # not measured in these runs: the same definition (far_flow.kept) on the simulated motion
        p, ir, got = m['p'][i, :, :2].to(DEV), (k['t_ir'] * 100).round().long() - 1, (k['t_hold'] * 100).round().long() - 1
        ok = (ir > 0) & (got > 0)
        v = torch.zeros(N, device=DEV)
        j = ok.nonzero()[:, 0]
        v[j] = kept(p[j], (ir[j] - 30).clamp_min(0), ir[j], got[j], torch.minimum(got[j] + 50, n[j] - 1)).clamp_min(0)
        k['v_flow'] = v
    return dict(f=torch.where(live, f, 1.), live=live, t=t * .01, stats=k, lane=i.to(DEV))


def kept(P, s, ir, got, e, B=10):
    """far_flow.kept (copied: importing it starts the simulator's modules)."""
    n, L = P.shape[:2]
    a, t = torch.arange(n, device=P.device), torch.arange(L - B, device=P.device)[None]
    mean = lambda i, j: (P[a, j] - P[a, i]) / (.01 * (j - i).clamp_min(1))[:, None]
    u = mean(s, ir) + mean(got, e)
    u = u / u.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    v = ((P[:, B:] - P[:, :-B]) / (.01 * B) * u[:, None]).sum(-1)
    low = lambda i, j: v.masked_fill((t < i[:, None]) | (t + B > j[:, None]), 9.).amin(1)
    x = torch.stack((low(s, ir), low(ir, got), low(got, e)), 1)
    return torch.where(x > 8, 0., x).amin(1)


def lack(f, tau, form):
    """0 .. 1, 0 where the room is enough."""
    if form == 'share':
        return ((tau - f) / tau).clamp_min(0).square()
    return (torch.log((tau + FLOOR) / (f + FLOOR)) / math.log((tau + FLOOR) / FLOOR)).clamp(0, 1)


def costs(S, tau, form):
    """Discounted sums per episode: over time [s]; worst value (paid whenever a new worst is reached); seconds below the threshold."""
    x, g = lack(S['f'], tau, form) * S['live'], GAMMA ** (S['t'] * 10)
    top = x.cummax(1).values
    new = torch.cat((top[:, :1], top[:, 1:] - top[:, :-1]), 1)
    return dict(time=(x * g).sum(1) * .01 * STEP, worst=(new * g).sum(1), seconds=((x > 0) * g).sum(1) * .01 * STEP)


def main():
    f1 = F1()
    A, X = {}, []
    cuts = torch.load(HERE / 'cache/sections.pt', weights_only=False)
    for p, name in enumerate(NAMES):
        D = load(name)
        S = series(name, f1, D['lanes'])
        k = S['stats']
        out = torch.zeros(len(D['lanes']), dtype=torch.bool)                # lost only on the way out
        if name in cuts:
            z = dict(zip(cuts[name]['lanes'], (cuts[name]['up_to_the_hold'] & ~cuts[name]['from_the_beam_on']).tolist()))
            out = torch.tensor([z.get(int(q), False) for q in D['lanes']])
        S.update(found=D['C2']['ok'].to(DEV), only_out=out.to(DEV), policy=torch.full((len(out),), p, device=DEV), level=D['C0']['ok'].to(DEV) if 'C0' in D else None)
        X.append(S)
    pad = lambda v, n, x: torch.nn.functional.pad(v.float(), (0, n - v.shape[1]), value=x)
    n = max(S['f'].shape[1] for S in X)
    S = dict(f=torch.cat([pad(S['f'], n, 1.) for S in X]), live=torch.cat([pad(S['live'], n, 0.) for S in X]) > 0, t=torch.arange(n, device=DEV)[None] * .01 * STEP, **{q: torch.cat([S[q] for S in X]) for q in ('lane', 'found', 'only_out', 'policy')})
    common = set.intersection(*[set(s['stats']) for s in X])
    k = {q: torch.cat([s['stats'][q] for s in X]) for q in common if X[0]['stats'][q].dim() == 1}
    even, y = S['lane'] % 2 == 0, S['found']
    ok = k['true_success'] > 0
    go = fluent(k)
    out = dict(rule=__doc__, motions=len(y), forms={})
    # 1. which form tells motions with and without a whole body apart
    for form in ('share', 'log'):
        for tau in TAUS:
            for q, c in costs(S, tau, form).items():
                r = dict(auc_even=round(auc(-c[even], y[even]), 3), auc_odd=round(auc(-c[~even], y[~even]), 3), mean_found=round(float(c[y].mean()), 3), mean_not_found=round(float(c[~y].mean()), 3), found_free_of_cost=round(float((c[y] < .02 * c[~y].mean()).float().mean()), 3))
                out['forms'][f'{form} {tau} {q}'] = r
                print('FORM', form, tau, f'{q:8s}', r)
    c = -torch.where(S['live'], S['f'], 1.).amin(1)
    print('smallest f', round(auc(-c, y), 3), 'depth', round(auc(-k['depth_max'], y), 3), 'intrusion cost now', round(auc(k['d_in_time'] + k['d_in_depth'], y), 3))
    torch.save(dict(S={q: v.cpu() for q, v in S.items()}, k={q: v.cpu() for q, v in k.items()}, go=go.cpu()), HERE / 'cache/reward_check.pt')
    json.dump(out, open(HERE / 'results/reward_check.json', 'w'), indent=1)


# ------------------------------------------------------------------ the whole return
def pair(R, a, b, lane, use):
    """Mean over the starts with both kinds of (mean of a - mean of b) -> mean, standard error, starts."""
    z = torch.zeros(4096, device=R.device)
    s = lambda m, v: z.clone().index_add_(0, lane[m], v[m])
    one = torch.ones_like(R)
    a, b = a & use, b & use
    na, nb = s(a, one), s(b, one)
    on = (na > 0) & (nb > 0)
    d = s(a, R)[on] / na[on] - s(b, R)[on] / nb[on]
    return [round(float(d.mean()), 2), round(float(d.std() / max(len(d), 2) ** .5), 2), int(on.sum())] if len(d) > 1 else [None, None, int(on.sum())]


def slope(R, x, m, lane):
    n = torch.zeros(4096, device=R.device)
    c = n.clone().index_add_(0, lane[m], torch.ones_like(R[m])).clamp_min(1)
    e = lambda v: v[m] - (n.clone().index_add_(0, lane[m], v[m]) / c)[lane[m]]
    return float((e(R) * e(x)).sum() / e(x).square().sum())


def kinds(k, y, go, only_out):
    ok, v, d = k['true_success'] > 0, k['v_flow'], k['depth_max']
    return dict(fast_whole=go & y & (v >= .2), fast_not=go & ~y & (v >= .2), slow_whole=go & y & (v < .12), shallow_not=ok & ~y & (d < .20), lost_on_the_way_out=ok & only_out, stops_whole=ok & y & ~go, deep_whole=ok & y & (d >= .25), failure=~ok)


def judge(R, cost, k, K, y, lane, use):
    F = K['fast_whole']
    P = {q: pair(R, F, K[q], lane, use) for q in ('fast_not', 'slow_whole', 'shallow_not', 'lost_on_the_way_out', 'stops_whole', 'failure')}
    P['slow_whole - failure'], P['any success - failure'] = pair(R, K['slow_whole'], K['failure'], lane, use), pair(R, ~K['failure'], K['failure'], lane, use)
    pos = lambda q: P[q][0] is not None and P[q][0] > 2 * P[q][1]
    dw, nf = float(cost[K['deep_whole'] & use].mean()), float(cost[~y & use].mean())
    s = .1 * slope(R, k['v_at_hold'], (k['true_success'] > 0) & use, lane)
    rule = {'1': pos('fast_not'), '2': pos('slow_whole') and (pos('slow_whole - failure') or P['slow_whole - failure'][2] < 3), '3': pos('shallow_not'), '4': pos('lost_on_the_way_out'), '5': pos('stops_whole'), '6': dw <= .1 * nf if nf > 0 else True, '7': s >= 0, '8': pos('any success - failure')}
    return dict(fast_whole_minus=P, deep_whole_cost=round(dw, 2), not_found_cost=round(nf, 2), per_0_1_m_s_at_the_hold=round(s, 2), rule={q: bool(v) for q, v in rule.items()}, all=all(rule.values()))


def second():
    d = torch.load(HERE / 'cache/reward_check.pt', map_location=DEV, weights_only=False)
    S, k, go = d['S'], d['k'], d['go']
    out = json.load(open(HERE / 'results/reward_check.json'))
    y, lane, even = S['found'], S['lane'], S['lane'] % 2 == 0
    K = kinds(k, y, go, S['only_out'])
    ok, end = k['true_success'] > 0, GAMMA ** (k['steps'] - 1)
    intr = k['d_in_time'] + k['d_in_depth']
    # as in the training the bonus is paid with the success of the proxies, here: true success (the two differ in under 1 % of the episodes)
    bonus = lambda w: w * (k['v_flow'] / V_FLOW).clamp(0, 1) * ok * end
    out['kinds'] = {q: dict(n=int(v.sum()), even=int((v & even).sum()), depth_cm=round(100 * float(k['depth_max'][v].mean()), 1), v_hold=round(float(k['v_at_hold'][v].mean()), 2), v_flow=round(float(k['v_flow'][v].mean()), 2), jerk=round(float(k['jerk_int'][v].mean())), time=round(float(k['time'][v].mean()), 1), intrusion_now=round(float(intr[v].mean()), 2), base=round(float((k['discounted'] - intr)[v].mean()), 1)) for q, v in K.items()}
    print('KINDS', json.dumps(out['kinds'], indent=1))
    base = k['discounted'] - intr
    out['returns'] = {}

    def show(name, R, c):
        r = {w: judge(R, c, k, K, y, lane, m) for w, m in (('even', even), ('odd', ~even), ('both', even | ~even))}
        out['returns'][name] = r
        b = r['both']
        print('RETURN', f'{name:34s}', 'even', ''.join('+' if v else '-' for v in r['even']['rule'].values()), 'odd', ''.join('+' if v else '-' for v in r['odd']['rule'].values()), 'both', ''.join('+' if v else '-' for v in b['rule'].values()), {q: v for q, v in b['fast_whole_minus'].items()}, 'deep', b['deep_whole_cost'], 'of', b['not_found_cost'], 'speed', b['per_0_1_m_s_at_the_hold'], flush=True)
    for w in (8., 16.):
        show(f'S0 (R3) bonus {w:g}', k['discounted'] + bonus(w), -intr)
        show(f'no intrusion, bonus {w:g}', base + bonus(w), 0 * base)
        for tau in (.05, .10, .20):
            c = costs(S, tau, 'share')
            for a in (4., 8., 16.):
                show(f'tau {tau} time {a:g} bonus {w:g}', base + bonus(w) - a * c['time'], a * c['time'])
                show(f'tau {tau} worst {a:g} bonus {w:g}', base + bonus(w) - a * c['worst'], a * c['worst'])
                show(f'tau {tau} time {a / 2:g} worst {a / 2:g} bonus {w:g}', base + bonus(w) - a / 2 * (c['time'] + c['worst']), a / 2 * (c['time'] + c['worst']))
    json.dump(out, open(HERE / 'results/reward_check.json', 'w'), indent=1)


# ------------------------------------------------------------------ the chosen form: holes, look-ahead, map, time
TAU, WEIGHT = .10, 10.


def third():
    import time as clock
    d = torch.load(HERE / 'cache/reward_check.pt', map_location=DEV, weights_only=False)
    S, k, go = d['S'], d['k'], d['go']
    out = json.load(open(HERE / 'results/reward_check.json'))
    y, lane, pol, L, t = S['found'], S['lane'], S['policy'], S['live'], S['t']
    even, ok, dt = lane % 2 == 0, k['true_success'] > 0, .01 * STEP
    K, end = kinds(k, y, go, S['only_out']), GAMMA ** (k['steps'] - 1)
    base = k['discounted'] - k['d_in_time'] - k['d_in_depth'] + W_FLOW * (k['v_flow'] / V_FLOW).clamp(0, 1) * ok * end
    r = {}
    for a in (8., WEIGHT, 14.):
        c = a * costs(S, TAU, 'share')['time']
        j = {w: judge(base - c, c, k, K, y, lane, m) for w, m in (('even', even), ('odd', ~even), ('both', even | ~even))}
        r[f'weight {a:g}'] = j
        print('CHOSEN', a, {w: ''.join('+' if v else '-' for v in q['rule'].values()) for w, q in j.items()}, j['both'], flush=True)
    out['chosen'] = dict(tau=TAU, weight=WEIGHT, judged=r)
    C, x = costs(S, TAU, 'share'), lack(S['f'], TAU, 'share') * L
    q = lambda v, p: [round(float(v.quantile(z)), 3) for z in p]
    names = list(NAMES)
    # the three known lanes, all policies that have them
    ex = {}
    for n in (833, 104, 993):
        for i in (lane == n).nonzero()[:, 0].tolist():
            ex[f'{names[int(pol[i])]} {n}'] = dict(whole_body=bool(y[i]), depth_cm=round(100 * float(k['depth_max'][i]), 1), cost_s=round(float(C['time'][i]), 3), worst=round(float(C['worst'][i]), 2), more_than_of_found=round(float((C['time'][y] < C['time'][i]).float().mean()), 3), intrusion_now=round(float((k['d_in_time'] + k['d_in_depth'])[i]), 2), points=round(-WEIGHT * float(C['time'][i]), 2))
    print('LANES', ex)
    # short dips: lost motions that the sum over time hardly sees
    n = ~y
    dips = dict(not_found=int(n.sum()), cost_below_1_point=round(float((WEIGHT * C['time'][n] < 1).float().mean()), 3), of_these_worst_above_half=round(float((C['worst'][n & (WEIGHT * C['time'] < 1)] > .5).float().mean()), 3), found_above_1_point=round(float((WEIGHT * C['time'][y] > 1).float().mean()), 3),
                cost_quantiles_found_50_90_99=q(C['time'][y], (.5, .9, .99)), cost_quantiles_not_found_10_50_90=q(C['time'][n], (.1, .5, .9)))
    print('DIPS', dips)
    # early end: what is still to come from any moment with lack, in seconds of full lack
    rest = (x.flip(1).cumsum(1).flip(1)) * dt
    m = x > .05
    per = rest[m] / x[m]
    early = dict(rest_seconds_50_95_99=q(rest[m][:: max(1, int(m.sum()) // 10 ** 6)], (.5, .95, .99)), rest_over_lack_now_50_90_95=q(per[:: max(1, len(per) // 10 ** 6)], (.5, .9, .95)), successes_worth_less_than_the_mean_failure=round(float(((base - WEIGHT * C['time'])[ok] < base[~ok].mean()).float().mean()), 3), smallest_success=round(float((base - WEIGHT * C['time'])[ok].min()), 1))
    parts = {p: round(float(k[f'd_{p}'][ok].mean()), 2) for p in ('progress', 'grasp', 'lift', 'exit', 'pass', 'success', 'jerk', 'jerk_yaw', 'time')}
    early['parts_of_a_success'] = parts
    early['grasps_and_stays_estimate'] = round(parts['progress'] + parts['grasp'] + parts['lift'] + parts['jerk'] - 2.2 - 5 * GAMMA ** 250, 1)
    print('EARLY', early)
    # when does the lack come, and how far ahead must one look
    hold, ir = k['t_hold'], k['t_ir']
    sec = {}
    w = (x * dt)
    after, before = (w * (t > hold[:, None])).sum(1), (w * (t < ir[:, None])).sum(1)
    sec['share_of_the_cost_of_motions_not_found'] = dict(before_the_beam=round(float((before[n] / w[n].sum(1).clamp_min(1e-6)).mean()), 3), after_the_hold=round(float((after[n] / w[n].sum(1).clamp_min(1e-6)).mean()), 3))
    o = S['only_out']
    first = torch.where((x > .25) & (t > hold[:, None]), t, 99.).amin(1) - hold
    fo = first[o & (first < 50)]
    sec['lost_on_the_way_out'] = dict(n=int(o.sum()), with_lack_after_the_hold=len(fo), begins_after_the_hold_s_10_50_90=q(fo, (.1, .5, .9)), gae_weight_at_the_hold=round(float(((.998 * .95) ** (fo * 10)).mean()), 3), gae_weight_one_second_before_the_hold=round(float(((.998 * .95) ** (fo * 10 + 10)).mean()), 3))
    hh = {}
    ref = y | o                                                             # motions that hold and leave, against those lost on the way out
    for H in (.5, 1., 1.5, 2., 3., 9.):
        z = (w * ((t > hold[:, None]) & (t <= hold[:, None] + H))).sum(1)
        hh[f'{H:g} s'] = dict(auc=round(auc(-z[ref & ok], y[ref & ok]), 3), lost_ones_seen=round(float((z[o] > .02).float().mean()), 3), found_ones_blamed=round(float((z[y & ok] > .02).float().mean()), 3))
    sec['looking_ahead_from_the_hold'] = hh
    print('SECTIONS', json.dumps(sec))
    out['known_lanes'], out['short_dips'], out['early_end'], out['ahead'] = ex, dips, early, sec
    # wrong or missing map
    f1, rob = F1(), {}
    g = torch.Generator(device=DEV).manual_seed(0)

    def moved(cm, deg):
        def f(P):
            a = cm / 100 * torch.randn(len(P), 1, 2, generator=g, device=DEV)      # map error per episode, seen from the table: the path is shifted
            b = math.radians(deg) * torch.randn(len(P), 1, generator=g, device=DEV)
            Q = P.clone()
            Q[..., :2] += a
            Q[..., 3] += b
            return Q
        return f
    for w_, kw in {'map as it is': {}, 'edge 2 cm, 2 deg (1 sigma)': dict(vary=moved(2, 2)), 'edge 5 cm, 5 deg (1 sigma)': dict(vary=moved(5, 5)), 'nothing known below the board': dict(unknown=1.), 'legs half known': dict(unknown=.5)}.items():
        cs, ys, ln = [], [], []
        for p, name in enumerate(NAMES):
            D = load(name)
            s = series(name, f1, D['lanes'], **kw)
            cs.append((lack(s['f'], TAU, 'share') * s['live']).sum(1) * dt), ys.append(D['C2']['ok'].to(DEV)), ln.append(s['lane'])
        c, z = torch.cat(cs), torch.cat(ys)
        rob[w_] = dict(auc=round(auc(-c, z), 3), mean_points_found=round(WEIGHT * float(c[z].mean()), 2), mean_points_not_found=round(WEIGHT * float(c[~z].mean()), 2), found_above_1_point=round(float((WEIGHT * c[z] > 1).float().mean()), 3))
        print('MAP', w_, rob[w_], flush=True)
    out['map'] = rob
    # time on the GPU for a step of the training (8,192 lanes)
    tim = {}
    for what, per in dict(S1_two_moments=2, S1_five_moments=5, S2_twenty_five_moments=25).items():
        N = 8192 * per
        a = [torch.rand(N, 2, device=DEV) * 2 - 1, torch.rand(N, device=DEV) * 6, torch.rand(N, device=DEV) * .4 + .7, torch.rand(N, 2, device=DEV) + .5, torch.rand(N, device=DEV) * .2 + .65]
        for _ in range(5):
            f1(*a)
        torch.cuda.synchronize(); t0 = clock.time()
        for _ in range(50):
            f1(*a)
        torch.cuda.synchronize()
        tim[what] = round((clock.time() - t0) / 50 * 1000, 2)
    out['ms_per_step_of_8192_lanes'] = tim | dict(step_of_R3_ms=round(1000 * 368 / (3932160 / 8192)))
    print('TIME', out['ms_per_step_of_8192_lanes'])
    # how many starts does the comparison S0 - S1 need: spread of paired differences between saved policies
    from flowing import fluent as fl
    B = {}
    for a, b in (('D4', 'R3'), ('E3', 'R3'), ('D3G', 'D4')):
        A_, B_ = load(a), load(b)
        va, vb = [(D['C2']['ok'] & fl(D['stats']))[:256].float() for D in (A_, B_)]
        B[f'{a} - {b}'] = dict(difference=round(float((va - vb).mean()), 3), spread=round(float((va - vb).std()), 3))
    sd = max(v['spread'] for v in B.values())
    out['starts_needed'] = dict(pairs=B, for_a_difference_of={f'{q_} points': math.ceil((2.8 * sd / (q_ / 100)) ** 2) for q_ in (5, 8, 10, 15)}, note='two-sided 5 %, power 80 %, paired by start')
    print('STARTS', out['starts_needed'])
    json.dump(out, open(HERE / 'results/reward_check.json', 'w'), indent=1)


def fourth():
    """The way out against staying with the object until the time is over; threshold against lane 833."""
    d = torch.load(HERE / 'cache/reward_check.pt', map_location=DEV, weights_only=False)
    S, k = d['S'], d['k']
    out = json.load(open(HERE / 'results/reward_check.json'))
    y, ok, n = S['found'], k['true_success'] > 0, ~S['found']
    g = GAMMA ** (S['t'] * 10)
    r833 = ((S['lane'] == 833) & (S['policy'] == list(NAMES).index('R3'))).nonzero()[0, 0]
    r = {}
    for tau in (.05, .10, .20):
        x = lack(S['f'], tau, 'share') * S['live'] * g * .01 * STEP
        late = (x * (S['t'] > k['t_hold'][:, None])).sum(1)
        gain = k['d_exit'] + k['d_pass'] + k['d_success'] + W_FLOW * (k['v_flow'] / V_FLOW).clamp(0, 1) * GAMMA ** (k['steps'] - 1)
        time_over = 5 * GAMMA ** 250 + .1 * (GAMMA ** (k['t_hold'] * 10) - GAMMA ** 250) / (1 - GAMMA) * .1
        for w in (8., 12., 16.):
            stay = (gain - w * late < -time_over)                           # leaving as recorded is worth less than staying
            settled = (gain - w * late < -time_over - w * 2.5 * GAMMA ** 250)
            r[f'tau {tau} weight {w:g}'] = dict(lane_833=round(-w * float(x[r833].sum()), 2), staying_better_not_found=round(float(stay[n & ok].float().mean()), 3), staying_better_found=round(float(stay[y & ok].float().mean()), 3), after_settling_not_found=round(float(settled[n & ok].float().mean()), 3))
            print(tau, w, r[f'tau {tau} weight {w:g}'])
    x = lack(S['f'], TAU, 'share') * S['live']
    m = x > .05
    print('smallest f of 833', float(S['f'][r833][S['live'][r833]].min()))
    out['staying'] = r | dict(settling='time over with the object in the gripper pays weight x 2.5 s, as if there were no room at all')
    json.dump(out, open(HERE / 'results/reward_check.json', 'w'), indent=1)


def fifth():
    """Threshold and weight once more, with rule 9."""
    d = torch.load(HERE / 'cache/reward_check.pt', map_location=DEV, weights_only=False)
    S, k = d['S'], d['k']
    out = json.load(open(HERE / 'results/reward_check.json'))
    y, lane, even = S['found'], S['lane'], S['lane'] % 2 == 0
    ok, K = k['true_success'] > 0, kinds(k, y, d['go'], S['only_out'])
    base = k['discounted'] - k['d_in_time'] - k['d_in_depth'] + W_FLOW * (k['v_flow'] / V_FLOW).clamp(0, 1) * ok * GAMMA ** (k['steps'] - 1)
    R3 = S['policy'] == list(NAMES).index('R3')
    at = lambda n: ((lane == n) & R3).nonzero()[0, 0]
    r = {}
    for tau in TAUS[1:]:
        c0 = costs(S, tau, 'share')['time']
        for w in (8., 10., 12., 14., 16.):
            c = w * c0
            j = {q: judge(base - c, c, k, K, y, lane, m) for q, m in (('even', even), ('odd', ~even), ('both', even | ~even))}
            nine = dict(points={n: round(-float(c[at(n)]), 2) for n in (833, 104, 993)}, more_than_of_found={n: round(float((c[y] < c[at(n)]).float().mean()), 3) for n in (104, 993)}, auc=round(auc(-c, y), 3))
            r[f'tau {tau} weight {w:g}'] = {q: ''.join(a if v else '-' for a, v in x['rule'].items()) for q, x in j.items()} | nine | dict(pairs=j['both']['fast_whole_minus'], speed=j['both']['per_0_1_m_s_at_the_hold'], deep=j['both']['deep_whole_cost'], not_found=j['both']['not_found_cost'])
            print(tau, w, r[f'tau {tau} weight {w:g}'])
    out['threshold_and_weight'] = r
    json.dump(out, open(HERE / 'results/reward_check.json', 'w'), indent=1)


if __name__ == '__main__':
    {'second': second, 'third': third, 'fourth': fourth, 'fifth': fifth}.get(sys.argv[-1], main)()
