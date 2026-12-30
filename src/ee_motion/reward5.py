"""Which reward tells the learning about the whole body? Stored motions only: no training, no simulator, no new whole-body search (rules, fixed before: knowledge/tasks/ee_learning_design.md, 27).

  R0  G (1 + .5 u + .5 p) - C      now (train5.reward)
  RA  G (1 + .5 p u + .5 p) - C    speed counts as far as the whole body is likely
  RB  R0 - .5 d                    d: how much is missing, least cost of chain5 between 0 and 1, also for failed grasps

  python reward5.py back    -> results/actor/signal/back.json, cache/signal_{split,flow}.pt: is .5 u in the stored rewards of the training known exactly? (stored actions -> plan -> time and jerk -> what is left)
  python reward5.py truth   -> truth.json: 128 development starts, every stored motion with physics AND search
  python reward5.py why     -> why.json: after the verdict, is it only that the whole body weighs more?
  python reward5.py trained -> trained.json, figures/actor_rewards.png: the two trainings against R0 (29)
  python reward5.py learn   -> learn.json: the motions of the training, only predictions of E2: what do the differences inside a start consist of"""
import json
import math
import sys

import torch

import actor5 as A
import candidates as C
import evaluator5 as V
import main5 as M5
import train5 as T5
from pose import HERE

DEV, OUT, W, LAM = A.DEV, HERE / 'results/actor/signal', T5.W, .5
SETTING = dict(margin=.03, joint=.6, slip=0.)                                # chosen in stage 1b on the old starts (14)
ROUNDS = ((0, 5), (20, 25), (44, 49))


def poses(P, ticks):
    """As train5.whole_probability: poses every 0.05 s."""
    p = P[:, 4::5]
    return torch.nn.functional.pad(p, (0, 0, 0, max(0, V.S - p.shape[1])))[:, :V.S], ((ticks - 5) // 5 + 1).clamp(2, V.S)


def costs(ticks, R):
    """Time and jerk of the reward (judge5: reference, whole episode)."""
    J, on = R[3].square(), torch.arange(R[3].shape[1], device=DEV)[None] < ticks[:, None]
    jl, jy = (J[..., :3].sum(-1) * on).sum(1) * .01, (J[..., 3] * on).sum(1) * .01
    return W['time'] * ticks * .01 + W['jerk'] * jl / (jl + W['jerk_half']) + W['yaw'] * jy / (jy + W['yaw_half'])


def speed_part(r, got, flow, p, c):
    """.5 u of the grasps from the stored reward, and whether all that is left can be explained."""
    left = r - got * (W['grasp'] + W['whole'] * p) + c                       # .5 u - .3 table (grasps) | -.3 table - .2 pushed (failures)
    fail = torch.stack([(left + x).abs() for x in (0., .2, .3, .5)]).amin(0)
    lo, hi = torch.where(flow, .2, 0.), torch.where(flow, .5, .2)            # slowest >= .2 m/s <=> u >= .4; turned back: u = 0, flow false
    away = lambda x: torch.maximum(lo - x, x - hi).clamp_min(0)
    a, b = away(left), away(left + W['table'])
    return torch.where(got, torch.where(b < a, left + W['table'], left), 0.).clamp(0, .5), torch.where(got, torch.minimum(a, b), fail), got & (b < a)


def back():
    OUT.mkdir(parents=True, exist_ok=True)
    out = dict(note='u of the training motions from the stored reward; exact: nothing unexplained above 0.001')
    # where slowest is stored
    e, n, bad = [], 0, 0
    for q in ('K49_draw', 'F49_draw', 'A_last_draw', 'M97_draw', 'K25_split', 'F25_split'):
        c, j = torch.load(HERE / f'cache/cand_{q}.pt', weights_only=False), torch.load(HERE / f'cache/phys_{q}.pt', weights_only=False)['judged']
        s = T5.ready({k: v for k, v in c['scene'].items() if k not in ('room',)})
        R, ticks, fine = T5.plans(s, c['kind'].to(DEV), c['action'].to(DEV))
        J = {k: v.to(DEV) for k, v in j.items()}
        p = c['p_whole'].to(DEV)
        r, part = T5.reward(J, c['ticks'].to(DEV) * .01, p, fine)
        u, miss, _ = speed_part(r, J['held_after'], (J['slowest'] >= .2) & (J['turn'] <= 90), p, costs(ticks, R))
        m = fine & J['held_after']
        e.append((u - part['flow']).abs()[m])
        bad += int((miss[fine] > 1e-3).sum())
        n += int(fine.sum())
    out['where_slowest_is_stored'] = dict(motions=n, unexplained=bad, largest_error_of_half_u=float(torch.cat(e).max()))
    print(out, flush=True)
    for run in ('split', 'flow'):
        keep, N, no, tab, nf, worst = [], 0, 0, 0, 0, 0.
        pools = [torch.load(HERE / f'cache/main_starts_{g}.pt', weights_only=False) for g in (0, 1)]
        for i in range(49):
            b = torch.load(HERE / f'cache/{run}_batch_{i}.pt', map_location=DEV, weights_only=False)
            s0 = T5.ready(pools[i // 25][i % 25])
            assert torch.allclose(A.observe(s0), b['obs'], atol=1e-4), i
            row = torch.arange(512, device=DEV).repeat_interleave(A.GROUP)
            k, s = A.allotted(512), C.tile(s0, row)
            with torch.no_grad():
                R, ticks, fine = T5.plans(s, k, b['x'])
            got, flow = b['got'].bool(), b['flow'].bool()
            u, miss, t = speed_part(b['r'], got, flow, b['p'], costs(ticks, R))
            miss = torch.where(fine, miss, (b['r'] - T5.WORST).abs())
            N, no, tab, nf, worst = N + len(k), no + int((miss > 1e-3).sum()), tab + int((t & fine).sum()), nf + int((~fine).sum()), max(worst, float(miss.max()))
            keep.append(dict(half_u=u.cpu(), exact=(miss <= 1e-3).cpu(), fine=fine.cpu()))
        torch.save(keep, HERE / f'cache/signal_{run}.pt')
        out[run] = dict(motions=N, not_exact=no, largest_left_over=round(worst, 6), grasps_with_table_contact=tab, plans_not_run=nf)
        print(run, out[run], flush=True)
    json.dump(out, open(OUT / 'back.json', 'w'), indent=1)


class Lack:
    """d of RB. The two ends of the scale come from the planned motions of the OLD starts."""

    def __init__(self):
        from chain5 import Chain
        t, c = torch.load(HERE / 'data/times_v3.pt', weights_only=False), torch.load(HERE / 'data/motions_v3.pt', weights_only=False)
        m = torch.tensor([q in ('candidates_N1', 'candidates_N2') for q in c['name']])
        self.lo, self.hi = (float(v) for v in t['chain'][m][:, 0].quantile(torch.tensor([.05, .95])))
        self.chain = Chain(**SETTING)

    def __call__(self, P, ticks, s, fine, part=2048):
        p, n = poses(P, ticks)
        g = torch.where(torch.arange(p.shape[1], device=DEV)[None] < n[:, None], (p[..., :2] - s['obj'][:, None, :2]).norm(dim=-1), 99.).argmin(1)
        c = torch.cat([self.chain(p[i], n[i], g[i], {k: s[k][i] for k in ('centre', 'tyaw', 'half', 'top')})[0][:, 0] for i in torch.arange(len(p), device=DEV).split(part)])
        return torch.where(fine, ((c - self.lo) / (self.hi - self.lo)).clamp(0, 1), 1.), c


def rewards(r0, got, half_u, p, d):
    """All from R0, so that every cost stays what it was."""
    return {'R0': r0, 'RA': r0 - got * half_u * (1 - p), 'RB': r0 - LAM * d, 'RB .25': r0 - .25 * d, 'RB 1': r0 - d}


def pairs(r, y, group, m=None):
    """[starts, 2]: per start, pairs of the same group with different truth: how many are ranked right, how many there are. m [N, N] or None: pairs that count (first index: the good one)."""
    D = (group[:, None] == group[None]) & (y[:, None] > y[None])
    if m is not None:
        D = D & m
    a = (r[:, None] > r[None]).double() + .5 * (r[:, None] == r[None]).double()
    out = torch.zeros(128, 2, dtype=torch.double, device=r.device)
    out[:, 0].index_add_(0, group // 3, (a * D).sum(1)), out[:, 1].index_add_(0, group // 3, D.double().sum(1))
    return out


def boot(x, base, level=.975, n=4000):
    """Share, difference to the base with its interval; starts drawn again."""
    g = torch.Generator(device=x.device).manual_seed(0)
    i = torch.randint(128, (n, 128), device=x.device, generator=g)
    f = lambda v: v[i].sum(1)
    z = f(x)[:, 0] / f(x)[:, 1] - f(base)[:, 0] / f(base)[:, 1]
    q = z.nanquantile(torch.tensor([(1 - level) / 2, (1 + level) / 2], device=x.device, dtype=z.dtype))
    s = lambda v: float(v[:, 0].sum() / v[:, 1].sum())
    return dict(right=round(100 * s(x), 2), minus_R0=round(100 * (s(x) - s(base)), 2), interval=[round(100 * float(v), 2) for v in q], pairs=int(x[:, 1].sum()))


def stored():
    """Every motion on the 128 development starts with physics and search; the same motion of the same start once."""
    import evaluate5 as E
    from reach5 import F1Pitch
    f1, e2, lack, rows = F1Pitch(), V.Evaluator('E2'), Lack(), []
    ref = torch.load(HERE / 'cache/starts_T.pt', weights_only=False)
    for f in sorted((HERE / 'cache').glob('whole_*.pt')):
        q = f.stem[6:]
        c = torch.load(HERE / f'cache/cand_{q}.pt', map_location='cpu', weights_only=False)
        if not torch.allclose(c['scene']['obj'][:128].float(), ref['obj'].float().cpu(), atol=1e-5) or 'action' not in c:
            continue
        w, j = torch.load(f, map_location='cpu', weights_only=False)['measures'], torch.load(HERE / f'cache/phys_{q}.pt', weights_only=False)
        J, same, n = {k: v.to(DEV) for k, v in j['judged'].items()}, j['same'], len(c['ticks'])
        assert len(w['ok']) == n, q
        s = {k: v.to(DEV).float() for k, v in c['scene'].items()}
        P, ticks = V.five(c['motion']['pref']).to(DEV), c['ticks'].to(DEV)
        fine = c['some'].to(DEV) if len(c['some']) == n and 'summary' not in c else c['quick']['limits'].to(DEV) if 'quick' in c else torch.ones(n, dtype=torch.bool, device=DEV)
        with torch.no_grad():
            p = T5.whole_probability(e2, f1, s, [P], ticks)
            d, cost = lack(P, ticks, s, fine)
        r0, part = T5.reward(J, ticks * .01, p, fine)
        X = {k: v for k, v in part.items()}
        got = J['held_after'].bool() & fine
        low = torch.stack([w[k] for k in ('speed_base_v', 'speed_base_w', 'speed_slide', 'speed_joint', 'acceleration_base_v', 'acceleration_base_w', 'acceleration_slide', 'acceleration_joint')], 1)
        rows.append(dict(set=[q] * n, start=torch.arange(n) % 128, kind=(c['kind'] if 'kind' in c else c['quick']['kind']).cpu(), action=c['action'].cpu(), fine=fine.cpu(), got=got.cpu(), u=X['flow'].cpu(), p=p.cpu(), d=d.cpu(), cost=cost.cpu(), r0=r0.cpu(), why=J['why'].cpu(), seconds=ticks.cpu() * .01,
                         flow=((J['slowest'] >= .2) & (J['turn'] <= 90)).cpu(), whole=(w['ok'] > 0) & same.bool(), depth=(-w['clearance']).clamp_min(0), over=(low - 1.02).clamp_min(0).sum(1), limit=(-w['joint_margin']).clamp_min(0), roll=w['base_slowest_in_grasp']))
        print(q, n, 'fine', int(fine.sum()), 'whole', round(float(rows[-1]['whole'].float().mean()), 3), flush=True)
    D = {k: sum((x[k] for x in rows), []) if k == 'set' else torch.cat([x[k] for x in rows]) for k in rows[0]}
    seen, use = set(), []
    for i in range(len(D['start'])):
        h = (int(D['start'][i]), int(D['kind'][i]), D['action'][i].numpy().round(4).tobytes())
        use.append(h not in seen and bool(D['fine'][i])), seen.add(h)
    use = torch.tensor(use)
    D = {k: [a for a, b in zip(v, use) if b] if k == 'set' else v[use] for k, v in D.items()}
    D['good'] = D['got'] & D['flow'] & D['whole']
    D['side'] = M5.side_of({k: ref[k].cpu() for k in ('p0', 'obj', 'edge_n')})[D['start']]
    D['stage'] = torch.tensor([0 if q[:2] in ('T_', 'A_') else 1 if q[1:3] == '25' else 2 for q in D['set']])
    torch.save(D, HERE / 'cache/signal_truth.pt')
    return D, dict(lo=lack.lo, hi=lack.hi)


def spearman(a, b):
    f = lambda x: x.argsort().argsort().double()
    return round(float(torch.corrcoef(torch.stack((f(a), f(b))))[0, 1]), 3)


def truth():
    D, scale = stored()
    X = {k: v.to(DEV) for k, v in D.items() if torch.is_tensor(v)}
    group, R = X['start'] * 3 + X['kind'], rewards(X['r0'], X['got'].float(), X['u'], X['p'], X['d'])
    N, B, H = len(group), {}, {'good': X['good'], 'whole': X['whole'], 'grasp': X['got'], 'grasp + no stop': X['got'] & X['flow'], 'whole, both grasped': X['whole'], 'whole, both failed': X['whole'], 'good, both grasp + no stop': X['good'],
                         'whole found against wrong promise of E2': X['whole']}
    both = lambda m: m[:, None] & m[None]
    where = {'whole, both grasped': both(X['got']), 'whole, both failed': both(~X['got']), 'good, both grasp + no stop': both(X['got'] & X['flow']), 'whole found against wrong promise of E2': (X['p'] >= .5)[None].expand(N, N)}
    masks = dict(all=X['side'] >= 0, front=X['side'] == 0, side=X['side'] == 1, behind=X['side'] == 2, early=X['stage'] == 0, middle=X['stage'] == 1, late=X['stage'] == 2, early_behind=(X['stage'] == 0) & (X['side'] == 2))
    for a, m in masks.items():
        B[a] = {}
        for h, y in H.items():
            w = both(m) & where[h] if h in where else both(m)
            z = {k: pairs(r, y, group, w) for k, r in R.items()}
            B[a][h] = {k: boot(v, z['R0']) for k, v in z.items()} if z['R0'][:, 1].sum() > 0 else None
        z = {'d alone': -X['d'], 'p alone': X['p']}
        B[a]['whole, one number alone'] = {k: boot(pairs(v, X['whole'], group, both(m)), pairs(R['R0'], X['whole'], group, both(m))) for k, v in z.items()}
        print(a, {h: {k: (v['right'], v['minus_R0'], v['interval']) for k, v in q.items()} for h, q in B[a].items() if q and h in ('good', 'whole', 'grasp', 'whole found against wrong promise of E2')}, flush=True)
    # does d say HOW FAR? only motions for which the search found nothing: what its best attempt still broke
    no = ~D['whole']
    inside = lambda v: v - torch.zeros(384).index_add_(0, D['start'][no] * 3 + D['kind'][no], v).div(torch.bincount(D['start'][no] * 3 + D['kind'][no], minlength=384).clamp_min(1))[D['start'][no] * 3 + D['kind'][no]]
    far = {q: dict(rank_correlation_with_d=spearman(D['d'][no], v[no]), with_1_minus_p=spearman(1 - D['p'][no], v[no]), inside_a_start_d=spearman(inside(D['d'][no]), inside(v[no].float())), inside_a_start_1_minus_p=spearman(inside(1 - D['p'][no]), inside(v[no].float()))) for q, v in dict(depth_in_the_table_or_itself=D['depth'], speed_and_acceleration_over_the_limit=D['over'], joint_beyond_its_limit=D['limit']).items()}
    fr = {k: v.cpu() for k, v in R.items()}
    bad, short = ~D['got'], D['seconds'] < D['seconds'].quantile(.1)
    odd = {k: dict(mean_of_failures=round(float(r[bad].mean()), 3), largest_failure=round(float(r[bad].max()), 3), least_grasp=round(float(r[~bad].min()), 3), mean_of_short_failures=round(float(r[bad & short].mean()), 3) if (bad & short).any() else None,
                   mean_good=round(float(r[D['good']].mean()), 3), mean_grasp_without_whole=round(float(r[~bad & ~D['whole']].mean()), 3), plan_not_run=round(T5.WORST - dict(R0=0, RA=0).get(k, {'RB': .5, 'RB .25': .25, 'RB 1': 1.}.get(k, 0)), 3)) for k, r in fr.items()}
    g = lambda k, h, a='all': B[a][h][k]
    rules = {k: dict(good=g(k, 'good')['interval'][0] > 0, whole=g(k, 'whole')['interval'][0] > 0, grasp=g(k, 'grasp')['minus_R0'] >= -1, behind=min(g(k, h, 'behind')['minus_R0'] for h in ('good', 'whole')) >= 0, early=g(k, 'whole', 'early')['minus_R0'] >= 0,
                     wrong_promises=-g(k, 'whole found against wrong promise of E2')['minus_R0'] <= 1) for k in ('RA', 'RB')}
    out = dict(note='pairs of the same start and kind with different truth: per cent in which the better one has the higher reward; intervals 97.5 %, starts drawn again. whole: found by the search ("not found" is not "impossible")', motions=N, starts=int(D['start'].unique().numel()), motions_by_stage=torch.bincount(D['stage']).tolist(), sets=sorted(set(D['set'])),
               failures=int(bad.sum()), scale_of_d_log10=scale, rules=rules, passed={k: all(v.values()) for k, v in rules.items()}, ranking=B, does_d_say_how_far=far, not_found=int(no.sum()), failures_and_short_motions=odd)
    json.dump(out, open(OUT / 'truth.json', 'w'), indent=1)
    print(json.dumps({k: out[k] for k in ('motions', 'motions_by_stage', 'failures', 'scale_of_d_log10', 'rules', 'passed', 'does_d_say_how_far', 'failures_and_short_motions')}, indent=1))


def learn():
    """Predictions of E2 only. The whole-body part of each reward: R0 .5 G p | RA .5 G p (1 + u) (what is lost with p = 0) | RB .5 G p - .5 d."""
    lack, out = Lack(), dict(note='share of the variance of the reward inside a start and a kind that comes from its whole-body part (E2, chain5; no truth)')
    inside = lambda v: torch.cat([q - q.mean(1, keepdim=True) for q in v.view(-1, A.GROUP).split(A.ALLOT, 1)], 1)
    for run in ('split', 'flow'):
        pools, keep = [torch.load(HERE / f'cache/main_starts_{g}.pt', weights_only=False) for g in (0, 1)], torch.load(HERE / f'cache/signal_{run}.pt', weights_only=False)
        for a, b in ROUNDS:
            Z = []
            for i in range(a, b):
                x, k = torch.load(HERE / f'cache/{run}_batch_{i}.pt', map_location=DEV, weights_only=False), A.allotted(512)
                s = C.tile(T5.ready(pools[i // 25][i % 25]), torch.arange(512, device=DEV).repeat_interleave(A.GROUP))
                with torch.no_grad():
                    R, ticks, fine = T5.plans(s, k, x['x'])
                    d, _ = lack(R[0], ticks, s, fine)
                Z.append(dict(d=d, side=x['side'], got=x['got'].float(), p=x['p'], r=x['r'], u=keep[i]['half_u'].to(DEV), exact=keep[i]['exact'].to(DEV)))
            Z = {q: torch.cat([z[q] for z in Z]) for q in Z[0]}
            R = rewards(Z['r'], Z['got'], Z['u'], Z['p'], Z['d'])
            part = {'R0': .5 * Z['got'] * Z['p'], 'RA': Z['got'] * Z['p'] * (.5 + Z['u']), 'RB': .5 * Z['got'] * Z['p'] - LAM * Z['d']}
            v = lambda y: y.view(-1, A.GROUP)
            for q, m in dict(all=Z['side'] >= 0, behind=Z['side'] == 2).items():
                low = m & (v(Z['p']).amax(1) < .2)
                out[f'{run} {a + 1}-{b} {q}'] = o = dict(share_of_the_whole_body={k: round(float((inside(w)[m] * inside(R[k])[m]).sum() / inside(R[k])[m].square().sum()), 3) for k, w in part.items()}, mean_d=round(float(v(Z['d'])[m].mean()), 3), spread_of_d_inside=round(float(inside(Z['d'])[m].square().mean().sqrt()), 3),
                                                       starts_where_E2_sees_nothing=int(low.sum()), spread_of_d_there=round(float(inside(Z['d'])[low].square().mean().sqrt()), 3), d_at_its_end_there=round(float((v(Z['d'])[low] >= 1).float().mean()), 3), exact=round(float(Z['exact'].float().mean()), 5))
                print(run, a + 1, b, q, o, flush=True)
    json.dump(out, open(OUT / 'learn.json', 'w'), indent=1)


def why():
    """Looked at after the verdict, changes none of it: is it the way the whole body comes in, or only that it weighs more? R0 with a larger weight of p against RA and RB at the same starts; RB against RA; what each number knows where the others are silent."""
    D = torch.load(HERE / 'cache/signal_truth.pt', weights_only=False)
    X = {k: v.to(DEV) for k, v in D.items() if torch.is_tensor(v)}
    group, got, r0 = X['start'] * 3 + X['kind'], X['got'].float(), X['r0']
    R = rewards(r0, got, X['u'], X['p'], X['d'])
    R |= {f'p weighs {w}': r0 + (w - .5) * got * X['p'] for w in (.75, 1., 1.5)} | {'- .5 (1 - p), failures too': r0 - .5 * (1 - X['p']), 'd only for grasps': r0 - .5 * got * X['d'], 'd only for failures': r0 - .5 * (1 - got) * X['d'], 'p alone': X['p'], 'd alone': -X['d']}
    both, N = (lambda m: m[:, None] & m[None]), len(group)
    near = (X['p'][:, None] - X['p'][None]).abs() < .1
    H = {'good': (X['good'], None), 'whole': (X['whole'], None), 'whole, both grasped': (X['whole'], both(X['got'])), 'whole, both failed': (X['whole'], both(~X['got'])), 'good, both grasp + no stop': (X['good'], both(X['got'] & X['flow'])),
         'whole, both grasped, E2 says the same (within 0.1)': (X['whole'], both(X['got']) & near), 'whole, both grasped, E2 below 0.2 for both': (X['whole'], both(X['got'] & (X['p'] < .2))), 'found against wrong promise': (X['whole'], (X['p'] >= .5)[None].expand(N, N))}
    masks, out = dict(all=X['side'] >= 0, behind=X['side'] == 2, early=X['stage'] == 0), dict(note=why.__doc__)
    for a, m in masks.items():
        out[a] = {}
        for h, (y, w) in H.items():
            w = both(m) if w is None else both(m) & w
            z = {k: pairs(r, y, group, w) for k, r in R.items()}
            if z['R0'][:, 1].sum() > 0:
                out[a][h] = {k: boot(v, z['R0']) for k, v in z.items()} | {'RB - RA': boot(z['RB'], z['RA']), 'RA - p weighs 1.0': boot(z['RA'], z['p weighs 1.0']), 'RB - p weighs 1.0': boot(z['RB'], z['p weighs 1.0'])}
                print(a, '|', h, out[a][h]['R0']['pairs'], {k: (v['right'], v['minus_R0'], v['interval']) for k, v in out[a][h].items()}, flush=True)
    # one motion per start and kind taken by its reward (many motions to choose from: an upper view, not what a policy will do)
    top = {}
    for k, r in R.items():
        v = torch.full((384,), -9., device=DEV).scatter_reduce_(0, group, r.float(), 'amax')
        i = (r.float() == v[group]).nonzero()[:, 0]
        top[k] = {q: round(float(X[q][i].float().mean()), 3) for q in ('good', 'whole')} | dict(speed_part=round(float(X['u'][i].mean() * 2), 3))
    out['best_by_reward_per_start_and_kind'] = top
    print(top)
    json.dump(out, open(OUT / 'why.json', 'w'), indent=1)


def trained():
    """After the two trainings (rules 29): R0 = flow after 25 updates (F), RB (B), RW (W). Three ways to take a motion averaged per start, 98.3 % intervals for the three differences."""
    import split5 as S
    ways, KEYS = ('mode', 'E1', 'split'), S.KEYS + ('good_and_base_does_not_stop',)
    names = dict(R0='F', RB='B', RW='W')
    T = {q: {w: S.table(f'{x}25_{w}') for w in ways + ('k0', 'k1', 'k2', 'draw')} | {'draw after 10': S.table(f'{x}10_draw')} for q, x in names.items()}
    O, sd = {q: {w: v[1] for w, v in t.items()} for q, t in T.items()}, M5.side_of(torch.load(HERE / 'cache/cand_F25_mode.pt', weights_only=False)['scene'])
    masks = dict(all=sd >= 0, **{q: sd == i for i, q in enumerate(M5.SIDES)})

    def ci(v, level=.983):
        q = v[torch.randint(len(v), (20000, len(v)), generator=torch.Generator().manual_seed(0))].mean(1).quantile(torch.tensor([(1 - level) / 2, (1 + level) / 2]))
        return [round(100 * float(x), 2) for x in (v.mean(), *q)]
    mean = {q: {k: torch.stack([O[q][w][k] for w in ways]).mean(0) for k in KEYS} for q in names}
    out = dict(note=trained.__doc__, shares={q: {w: {k: round(100 * float(v[k].mean()), 1) for k in KEYS} for w, v in o.items()} for q, o in O.items()}, behind={q: {w: {k: round(100 * float(v[k][sd == 2].mean()), 1) for k in ('whole', 'good')} for w, v in o.items()} for q, o in O.items()},
               other={q: {w: {k: v[0][k] for k in ('v_hold', 'slowest', 'jerk', 'jerk_yaw', 'seconds', 'kinds', 'base_does_not_stop_among_the_found')} for w, v in t.items()} for q, t in T.items()}, E2={q: {w: dict(v[0]['E2_wrong_promises_at_05']['all'], said=v[0]['E2_against_the_search']['said'], found=v[0]['E2_against_the_search']['found']) for w, v in t.items()} for q, t in T.items()}, differences={}, rules={})
    for a, b in (('RB', 'R0'), ('RW', 'R0'), ('RB', 'RW')):
        out['differences'][f'{a} - {b}'] = {s: dict(mean_of_the_three={k: ci((mean[a][k] - mean[b][k])[m]) for k in KEYS}, **{w: {k: ci((O[a][w][k] - O[b][w][k])[m]) for k in KEYS} for w in (*ways, 'draw', 'draw after 10')}) for s, m in masks.items()}
        d = out['differences'][f'{a} - {b}']['all']['mean_of_the_three']
        out['rules'][f'{a} - {b}'] = dict(both_better=d['whole'][0] > 0 and d['good'][0] > 0, one_for_sure=d['whole'][1] > 0 or d['good'][1] > 0, strict_grasp=out['shares'][a]['mode']['strict_grasp'] >= 95)
    out['improved'] = {k: all(v.values()) for k, v in out['rules'].items()}
    L = {q: [json.loads(l) for l in open(HERE / f'results/actor/{r}/log.jsonl')][:25] for q, r in dict(R0='flow', RB='lack', RW='weight').items()}
    now = lambda q, l: l['lack']['reward_as_in_25_by_kind'] if 'lack' in l else [l['by_kind'][str(h)]['reward'] for h in range(3)]
    out['last_round'] = {q: dict(reward_as_in_R0=now(q, l[-1]), E2=[l[-1]['by_kind'][str(h)]['whole_probability'] for h in range(3)], no_stop=[l[-1]['by_kind'][str(h)]['grasp_no_stop'] for h in range(3)], entropy=[l[-1]['by_kind'][str(h)]['entropy_numbers'] for h in range(3)], lack=l[-1].get('lack'), minutes=round(sum(z['seconds_plans'] + z['seconds_physics'] + z['seconds_rest'] for z in l) / 60, 1)) for q, l in L.items()}
    out['ways_of_eight'] = {q: {f'kind {h}': {k: json.load(open(HERE / f'results/actor/{r}/variety_{names[q]}25.json'))[f'kind {h}'][w][k] for w, k in (('eight_drawn', 'curve_mean_m'), ('eight_drawn_ways', 'starts_with_both_sides'))} for h in range(3)} for q, r in dict(R0='flow', RB='lack', RW='weight').items()}
    json.dump(out, open(OUT / 'trained.json', 'w'), indent=1)
    for k in ('shares', 'behind', 'E2', 'other', 'last_round', 'ways_of_eight'):
        for q, v in out[k].items():
            print(k, q, json.dumps(v))
    for q, v in out['differences'].items():
        for s in ('all', 'behind'):
            print(q, s, json.dumps(v[s]['mean_of_the_three']), 'draw', v[s]['draw']['whole'], v[s]['draw']['good'], 'draw 10', v[s]['draw after 10']['whole'], v[s]['draw after 10']['good'])
    print(out['rules'], out['improved'])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    C3 = dict(R0='#6b7280', RB='#2a78d6', RW='#eb6834')
    fig, ax = plt.subplots(2, 3, figsize=(17, 9))
    n = [4.096 * (i + 1) for i in range(25)]
    avg = lambda v: sum(a * b for a, b in zip(v, (3, 3, 2))) / 8
    for z, f, title in ((ax[0, 0], lambda q, l: avg(now(q, l)), 'Training: mean reward in the formula of R0'), (ax[0, 1], lambda q, l: avg([l['by_kind'][str(h)]['whole_probability'] for h in range(3)]), 'Training: whole body exists (E2, PREDICTED)')):
        for q, l in L.items():
            z.plot(n, [f(q, x) for x in l], color=C3[q], lw=2, label=q)
        z.set_title(title), z.set_xlabel('motions learned from [thousand]'), z.set_ylim(0, None), z.legend(frameon=False, loc='lower right')
    z = ax[0, 2]
    for q in ('RB', 'RW'):
        for s, ls in (('all', '-'), ('behind', '--')):
            z.plot(n, [x['lack'][s]['d_mean'] for x in L[q]], color=C3[q], lw=2, ls=ls, label=f'{q}, {s}')
    z.set_title('Training: missing for the whole body, d (0 .. 1)'), z.set_xlabel('motions learned from [thousand]'), z.set_ylim(0, 1), z.legend(frameon=False)
    g_ = ('draw after 10', 'draw', *ways)
    for z, k, m, title in ((ax[1, 0], 'whole', 'all', 'Whole body FOUND BY THE SEARCH, 128 starts [%]'), (ax[1, 1], 'good', 'all', 'Grasp + no stop + whole body, 128 starts [%]'), (ax[1, 2], 'whole', 'behind', 'Whole body found, 29 starts behind [%]')):
        for i, q in enumerate(names):
            v = [V.ci(O[q][w][k][masks[m]]) for w in g_]
            x = [j + (i - 1) * .27 for j in range(len(g_))]
            z.bar(x, [a[0] for a in v], .25, color=C3[q], label=q), z.errorbar(x, [a[0] for a in v], [a[1] for a in v], fmt='none', ecolor='#374151', elinewidth=1)
            for a, b in zip(x, v):
                z.text(a, .015, f'{100 * b[0]:.0f}', ha='center', fontsize=8, color='white')
        z.set_xticks(range(len(g_)), ('1 drawn,\n41 k', '1 drawn,\n102 k', 'represent-\native', '8 drawn\n+ E1', '3/3/2\n+ E1'), fontsize=9), z.set_title(title), z.set_ylim(0, 1.08), z.legend(frameon=False, ncol=3, fontsize=8, loc='upper left')
    for z in ax.flat:
        z.spines[['top', 'right']].set_visible(False), z.grid(alpha=.25, axis='y'), z.set_axisbelow(True)
    fig.tight_layout(), fig.savefig(HERE / 'figures/actor_rewards.png', dpi=130)


if __name__ == '__main__':
    dict(back=back, truth=truth, why=why, trained=trained, learn=learn)[sys.argv[1]]()
