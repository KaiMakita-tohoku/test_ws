"""Whole-body search and comparison of the candidates (candidates.py). Kinematic and geometric; not found is not 'impossible'.

Conditions of the gripper: S1b, S3a, N1 (planned level): the old cone of 5 deg, pitch and roll. N2: planned pitch +-5 deg, roll +-5 deg. Same beginnings, iterations and check for all."""
import json
import math
import time

import torch

import whole as B
from pose import HERE
from whole import D, DEV, P_

ORDER = ('S1b', 'S3a', 'N1', 'N2', 'S1b64', 'S3a64', 'N1r')
SINGLE = tuple(f'{a}_{m}' for a in ('N1', 'N2') for m in (8, 64, 256)) + ('N0',)
PART = 128
PAIRS = (('N1', 'S3a'), ('N1', 'S1b'), ('N2', 'N1'), ('N2', 'S1b'), ('N1', 'S1b64'), ('N1', 'S3a64'), ('N1', 'N1r'), ('N1r', 'S1b'), ('S1b64', 'S1b'))


def load(name):
    c = torch.load(HERE / f'cache/cand_{name}.pt', weights_only=False)
    m = c['motion']
    if 'stats' not in c and 'phys' not in c:                                # later sets: beam and hold from the common judgement
        j = torch.load(HERE / f'cache/phys_{name}.pt', weights_only=False)['judged']
        beam = torch.where(j['beam'] >= 0, j['beam'], (c['t_grasp'] * 100).round().long())
        held = torch.where(j['shut'] >= 0, j['shut'], beam + 34)
        pref = m['pref']
    elif 'phys' in c:                                                       # N1, N2: windows of the search as it was run
        st = c['phys']['state']
        ir = c['phys']['t_ir']
        beam = torch.where(ir > 0, (ir * 100).round().long() - 1, (c['t_grasp'] * 100).round().long())
        held = torch.where((st == 2).any(1), (st == 2).float().argmax(1), beam + 34)      # no hold: 0.34 s after the beam (usual closing time)
        pref = m['pref']
    else:
        n = c['ticks']
        held = torch.where((m['state'] == 2).any(1), (m['state'] == 2).float().argmax(1), n - 1)
        beam = torch.where(m['ir'].any(1), m['ir'].float().argmax(1), n - 1)
        pref = torch.nn.functional.pad(m['pref'], (0, 1))
    return c, pref, torch.minimum(held, c['ticks'] - 1), torch.minimum(beam, c['ticks'] - 1)


def solve(names):
    for name in names or ORDER:
        f = HERE / f'cache/whole_{name}.pt'
        if f.exists():
            continue
        c, pref, held, beam = load(name)
        level, most = not name.startswith('N2'), 256 if name in ('N0', 'N1r') else len(pref)      # N0, N1r (controls): two per start
        P = P_.Path(B.tables.Reach()) if level else B.Path5(B.Reach5(-30 * D, 30 * D))
        t0, out = time.time(), []
        for a in range(0, most, PART):
            i = slice(a, a + PART)
            torch.manual_seed(0)
            M = B.Given(name, pref[i], c['ticks'][i], held[i], beam[i], {k: v[i] for k, v in c['scene'].items()}, tol=(5 * D, 5 * D))
            if level:
                M.goal, M.fine = M.goal[..., :4], M.fine[..., :4]
            A = P_.solve(P, M, 'C2')
            out.append(dict(measures=B.measures(P.r, M, A), kinds=A['kinds'].cpu(), x=A['x'].cpu(), live=M.live.cpu()))
            torch.save(dict(parts=out, done=a + len(M.live), of=len(pref), held=held, beam=beam, seconds=time.time() - t0), HERE / f'cache/part_{name}.pt')      # readable at any time: python candidates.py part
            torch.cuda.empty_cache()
        m = {k: torch.cat([o['measures'][k] for o in out]) for k in out[0]['measures']}
        torch.save(dict(measures=m, kinds=torch.cat([o['kinds'] for o in out]), parts=[(o['x'], o['live']) for o in out], held=held, beam=beam, seconds=time.time() - t0), f)
        print('WHOLE', name, 'found', round(float(m['ok'].mean()), 4), 'of', len(m['ok']), round(time.time() - t0), 's', flush=True)


def figures(name, W=None):
    """Per candidate [K, n]. Every motion counts in every share: one without a grasp or without a whole-body motion is a 0, nothing is selected by speed."""
    c, pref, held, beam = load(name)
    W = W or torch.load(HERE / f'cache/whole_{name}.pt', weights_only=False)
    if (f := HERE / f'cache/check_{name}.pt').exists():                     # sections by the beam and hold of the common judgement
        k_ = torch.load(f, weights_only=False)
        W = dict(W, measures={k: torch.cat([x['measures'][k] for x in k_]) for k in k_[0]['measures']})
    n, N, mo = c['starts'], len(W['measures']['ok']), c['motion']
    pref, held, beam = pref[:N], held[:N], beam[:N]
    if N < len(c['ticks']):                                                 # an unfinished search
        cut = lambda x: {k: cut(v) if isinstance(v, dict) else v[:N] if torch.is_tensor(v) and v.dim() and len(v) == len(c['ticks']) else v for k, v in x.items()}
        c = cut({k: v for k, v in c.items() if k not in ('ticks', 'quick32')}) | dict(ticks=c['ticks'][:N])
        mo = c['motion']
    Jd = torch.load(HERE / f'cache/phys_{name}.pt', weights_only=False)
    j = {k: v[:N] for k, v in Jd['judged'].items()}
    ee, vh, low, turn, dt = j['success'].float(), j['v_hold'], j['slowest'], j['turn'], .01
    m, by = W['measures'], lambda x: x.float().view(-1, n)
    whole, roll = m['ok'] * Jd['same'][:N], m['base_slowest_in_grasp']      # a reference that is not the one searched has no whole-body result
    o = dict(ee=ee, whole=whole, contact_leave=m['contact_leave'], contact_grasp=m['contact_grasp'], contact_approach=m['contact_approach'], v_hold=torch.where(vh > 0, vh, torch.nan), slowest=low, turn=turn, jerk=j['jerk'], jerk_yaw=j['jerk_yaw'], jerk_pitch=j['jerk_pitch'], grasp_jerk=j['grasp_jerk'], grasp_jerk_yaw=j['grasp_jerk_yaw'], grasp_jerk_pitch=j['grasp_jerk_pitch'], held_after=j['held_after'], time=c['ticks'] * dt, base_slowest=roll, body_pitch=m['body_pitch_deg'], body_roll=m['body_roll_deg'], clearance=m['clearance'])
    o['ee_strict'] = j['held_after'].float()                                # success and held without a break until 1 s behind the end
    o['whole_flows_strict_0.2'] = (j['held_after'] > 0) & (whole > 0) & (low >= .2) & (turn <= 90)
    for q in (.05, .1, .2, .3):
        flow = (ee > 0) & (low >= q) & (turn <= 90)
        o[f'ee_flows_{q}'] = flow
        o[f'whole_flows_{q}'] = flow & (whole > 0)
        o[f'whole_base_{q}'] = flow & (whole > 0) & (roll >= q)
    for q in (.2, .3, .4, .5):                                              # speed at the hold AND whole body AND grasp AND never slower than 0.2 m/s around it, of ALL motions
        o[f'whole_fast_{q}'] = (ee > 0) & (whole > 0) & (vh >= q) & (low >= .2) & (turn <= 90)
    for q in ('base', 'lidar', 'slides', 'shoulder', 'upper_arm', 'elbow', 'wrist', 'forearm', 'gripper', 'camera'):
        o[f'contact_{q}'] = m[f'contact_{q}']
    return {k: by(v) for k, v in o.items()}, c, W


def part(_):
    """What is finished so far (one candidate per start after the other, so that the parts are comparable between the methods)."""
    X = {}
    for q in ORDER:
        f, g = HERE / f'cache/whole_{q}.pt', HERE / f'cache/part_{q}.pt'
        if not (f.exists() or g.exists()) or not (HERE / f'cache/phys_{q}.pt').exists():
            continue
        if f.exists():
            W = torch.load(f, weights_only=False)
        else:
            d = torch.load(g, weights_only=False)
            W = dict(measures={k: torch.cat([o['measures'][k] for o in d['parts']]) for k in d['parts'][0]['measures']}, seconds=d['seconds'])
        X[q] = figures(q, W)[0]
    m = min(len(e['ee']) for e in X.values())
    print('candidates per start compared', m, {q: len(e['ee']) for q, e in X.items()})
    for k in ('ee', 'whole', 'whole_flows_0.1', 'whole_flows_0.2', 'whole_flows_0.3', 'whole_base_0.1', 'whole_fast_0.3', 'whole_fast_0.5'):
        print(f'{k:20s}', 'each', *[f'{q} {float(e[k][:m].mean()):.3f}' for q, e in X.items()], '| any', *[f'{q} {float(e[k][:m].amax(0).mean()):.3f}' for q, e in X.items()])


def report(_):
    out = dict(note='diagnosis; candidates of untrained random motions (N1, N2) and of trained policies (S1b, S3a). whole body: kinematic and geometric search. first: the candidate ranked first by the quick cost (N) or the first draw (S); any: at least one of 8', methods={})
    X = {}
    for q in ORDER:
        if not ((HERE / f'cache/whole_{q}.pt').exists() and (HERE / f'cache/phys_{q}.pt').exists()):
            continue
        E, c, W = figures(q)
        X[q] = E
        f = lambda x: round(float(torch.nanmean(x)), 4)
        flag = ('ee', 'ee_strict', 'whole', 'whole_flows_strict_0.2', *(f'{p}_{s}' for p in ('ee_flows', 'whole_flows', 'whole_base') for s in (.05, .1, .2, .3)), *(f'whole_fast_{s}' for s in (.2, .3, .4, .5)))
        r = dict(starts=c['starts'], candidates=len(E['ee']), each={k: f(v) for k, v in E.items()}, first={k: f(E[k][0]) for k in flag}, any={k: f(E[k].amax(0)) for k in flag}, seconds_whole_body=round(W['seconds']))
        for k in ('quick', 'summary'):
            if k in c:
                r[k] = c[k] if k == 'summary' else {a: round(float(v.float().mean()), 3) for a, v in c[k].items()}
        out['methods'][q] = r
    se = lambda d: [round(float(d.mean()), 4), round(float(1.96 * d.std() / len(d) ** .5), 4)]
    out['differences_any'] = {f'{a} - {b}': {k: se(X[a][k].amax(0) - X[b][k].amax(0)) for k in ('ee', 'whole', 'whole_flows_0.1', 'whole_flows_0.2', 'whole_flows_0.3', 'whole_base_0.05', 'whole_base_0.1', 'whole_fast_0.3', 'whole_fast_0.5')} for a, b in PAIRS if a in X and b in X}
    out['differences_each'] = {f'{a} - {b}': {k: se(X[a][k].mean(0) - X[b][k].mean(0)) for k in ('ee', 'whole', 'whole_flows_0.2', 'whole_base_0.1', 'whole_fast_0.3', 'whole_fast_0.5')} for a, b in PAIRS if a in X and b in X}
    json.dump(out, open(HERE / 'results/candidates.json', 'w'), indent=1)
    ks = list(out['methods'][next(iter(out['methods']))]['each'])
    print(' ' * 22, *[f'{q:>7s}' for q in X])
    for k in ks:
        print(f'{k:22s}', *[f"{out['methods'][q]['each'][k]:7.3f}" for q in X])
    for w in ('first', 'any'):
        print(w)
        for k in out['methods'][next(iter(X))][w]:
            print(f'  {k:20s}', *[f"{out['methods'][q][w][k]:7.3f}" for q in X])
    print(json.dumps(out['differences_any'], indent=0))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    K = {'whole': 'whole\nbody', 'whole_flows_0.1': 'whole + EE\n>= 0.1', 'whole_flows_0.2': 'whole + EE\n>= 0.2', 'whole_flows_0.3': 'whole + EE\n>= 0.3', 'whole_base_0.1': 'whole + EE\n+ base >= 0.1', 'whole_fast_0.3': 'whole + hold\n>= 0.3 m/s'}
    col = dict(S1b='#6b7280', S3a='#eb6834', N1='#1baf7a', N2='#2a78d6')
    X = {q: X[q] for q in col if q in X}
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.6))
    for z, w, t in ((ax[0], 'each', 'mean of all 8 candidates'), (ax[1], 'any', 'at least one of 8 (what can be expressed)')):
        for i, q in enumerate(X):
            b = z.bar([j + .21 * (i - 1.5) for j in range(len(K))], [100 * out['methods'][q][w][k] for k in K], .19, color=col[q], label=q)
            z.bar_label(b, fmt='%.0f', fontsize=8)
        z.set_xticks(range(len(K)), K.values(), fontsize=8)
        z.set(title=t, ylabel='share [%]', ylim=(0, 105)), z.spines[['top', 'right']].set_visible(False)
    ax[0].legend(frameon=False, ncols=4)
    fig.tight_layout(), fig.savefig(HERE / 'figures/candidates.png', dpi=130)
