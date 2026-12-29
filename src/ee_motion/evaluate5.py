"""Whole-body search and comparison of the candidates (candidates.py). Kinematic and geometric; not found is not 'impossible'.

Conditions of the gripper: S1b, S3a, N1 (planned level): the old cone of 5 deg, pitch and roll. N2: planned pitch +-5 deg, roll +-5 deg. Same beginnings, iterations and check for all."""
import json
import math
import time

import torch

import whole as B
from pose import HERE
from whole import D, DEV, P_

ORDER = ('S1b', 'S3a', 'N1', 'N2')
PART = 128


def load(name):
    c = torch.load(HERE / f'cache/cand_{name}.pt', weights_only=False)
    m = c['motion']
    if 'phys' in c:                                                         # N1, N2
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
        level = name != 'N2'
        P = P_.Path(B.tables.Reach()) if level else B.Path5(B.Reach5(-30 * D, 30 * D))
        t0, out = time.time(), []
        for a in range(0, len(pref), PART):
            i = slice(a, a + PART)
            torch.manual_seed(0)
            M = B.Given(name, pref[i], c['ticks'][i], held[i], beam[i], {k: v[i] for k, v in c['scene'].items()}, tol=(5 * D, 5 * D))
            if level:
                M.goal, M.fine = M.goal[..., :4], M.fine[..., :4]
            A = P_.solve(P, M, 'C2')
            out.append(dict(measures=B.measures(P.r, M, A), kinds=A['kinds'].cpu(), x=A['x'].cpu(), live=M.live.cpu()))
            torch.cuda.empty_cache()
        m = {k: torch.cat([o['measures'][k] for o in out]) for k in out[0]['measures']}
        torch.save(dict(measures=m, kinds=torch.cat([o['kinds'] for o in out]), parts=[(o['x'], o['live']) for o in out], held=held, beam=beam, seconds=time.time() - t0), f)
        print('WHOLE', name, 'found', round(float(m['ok'].mean()), 4), 'of', len(m['ok']), round(time.time() - t0), 's', flush=True)


def figures(name):
    """Per candidate [K, n]."""
    c, pref, held, beam = load(name)
    W = torch.load(HERE / f'cache/whole_{name}.pt', weights_only=False)
    n, N, mo = c['starts'], len(pref), c['motion']
    a, T = torch.arange(N), pref.shape[1]
    if 'phys' in c:
        v, sp = c['motion']['vref'][..., :2], c['phys']['speed']
        ee, vh = c['phys']['success'].float(), c['phys']['v_hold']
        J = mo['jref']
        jp = J[..., 4]
    else:
        v = mo['v'][..., :2]
        sp = v.norm(dim=-1)
        k = c['stats']
        ee, vh = (k['true_success'] > 0).float(), k['v_at_hold']
        J, jp = mo['jref'], 0 * mo['jref'][..., 0]
    t = torch.arange(T)[None]
    sp = torch.nn.functional.pad(sp, (0, T - sp.shape[1])) if sp.shape[1] < T else sp[:, :T]
    live = t < c['ticks'][:, None]
    win = live & (t >= (beam - 50)[:, None]) & (t <= (held + 60)[:, None])      # 0.5 s before the beam .. 0.5 s after the hold is confirmed (0.1 s after the fingers stand)
    low = torch.where(win, sp, 9.).amin(1)
    pos = pref[..., :2]
    at = lambda q: pos[a, q.clamp(0, T - 1)]
    d0, d1 = at(beam) - at(beam - 30), at(torch.minimum(held + 40, c['ticks'] - 1)) - at(held + 10)
    turn = torch.rad2deg(torch.acos(torch.nn.functional.cosine_similarity(d0, d1, dim=-1).clamp(-1, 1)))
    m, by = W['measures'], lambda x: x.float().view(-1, n)
    whole, roll = m['ok'], m['base_slowest_in_grasp']
    dt = .01
    o = dict(ee=ee, whole=whole, contact_leave=m['contact_leave'], contact_grasp=m['contact_grasp'], contact_approach=m['contact_approach'], v_hold=torch.where(vh > 0, vh, torch.nan), slowest=low, turn=turn, jerk=(J[..., :3].square().sum(-1) * live).sum(1) * dt, jerk_yaw=(J[..., 3].square() * live).sum(1) * dt, jerk_pitch=(jp.square() * live).sum(1) * dt, time=c['ticks'] * dt, base_slowest=roll, body_pitch=m['body_pitch_deg'], body_roll=m['body_roll_deg'], clearance=m['clearance'])
    for q in (.05, .1, .2, .3):
        flow = (ee > 0) & (low >= q) & (turn <= 90)
        o[f'ee_flows_{q}'] = flow
        o[f'whole_flows_{q}'] = flow & (whole > 0)
        o[f'whole_base_{q}'] = flow & (whole > 0) & (roll >= q)
    o['whole_fast'] = (ee > 0) & (whole > 0) & (vh >= .3) & (low >= .2) & (turn <= 90)
    return {k: by(v) for k, v in o.items()}, c, W


def report(_):
    out = dict(note='diagnosis; candidates of untrained random motions (N1, N2) and of trained policies (S1b, S3a). whole body: kinematic and geometric search. first: the candidate ranked first by the quick cost (N) or the first draw (S); any: at least one of 8', methods={})
    X = {}
    for q in ORDER:
        if not (HERE / f'cache/whole_{q}.pt').exists():
            continue
        E, c, W = figures(q)
        X[q] = E
        f = lambda x: round(float(torch.nanmean(x)), 4)
        flag = ('ee', 'whole', *(f'{p}_{s}' for p in ('ee_flows', 'whole_flows', 'whole_base') for s in (.05, .1, .2, .3)), 'whole_fast')
        r = dict(starts=c['starts'], candidates=len(E['ee']), each={k: f(v) for k, v in E.items()}, first={k: f(E[k][0]) for k in flag}, any={k: f(E[k].amax(0)) for k in flag}, seconds_whole_body=round(W['seconds']))
        for k in ('quick', 'summary'):
            if k in c:
                r[k] = c[k] if k == 'summary' else {a: round(float(v.float().mean()), 3) for a, v in c[k].items()}
        out['methods'][q] = r
    se = lambda d: [round(float(d.mean()), 4), round(float(1.96 * d.std() / len(d) ** .5), 4)]
    out['differences_any'] = {f'{a} - {b}': {k: se(X[a][k].amax(0) - X[b][k].amax(0)) for k in ('ee', 'whole', 'whole_flows_0.1', 'whole_flows_0.2', 'whole_flows_0.3', 'whole_base_0.05', 'whole_base_0.1', 'whole_fast')} for a, b in (('N1', 'S3a'), ('N1', 'S1b'), ('N2', 'N1'), ('N2', 'S1b')) if a in X and b in X}
    out['differences_each'] = {f'{a} - {b}': {k: se(X[a][k].mean(0) - X[b][k].mean(0)) for k in ('ee', 'whole', 'whole_flows_0.2', 'whole_base_0.1', 'whole_fast')} for a, b in (('N1', 'S3a'), ('N1', 'S1b'), ('N2', 'N1'), ('N2', 'S1b')) if a in X and b in X}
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
    K = {'whole': 'whole\nbody', 'whole_flows_0.1': 'whole + EE\n>= 0.1', 'whole_flows_0.2': 'whole + EE\n>= 0.2', 'whole_flows_0.3': 'whole + EE\n>= 0.3', 'whole_base_0.1': 'whole + EE\n+ base >= 0.1', 'whole_fast': 'whole + fast\ngrasp'}
    col = dict(S1b='#6b7280', S3a='#eb6834', N1='#1baf7a', N2='#2a78d6')
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.6))
    for z, w, t in ((ax[0], 'each', 'mean of all 8 candidates'), (ax[1], 'any', 'at least one of 8 (what can be expressed)')):
        for i, q in enumerate(X):
            b = z.bar([j + .21 * (i - 1.5) for j in range(len(K))], [100 * out['methods'][q][w][k] for k in K], .19, color=col[q], label=q)
            z.bar_label(b, fmt='%.0f', fontsize=8)
        z.set_xticks(range(len(K)), K.values(), fontsize=8)
        z.set(title=t, ylabel='share [%]', ylim=(0, 105)), z.spines[['top', 'right']].set_visible(False)
    ax[0].legend(frameon=False, ncols=4)
    fig.tight_layout(), fig.savefig(HERE / 'figures/candidates.png', dpi=130)
