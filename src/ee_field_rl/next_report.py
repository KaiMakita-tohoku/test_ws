"""Pictures and films of V1, V3 and V4 on the same 128 starts at E0 .. E3, from stored plans and records. Nothing is trained or tried again.

  python -m ee_field_rl.next_report figures n1 25     -> results/figures/n1_*.png, cache/n1_films.json (motions chosen by the rules in `choose`, for the films and the picture of their speed)
  python -m ee_field_rl.next_report ways n1 25        -> results/n1_way.json: what the speed after the grasp is paid with (longer way, direction of the grasp), where the slow moments are, which starts fail
  python -m ee_field_rl.next_report films n1 25       -> results/videos/3d_n1_*.mp4; needs the GPU for itself"""
import json
import sys

import torch

from . import config as F
from . import leave as LV
from . import passage as A
from . import place as L
from . import score as SE

PLACES = dict(E0='E0 as drawn', E1='E1 touches the edge', E2='E2 5 mm inside', E3='E3 5 to 20 mm inside')
COL = dict(V0='#eb6834', V1='#2a78d6', V3='#1baf7a', V4='#4a3aa7')
MARK = dict(V0='s', V1='o', V3='^', V4='D')
INK, OBJECT = '#374151', '#e34948'


def sets(run, u):
    return {'V0': ('f1', 25), 'V1': ('f1', 25), 'V3': (run, u), 'V4': (run, u)}


def one(run, v, u, e):
    """Everything of one variant at one place; speeds [128, T] at the ticks of the record."""
    s, c, p = A.load(run, u, v, e)
    o, n, f = SE.rows(run, v, u, e)
    r = A.measured(s, c, p)
    real = p['series']['v'].float()[..., :2].norm(dim=-1).cpu()
    plan = c['motion']['vref'][..., :2].norm(dim=-1)
    T = min(real.shape[1], plan.shape[1])
    return dict(s=s, c=c, p=p, o=o, n=n, f=f, r=r, real=real[:, :T], plan=plan[:, :T], ticks=c['ticks'].long())


def choose(X, side):
    """-> name: (variant, place, start, why this one). Rules, not taste; `usual` is the one nearest to the middle of the motions that reach the exit."""
    out = {}

    def best(name, v, e, m, by, text):
        m = m & X[v, e]['f'] & (X[v, e]['p']['judged']['beam'] >= 0)
        if m.any():
            y = torch.where(m & torch.isfinite(by), by.float(), torch.tensor(-1e9))
            out[name] = (v, e, int(y.argmax()), text)
    for v in ('V3', 'V4'):
        x = X[v, 'E0']
        z = torch.stack((x['n']['v_beam'] / .3, x['n']['slowest'] / .2, x['n']['seconds'] / 3), 1)
        ok = x['o']['held_to_the_exit']
        if ok.any():
            best(f'{v}_usual', v, 'E0', ok, -(z - z[ok].median(0).values).square().sum(1), 'nearest to the middle of the motions held to the exit')
    a, b = X['V1', 'E0'], X['V4', 'E0']
    both = a['o']['held_to_the_exit'] & b['o']['held_to_the_exit']
    gain = b['n']['slowest'] - a['n']['slowest']
    if both.any():
        best('V4_pair', 'V4', 'E0', both, -(gain - gain[both].median()).abs(), 'the pair V1, V4 with the middle difference of the slowest speed')
        i = out['V4_pair'][2]
        out['V1_pair'] = ('V1', 'E0', i, 'the same start as V4_pair')
    for v, e, name, m, by, text in (
            ('V4', 'E1', 'fast_at_the_edge', X['V4', 'E1']['o']['held_to_the_exit'], X['V4', 'E1']['n']['slowest'], 'highest slowest speed at E1'),
            ('V4', 'E1', 'around_from_behind', X['V4', 'E1']['o']['held_to_the_exit'] & ~X['V4', 'E1']['o']['short_cut'] & (side == 2), X['V4', 'E1']['n']['slowest'], 'start from behind, goes around, highest slowest speed'),
            ('V4', 'E0', 'across_failure', X['V4', 'E0']['o']['short_cut'] & ~X['V4', 'E0']['o']['grasp'], X['V4', 'E0']['n']['saved_m'], 'no strict grasp and the largest way saved across the board'),
            ('V4', 'E0', 'brakes', X['V4', 'E0']['o']['held_to_the_exit'], -X['V4', 'E0']['n']['slowest'], 'lowest slowest speed of the motions held to the exit'),
            ('V4', 'E1', 'failure_at_the_edge', ~X['V4', 'E1']['o']['grasp'], X['V4', 'E1']['r']['sunk_mm'], 'no strict grasp at E1, object sunk most')):
        best(f'{v}_{name}', v, e, m, by, text)
    return out


def figures(run, u):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    S, side = sets(run, int(u)), A.sides()
    X = {(v, e): one(r, v, n, e) for v, (r, n) in S.items() for e in PLACES}
    out = F.RESULTS / 'figures'
    bare = lambda a: (a.grid(alpha=.25), a.spines[['top', 'right']].set_visible(False))

    # shares per place
    what = {'grasp': 'strict grasp', 'held_to_the_exit': 'held to the exit', **{f'to_the_exit_{q}': f'never below {q} m/s' for q in SE.LEVELS}, 'short_cut': 'shortens the way\nacross the board', 'around_and_to_the_exit_0.5': 'around the board and\nnever below 0.5 m/s'}
    fig, ax = plt.subplots(2, 4, figsize=(17, 7.6), layout='constrained', sharey=True)
    for a, (k, t) in zip(ax.flat, what.items()):
        for j, v in enumerate(S):
            q = [SE.ci(X[v, e]['o'][k]) for e in PLACES]
            q = [x if isinstance(x, (list, tuple)) else list(x.values()) for x in q]
            a.errorbar(np.arange(4) + .16 * (j - 1.5), [x[0] for x in q], [x[1] for x in q], fmt=MARK[v], color=COL[v], ms=8, lw=1.6, label=v)
        a.set_title(t, fontsize=11), a.set_xticks(range(4), list(PLACES)), a.set_ylim(-3, 103), bare(a)
    ax[0, 0].legend(frameon=False, ncols=2), ax[0, 0].set_ylabel('of 128 starts [%]'), ax[1, 0].set_ylabel('of 128 starts [%]')
    fig.savefig(out / f'{run}_shares.png', dpi=100), plt.close(fig)

    # speed over the time
    tt = torch.arange(-200, 401)
    fig, ax = plt.subplots(3, 4, figsize=(18, 10), layout='constrained', sharex=True, sharey=True)
    for i, v in enumerate(('V1', 'V3', 'V4')):
        for a, e in zip(ax[i], PLACES):
            x = X[v, e]
            g = x['o']['held_to_the_exit'].nonzero()[:, 0]
            bare(a), a.axvline(0, color=INK, lw=1, ls=':'), a.axhline(.5, color='#9ca3af', lw=1, ls='--')
            a.set_title(f'{v}   {PLACES[e]}   ({len(g)} held to the exit)', fontsize=10)
            if not len(g):
                continue
            k = x['p']['judged']['beam'][g].long()[:, None] + tt[None]
            on = (k >= 0) & (k <= x['r']['exit'][g].long()[:, None])
            for y, ls, c in ((x['real'], '-', COL[v]), (x['plan'], ':', INK)):
                w = torch.where(on, y[g].gather(1, k.clamp(0, y.shape[1] - 1)), torch.nan).numpy()
                keep = np.isfinite(w).mean(0) > .5                           # while more than half are still on the way
                q = np.full((3, len(tt)), np.nan)
                q[:, keep] = np.nanpercentile(w[:, keep], (10, 50, 90), axis=0)
                if ls == '-':
                    a.fill_between(tt * .01, q[0], q[2], color=c, alpha=.18, lw=0)
                a.plot(tt * .01, q[1], color=c, lw=2.2 if ls == '-' else 1.3, ls=ls, label='measured, median (10 to 90 %)' if ls == '-' else 'planned, median')
        ax[i, 0].set_ylabel('level speed of the gripper [m/s]'), ax[i, 0].legend(frameon=False, fontsize=8)
    [a.set_xlabel('time against the beam [s]') for a in ax[-1]], ax[0, 0].set_ylim(0)
    fig.savefig(out / f'{run}_speed.png', dpi=95), plt.close(fig)

    # starts from behind, seen from above
    b = (side == 2).nonzero()[:, 0].tolist()[:24]
    for e in ('E0', 'E1'):
        fig, ax = plt.subplots(3, 8, figsize=(21, 9), layout='constrained')
        [a.axis('off') for a in ax.flat]
        s = {k: v.cpu() for k, v in X['V1', e]['s'].items() if torch.is_tensor(v)}
        for a, i in zip(ax.flat, b):
            c, k = float(torch.cos(s['tyaw'][i])), float(torch.sin(s['tyaw'][i]))
            q = np.array([[x * float(s['half'][i, 0]), y * float(s['half'][i, 1])] for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]) @ np.array([[c, k], [-k, c]]) + s['centre'][i].numpy()
            a.fill(*q.T, color='#e5e7eb'), a.plot(*s['obj'][i, :2], 'o', color=OBJECT, ms=5), a.plot(*s['p0'][i, :2], 's', color=INK, ms=4), a.plot(*s['region'][i], 'x', color=INK, ms=6)
            t = []
            for v in ('V1', 'V3', 'V4'):
                x = X[v, e]
                if not x['f'][i]:
                    t.append(f'{v} no plan')
                    continue
                w = x['c']['motion']['pref'][i, :int(x['ticks'][i]), :2]
                a.plot(*w.T, color=COL[v], lw=1.8, ls='-' if x['o']['held_to_the_exit'][i] else ':')
                t.append(f"{v} {'across' if x['o']['short_cut'][i] else 'around'}{'' if x['o']['grasp'][i] else ', lost'}")
            a.set_aspect('equal'), a.set_title('\n'.join(t), fontsize=8)
        fig.suptitle(f'{PLACES[e]}: the first {len(b)} starts from behind. Blue V1, green V3, violet V4; dotted: not held to the exit. Square start, red object, cross exit', fontsize=12)
        fig.savefig(out / f'{run}_behind_{e}.png', dpi=90), plt.close(fig)

    # learning
    log = {v: [json.loads(l) for l in open(F.RESULTS / f'{run}_{v}/log.jsonl')] for v in ('V3', 'V4')} if (F.RESULTS / f'{run}_V3').exists() else {}
    if log:
        fig, ax = plt.subplots(1, 4, figsize=(18, 4), layout='constrained')
        for a, (k, t) in zip(ax, dict(strict_grasp='strict grasp', slowest='slowest speed of the grasp (training measure) [m/s]', v_hold='speed at the hold [m/s]', crossing='crosses the board (old measure)').items()):
            for v in log:
                a.plot([l['update'] + 1 for l in log[v]], [l['all'][k] for l in log[v]], color=COL[v], marker=MARK[v], ms=4, lw=2, label=v)
            a.set_title(t, fontsize=10), a.set_xlabel('update'), bare(a)
        ax[0].legend(frameon=False), fig.savefig(out / f'{run}_learning.png', dpi=95), plt.close(fig)

    # the motions of the films: plan against measured
    C = choose(X, side)
    json.dump(C, open(F.CACHE / f'{run}_films.json', 'w'), indent=1)
    fig, ax = plt.subplots(3, 3, figsize=(17, 10), layout='constrained', sharey=True)
    [a.axis('off') for a in ax.flat]
    for a, (n, (v, e, i, _)) in zip(ax.flat, C.items()):
        x = X[v, e]
        a.axis('on'), bare(a)
        m, j = int(x['ticks'][i]), x['p']['judged']
        t0 = int(j['beam'][i])
        t = (np.arange(m) - t0) * .01
        a.plot(t, x['real'][i, :m], color=COL[v], lw=2.6, label='measured'), a.plot(t, x['plan'][i, :m], color='black', lw=1.2, ls='--', label='planned')
        a.axvline(0, color=INK, lw=1, ls=':'), a.axhline(.5, color='#9ca3af', lw=1, ls='--')
        for y, k in ((x['r']['exit'][i], 'exit'), (j['hold'][i], 'hold')):
            if int(y) >= 0:
                a.axvline((int(y) - t0) * .01, color='#9ca3af', lw=1), a.text((int(y) - t0) * .01, a.get_ylim()[1], f' {k}', fontsize=8, va='top')
        a.set_title(f"{n}  ({e}, start {i}{'' if x['o']['grasp'][i] else ', no strict grasp'})", fontsize=10), a.set_xlabel('time against the beam [s]')
    ax[0, 0].set_ylabel('level speed [m/s]'), ax[0, 0].legend(frameon=False, fontsize=8)
    fig.savefig(out / f'{run}_films_speed.png', dpi=95), plt.close(fig)
    print(json.dumps(C, indent=1))


def ways(run, u):
    """Looked at after the results were known: an explanation, not a test."""
    X, out, side = {}, dict(note=ways.__doc__, sets={}, pairs={}), A.sides()
    n_ = torch.nn.functional.normalize
    for v, (r, n) in sets(run, int(u)).items():
        for e in PLACES:
            x = X[v, e] = one(r, v, n, e)
            s, R, g, low = x['s'], x['r'], x['o']['held_to_the_exit'], x['n']['slowest']
            to = (s['region'] - s['obj'][:, :2]).cpu()
            k = ((x['c']['t_grasp'] * 100).long() - 1).clamp_min(0)
            a = torch.rad2deg(torch.acos((n_(to, dim=1) * n_(x['c']['motion']['vref'][torch.arange(128), k, :2], dim=1)).sum(1).clamp(-1, 1)))
            ratio = R['way_to_exit'] / to.norm(dim=1)
            sec = torch.stack([torch.nan_to_num(x['n'][f'slowest_{q}'], nan=99.) for q in ('grasp', 'board', 'way')], 1).argmin(1)
            lost = (x['f'] & ~x['o']['grasp']).nonzero()[:, 0].tolist()
            out['sets'][f'{v}_{e}'] = dict(held_to_the_exit=int(g.sum()), way_hold_to_exit_m=SE.q3(R['way_to_exit'][g], 3), seconds_hold_to_exit=SE.q3(R['seconds_to_exit'][g], 3), way_against_the_straight_line=SE.q3(ratio[g], 3),
                                           by_angle_between_travel_at_the_grasp_and_exit={f'{p} .. {q} deg': dict(held=int(m.sum()), never_below_05=int((m & (low >= .5)).sum()), way_against_the_straight_line=SE.q3(ratio[m], 3)) for p, q in ((0, 60), (60, 120), (120, 181)) for m in [g & (a >= p) & (a < q)]},
                                           slowest_below_05_in={q: int((g & (low < .5) & (sec == i)).sum()) for i, q in enumerate(('grasp', 'board', 'way'))}, no_strict_grasp={i: dict(why=int(R['why'][i]), side=('front', 'side', 'behind')[side[i]]) for i in lost}, no_plan=(~x['f']).nonzero()[:, 0].tolist())
    for b, a in (('V4', 'V3'), ('V4', 'V1'), ('V4', 'V0'), ('V3', 'V1')):
        for e in PLACES:
            B, C = X[b, e], X[a, e]
            m = B['o']['held_to_the_exit'] & C['o']['held_to_the_exit']
            d = {k: (B['r'][k] - C['r'][k])[m] for k in ('way_to_exit', 'seconds_to_exit')}
            fast = B['n']['slowest'][m] >= .5
            out['pairs'][f'{b} - {a} {e}'] = {k: [round(float(y.mean()), 3), round(1.96 * float(y.std()) / len(y) ** .5, 3)] for k, y in d.items()} | {f'{b}_never_below_05': int(fast.sum()), 'of_them_with_a_way_not_longer': int((fast & (d['way_to_exit'] <= 0)).sum())}
    json.dump(out, open(F.RESULTS / f'{run}_way.json', 'w'), indent=1)
    print(json.dumps(out['pairs'], indent=1))


def films(run, u):
    from ee_grasp_field import sim as S
    from .film3d import draw
    R, items = sets(run, int(u)), []
    for n, (v, e, i, _) in json.load(open(F.CACHE / f'{run}_films.json')).items():
        s, c, p = A.load(*R[v], v, e)
        items.append((f'{run}_{n}_{e}', p['series'], p['judged'], {k: q.cpu() if torch.is_tensor(q) else q for k, q in s.items()}, c['ticks'], c['alpha'], None, i))
    draw(items, F.RESULTS / f'videos/{run}.json')
    S.leave()


if __name__ == '__main__':
    dict(figures=figures, ways=ways, films=films)[sys.argv[1]](*sys.argv[2:])
