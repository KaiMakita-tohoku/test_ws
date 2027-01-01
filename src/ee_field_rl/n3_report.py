"""Results of n3 (V8 against V4 and V7) from the stored plans and records, no simulator (except films). Decision, classes of events and choice of the films were written before V8 was evaluated. Rules: knowledge/tasks/ee_field_n3.md, 4 and 9.

  python -m ee_field_rl.n3_report table      -> results/n3_result.json
  python -m ee_field_rl.n3_report events     -> results/n3_events.json: what happens to the object
  python -m ee_field_rl.n3_report figures    -> results/figures/n3_*.png, cache/n3_films.json
  python -m ee_field_rl.n3_report films      -> results/videos/3d_n3_*.mp4; needs the GPU for itself
  python -m ee_field_rl.n3_report together   -> results/videos/n3_<case>.mp4: V4, V7, V8 side by side with the view from above"""
import json
import sys

import torch

from ee_geometry_rl import config as K
from ee_geometry_rl import geometry as GE

from . import config as F
from . import n3
from . import outline as O
from . import passage as A
from . import score as SE
from . import shortcut as SC
from .n2 import est
from .n2_report import SHARES, classes
from .passage import DEV, q3

PLACES = n3.PLACES
SETS = dict(V4=('n1', 'V4', 25), V7=('n2', 'V7', 25), V8=('n3', 'V8', 25))
COL, MARK = dict(V4='#4a3aa7', V7='#1baf7a', V8='#eb6834'), dict(V4='D', V7='o', V8='s')
V7_MAIN = 43.6                                                               # of n2, as written in the rules


def one(v, e):
    """shares, numbers of score.rows and, besides: both versions of the short cut, geometry that is not the cost."""
    r, w, u = SETS[v]
    o, n, f = SE.rows(r, w, u, e)
    s, c, p = A.load(r, u, w, e)
    P = dict(R=[c['motion'][k].to(DEV) for k in ('pref', 'vref', 'aref', 'jref')], ticks=c['ticks'].to(DEV).long(), tg=c['t_grasp'].to(DEV))
    g, m = {k: x.cpu() for k, x in GE.costs(P, s).items()}, {k: x.cpu() for k, x in SC.measure(P, O.rectangle(s), s, whole=True).items()}
    new = (m['saved'] > SC.CUT) & f
    o |= dict(short_cut_whole=new, main_whole=(o['fast_and_detour_up_to_1'] & ~new), fell=o['fell_before_the_hold'] | o['lost_after_the_hold'], alpha_at_the_limit=(c['alpha'].abs() / A.D >= 49) & f)
    n |= dict(over_the_board_m=g['over_before'] + g['over_behind'], over_the_board_before_m=g['over_before'], over_the_board_s=g['over'], deepest_m=g['depth'], beyond_the_object_m=(g['depth'] - g['object_depth']).clamp_min(0), saved_whole_m=m['saved'], before_m=m['before'], behind_m=m['behind'], pitch_deg=p['judged']['pitch_beam'].float() / A.D)
    return o, {k: x.float() for k, x in n.items()}, f


def table():
    R = {v: {e: one(v, e) for e in PLACES} for v in SETS}
    S = lambda v, k: torch.stack([R[v][e][0][k].float() for e in PLACES]).mean(0)
    keys = (*SHARES, 'short_cut_whole', 'main_whole', 'fell', 'alpha_at_the_limit')
    out = dict(note=__doc__.split('\n')[0] + ' % of all 128 starts, mean of the places, 95 % over the starts; one training seed', shares={v: {k: est(S(v, k)) for k in keys} for v in SETS}, by_place={v: {e: {k: SE.ci(R[v][e][0][k]) for k in keys} for e in PLACES} for v in SETS}, differences={}, motions={}, motions_differences={}, groups={}, radius={})
    num = R['V4']['E0'][1]
    for v in SETS:
        out['motions'][v] = {k: q3(torch.cat([R[v][e][1][k][R[v][e][0]['held_to_the_exit']] for e in PLACES]), 3) for k in num}
    for a, b in (('V8', 'V4'), ('V8', 'V7'), ('V7', 'V4')):
        out['differences'][f'{a} - {b}'] = {k: est(S(a, k) - S(b, k)) for k in keys}
        q = {}
        for k in num:
            d = torch.stack([torch.where(R[a][e][0]['held_to_the_exit'] & R[b][e][0]['held_to_the_exit'], R[a][e][1][k] - R[b][e][1][k], torch.nan) for e in PLACES]).nanmean(0)
            d = d[torch.isfinite(d)]
            q[k] = [round(float(d.mean()), 3), round(1.96 * float(d.std()) / len(d) ** .5, 3), round(float(d.median()), 3)]
        out['motions_differences'][f'{a} - {b}'] = q
    for n, m in classes().items():
        out['groups'][n] = dict(starts=int(m.sum()), **{v: {k: est(S(v, k)[m]) for k in ('main', 'grasp', 'to_the_exit_0.5', 'short_cut', 'held_and_detour_up_to_1')} for v in SETS}, **{f'V8 - {v}': {k: est((S('V8', k) - S(v, k))[m]) for k in ('main', 'grasp', 'to_the_exit_0.5', 'short_cut')} for v in ('V4', 'V7')})
    for r in (.15, .3, .5, .75):
        q = {v: torch.stack([SE.rows(*SETS[v], e, r)[0]['main'].float() for e in PLACES]).mean(0) for v in SETS}
        out['radius'][str(r)] = {v: est(x) for v, x in q.items()} | {f'V8 - {v}': est(q['V8'] - q[v]) for v in ('V4', 'V7')}
    a, b = out['differences']['V8 - V4'], out['differences']['V8 - V7']
    worse = {k: b[k][0] > 2 or b[k][0] - b[k][1] > 0 for k in ('sunk_more_than_2_mm', 'moved_before_the_beam', 'fell')}
    rule = {'1 main measure, lower end against V4 at least +10': a['main'][0] - a['main'][1] >= 10, '2 grasp at most 2 below V4': a['grasp'][0] >= -2, '3 short cuts at most 5 above V4': a['short_cut'][0] <= 5, '4 main measure not below 43.6 of V7': out['shares']['V8']['main'][0] >= V7_MAIN, '5 object not clearly worse than V7': not any(worse.values())}
    j = out['motions']
    out['decision'] = dict(rules=rule, main_against_V4=a['main'], grasp_against_V4=a['grasp'], short_cut_against_V4=a['short_cut'], short_cut_whole_against_V4=a['short_cut_whole'], main=out['shares']['V8']['main'], main_against_V7=b['main'], object_against_V7={k: b[k] for k in worse}, object_worse=worse, adopted=all(rule.values()), watched_jerk=dict(V7=j['V7']['jerk'][1], V8=j['V8']['jerk'][1], over_20_percent_more=j['V8']['jerk'][1] > 1.2 * j['V7']['jerk'][1]))
    # what is missing for the main measure
    st = lambda v, k: torch.stack([R[v][e][0][k] for e in PLACES])
    out['missing'] = {}
    for v in SETS:
        kept, quick, near, cut = (st(v, k) for k in ('held_to_the_exit', 'to_the_exit_0.5', 'held_and_detour_up_to_1', 'short_cut'))
        bad, pc = (~quick).int() + (~near).int() + cut.int(), lambda m: round(100 * float(m.float().mean()), 1)
        out['missing'][v] = dict(main=pc(kept & (bad == 0)), not_held=pc(~kept), only_too_slow=pc(kept & ~quick & (bad == 1)), only_detour=pc(kept & ~near & (bad == 1)), only_short_cut=pc(kept & cut & (bad == 1)), two_or_more=pc(kept & (bad > 1)))
    change = lambda k: {f'{x}->{y}': int(((st('V7', k) == x) & (st('V8', k) == y)).sum()) for x in (False, True) for y in (False, True)}
    out['from_V7_to_V8_of_512'] = {k: change(k) for k in ('main', 'grasp', 'short_cut', 'to_the_exit_0.5')}
    json.dump(out, open(F.RESULTS / 'n3_result.json', 'w'), indent=1)
    print('DECISION', json.dumps(out['decision'], indent=1))
    for k in keys:
        print(f'{k:36s}', {v: out['shares'][v][k] for v in SETS}, {d: x[k] for d, x in out['differences'].items() if d != 'V7 - V4'})
    for k in num:
        print(f'{k:36s}', {v: out['motions'][v][k] for v in SETS}, out['motions_differences']['V8 - V7'][k])
    for n, q in out['groups'].items():
        print(n, q['starts'], {v: tuple(q[v][k][0] for k in ('main', 'to_the_exit_0.5', 'short_cut')) for v in SETS}, q['V8 - V7']['main'])
    for v in SETS:
        print(v, {e: tuple(out['by_place'][v][e][k][0] for k in ('main', 'grasp', 'short_cut', 'sunk_more_than_2_mm', 'moved_before_the_beam')) for e in PLACES}, out['missing'][v])
    print(out['radius']), print(out['from_V7_to_V8_of_512'])


# ------------------------------------------------------------------ the object
KINDS = ('taken in', 'pushed first, then held', 'began to fall, then held', 'thrown away or dropped', 'not held, hardly moved')
BINS = dict(alpha=(0, 15, 30, 40, 49, 91), pitch=(-1, 10, 15, 20, 31), v=(0, .75, 1., 1.25, 9), diameter=(0, 35, 40, 45, 99), gap_mm=(-1, 1, 6, 21, 999))


def events_of(v, e):
    r, w, u = SETS[v]
    Z = n3.handled(r, w, u, e)
    s, c, p = A.load(r, u, w, e)
    S, j, f = p['series'], p['judged'], c['some']
    P, X, ax, V = (S[k].to(DEV).float() for k in ('p', 'obj', 'ax', 'v'))
    t, N = torch.arange(P.shape[1], device=DEV)[None], torch.arange(len(P), device=DEV)
    b, h = (torch.where(f, j[k].long().cpu(), -1).to(DEV)[:, None] for k in ('beam', 'hold'))
    both = torch.where(f, torch.where(j['both'] >= 0, j['both'], j['hold']).long().cpu(), -1).to(DEV)[:, None]
    run = t < c['ticks'].to(DEV)[:, None]
    gone = X - s['obj'][:, None]
    moved = (gone.norm(dim=-1) > 2e-4) & run
    first = torch.where(moved.any(1), moved.float().argmax(1), -1)
    i = first.clamp_min(0)
    d, yaw, th = (X - P[..., :3])[N, i], P[N, i, 3], P[N, i, 4]
    a, l = yaw.cos() * d[:, 0] + yaw.sin() * d[:, 1], -yaw.sin() * d[:, 0] + yaw.cos() * d[:, 1]
    ahead = th.cos() * a - th.sin() * d[:, 2]                                # of the TCP; finger tips at +37.5 mm, beam at +12.4 mm
    rad = s['d'] / 2
    where = torch.where(first < 0, -1, torch.where(ahead > .0375, 0, torch.where(ahead - rad < -.0375, 2, 1)))      # 0 in front of the tips, 1 between / beside the fingers, 2 at the root
    vo = torch.nn.functional.pad((X[:, 2:] - X[:, :-2]) / (2 * K.DT), (0, 0, 1, 1))
    until = run & (t <= torch.where(h >= 0, h, b + 30)) & (b >= 0)
    top = lambda y, m: torch.where(m.any(1), torch.where(m, y, -9e9).amax(1), torch.nan).cpu()
    up = -P[..., 4].sin() * ax[..., 0] + P[..., 4].cos() * ax[..., 2]        # axis of the object against the vertical; ax is given in the frame of the gripper
    tilt = torch.acos((up.abs() / ax.norm(dim=-1).clamp_min(1e-6)).clamp(0, 1)) / A.D
    far = top(gone[..., :2].norm(dim=-1), run) > .05
    sunk, push, g = torch.nan_to_num(A.measured(s, c, p)['sunk_mm']), torch.nan_to_num(Z['pushed_mm']), Z['grasp']
    kind = torch.where(g, torch.where(sunk > 2, 2, torch.where(push > 2, 1, 0)), torch.where(far, 3, 4))
    return Z | dict(kind=torch.where(f, kind, -1), where=where.cpu(), sunk=sunk, ahead_mm=1000 * ahead.cpu(), beside_mm=1000 * l.abs().cpu(), gap_mm=1000 * (-GE.board(s['obj'][:, None, :2], s)[0][:, 0] - rad).cpu(), object_speed=top(vo[..., :2].norm(dim=-1), until), object_falls_at=top(-vo[..., 2], run & (t >= b) & (t <= both) & (b >= 0)), tilt_deg=top(tilt, until), tilt_before_deg=top(tilt, run & (t < (first[:, None] - 1).clamp_min(1))), overtakes=top(vo[..., :2].norm(dim=-1) - V[..., :2].norm(dim=-1), until & (t > i[:, None])))


def events():
    out = dict(note=events_of.__doc__, kinds=KINDS, sets={})
    for v in SETS:
        Q = [events_of(v, e) for e in PLACES]
        Z = {k: torch.cat([q[k] for q in Q]) for k in Q[0]} | dict(place=torch.arange(4).repeat_interleave(128))
        m = Z['ran']
        n = lambda x, w=m: round(100 * float(x[w].float().mean()), 2)
        nums = ('pushed_mm', 'taken_along_mm', 'sunk_until_hold_mm', 'slip_after_hold_mm', 'object_speed', 'object_falls_at', 'overtakes', 'tilt_deg', 'tilt_before_deg', 'beam_to_both_s')
        desc = lambda w: dict(motions=int(w.sum()), **{KINDS[i]: int((Z['kind'][w] == i).sum()) for i in range(5)}, grasp=n(Z['grasp'], w), first_touch=dict(in_front_of_the_tips=n(Z['where'] == 0, w), between_or_beside_the_fingers=n(Z['where'] == 1, w), at_the_root=n(Z['where'] == 2, w)), table=n(Z['table'], w), **{k: q3(Z[k][w][torch.isfinite(Z[k][w])], 3) for k in nums})
        o = out['sets'][v] = dict(all=desc(m), alpha_at_the_limit=n(Z['alpha'] >= 49), by_kind={KINDS[i]: desc(m & (Z['kind'] == i)) for i in range(5) if int((m & (Z['kind'] == i)).sum()) >= 5}, groups={k: {f'{a} .. {b}': desc(w) for a, b in zip(e, e[1:]) if int((w := m & (Z[k] >= a) & (Z[k] < b)).sum()) >= 10} for k, e in BINS.items()}, slipped_over_1_mm=int((torch.nan_to_num(Z['slip_after_hold_mm']) > 1).sum()))
        print('==', v, json.dumps(o['all']), 'alpha at the limit', o['alpha_at_the_limit'], 'slipped', o['slipped_over_1_mm'])
        for k, q in o['groups'].items():
            print('  ', k, {b: (x['motions'], *(x[z] for z in KINDS)) for b, x in q.items()})
    json.dump(out, open(F.RESULTS / 'n3_events.json', 'w'), indent=1)


# ------------------------------------------------------------------ films and figures
def choose(X):
    """case -> (place, start, why). The same start for V4, V7, V8; written before V8 had been evaluated."""
    side, out, used = A.sides(), {}, []
    o, n = (lambda v, e, k: X[v, e][0][k]), (lambda v, e, k: X[v, e][1][k])

    def take(name, m, by, text):
        """m, by: place -> [128]; the largest `by`."""
        best = None
        for e in m:
            ok = m[e] & torch.isfinite(by[e])
            ok[used] = False
            if bool(ok.any()):
                i = int(torch.where(ok, by[e], -1e9).argmax())
                if best is None or float(by[e][i]) > best[0]:
                    best = (float(by[e][i]), e, i)
        if best is None:
            return print('NO MOTION for', name)
        used.append(best[2])
        out[name] = (best[1], best[2], text)
    held = lambda e: o('V7', e, 'held_to_the_exit') & o('V8', e, 'held_to_the_exit')
    mid = lambda x, m: -(x - x[m].median()).abs() if bool(m.any()) else x
    for i, k in enumerate(('front', 'side', 'behind')):
        m = held('E0') & o('V8', 'E0', 'to_the_exit_0.5') & (side == i) & (~o('V8', 'E0', 'short_cut') if i == 2 else True)
        take(k, {'E0': m}, {'E0': mid(n('V8', 'E0', 'v_beam'), m)}, 'held by V7 and V8, V8 never below 0.5 m/s' + (', V8 without a short cut' if i == 2 else '') + ', middle speed at the beam')
    m = held('E1')
    take('at_the_edge', {'E1': m}, {'E1': mid(n('V8', 'E1', 'slowest'), m)}, 'object touches the edge, held by V7 and V8, middle of the slowest speed')
    m = {e: held(e) & (n('V8', e, 'alpha_deg') >= 45) for e in PLACES}
    take('alpha_50', m, {e: mid(n('V8', e, 'v_beam'), m[e]) for e in PLACES}, 'alpha of V8 over 45 deg, held, middle speed at the beam')
    take('short_cut_gone', {e: held(e) & o('V7', e, 'short_cut') & ~o('V8', e, 'short_cut') for e in PLACES}, {e: n('V7', e, 'saved_m') - n('V8', e, 'saved_m') for e in PLACES}, 'short cut in V7, none in V8, both held, largest difference')
    for a, b, k in (('V7', 'V8', 'lost_by_V8'), ('V8', 'V7', 'won_by_V8')):
        take(k, {e: o(a, e, 'main') & ~o(b, e, 'main') for e in PLACES}, {e: 10. * ~o(b, e, 'grasp') + torch.nan_to_num(n(a, e, 'slowest')) - torch.nan_to_num(n(b, e, 'slowest')) for e in PLACES}, f'{a} meets the main measure, {b} does not: a lost grasp first, then the largest loss of the slowest speed')
    return out


def figures():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    J, E_, out = json.load(open(F.RESULTS / 'n3_result.json')), json.load(open(F.RESULTS / 'n3_events.json')), F.RESULTS / 'figures'
    bare = lambda a: (a.grid(alpha=.25), a.spines[['top', 'right']].set_visible(False), a.set_axisbelow(True))
    what = {'main': 'main measure', 'grasp': 'strict grasp', 'to_the_exit_0.5': 'held, never below 0.5 m/s', 'held_and_detour_up_to_1': 'held, detour up to 1 m', 'short_cut': 'short cut across the board'}
    fig, ax = plt.subplots(1, 5, figsize=(19, 4.2), layout='constrained', sharey=True)
    for a, (k, t) in zip(ax, what.items()):
        for i, v in enumerate(SETS):
            q = [J['by_place'][v][e][k] for e in PLACES] + [J['shares'][v][k]]
            a.errorbar(np.arange(5) + .2 * (i - 1), [x[0] for x in q], [x[1] for x in q], fmt=MARK[v], color=COL[v], ms=7, lw=1.5, label=v)
        a.set_title(t, fontsize=11), a.set_xticks(range(5), [*PLACES, 'mean']), a.set_ylim(-3, 103), bare(a)
    ax[0].set_ylabel('of 128 starts [%]'), ax[0].legend(frameon=False)
    fig.savefig(out / 'n3_shares.png', dpi=100), plt.close(fig)

    G = J['groups']
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6), layout='constrained', sharey=True)
    for a, k in zip(ax, ('main', 'to_the_exit_0.5', 'short_cut')):
        for i, v in enumerate(SETS):
            a.errorbar([G[n][v][k][0] for n in G], np.arange(len(G)) + .2 * (i - 1), xerr=[G[n][v][k][1] for n in G], fmt=MARK[v], color=COL[v], ms=7, lw=1.5, label=v)
        a.set_title(what[k], fontsize=11), a.set_xlim(-3, 103), a.set_xlabel('mean of the four places [%]'), bare(a)
    ax[0].set_yticks(range(len(G)), [f"{n.replace('_', ' ')}  ({G[n]['starts']})" for n in G]), ax[0].invert_yaxis(), ax[0].legend(frameon=False)
    fig.savefig(out / 'n3_groups.png', dpi=100), plt.close(fig)

    log = {v: [json.loads(q) for q in open(F.RESULTS / f'{r}_{v}/log.jsonl')] for v, (r, _, _) in SETS.items()}
    W = [q['ways'] for q in log['V8']]
    fig, ax = plt.subplots(2, 4, figsize=(19, 7.4), layout='constrained')
    x = lambda v: [q['update'] + 1 for q in log[v]]
    for a, (t, f) in zip(ax.flat, {'strict grasp': lambda q: q['all']['strict_grasp'], 'never below 0.5 m/s until the exit': lambda q: q['distribution']['until_the_exit']['never_below']['0.5'], 'crosses the board (old measure)': lambda q: q['all']['crossing'], 'size of alpha, median [deg]': lambda q: q['distribution']['alpha_size_deg'][2]}.items()):
        for v in SETS:
            a.plot(x(v), [f(q) for q in log[v]], color=COL[v], marker=MARK[v], ms=4, lw=2, label=v)
        a.set_title(t, fontsize=10), bare(a)
    ax[0, 0].legend(frameon=False)
    hue = ('#2a78d6', '#eb6834', '#1baf7a', '#4a3aa7')
    for c, k in zip(hue, ('saved', 'before', 'behind')):
        ax[1, 0].plot(x('V8'), [w[k]['mean'] for w in W], color=c, lw=2, label=k)
    for c, k in zip(hue, ('short_cut', 'alpha_at_the_limit', 'pushed_over_2_mm', 'sunk_over_2_mm')):
        ax[1, 1].plot(x('V8'), [w[k] for w in W], color=c, lw=2, label=k.replace('_', ' '))
    for c, k in zip(hue, ('flow', 'deep', 'rear', 'jerk')):
        ax[1, 2].plot(x('V8'), [w['spread_within_a_start'][k] for w in W], color=c, lw=2, label=dict(deep='cost of ways').get(k, k))
    ax[1, 3].plot(x('V8'), [q['update_']['kl'] for q in log['V8']], color=hue[0], lw=2, label='KL of the update')
    for a, t in zip(ax[1], ('V8: parts of the cost, mean [m]', 'V8: shares of the motions', 'V8: spread of a term within a start', 'V8: KL')):
        a.set_title(t, fontsize=10), a.set_xlabel('update'), a.set_ylim(0), bare(a), a.legend(frameon=False, fontsize=8)
    fig.savefig(out / 'n3_learning.png', dpi=95), plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(17, 4), layout='constrained', sharey=True)
    for a, (k, t) in zip(ax, dict(alpha='size of alpha [deg]', gap_mm='object to the edge [mm]', diameter='diameter [mm]').items()):
        bins = [f'{p} .. {q}' for p, q in zip(BINS[k], BINS[k][1:])]
        for i, v in enumerate(SETS):
            g = E_['sets'][v]['groups'][k]
            for z, mk in ((1, 'o'), (2, '^')):
                a.plot([j + .2 * (i - 1) for j, b in enumerate(bins) if b in g], [100 * g[b][KINDS[z]] / g[b]['motions'] for b in bins if b in g], mk, color=COL[v], ms=8, mfc=COL[v] if z == 1 else 'white', label=f'{v}: {KINDS[z]}')
        a.set_xticks(range(len(bins)), [b.replace(' .. ', ' to ').replace('-1', '0') for b in bins]), a.set_xlabel(t), bare(a)
    ax[0].set_ylabel('of the motions that were run [%]'), ax[0].legend(frameon=False, fontsize=8)
    fig.savefig(out / 'n3_object.png', dpi=100), plt.close(fig)

    X = {(v, e): one(v, e) for v in SETS for e in PLACES}
    C = choose(X)
    json.dump(C, open(F.CACHE / 'n3_films.json', 'w'), indent=1)
    fig, ax = plt.subplots(2, len(C), figsize=(3.6 * len(C), 7.4), layout='constrained', squeeze=False)
    for (a, b), (k, (e, i, _)) in zip(ax.T, C.items()):
        board(a, A.load('n2', 25, 'V7', e)[0], i)
        for v in SETS:
            r, w, u = SETS[v]
            s, c, p = A.load(r, u, w, e)
            if not bool(c['some'][i]):
                continue
            m, t0 = int(c['ticks'][i]), max(int(p['judged']['beam'][i]), 0)
            a.plot(*p['series']['p'][i, :m, :2].float().cpu().T, color=COL[v], lw=2, label=f"{v}  saved {float(X[v, e][1]['saved_m'][i]):.2f} m, detour {float(X[v, e][1]['detour_whole_m'][i]):.1f} m")
            b.plot((np.arange(m) - t0) * .01, p['series']['v'][i, :m, :2].float().norm(dim=-1).cpu(), color=COL[v], lw=2)
        a.set_aspect('equal'), a.set_title(f"{k.replace('_', ' ')}\n{e}, start {i}", fontsize=10), a.legend(frameon=False, fontsize=7), a.spines[['top', 'right']].set_visible(False)
        b.axvline(0, color='#374151', lw=1, ls=':'), b.axhline(.5, color='#9ca3af', lw=1, ls='--'), b.set_xlabel('time against the beam [s]'), b.set_ylim(0), bare(b)
    ax[1, 0].set_ylabel('measured level speed [m/s]')
    fig.savefig(out / 'n3_examples.png', dpi=90), plt.close(fig)
    print(json.dumps(C, indent=1))


def corners(s, i):
    import numpy as np
    c, k, h = float(torch.cos(s['tyaw'][i])), float(torch.sin(s['tyaw'][i])), s['half'][i].tolist()
    return np.array([[x * h[0], y * h[1]] for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]) @ np.array([[c, k], [-k, c]]) + s['centre'][i].cpu().numpy()


def board(a, s, i):
    q = lambda k: s[k][i].cpu()
    a.fill(*corners(s, i).T, color='#e5e7eb'), a.plot(*q('obj')[:2], 'o', color='#e34948', ms=6), a.plot(*q('p0')[:2], 's', color='#374151', ms=5), a.plot(*q('region'), 'x', color='#374151', ms=8)


def films():
    from ee_grasp_field import sim as S
    from .film3d import draw
    items = []
    for n, (e, i, _) in json.load(open(F.CACHE / 'n3_films.json')).items():
        for v, (r, w, u) in SETS.items():
            s, c, p = A.load(r, u, w, e)
            if bool(c['some'][i]) and int(p['judged']['beam'][i]) >= 0:
                items.append((f'n3_{n}_{v}', p['series'], p['judged'], {k: q.cpu() if torch.is_tensor(q) else q for k, q in s.items()}, c['ticks'], c['alpha'], None, i))
            else:
                print('NO FILM', n, v, 'plan not allowed or beam never met')
    draw(items, F.RESULTS / 'videos/n3.json')
    S.leave()


def together(only=None):
    """Top: the film (from 0.9 s before the beam, quarter speed around it). Below: from above, left the surroundings of the gripper, right the whole way. Same time against the beam in all three."""
    import imageio.v2 as imageio
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    font = lambda n: ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', n)
    for n, (e, i, text) in json.load(open(F.CACHE / 'n3_films.json')).items():
        if only and n not in only.split(','):
            continue
        D = {}
        for v, (r, w, u) in SETS.items():
            s, c, p = A.load(r, u, w, e)
            f = F.RESULTS / f'videos/3d_n3_{n}_{v}.mp4'
            D[v] = dict(s=s, frames=[np.asarray(Image.fromarray(x).resize((640, 360))) for x in imageio.get_reader(f)] if f.exists() and bool(c['some'][i]) else None, end=int(c['ticks'][i]), beam=int(p['judged']['beam'][i]), **{k: p['series'][k][i].float().cpu().numpy() for k in ('p', 'v', 'obj', 'q')})
        Q = [d for d in D.values() if d['frames']]
        early = -max(d['beam'] for d in Q)
        rel = [*range(early, -90, 4), *range(-90, -25, 4), *range(-25, 35), *range(35, max(d['end'] - d['beam'] for d in Q), 4)]
        skip = len(range(early, -90, 4))
        out = imageio.get_writer(F.RESULTS / f'videos/n3_{n}.mp4', fps=25, codec='libx264', macro_block_size=8, ffmpeg_params=['-crf', '22', '-preset', 'veryfast'])
        for k, dt in enumerate(rel):
            im = Image.new('RGB', (1920, 744), (255, 255, 255))
            g = ImageDraw.Draw(im)
            g.text((12, 4), f'{n.replace("_", " ")}   {e}, start {i}   {dt * .01:+.2f} s against the beam{"   slow motion" if -25 <= dt < 35 else ""}', font=font(18), fill=(20, 20, 20))
            for h, (v, d) in enumerate(D.items()):
                x0, col = 640 * h, tuple(int(COL[v][q:q + 2], 16) for q in (1, 3, 5))
                g.text((x0 + 12, 30), v, font=font(20), fill=col)
                if not d['frames']:
                    g.text((x0 + 80, 30), 'no allowed plan', font=font(18), fill=(150, 30, 30))
                    continue
                late = max(d['beam'] - 90, 0) - (d['beam'] - 90)             # a beam earlier than 0.9 s: the film begins later
                im.paste(Image.fromarray(d['frames'][min(max(k - skip - late // 4, 0), len(d['frames']) - 1)]), (x0, 58))
                t = min(max(d['beam'] + dt, 0), d['end'] - 1)
                P, V, B, q = d['p'][t], d['v'][t, :2], d['obj'][t], d['q'][t]
                g.text((x0 + 60, 32), f'{np.hypot(*V):.2f} m/s{"" if dt >= -90 else "    (film stands until -0.9 s)"}', font=font(16), fill=(60, 60, 60))
                path, K_ = d['p'][:d['end'], :2], corners(d['s'], i)
                box = np.concatenate((path, K_, d['s']['region'][i].cpu().numpy()[None]))
                lo, hi = box.min(0), box.max(0)
                for near, left in ((True, x0), (False, x0 + 322)):
                    size, mid = (.7, P[:2]) if near else (1.08 * float((hi - lo).max()), (lo + hi) / 2)
                    to = lambda z: [(left + 159 + (a - mid[0]) * 318 / size, 424 + 159 - (b - mid[1]) * 318 / size) for a, b in np.atleast_2d(z)]
                    part = Image.new('RGB', (1920, 744), (246, 246, 244))
                    y = ImageDraw.Draw(part)
                    y.polygon(to(K_), fill=(214, 200, 176), outline=(90, 80, 60))
                    y.line(to(path), fill=(170, 170, 170), width=1), y.line(to(path[:t + 1]) if t else to(path[:2]), fill=col, width=3)
                    c_, s_ = np.cos(P[3]), np.sin(P[3])
                    R = np.array([[c_, s_], [-s_, c_]])
                    zoom = 1 if near else 2.5
                    shape = [np.array([[-.11, -.05], [-.0375, -.05], [-.0375, .05], [-.11, .05]])] + [np.array([[-.0375, z * o_], [.0375, z * o_], [.0375, z * (o_ + .014)], [-.0375, z * (o_ + .014)]]) for z, o_ in ((-1, q[0] + .0015), (1, q[1] + .0015))]
                    for z in shape:
                        y.polygon(to(zoom * z @ R + P[:2]), fill=(80, 84, 92))
                    w = max(float(d['s']['d'][i]) / 2 * 318 / size, 3)
                    a, b = to(B[:2])[0]
                    y.ellipse((a - w, b - w, a + w, b + w), fill=(42, 120, 214))
                    a, b = to(d['s']['region'][i].cpu().numpy())[0]
                    y.line((a - 6, b - 6, a + 6, b + 6), fill=(30, 30, 30), width=2), y.line((a - 6, b + 6, a + 6, b - 6), fill=(30, 30, 30), width=2)
                    ends = to(np.stack((P[:2], P[:2] + V * (.15 if near else .6))))
                    y.line(ends, fill=(227, 73, 72), width=4)
                    im.paste(part.crop((left, 424, left + 318, 742)), (left, 424))
            out.append_data(np.asarray(im))
        out.close()
        print('FILM', n, len(rel), 'pictures', flush=True)


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
