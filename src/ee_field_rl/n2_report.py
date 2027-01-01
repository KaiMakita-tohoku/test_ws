"""Results of n2 from the stored plans and records, no simulator (except films). Groups, rules of the decision and the choice of the films were written before the training had ended.

  python -m ee_field_rl.n2_report table       -> results/n2_result.json: decision, groups, numbers of the motions, memory
  python -m ee_field_rl.n2_report why         -> results/n2_why.json: new short cuts, what is missing for the main measure, sinking and pushing (written AFTER the result)
  python -m ee_field_rl.n2_report figures     -> results/figures/n2_*.png, cache/n2_films.json
  python -m ee_field_rl.n2_report films       -> results/videos/3d_n2_*.mp4; needs the GPU for itself"""
import json
import sys

import torch

from . import config as F
from . import detour as DT
from . import leaving_study as LS
from . import next_report as NR
from . import passage as A
from . import place as L
from . import score as SE
from .n2 import PLACES, est
from .passage import q3

SETS = dict(V4=('n1', 'V4', 25), V7_untrained=('n2pre', 'V7', 0), V6=('n2', 'V6', 25), V7=('n2', 'V7', 25))      # V7_untrained: motions of V4 with the leaving of V7
COL, MARK = dict(V4='#4a3aa7', V6='#eb6834', V7='#1baf7a', V7_untrained='#9ca3af'), dict(V4='D', V6='s', V7='o', V7_untrained='x')
SHARES = ('main', 'grasp', 'held_to_the_exit', 'to_the_exit_0.3', 'to_the_exit_0.5', 'to_the_exit_0.75', 'short_cut', 'around_and_grasped', *(f'{a}_{q}' for a in ('held_and_detour_up_to', 'fast_and_detour_up_to', 'fast_around_and_detour_up_to') for q in (.5, 1, 2)), 'table_contact', 'sunk_more_than_2_mm', 'moved_before_the_beam', 'fell_before_the_hold', 'closed_on_nothing', 'lost_after_the_hold', 'not_allowed')


def classes():
    """Groups of the 128 starts from the start conditions alone."""
    s, side = L.scene('E0'), A.sides()
    g = {k: v.cpu() for k, v in LS.geometry_class(s).items()}
    o = {f'start_{n}': side == i for i, n in enumerate(('front', 'side', 'behind'))}
    for k, n in (('exit_against_the_edge', 'exit_from_edge_normal'), ('exit_against_the_line_from_the_start', 'exit_from_line_start_object')):
        for a, b in ((0, 60), (60, 120), (120, 181)):
            o[f'{n}_{a}_{min(b, 180)}_deg'] = (g[k] >= a) & (g[k] < b)
    return o


def table():
    R = {v: {e: SE.rows(r, w, u, e) for e in PLACES} for v, (r, w, u) in SETS.items()}
    mean = lambda v, k: torch.stack([R[v][e][0][k].float() for e in PLACES]).mean(0)
    out = dict(note=__doc__ + ' % of all starts, mean of the places, 95 % over the 128 starts; one training seed', shares={}, difference_to_V4={}, V7_minus_V6={}, by_place={}, groups={}, motions={}, motions_difference_to_V4={}, radius={}, decision={})
    keys = SHARES
    for v in SETS:
        out['shares'][v] = {k: est(mean(v, k)) for k in keys}
        out['by_place'][v] = {e: {k: SE.ci(R[v][e][0][k]) for k in keys} for e in PLACES}
        g = {e: R[v][e][0]['held_to_the_exit'] for e in PLACES}
        out['motions'][v] = {k: q3(torch.cat([R[v][e][1][k][g[e]] for e in PLACES]), 3) for k in R[v]['E0'][1]}
        if v != 'V4':
            out['difference_to_V4'][v] = {k: est(mean(v, k) - mean('V4', k)) for k in keys}
            o = {}
            for k in R[v]['E0'][1]:                                          # both held: mean over the places of each start
                d = torch.stack([torch.where(g[e] & R['V4'][e][0]['held_to_the_exit'], R[v][e][1][k] - R['V4'][e][1][k], torch.nan) for e in PLACES]).nanmean(0)
                d = d[torch.isfinite(d)]
                o[k] = [round(float(d.mean()), 3), round(1.96 * float(d.std()) / len(d) ** .5, 3)]
            out['motions_difference_to_V4'][v] = o
    out['V7_minus_V6'] = {k: est(mean('V7', k) - mean('V6', k)) for k in keys}
    for n, m in classes().items():
        out['groups'][n] = dict(starts=int(m.sum()), **{v: {k: est(mean(v, k)[m]) for k in ('main', 'grasp', 'to_the_exit_0.5', 'short_cut', 'held_and_detour_up_to_1')} for v in SETS}, **{f'{v}_minus_V4': {k: est((mean(v, k) - mean('V4', k))[m]) for k in ('main', 'grasp', 'to_the_exit_0.5', 'short_cut')} for v in ('V6', 'V7')})
    for r in (.15, .3, .5, .75):
        q = {v: torch.stack([SE.rows(*SETS[v], e, r)[0]['main'].float() for e in PLACES]).mean(0) for v in SETS}
        out['radius'][str(r)] = {v: est(x) for v, x in q.items()} | {f'{v}_minus_V4': est(q[v] - q['V4']) for v in ('V6', 'V7')}
    for v in ('V6', 'V7'):
        d = out['difference_to_V4'][v]
        ok = dict(main_lower_end_10=d['main'][0] - d['main'][1] >= 10, grasp=d['grasp'][0] >= -2, short_cut=d['short_cut'][0] <= 5)
        out['decision'][v] = dict(main=d['main'], grasp=d['grasp'], short_cut=d['short_cut'], rules=ok, met=all(ok.values()))
    both, x = [v for v in ('V6', 'V7') if out['decision'][v]['met']], out['V7_minus_V6']['main']
    out['decision']['adopted'] = 'V4' if not both else both[0] if len(both) == 1 else 'V7' if x[0] + x[1] >= 0 else 'V6'
    m = [json.loads(q) for q in open(F.CACHE / 'n2_rounds/seconds.jsonl')]
    out['memory_gb_by_round'] = [dict(update=q['update'], seconds=q['all'], nvidia_smi=q['gpu_memory_gb'], **q['memory_gb']) for q in m]
    json.dump(out, open(F.RESULTS / 'n2_result.json', 'w'), indent=1)
    print('DECISION', json.dumps(out['decision'], indent=1))
    for v in SETS:
        print(v, {k: x for k, x in out['shares'][v].items()})
    for v, o in out['motions'].items():
        print('motions', v, o)
    for v, o in out['motions_difference_to_V4'].items():
        print('motions', v, '- V4', o)
    for n, o in out['groups'].items():
        print(n, o['starts'], {v: (o[v]['main'][0], o[v]['to_the_exit_0.5'][0], o[v]['short_cut'][0]) for v in SETS}, 'V7-V4', o['V7_minus_V4']['main'])
    print('radius', out['radius'])
    print('V7 - V6', out['V7_minus_V6'])


def choose(X):
    """Films and pictures of single motions: name -> (variant, place, start, why). V4 and V7 (and V6) are always shown for the same start."""
    side, g, out = A.sides(), classes(), {}
    o = lambda v, e, k: X[v, e]['o'][k]
    n = lambda v, e, k: X[v, e]['n'][k]
    held = lambda e: o('V4', e, 'held_to_the_exit') & o('V7', e, 'held_to_the_exit')

    def best(name, e, m, by, text, which=('V4', 'V7')):
        if not bool(m.any()):
            return print('NO MOTION for', name)
        new = m.clone()
        new[[q[2] for q in out.values()]] = False                            # another start than the films before, if there is one
        m = new if bool(new.any()) else m
        i = int(torch.where(m & torch.isfinite(by), by.float(), torch.tensor(-1e9)).argmax())
        for v in which:
            out[f'{name}_{v}'] = (v, e, i, text)
    near = lambda x, m: -(x - x[m].median()).abs() if bool(m.any()) else x
    d = n('V7', 'E0', 'detour_whole_m') - n('V4', 'E0', 'detour_whole_m')
    m = held('E0') & o('V6', 'E0', 'held_to_the_exit')
    best('same_start', 'E0', m, near(d, m), 'held by all three, middle difference of the detour V7 - V4', ('V4', 'V6', 'V7'))
    best('less_detour', 'E0', held('E0') & o('V7', 'E0', 'main'), -d, 'V7 meets the main measure, largest reduction of the detour')
    m = o('V7', 'E0', 'main') & (side == 2)
    best('around_from_behind', 'E0', m, n('V7', 'E0', 'slowest'), 'start from behind, V7 meets the main measure, highest slowest speed', ('V7',))
    m = o('V7', 'E1', 'main')
    best('at_the_edge', 'E1', m, near(n('V7', 'E1', 'slowest'), m), 'object touches the edge, V7 meets the main measure, middle of the slowest speed', ('V7',))
    m = o('V7', 'E0', 'held_to_the_exit') & g['exit_from_line_start_object_0_60_deg']
    best('exit_ahead', 'E0', m, near(n('V7', 'E0', 'slowest'), m), 'exit less than 60 deg from the line start - object, middle of the slowest speed', ('V4', 'V7'))
    best('worse_without_the_knot', 'E0', o('V4', 'E0', 'held_to_the_exit') & X['V7', 'E0']['f'], n('V4', 'E0', 'slowest') - torch.nan_to_num(n('V7', 'E0', 'slowest')) + 10. * ~o('V7', 'E0', 'grasp'), 'held by V4; a lost grasp of V7 first, else the largest loss of the slowest speed')
    return out


def figures():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    three, out = ('V4', 'V6', 'V7'), F.RESULTS / 'figures'
    X = {(v, e): NR.one(SETS[v][0], SETS[v][1], SETS[v][2], e) for v in three for e in PLACES}
    J = json.load(open(F.RESULTS / 'n2_result.json'))
    bare = lambda a: (a.grid(alpha=.25), a.spines[['top', 'right']].set_visible(False), a.set_axisbelow(True))

    what = {'main': 'main measure', 'grasp': 'strict grasp', 'to_the_exit_0.5': 'held, never below 0.5 m/s', 'held_and_detour_up_to_1': 'held, detour up to 1 m', 'short_cut': 'short cut across the board'}
    fig, ax = plt.subplots(1, 5, figsize=(19, 4.2), layout='constrained', sharey=True)
    for a, (k, t) in zip(ax, what.items()):
        for j, v in enumerate(('V4', 'V7_untrained', 'V6', 'V7')):
            q = [J['by_place'][v][e][k] for e in PLACES] + [J['shares'][v][k]]
            a.errorbar(np.arange(5) + .17 * (j - 1.5), [x[0] for x in q], [x[1] for x in q], fmt=MARK[v], color=COL[v], ms=7, lw=1.5, label=dict(V7_untrained='V4 with the leaving of V7').get(v, v))
        a.set_title(t, fontsize=11), a.set_xticks(range(5), [*PLACES, 'mean']), a.set_ylim(-3, 103), bare(a)
    ax[0].set_ylabel('of 128 starts [%]'), ax[0].legend(frameon=False, fontsize=8)
    fig.savefig(out / 'n2_shares.png', dpi=100), plt.close(fig)

    G = J['groups']
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6), layout='constrained', sharey=True)
    for a, k in zip(ax, ('main', 'to_the_exit_0.5', 'short_cut')):
        for j, v in enumerate(three):
            a.errorbar([G[n][v][k][0] for n in G], np.arange(len(G)) + .2 * (j - 1), xerr=[G[n][v][k][1] for n in G], fmt=MARK[v], color=COL[v], ms=7, lw=1.5, label=v)
        a.set_title(what[k], fontsize=11), a.set_xlim(-3, 103), a.set_xlabel('mean of the four places [%]'), bare(a)
    ax[0].set_yticks(range(len(G)), [f"{n.replace('_', ' ')}  ({G[n]['starts']})" for n in G]), ax[0].invert_yaxis(), ax[0].legend(frameon=False)
    fig.savefig(out / 'n2_groups.png', dpi=100), plt.close(fig)

    tt = torch.arange(-200, 401)
    fig, ax = plt.subplots(1, 4, figsize=(18, 4.2), layout='constrained', sharey=True)
    for a, e in zip(ax, PLACES):
        bare(a), a.axvline(0, color=NR.INK, lw=1, ls=':'), a.axhline(.5, color='#9ca3af', lw=1, ls='--'), a.set_title(NR.PLACES[e], fontsize=10), a.set_xlabel('time against the beam [s]')
        for v in three:
            x = X[v, e]
            g = x['o']['held_to_the_exit'].nonzero()[:, 0]
            k = x['p']['judged']['beam'][g].long()[:, None] + tt[None]
            on = (k >= 0) & (k <= x['r']['exit'][g].long()[:, None])
            w = torch.where(on, x['real'][g].gather(1, k.clamp(0, x['real'].shape[1] - 1)), torch.nan).numpy()
            keep = np.isfinite(w).mean(0) > .5
            q = np.full((3, len(tt)), np.nan)
            q[:, keep] = np.nanpercentile(w[:, keep], (10, 50, 90), axis=0)
            a.fill_between(tt * .01, q[0], q[2], color=COL[v], alpha=.12, lw=0), a.plot(tt * .01, q[1], color=COL[v], lw=2.2, label=f'{v}, median (10 to 90 %)')
    ax[0].set_ylabel('measured level speed [m/s]'), ax[0].legend(frameon=False, fontsize=8), ax[0].set_ylim(0)
    fig.savefig(out / 'n2_speed.png', dpi=95), plt.close(fig)

    log = {v: [json.loads(q) for q in open(F.RESULTS / f'{r}_{v}/log.jsonl')] for v, r in (('V4', 'n1'), ('V6', 'n2'), ('V7', 'n2'))}
    fig, ax = plt.subplots(1, 5, figsize=(21, 4), layout='constrained')
    for a, (t, f) in zip(ax, {'reward': lambda q: q['all']['reward'], 'strict grasp': lambda q: q['all']['strict_grasp'], 'never below 0.5 m/s until the exit': lambda q: q['distribution']['until_the_exit']['never_below']['0.5'], 'crosses the board (old measure)': lambda q: q['all']['crossing'], 'seconds of a motion, median': lambda q: q['distribution']['seconds'][2]}.items()):
        for v in log:
            a.plot([q['update'] + 1 for q in log[v]], [f(q) for q in log[v]], color=COL[v], marker=MARK[v], ms=4, lw=2, label=v)
        a.set_title(t, fontsize=10), a.set_xlabel('update'), bare(a)
    ax[0].legend(frameon=False), fig.savefig(out / 'n2_learning.png', dpi=95), plt.close(fig)

    M_ = J['memory_gb_by_round']
    fig, a = plt.subplots(figsize=(7, 3.6), layout='constrained')
    u = [q['update'] + 1 for q in M_]
    for k, t, c in (('largest_reserved', 'PyTorch, most reserved in the round', '#2a78d6'), ('after_reserved', 'PyTorch, reserved after the round', '#1baf7a'), ('outside', 'outside of PyTorch (PhysX and others)', '#eb6834')):
        a.plot(u, [q.get(k) for q in M_], color=c, lw=2, label=t)
    a.plot([q['update'] + 1 for q in map(json.loads, open(F.CACHE / 'n1_rounds/seconds.jsonl'))], [q['gpu_memory_gb'] for q in map(json.loads, open(F.CACHE / 'n1_rounds/seconds.jsonl'))], color='#9ca3af', ls='--', label='n1, whole card'), a.plot(u, [q['nvidia_smi'] for q in M_], color='black', ls='--', label='n2, whole card')
    bare(a), a.set_ylim(0), a.set_xlabel('update'), a.set_ylabel('GB'), a.legend(frameon=False, fontsize=8)
    fig.savefig(out / 'n2_memory.png', dpi=100), plt.close(fig)

    C = choose(X)
    json.dump(C, open(F.CACHE / 'n2_films.json', 'w'), indent=1)
    names = list(dict.fromkeys(k.rsplit('_', 1)[0] for k in C))
    fig, ax = plt.subplots(2, len(names), figsize=(4.1 * len(names), 7.6), layout='constrained', squeeze=False)
    for (a, b), n in zip(ax.T, names):
        _, e, i, _ = next(q for k, q in C.items() if k.startswith(n))
        s = {k: v.cpu() for k, v in X['V4', e]['s'].items() if torch.is_tensor(v)}
        c, k = float(torch.cos(s['tyaw'][i])), float(torch.sin(s['tyaw'][i]))
        q = np.array([[x * float(s['half'][i, 0]), y * float(s['half'][i, 1])] for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]) @ np.array([[c, k], [-k, c]]) + s['centre'][i].numpy()
        a.fill(*q.T, color='#e5e7eb'), a.plot(*s['obj'][i, :2], 'o', color=NR.OBJECT, ms=6), a.plot(*s['p0'][i, :2], 's', color=NR.INK, ms=5), a.plot(*s['region'][i], 'x', color=NR.INK, ms=8)
        for v in three:
            x = X[v, e]
            if not x['f'][i]:
                continue
            m, t0 = int(x['ticks'][i]), int(x['p']['judged']['beam'][i])
            a.plot(*x['p']['series']['p'][i, :m, :2].float().cpu().T, color=COL[v], lw=2, label=f"{v}  detour {float(x['n']['detour_whole_m'][i]):.1f} m")
            b.plot((np.arange(m) - t0) * .01, x['real'][i, :m], color=COL[v], lw=2)
        a.set_aspect('equal'), a.set_title(f"{n.replace('_', ' ')}\n{e}, start {i}", fontsize=10), a.legend(frameon=False, fontsize=7), a.spines[['top', 'right']].set_visible(False)
        b.axvline(0, color=NR.INK, lw=1, ls=':'), b.axhline(.5, color='#9ca3af', lw=1, ls='--'), b.set_xlabel('time against the beam [s]'), b.set_ylim(0), bare(b)
    ax[1, 0].set_ylabel('measured level speed [m/s]')
    fig.savefig(out / 'n2_examples.png', dpi=95), plt.close(fig)
    print(json.dumps(C, indent=1))


def why():
    """After the result: where the new short cuts of V7 come from, which part of the main measure is missed, which motions sink or push the object."""
    from .check_report import WHY
    V = ('V4', 'V6', 'V7')
    R = {v: {e: SE.rows(*SETS[v], e) for e in PLACES} for v in V}
    sh, nu = (lambda v, k: torch.stack([R[v][e][0][k] for e in PLACES])), (lambda v, k: torch.stack([R[v][e][1][k] for e in PLACES]))
    pc, out, ang = (lambda m: round(100 * float(m.float().mean()), 1)), dict(note=why.__doc__ + ' 4 x 128 motions; 10, 50, 90 %'), {}
    for v in V:
        a = []
        for e in PLACES:                                                     # level travel at the grasp against the way object - exit
            s, c, p = A.load(SETS[v][0], SETS[v][2], v, e)
            i, m = torch.arange(128), c['motion']
            k = (c['t_grasp'].cpu().float() * 100).round().long().clamp(0, m['vref'].shape[1] - 1)
            w, q = m['vref'].cpu()[i, k, :2], s['region'].cpu() - m['pref'].cpu()[i, k, :2]
            d = torch.atan2(w[:, 1], w[:, 0]) - torch.atan2(q[:, 1], q[:, 0])
            a.append(torch.atan2(d.sin(), d.cos()).abs() / A.D)
        ang[v] = torch.stack(a)
        kept, fast, near, cut = (sh(v, k) for k in ('held_to_the_exit', 'to_the_exit_0.5', 'held_and_detour_up_to_1', 'short_cut'))
        bad = (~fast).int() + (~near).int() + cut.int()
        far = kept & fast & ~near
        before = nu(v, 'detour_until_the_grasp_m') > nu(v, 'detour_behind_the_grasp_m')
        o = dict(main=pc(kept & (bad == 0)), not_held=pc(~kept), only_too_slow=pc(kept & ~fast & (bad == 1)), only_detour=pc(kept & ~near & (bad == 1)), only_short_cut=pc(kept & cut & (bad == 1)), two_or_more=pc(kept & (bad > 1)), fast_but_detour_mostly_before_the_grasp=pc(far & before), fast_but_detour_mostly_after_it=pc(far & ~before), travel_at_the_grasp_against_the_exit_deg=q3(ang[v][sh(v, 'grasp')], 0))
        rec = [A.measured(*A.load(SETS[v][0], SETS[v][2], v, e)) for e in PLACES]
        f = torch.stack([R[v][e][2] for e in PLACES])
        al, sunk, push = nu(v, 'alpha_deg'), *(torch.stack([r[k] for r in rec]) for k in ('sunk_mm', 'pushed_mm'))
        o['alpha_at_the_limit'] = pc(al[f] >= 49)
        o['object'] = {n: dict(motions=int(b.sum()), starts=int(b.any(0).sum()), grasped=int((b & sh(v, 'grasp')).sum()), alpha_deg=q3(al[b], 0), speed_at_the_beam=q3(nu(v, 'v_beam')[b], 2), most_mm=round(float((sunk if n.startswith('sunk') else push)[b].max()), 1)) for n, b in dict(sunk_more_than_2_mm=f & (sunk > 2), pushed_more_than_2_mm=f & (push > 2), neither=f & (sunk <= 2) & (push <= 2)).items() if bool(b.any())}
        if v != 'V4':
            c4, both = sh('V4', 'short_cut'), sh(v, 'grasp') & sh('V4', 'grasp')
            n = ~c4 & cut & both
            o['short_cuts'] = dict(new_by_place=(~c4 & cut).sum(1).tolist(), gone_by_place=(c4 & ~cut).sum(1).tolist(), starts_with_a_new_one=int((~c4 & cut).any(0).sum()), angle_of_the_new_ones=dict(V4=q3(ang['V4'][n], 0), now=q3(ang[v][n], 0)), angle_of_the_others=dict(V4=q3(ang['V4'][both & ~n], 0), now=q3(ang[v][both & ~n], 0)))
            o['lost_but_held_by_V4'] = [dict(place=PLACES[e], start=int(i), why='no allowed plan' if bool(rec[e]['bad_plan'][i]) else WHY[int(rec[e]['why'][i])] or 'not strict') for e, i in (sh('V4', 'grasp') & ~sh(v, 'grasp')).nonzero()]
        out[v] = o
        print(v, json.dumps(o))
    json.dump(out, open(F.RESULTS / 'n2_why.json', 'w'), indent=1)


def films():
    from ee_grasp_field import sim as S
    from .film3d import draw
    items = []
    for n, (v, e, i, _) in json.load(open(F.CACHE / 'n2_films.json')).items():
        r, w, u = SETS[v]
        s, c, p = A.load(r, u, w, e)
        items.append((f'n2_{n}_{e}', p['series'], p['judged'], {k: q.cpu() if torch.is_tensor(q) else q for k, q in s.items()}, c['ticks'], c['alpha'], None, i))
    draw(items, F.RESULTS / 'videos/n2.json')
    S.leave()


if __name__ == '__main__':
    dict(table=table, why=why, figures=figures, films=films)[sys.argv[1]]()
