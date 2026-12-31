"""The tables and pictures of passage.py."""
import json
import math

import torch

from . import config as F
from . import passage as A
from .check_report import quant
from .passage import DEV, EVERY, ci, q3

SIDES = ('front', 'side', 'behind')
WAY = ('way_before', 'extra', 'way_behind', 'object_depth', 'deepest_before', 'deepest_behind', 'deeper_than_the_object', 'seconds_before', 'seconds_behind', 'rear', 'deep', 'deep_if_0.02', 'deep_if_0.0', 'travel_against_the_outward_normal_deg', 'yaw_against_the_outward_normal_deg', 'pitch_deg')


def diff(b, a):
    """Paired difference of shares or numbers with its 95 % interval; pairs in which one is not known are left out and counted."""
    if b.dtype == torch.bool:
        return ci(b.float() - a.float())
    m = torch.isfinite(a) & torch.isfinite(b)
    d = (b - a)[m].float()
    return dict(mean=round(float(d.mean()), 3), pm=round(float(1.96 * d.std() / len(d) ** .5), 3), pairs=int(m.sum()))


def board(run, u):
    side, o, X = A.sides(), {}, {}
    for v in ('V0', 'V1'):
        for e in EVERY:
            s, c, _ = A.load(run, u, v, e, False)
            f, x = c['some'], A.over(s, c)
            X[v, e] = x | dict(some=f)
            al = x['alpha_deg'].abs()
            y = o[f'{v}_{e}'] = {k: q3(x[k].float()[f], 3) for k in WAY} | dict(crossing_as_before=ci(x['crossing'] & f), over_30_cm_before=ci(x['way_over_30_cm'] & f), pays_for_depth=ci((x['deep'] > 1e-3) & f), seconds_mean=dict(before=round(float(x['seconds_before'][f].mean()), 3), behind=round(float(x['seconds_behind'][f].mean()), 3)),
                                                                                    by_side={n: dict(starts=int((side == i).sum()), crossing=ci((x['crossing'] & f)[side == i]), over_30_cm=ci((x['way_over_30_cm'] & f)[side == i]), way_before=q3(x['way_before'][f & (side == i)], 3), extra=q3(x['extra'][f & (side == i)], 3)) for i, n in enumerate(SIDES)})
            if v == 'V1':
                y['crossing_by_size_of_alpha'] = {f'{a} .. {b} deg': [int((x['crossing'] & f & (al >= a) & (al < b)).sum()), int((f & (al >= a) & (al < b)).sum())] for a, b in ((0, 15), (15, 30), (30, 51))}
    for v in ('V0', 'V1'):
        for e in ('E1', 'E2'):
            a, b = X[v, 'E0'], X[v, e]
            o[f'{v}_{e}_minus_E0'] = {k: diff(torch.where(b['some'], b[k].float(), torch.nan), torch.where(a['some'], a[k].float(), torch.nan)) for k in ('way_before', 'extra', 'way_behind', 'seconds_before', 'rear', 'deep')} | dict(crossing=ci((b['crossing'] & b['some']).float() - (a['crossing'] & a['some']).float()), over_30_cm=ci((b['way_over_30_cm'] & b['some']).float() - (a['way_over_30_cm'] & a['some']).float()))
    return o


def alpha_off(run, u):
    """V1 with one property of the grasp taken away, plans only: does the crossing belong to alpha or to the speed?"""
    from . import trajectory as T
    from ee_geometry_rl import geometry as GE
    out = {}
    for e in EVERY:
        s, c, _ = A.load(run, u, 'V1', e, False)
        x0, k, o = c['action'].to(DEV), c['kind'].to(DEV), {}
        form = F.VARIANTS['V1']['form']
        for n, (x, f) in dict(as_planned=(x0, form), alpha_0_yaw_kept=(x0.clone().index_fill_(1, torch.tensor([T.N_ALPHA], device=DEV), 0.), form), grasp_at_most_0_75=(x0.clone(), form), pitch_0=(x0, form | dict(PITCH=(0., 1e-3)))).items():
            if n == 'grasp_at_most_0_75':
                j = T.G0 + 5
                x[:, j] = x[:, j].clamp_max(2 * (.75 - .2) / 1.3 - 1)
            P = T.plans(s, k, x, f)
            g, fine = GE.costs(P, s), P['fine']
            o[n] = dict(within_the_limits=int(fine.sum()), crossing=ci(g['crossing'] & fine), way_before=q3(g['over_before'][fine], 3), rear=round(float(g['rear'][fine].mean()), 3))
        out[e] = o
    return out


def whole_E0(run, u):
    """Why the search found no motion of the whole robot in E0 (stored results of the search, nothing new)."""
    from ee_whole_body import forward as W
    from .result import Set
    out = {}
    for v in ('V0', 'V1'):
        z = Set(f'G_{run}_{v}_{u}')
        s, c, p = A.load(run, u, v, 'E0')
        x, m, r = A.over(s, c), A.measured(s, c, p), z.r
        g, w = r['no_stop'].bool(), r['whole'].bool()
        gap = 1000 * (x['object_depth'] - s['d'].cpu() / 2)
        cut = gap.quantile(torch.tensor([1 / 3, 2 / 3])).tolist()
        third = lambda t: {n: [int((w & g & k).sum()), int((g & k).sum())] for n, k in ((f'gap to the edge below {cut[0]:.0f} mm', t < cut[0]), (f'{cut[0]:.0f} .. {cut[1]:.0f} mm', (t >= cut[0]) & (t < cut[1])), (f'above {cut[1]:.0f} mm', t >= cut[1]))}
        k = z.r['conditions'].bool()
        o = dict(found_of_the_grasps_without_a_stop=third(gap), found_by_slowest_speed_until_the_exit={n: [int((w & g & q).sum()), int((g & q).sum())] for n, q in (('below 0.2 m/s', ~(m['low_all'] >= .2)), ('0.2 .. 0.5', (m['low_all'] >= .2) & (m['low_all'] < .5)), ('0.5 and more', m['low_all'] >= .5))},
                 found_against_not={n: dict(found=q3(y.float()[g & w], 3), not_found=q3(y.float()[g & ~w], 3)) for n, y in dict(gap_mm=gap, way_over_the_board_before=x['way_before'], way_over_the_board_behind=x['way_behind'], rear=x['rear'], deepest_before=x['deepest_before'], slowest_until_the_exit=m['low_all'], turned_deg=m['turned_deg'], alpha=x['alpha_deg'].abs(), yaw_against_the_outward_normal_deg=x['yaw_against_the_outward_normal_deg']).items()})
        n = z.r['conditions'].shape[0]
        o['conditions_broken'] = {q: int((~k[:, i]).sum()) for i, q in enumerate(W.KINDS[:14])}
        o['searched'] = n
        out[v] = o
    return out


def plan(run, u):
    out = dict(note=A.__doc__, cause=A.cause(run, u), board=board(run, u), one_property_of_the_grasp_taken_away=alpha_off(run, u), whole_body_E0=whole_E0(run, u), ways_from_behind=A.ways(run, u))
    json.dump(out, open(F.RESULTS / 'passage_plan.json', 'w'), indent=1)
    from .check_report import show
    show({k: v for k, v in out.items() if k not in ('note', 'ways_from_behind')})


SHARES = ('grasp', 'no_stop', *(f'low_{k}_{q}' for k in ('1', '1_5', '2', 'to_clear', 'to_exit') for q in (.2, .3, .5)), 'reached_after_the_grasp', 'carry_0.2', 'carry_0.3', 'carry_0.5', 'turned_back', 'contact', 'bad_plan', 'fell_before_the_hold')
NUMBERS = ('v_beam', 'low_1', 'low_1_5', 'low_2', 'low_to_clear', 'low_to_exit', 'low_all', 'slow_s_0.2', 'slow_s_0.3', 'slow_s_0.5', 'way_to_clear', 'seconds_to_clear', 'way_to_exit', 'seconds_to_exit', 'turned_deg', 'slowest_at', 'pushed_mm', 'taken_along_mm', 'sunk_mm')
FROM_PLAN = ('brake', 'sideways', 'curvature', 'acceleration', 'jerk_peak', 'jerk_leaving')
WHY = ('none', 'table', 'pushed', 'empty', 'drop', 'outside', 'time', 'no beam')


def everything(run, u):
    X = {}
    for v in ('V0', 'V1'):
        for e in EVERY:
            s, c, p = A.load(run, u, v, e)
            r, o, m = A.measured(s, c, p), A.over(s, c), A.planned(s, c)
            f = c['some']
            # the plan read at the ticks of the real beam and hold: where the slowing comes from, plan or execution
            j, S = p['judged'], p['series']
            V = c['motion']['vref'].to(DEV)
            n = min(V.shape[1], S['v'].shape[1])
            t, b = torch.arange(n, device=DEV)[None], j['beam'].long().to(DEV)[:, None]
            w = (t >= b) & (t < c['ticks'].to(DEV)[:, None]) & (b >= 0) & f.to(DEV)[:, None]
            sp, sr = V[:, :n, :2].norm(dim=-1), S['v'].to(DEV).float()[:, :n, :2].norm(dim=-1)
            r['plan_minus_real_speed'] = torch.where(w, (sp - sr).abs(), 0.).amax(1).cpu()
            r['real_low_minus_plan_low'] = (torch.where(w, sr, 99.).amin(1) - torch.where(w, sp, 99.).amin(1)).cpu()
            r['reached_after_the_grasp'], r['turned_back'] = r['grasp'] & r['reached'], r['turned_back'] & r['grasp']
            g, i = S['p'].to(DEV)[..., :2], torch.arange(128, device=DEV)
            k = ((c['t_grasp'].to(DEV) * 100).round().long() - 1).clamp(0, V.shape[1] - 1)
            r['exit_against_the_travel_deg'] = (A.wrap(A.angle(s['region'] - s['obj'][:, :2]) - A.angle(V[i, k, :2])).abs() / A.D).cpu()
            X[v, e] = dict(s=s, c=c, p=p, r=r | {k_: m[k_] for k_ in FROM_PLAN}, o=o, speed=sr, plan=sp)
    return X


def table(X, m=None):
    r, f = X['r'], X['c']['some']
    m = torch.ones(128, dtype=torch.bool) if m is None else m
    g = r['grasp'] & m
    return dict(starts=int(m.sum()), shares={k: ci(r[k][m]) for k in SHARES}, of_the_grasps={k: q3(r[k].float()[g], 3) for k in (*NUMBERS, *FROM_PLAN, 'exit_against_the_travel_deg')}, why_not={WHY[i]: int((m & f & ~r['grasp'] & (r['why'] == i)).sum()) for i in range(8) if int((m & f & ~r['grasp'] & (r['why'] == i)).sum())},
                object=dict(moved_more_than_2_mm_before_the_beam=int(((r['pushed_mm'] > 2) & f & m).sum()), of_them_grasped=int(((r['pushed_mm'] > 2) & g).sum()), moved_most_while_the_gripper_was_far_mm=round(float(r['still_mm'][f & m].max()), 3), sunk_more_than_2_mm_before_both_fingers_touch=int(((r['sunk_mm'] > 2) & f & m).sum()), of_these_grasped=int(((r['sunk_mm'] > 2) & g).sum()), sunk_most_mm=round(float(r['sunk_mm'][f & m].max()), 1), below_the_board_before_the_hold=int((r['fell_before_the_hold'] & m).sum())),
                plan_against_real=dict(largest_difference_of_the_speed=q3(r['plan_minus_real_speed'][g], 3), slowest_real_minus_slowest_planned=q3(r['real_low_minus_plan_low'][g], 4)))


def report(run, u):
    X, side = everything(run, u), A.sides()
    out = dict(note=A.__doc__, limits='one seed, 128 development starts; E1 and E2 are places the policies hardly saw in the training; not trained for them', runs={}, places_paired={}, variants_paired={})
    for (v, e), x in X.items():
        o, f, g = x['o'], x['c']['some'], x['r']['grasp']
        y = out['runs'][f'{v}_{e}'] = table(x) | dict(by_side={n: table(x, side == i) for i, n in enumerate(SIDES)})
        y['around_and_carry_0.2'] = ci(x['r']['carry_0.2'] & ~o['crossing'])
        y['behind_around_and_grasped'] = [int((x['r']['no_stop'] & ~o['crossing'] & (side == 2)).sum()), int((side == 2).sum())]
        y['depth_beyond_the_object_mm'] = {n: q3(1000 * o['deeper_than_the_object'][f & m], 1) for n, m in dict(around=~o['crossing'], crossing=o['crossing']).items()}
        y['slowest_by_angle_of_the_exit'] = {f'{a} .. {b} deg': dict(grasps=int((g & k).sum()), slowest_until_the_exit=q3(x['r']['low_to_exit'][g & k]), carry=[int((x['r']['carry_0.2'] & k).sum()), int(k.sum())]) for a, b in ((0, 60), (60, 120), (120, 181)) for k in [(x['r']['exit_against_the_travel_deg'] >= a) & (x['r']['exit_against_the_travel_deg'] < b)]}

    def pair(b, a):
        q = {k: ci(b['r'][k].float() - a['r'][k].float()) for k in SHARES if k in ('grasp', 'no_stop', 'carry_0.2', 'carry_0.3', 'carry_0.5', 'low_1_5_0.2', 'low_2_0.2', 'low_to_clear_0.5', 'reached_after_the_grasp', 'contact')}
        g = a['r']['grasp'] & b['r']['grasp']
        q |= {k: diff(torch.where(g, b['r'][k].float(), torch.nan), torch.where(g, a['r'][k].float(), torch.nan)) for k in ('v_beam', 'low_1_5', 'low_to_clear', 'low_to_exit', 'slow_s_0.3', 'seconds_to_exit', 'way_to_exit', 'acceleration', 'jerk_leaving')}
        return q | dict(around_and_carry=ci((b['r']['carry_0.2'] & ~b['o']['crossing']).float() - (a['r']['carry_0.2'] & ~a['o']['crossing']).float()), crossing=ci((b['o']['crossing'] & b['c']['some']).float() - (a['o']['crossing'] & a['c']['some']).float()))
    for v in ('V0', 'V1'):
        for e in ('E1', 'E2'):
            out['places_paired'][f'{v}_{e}_minus_E0'] = pair(X[v, e], X[v, 'E0'])
    for e in EVERY:
        out['variants_paired'][f'V1_minus_V0_{e}'] = pair(X['V1', e], X['V0', e])
    json.dump(out, open(F.RESULTS / 'passage.json', 'w'), indent=1)
    pictures(X, side)


def pictures(X, side):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from .result import COL, GREEN, INK
    out = F.RESULTS / 'figures'
    tt = np.arange(-150, 451)
    fig, ax = plt.subplots(2, 3, figsize=(17, 8.4), layout='constrained', sharey='row')
    for i, e in enumerate(EVERY):
        for v in ('V0', 'V1'):
            x = X[v, e]
            r = x['r']
            g = r['grasp'].nonzero()[:, 0]
            b, z = x['p']['judged']['beam'][g].long(), torch.where(r['exit'] >= 0, r['exit'], x['c']['ticks'] - 1)[g]
            k = b[:, None] + torch.tensor(tt)[None]
            for sp, ls in ((x['speed'], '-'), (x['plan'], ':')):
                w = torch.where((k >= 0) & (k <= z[:, None]), sp.cpu()[g].gather(1, k.clamp(0, sp.shape[1] - 1)), torch.nan).numpy()
                keep = np.isfinite(w).mean(0) > .5                           # only while more than half of the motions are still on the way
                q = np.where(keep, np.nanpercentile(np.where(keep, w, 0), (10, 50, 90), axis=0), np.nan)
                if ls == '-':
                    ax[0, i].fill_between(tt * .01, q[0], q[2], color=COL[v], alpha=.16, lw=0)
                ax[0, i].plot(tt * .01, q[1], color=COL[v] if ls == '-' else INK, lw=2.2 if ls == '-' else 1.1, ls=ls, label=f'{v} measured (median, 10 to 90 %)' if ls == '-' else ('planned (median)' if v == 'V1' else None))
            ax[1, i].plot((.1, .2, .3, .4, .5, .6, .7), [100 * float((r['grasp'] & r['reached'] & (r['low_all'] >= q)).float().mean()) for q in (.1, .2, .3, .4, .5, .6, .7)], 'o-', color=COL[v], lw=2.2, label=f'{v} from 0.5 s before the beam to the exit')
            ax[1, i].plot((.1, .2, .3, .4, .5, .6, .7), [100 * float((r['grasp'] & (r['low_to_clear'] >= q)).float().mean()) for q in (.1, .2, .3, .4, .5, .6, .7)], 's--', color=COL[v], lw=1.4, ms=4, label=f'{v} from the hold until the object is off the board')
        ax[0, i].axvline(0, color=INK, lw=1, ls=':'), ax[0, i].set_title(dict(E0='E0 as before', E1='E1 object touches the edge line', E2='E2 5 mm inside')[e]), ax[0, i].set_xlabel('time against the beam [s]')
        ax[1, i].set_xlabel('never slower than [m/s]'), ax[1, i].set_ylim(0, 100)
        for a in ax[:, i]:
            a.grid(alpha=.25), a.spines[['top', 'right']].set_visible(False)
    ax[0, 0].set_ylabel('level speed of the gripper [m/s]'), ax[1, 0].set_ylabel('strict grasps, of all 128 starts [%]'), ax[0, 0].set_ylim(0), ax[0, 0].legend(frameon=False, fontsize=8), ax[1, 2].legend(frameon=False, fontsize=8)
    fig.savefig(out / 'passage_speed.png', dpi=100), plt.close(fig)
    b, n = (side == 2).nonzero()[:, 0].tolist(), 8
    for e in EVERY:
        fig, ax = plt.subplots(math.ceil(len(b) / n), n, figsize=(2.5 * n, 2.7 * math.ceil(len(b) / n)), layout='constrained')
        [a.axis('off') for a in ax.flat]
        for a, i in zip(ax.flat, b):
            s = {k: v.cpu() for k, v in X['V0', e]['s'].items() if torch.is_tensor(v)}
            c, k = math.cos(s['tyaw'][i]), math.sin(s['tyaw'][i])
            q = np.array([[x * s['half'][i, 0], y * s['half'][i, 1]] for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]) @ np.array([[c, k], [-k, c]]) + s['centre'][i].numpy()
            a.fill(*q.T, color='#e5e7eb'), a.plot(*s['obj'][i, :2], 'o', color=GREEN, ms=5), a.plot(*s['p0'][i, :2], 's', color=INK, ms=4), a.plot(*s['region'][i], 'x', color=INK, ms=5)
            lab = []
            for v in ('V0', 'V1'):
                x = X[v, e]
                r, m = x['r'], x['o']['crossing'][i]
                if not x['c']['some'][i]:
                    lab.append(f'{v} no plan')
                    continue
                w = x['c']['motion']['pref'][i, :int(x['c']['ticks'][i]), :2]
                a.plot(*w.T, color=COL[v], lw=1.7, ls='-' if r['carry_0.2'][i] else ':')
                if r['grasp'][i]:
                    a.plot(*w[int(r['slowest_tick'][i])], 'v', color=COL[v], ms=6)
                lab.append(f'{v} ' + ('across' if m else 'around') + ('' if r['grasp'][i] else ', no grasp'))
            a.set_aspect('equal'), a.set_title(' | '.join(lab), fontsize=8)
        fig.suptitle(f'{e}: starts from behind, from above. Orange V0, blue V1. Dotted: no grasp, or slower than 0.2 m/s before the exit. Triangle: slowest place after the grasp. Square start, cross exit', fontsize=11)
        fig.savefig(out / f'passage_behind_{e}.png', dpi=95), plt.close(fig)


def film(run, u):
    """From the records of E1 (and the braking in E0): a success in the middle, one that keeps its speed, one that brakes, a failure. Nothing is run again."""
    from .film3d import draw
    X, items = everything(run, u), []
    for v in ('V0', 'V1'):
        x = X[v, 'E1']
        r, j, c, p = x['r'], x['p']['judged'], x['c'], x['p']
        inf = lambda y, m, w: torch.where(m & torch.isfinite(y), y, torch.tensor(w))
        g, ok = r['grasp'], r['carry_0.2']
        z = torch.stack((j['v_hold'] / .3, r['low_to_exit'], c['ticks'] / 300.), 1)
        i = ok.nonzero()[:, 0]
        pick = dict(usual=int(i[(z[i] - z[i].median(0).values).square().sum(1).argmin()]), keeps_its_speed=int(inf(r['low_all'], ok, -1.).argmax()), brakes=int(inf(r['low_to_exit'], g & r['reached'], 9.).argmin()))
        bad = (c['some'] & ~g & (j['beam'] >= 0)).nonzero()[:, 0]
        if len(bad):
            pick['failure'] = int(bad[0])
        cpu = {k: q.cpu() if torch.is_tensor(q) else q for k, q in x['s'].items()}
        items += [(f'E1_{v}_{k}', p['series'], j, cpu, c['ticks'], c['alpha'], None, n) for k, n in pick.items()]
    draw(items, F.RESULTS / 'videos/passage_E1.json')
    from ee_grasp_field import sim as S
    S.leave()
