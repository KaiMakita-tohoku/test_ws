"""What the next trainings are built on, from stored motions only: no simulator, no training of anything new.

  python -m ee_field_rl.study again      the 25 updates of f1 from its stored rounds: the changed code must end with the same weights
  python -m ee_field_rl.study leave      candidates for the reward until the exit (V4)
  python -m ee_field_rl.study shortcut   is `crossing` right, what separates a short cut from a way in (V5), figures/next_shortcut.png
  python -m ee_field_rl.study sense      how many rays: shape, near edge, time
  python -m ee_field_rl.study board      costs of the rectangle against the general outline, times of polygon and raster
each -> results/next_<name>.json"""
import json
import math
import sys
import time

import torch

from ee_geometry_rl import config as K
from ee_geometry_rl import geometry as GE
from ee_geometry_rl import train as TR

from . import config as F
from . import leave as LV
from . import outline as O
from . import passage as A
from . import sense as SE
from . import shortcut as SC
from . import trajectory as T
from .check_report import auc
from .passage import DEV, EVERY, ci, q3

import candidates as C
import main5 as M5
import train5 as T5


def rounds(v, u, part=1024):
    """Round u of f1 again from the stored actions: starts, plan (in parts), everything stored. Yields i, s, plan, z of the part."""
    z = torch.load(F.CACHE / f'f1_rounds/{u}.pt', map_location=DEV, weights_only=False)['rounds'][v]
    s = TR.tiled(T5.ready(torch.load(K.OLD_CACHE / 'main_starts_0.pt', weights_only=False)[u]), K.STARTS)
    for i in torch.arange(4096, device=DEV).split(part):
        q = C.tile(s, i)
        P = T.plans(q, z['kind'][i], z['action'][i], F.load_form(z))
        assert torch.equal(P['ticks'], z['ticks'][i]) and torch.equal(P['fine'], z['fine'][i])
        yield i, q, P, z


def again():
    import shutil
    from .tests.test_all import Loop
    real, out = F.CACHE, {}
    with Loop() as l:
        d = l.d / 'f1_rounds'
        d.mkdir()
        [(d / f'{u}.pt').symlink_to(real / f'f1_rounds/{u}.pt') for u in range(25)]
        l.TR.learn('f1', ('V0', 'V1'), 25)
        for v in ('V0', 'V1'):
            a, b = l.net('f1', v), torch.load(real / f'f1_{v}_u25.pt', map_location='cpu', weights_only=False)
            out[v] = dict(updates=a['update'], weights_equal_to_the_bit=all(torch.equal(a['net'][k], b['net'][k]) for k in b['net']), largest_difference=max(float((a['net'][k].float() - b['net'][k].float()).abs().max()) for k in b['net']))
    # rewards again from the stored judgements
    from .reward import reward
    for v in ('V0', 'V1'):
        w = 0.
        for i, q, P, z in rounds(v, 24):
            j = {k: x[i] for k, x in z['judged'].items()}
            w = max(w, float((reward(j, P, GE.costs(P, q))[0] - z['r'][i]).abs().max()))
        out[v]['largest_difference_of_the_reward_of_the_last_round'] = w
    return out


def leave():
    """Planned speeds at the measured ticks of beam and hold (plan and record differ by 1 .. 2 mm/s in the slowest speed: passage.json)."""
    out = {}
    names = dict(old=None, slowest=LV.flow, short_0_1=lambda j: LV.flow_short(j, .1), short_0_5=lambda j: LV.flow_short(j, .5), **LV.OTHERS)
    for v in ('V0', 'V1'):
        for u in (0, 24):
            X = []
            for i, q, P, z in rounds(v, u):
                j = {k: x[i] for k, x in z['judged'].items()}
                p, vel = P['R'][0][..., :2], P['R'][1][..., :2]
                b, h = (torch.where(P['fine'], j[k].long(), -1) for k in ('beam', 'hold'))
                t = torch.arange(p.shape[1], device=DEV)[None]
                obj = torch.where((t < b[:, None])[..., None], q['obj'][:, None, :2], p)
                o = O.rectangle(q)
                m = j | LV.sections(vel, obj, (q['d'] / 2)[:, None].expand(p.shape[:2]), b, h, P['ticks'], lambda y, r: o.sdf(y) > r, q['region'])
                f = P['fine'].float()
                sc = SC.measure(P, o, q)
                y = dict(old=j['held_after'] * (j['slowest'] / .5).clamp(0, 1) * (j['turn'] <= 90) * f, low=LV.slowest(m) * f, got=j['held_after'] * f, r=z['r'][i], v_hold=j['v_hold'], jerk=j['jerk'], cut=(sc['saved'] > SC.CUT).float() * f, seconds=P['ticks'] * K.DT, low_way=torch.nan_to_num(m['low_way'], nan=9.), short=LV.short(m), **{f'seconds_{k}': m[f'seconds_{k}'] for k in ('grasp', 'board', 'way')})
                X.append(y | {k: w(m) * f for k, w in names.items() if w})
            X = {k: torch.cat([x[k].float() for x in X]) for k in X[0]}
            g, w = X['got'] > 0, K.W['flow']
            o = dict(motions=4096, grasp=round(float(X['got'].mean()), 4), slowest_until_the_exit=q3(X['low'][g], 3), missing_seconds=q3(X['short'][g], 3), sections_seconds={k: q3(X[f'seconds_{k}'][g]) for k in ('grasp', 'board', 'way')}, candidates={})
            best = lambda r: r.view(-1, 8).argmax(1) + 8 * torch.arange(512, device=DEV)
            for k in names:
                r = X['r'] + w * (X[k] - X['old'])
                i, c = best(r), X[k]
                rank = lambda y: y.argsort().argsort().float()
                o['candidates'][k] = dict(mean=round(float(c[g].mean()), 3), full=round(float((c[g] > .999).float().mean()), 3), spread_within_a_start=round(float((w * c).view(-1, 8).std(1).mean()), 4), rank_correlation_with_the_slowest_speed=round(float(torch.corrcoef(torch.stack((rank(c[g]), rank(X['low'][g]))))[0, 1]), 3),
                                          best_of_8=dict(grasp=round(float(X['got'][i].mean()), 3), slowest=q3(X['low'][i], 3), not_below_05=round(float((X['low'][i] >= .5).float().mean()), 3), missing_seconds=round(float(X['short'][i].mean()), 3), v_hold=round(float(X['v_hold'][i].mean()), 3), jerk=round(float(X['jerk'][i].mean()), 1), seconds=round(float(X['seconds'][i].mean()), 2), short_cut=round(float(X['cut'][i].mean()), 3)))
            out[f'{v}_update_{u + 1}'] = o
    return out


def stored(v, e):
    s, c, p = A.load('f1', 25, v, e)
    P = dict(R=[c['motion'][k].to(DEV) for k in ('pref', 'vref', 'aref', 'jref')], ticks=c['ticks'].to(DEV).long(), tg=c['t_grasp'].to(DEV), fine=c['some'].to(DEV))
    return s, P, p['judged']['held_after'].bool().to(DEV) & P['fine']


def shortcut():
    X, side, keep = [], A.sides().to(DEV), []
    for v in ('V0', 'V1'):
        for e in EVERY:
            s, P, g = stored(v, e)
            m, c = SC.measure(P, O.rectangle(s), s), GE.costs(P, s)
            X.append(dict(set=torch.full((128,), len(X), device=DEV), fine=P['fine'], got=g, side=side, extra=c['over_before'] - c['object_depth'], cost=SC.cost(m), **m, **{k: c[k] for k in ('crossing', 'deep', 'rear', 'rear_approach', 'over')}))
            keep.append((v, e, s, P, m, c))
        for u in (0, 24):
            for i, q, P, z in rounds(v, u):
                m, c = SC.measure(P, O.rectangle(q), q), GE.costs(P, q)
                X.append(dict(set=torch.full((len(i),), (100 if u == 0 else 200) + (v == 'V1'), device=DEV), fine=P['fine'], got=z['judged']['held_after'][i].bool() & P['fine'], side=M5.side_of(q).to(DEV), extra=c['over_before'] - c['object_depth'], cost=SC.cost(m), **m, **{k: c[k] for k in ('crossing', 'deep', 'rear', 'rear_approach', 'over')}))
    X = {k: torch.cat([x[k].float() for x in X]).cpu() for k in X[0]}
    out = {}
    for n, m in dict(stored_128_x_6=X['set'] < 100, first_round=(X['set'] >= 100) & (X['set'] < 200), last_round_V0=X['set'] == 200, last_round_V1=X['set'] == 201).items():
        m = m & (X['fine'] > 0)
        cut, was = X['saved'][m] > SC.CUT, X['crossing'][m] > 0
        none = m & (X['got'] > 0) & (X['saved'] < .05)
        out[n] = dict(motions=int(m.sum()), short_cuts=round(float(cut.float().mean()), 3), crossing_as_before=round(float(was.float().mean()), 3), both=int((cut & was).sum()), only_as_before=int((~cut & was).sum()), only_short_cut=int((cut & ~was).sum()),
                      only_as_before_saves=q3(X['saved'][m][~cut & was], 3), only_as_before_deeper_way=q3(X['before'][m][~cut & was], 3), only_as_before_way=q3(X['way'][m][~cut & was], 3), only_short_cut_way=q3(X['way'][m][cut & ~was], 3), only_short_cut_saves=q3(X['saved'][m][cut & ~was], 3),
                      auc_for_short_cuts={k: auc(X[k][m], cut) for k in ('extra', 'way', 'deep', 'before', 'behind', 'rear', 'rear_approach', 'over')},
                      grasps_that_save_nothing=dict(motions=int(none.sum()), before=q3(X['before'][none], 3), behind=q3(X['behind'][none], 3), cost=q3(X['cost'][none], 3), pay_before_the_grasp=round(float((X['saved'][none] > .02).float().mean()), 3), pay_more_than_0_05_m=round(float(((X['saved'] + X['behind'])[none] > .05).float().mean()), 3), pay_deep_of_g2=round(float((X['deep'][none] > .05).float().mean()), 3)),
                      by_side={w: dict(short_cuts=round(float((X['saved'][m & (X['side'] == i)] > SC.CUT).float().mean()), 3), crossing_as_before=round(float((X['crossing'][m & (X['side'] == i)] > 0).float().mean()), 3)) for i, w in enumerate(('front', 'side', 'behind'))})
    out['by_set'] = {f'{v}_{e}': dict(saves_more_than={str(q): round(100 * float(((m['saved'] > q) & P['fine']).float().mean()), 1) for q in (.1, .2, .3, .5, .8)}, short_cuts=ci((m['saved'] > SC.CUT) & P['fine']), crossing_as_before=ci(c['crossing'] & P['fine']), behind=ci(((m['saved'] > SC.CUT) & P['fine'])[side == 2]), saved=q3(m['saved'][P['fine']].cpu(), 3), behind_m=q3(m['behind'][P['fine']].cpu(), 3), deep=q3(c['deep'][P['fine']].cpu(), 3)) for v, e, s, P, m, c in keep}
    out['which_way_the_reward_leans'] = lean()
    out['best_of_8'] = chosen()
    picture(keep)
    return out


REWARDS = dict(as_V1=(0., 0.), weight_02=(.2, .3), weight_04=(.4, .3), weight_02_half_01=(.2, .1), without_deep=(1e-9, .3))


def swap(r, c, m, w, half):
    """Reward with `deep` replaced: weight w, half value `half` [m]. w 0: as it is."""
    return r if not w else r + K.W['deep'] * c['deep'] / (c['deep'] + K.W['deep_half']) - w * SC.cost(m, half)


def lean(n=1024, part=1024):
    """Starts from behind, random plans as in passage.ways: the best plan without a short cut against the best with one."""
    out = {}
    for e in ('E0', 'E2'):
        s = A.load('f1', 25, 'V1', e, False)[0]
        b, gen = (A.sides() == 2).nonzero()[:, 0].to(DEV), torch.Generator(DEV).manual_seed(11)
        for kind in (0, 1):
            i, R, cut = b.repeat_interleave(n), [], []
            x = torch.randn(len(i), 37, generator=gen, device=DEV) * .5
            for a in range(0, len(i), part):
                q = C.tile(s, i[a:a + part])
                P = T.plans(q, torch.full((len(q['top']),), kind, device=DEV), x[a:a + part], F.FREE)
                g, m = GE.costs(P, q), SC.measure(P, O.rectangle(q), q)
                r, low = A.score(P, g)
                R.append(torch.stack([torch.where(P['fine'] & (low >= .2), swap(r, g, m, *w), -9.) for w in REWARDS.values()])), cut.append(m['saved'] > SC.CUT)
            R, cut = torch.cat(R, 1).view(len(REWARDS), len(b), n), torch.cat(cut).view(len(b), n)
            ar, ac = (torch.where(m, R, -9.).amax(2) for m in (~cut, cut))
            w = (ar[0] > -9) & (ac[0] > -9)
            out[f'{e}_{kind}_via'] = dict(starts_with_both=int(w.sum()), **{k: dict(no_short_cut_is_better=int((ar[h] > ac[h])[w].sum()), median_lead=round(float((ar[h] - ac[h])[w].median()), 3)) for h, k in enumerate(REWARDS)})
    return out


def chosen():
    """Which of the eight stored motions of a start would have had the most reward (last round, V1), all else as it was."""
    X = []
    for i, q, P, z in rounds('V1', 24):
        g, m = GE.costs(P, q), SC.measure(P, O.rectangle(q), q)
        X.append(dict(cut=((m['saved'] > SC.CUT) & P['fine']).float(), behind_=m['behind'], deep_=g['deep'], rear_=g['rear'], got=(z['judged']['held_after'][i].bool() & P['fine']).float(), side=M5.side_of(q).to(DEV).float(), alpha=P['alpha'].abs() / A.D, **{k: swap(z['r'][i], g, m, *w) for k, w in REWARDS.items()}))
    X = {k: torch.cat([x[k] for x in X]) for k in X[0]}
    o = {}
    for k in REWARDS:
        i = X[k].view(-1, 8).argmax(1) + 8 * torch.arange(512, device=DEV)
        o[k] = dict(short_cuts=round(float(X['cut'][i].mean()), 3), behind=round(float(X['cut'][i][X['side'][i] == 2].mean()), 3), grasp=round(float(X['got'][i].mean()), 3), alpha_size_deg=round(float(X['alpha'][i].mean()), 1), way_deep_behind_the_grasp=round(float(X['behind_'][i].mean()), 3), deep_of_g2=round(float(X['deep_'][i].mean()), 3), rear=round(float(X['rear_'][i].mean()), 3))
    return o | dict(all_drawn=dict(short_cuts=round(float(X['cut'].mean()), 3), behind=round(float(X['cut'][X['side'] == 2].mean()), 3)))


def picture(keep):
    """Motions about which `crossing` and `short cut` do not agree, and some about which they do."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    pick = []
    for lab, want in (('crossing, but no short cut', (True, False)), ('short cut, but no crossing', (False, True)), ('both', (True, True)), ('neither', (False, False))):
        some = [(v, e, s, P, m, i) for v, e, s, P, m, c in keep for i in (P['fine'] & (c['crossing'] == want[0]) & ((m['saved'] > SC.CUT) == want[1])).nonzero()[:, 0].tolist()]
        g = torch.Generator().manual_seed(0)
        pick.append((lab, len(some), [some[k] for k in torch.randperm(len(some), generator=g)[:8].tolist()]))
    fig, ax = plt.subplots(4, 8, figsize=(20, 10.5), layout='constrained')
    for row, (lab, n, some) in zip(ax, pick):
        [a.axis('off') for a in row]
        for a, (v, e, s, P, m, i) in zip(row, some):
            o = O.rectangle(s).a[i].cpu()
            k = int(P['tg'][i] * 100)
            w = P['R'][0][i, :int(P['ticks'][i]), :2].cpu()
            a.fill(*o.T, color='#e5e7eb'), a.plot(*w[k:].T, color='#9ca3af', lw=1), a.plot(*w[:k].T, color='#2a78d6', lw=2), a.plot(*s['obj'][i, :2].cpu(), 'o', color='#1baf7a', ms=6)
            c = o.mean(0)
            a.set_xlim(c[0] - 1.1, c[0] + 1.1), a.set_ylim(c[1] - 1.1, c[1] + 1.1), a.set_aspect('equal')
            a.set_title(f'{v} {e}: over {float(m["way"][i]):.2f} m\nsaves {float(m["saved"][i]):.2f} m', fontsize=9)
        row[0].annotate(f'{lab}\n({n} motions)', (0, .5), xycoords='axes fraction', rotation=90, va='center', ha='right', fontsize=10)
    fig.savefig(F.RESULTS / 'figures/next_shortcut.png', dpi=90), plt.close(fig)


def sense():
    """The outline again from the rays of the object: what is lost with fewer rays. Object at the edge (0 .. 20 mm) and as before (30 .. 150 mm)."""
    n, out = 256, dict(shape={}, from_the_gripper={}, milliseconds={})
    for kind in O.KINDS:
        g = torch.Generator(DEV).manual_seed(5)
        o = O.shapes(kind, n, g, DEV)
        u = lambda a, b, *k: a + (b - a) * torch.rand(n, *k, generator=g, device=DEV)
        for lab, room in (('at_the_edge', u(0., .02)), ('30_to_150_mm', u(.03, .15))):
            at, _, _, moved = O.beside(o, o.a.mean(1) + u(-.3, .3, 2), u(.015, .025), room)
            ok = torch.isfinite(moved)
            q = o.pick(ok)
            c, m = at[ok], int(ok.sum())
            pts = c[:, None] + .9 * (2 * torch.rand(m, 6000, 2, generator=g, device=DEV) - 1)
            ins = q.inside(pts)
            s0 = torch.linspace(0, 1, 400, device=DEV)[None, :-1] * q.at[:, -1:]
            k = (torch.searchsorted(q.at, s0, right=True) - 1).clamp(0, q.a.shape[1] - 1)
            i = torch.arange(m, device=DEV)[:, None]
            rim = q.a[i, k] + ((s0 - q.at[i, k]) / q.len[i, k].clamp_min(1e-9))[..., None] * q.e[i, k]
            for R in (8, 16, 32, 64, 128):
                a = 2 * math.pi * torch.arange(R, device=DEV)[None].expand(m, -1) / R + u(0, 6.28)[ok][:, None]
                t, cnt, _ = q.rays(c, a, 1)
                z = O.Outline(c[:, None] + t * torch.stack((torch.cos(a), torch.sin(a)), -1))
                y = z.inside(pts)
                d = z.sdf(rim).abs()
                near, true = z.nearest(c[:, None]), q.nearest(c[:, None])
                out['shape'].setdefault(kind, {}).setdefault(lab, {})[R] = dict(overlap=round(float(((ins & y).sum(1) / (ins | y).sum(1)).median()), 3), overlap_worst_tenth=round(float(((ins & y).sum(1) / (ins | y).sum(1)).quantile(.1)), 3), outline_off_mm=[round(1000 * float(v), 1) for v in (d.mean(1).median(), d.amax(1).median())], edge_of_the_object_off_mm=round(1000 * float((near['d'] - true['d']).abs().median()), 1), normal_off_deg=round(float(torch.rad2deg(torch.acos((near['normal'] * true['normal']).sum(-1).clamp(-1, 1))).median()), 1), rays_with_more_than_one_edge=round(float((cnt > 1).float().mean()), 3))
    s = T5.ready(torch.load(K.OLD_CACHE / 'main_starts_1.pt', weights_only=False)[2])
    b = torch.atan2(s['p0'][:, 1] - s['obj'][:, 1], s['p0'][:, 0] - s['obj'][:, 0])
    for R in (8, 16, 32, 64, 128):
        t, c, _ = O.rectangle(s).rays(s['p0'][:, :2], b[:, None] + 2 * math.pi * torch.arange(R, device=DEV) / R, 1)
        h = (c > 0).sum(1)
        out['from_the_gripper'][R] = dict(rays_that_meet_the_board=q3(h.float().cpu(), 1), starts_with_at_most_one=round(float((h <= 1).float().mean()), 3))
        for lab, o in (('rectangle', O.rectangle(s)), ('96_corners', O.shapes('free', 512, torch.Generator(DEV).manual_seed(1), DEV))):
            k = SE.truth(s, o)
            one = SE.truth({q: v[:1] if torch.is_tensor(v) and v.dim() and len(v) == 512 else v for q, v in s.items()}, o.pick(slice(0, 1)))
            for m, w in (('512_starts', k), ('one_start', one)):
                for _ in range(3):
                    SE.observe(w, R)
                torch.cuda.synchronize()
                t0 = time.time()
                for _ in range(30):
                    SE.observe(w, R)
                torch.cuda.synchronize()
                out['milliseconds'].setdefault(f'{lab}_{m}', {})[R] = round((time.time() - t0) / 30 * 1000, 2)
        out.setdefault('numbers', {})[R] = SE.size(R)
    return out


def rear(P, d, n, s):
    """`rear` of g2 with any signed distance and outward direction (common frame)."""
    p = P['R'][0]
    on = torch.arange(p.shape[1], device=DEV)[None] < P['ticks'][:, None]
    f = torch.stack((torch.cos(p[..., 3]), torch.sin(p[..., 3])), -1)
    return ((1 - d.clamp_min(0) / K.NEAR).clamp(0, 1) * (f * n).sum(-1).clamp_min(0).square() * on).sum(1) * K.DT


def board():
    out = {}
    for v in ('V0', 'V1'):
        s, P, g = stored(v, 'E0')
        o, c, f = O.rectangle(s), GE.costs(P, s), P['fine']
        p = P['R'][0][..., :2]
        d, n = o.push(p)
        r = rear(P, d, n, s)
        z = O.Grid(o)
        rank = lambda y: y.argsort().argsort().float()
        out[v] = dict(signed_distance_largest_difference_mm=round(1000 * float((d - GE.board(p, s)[0]).abs().max()), 4), raster_largest_difference_mm=round(1000 * float((z.sdf(p) - d)[d < .4].abs().max()), 2), rear_as_before=q3(c['rear'][f].cpu(), 3), rear_general=q3(r[f].cpu(), 3), largest_difference=round(float((r - c['rear'])[f].abs().max()), 3), mean_difference=round(float((r - c['rear'])[f].abs().mean()), 4), rank_correlation=round(float(torch.corrcoef(torch.stack((rank(r[f]), rank(c['rear'][f]))))[0, 1]), 4))
    p, t = P['R'][0][..., :2], {}
    big = p.repeat(8, 1, 1)[:1024]
    for lab, o in (('4_corners', O.rectangle(s)), ('96_corners', O.shapes('free', 128, torch.Generator(DEV).manual_seed(1), DEV))):
        i = torch.arange(128, device=DEV).repeat(8)
        q = o.pick(i)
        G_ = O.Grid(o)
        z = O.Grid.__new__(O.Grid)
        z.lo, z.cell, z.size, z.d = G_.lo[i], G_.cell, G_.size, G_.d[i]
        run = lambda f: [f(q_, x) for q_, x in ((q.pick(slice(a, a + 64)), big[a:a + 64]) for a in range(0, 1024, 64))]
        for k, f in dict(distance=lambda: run(lambda a, x: a.sdf(x)), distance_and_direction=lambda: run(lambda a, x: a.push(x)), distance_from_the_raster=lambda: z.sdf(big)).items():
            f()
            torch.cuda.synchronize()
            t0 = time.time()
            f()
            torch.cuda.synchronize()
            t[f'{lab}_{k}'] = round(1000 * (time.time() - t0), 1)
    out['milliseconds_for_1024_motions_of'] = dict(ticks=big.shape[1], **t)
    return out


if __name__ == '__main__':
    n = sys.argv[1]
    o = dict(again=again, leave=leave, shortcut=shortcut, sense=sense, board=board)[n]()
    json.dump(o, open(F.RESULTS / f'next_{n}.json', 'w'), indent=1)
    print('RESULT', json.dumps(o, indent=None))
