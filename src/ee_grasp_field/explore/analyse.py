"""What the finished function says about the questions of the task (knowledge/tasks/ee_grasp_field.md, 12): python -m ee_grasp_field.explore.analyse RUN [cpu] -> <RUN>/analysis.json, figures/{weights,pairs,aim,overlap}.png
Objects and errors as an EE motion would meet them: height 6 .. 12 cm, 50 .. 250 g, frictions 0.5 .. 0.9 (nominal closing 0.40 m/s, rated torque, 20 ms from the beam to the command, unless said otherwise)."""
import json
import math
import sys

import torch

from .model import Model
from .run import folder
from .space import closing_time, load

D = math.pi / 180
AIM = .042                                                                   # m: usual aim AIM sin(al), as in the final set
RANGE = dict(pitch=(-20, 60), al=(-75, 75), v=(.2, 1.8), vz=(-.15, .15), clear=(.002, .04), side=(-.02, .02), d=(.018, .065), h=(.06, .12), m=(.05, .25), mu_f=(.5, .9), mu_t=(.5, .9), edge=(-180, 180), depth=(.03, .25), close=(.2, .8), delay=(0., .05), torque=(.8, 2.))
r3 = lambda v: round(float(v), 3)


class Ask:
    def __init__(self, m):
        self.m, self.i, self.names = m, m.sp.i, m.sp.names

    def of(self, U):
        """0 .. 1 of every variable -> points; `side` is the error of the aim against the usual one."""
        X = torch.stack([RANGE[n][0] + (RANGE[n][1] - RANGE[n][0]) * U[:, k] for k, n in enumerate(self.names)], 1)
        X[:, self.i['side']] += AIM * torch.sin(X[:, self.i['al']] * D)
        return X

    def mean(self, n=96, seed=3, **k):
        """Mean over objects (height, mass, frictions) for conditions k: tensors of one length L -> [L]"""
        L = max(len(v) for v in k.values() if torch.is_tensor(v))
        U = torch.quasirandom.SobolEngine(len(self.names), scramble=True, seed=seed).draw(n)
        X = self.of(U)
        for a, v in dict(vz=0., close=.4, delay=.01, torque=1.3).items():
            X[:, self.i[a]] = v
        X = X[None].repeat(L, 1, 1)
        for a, v in k.items():
            X[..., self.i[a]] = v[:, None] if torch.is_tensor(v) else v
        return self.m(X.view(L * n, -1)).view(L, n).mean(1).cpu()


def weights(a, n=2 ** 16):
    """Shares of the variance of the function: alone, in all combinations, and of the pairs asked for (Saltelli)."""
    K = len(a.names)
    U = torch.quasirandom.SobolEngine(2 * K, scramble=True, seed=11).draw(n)
    A, B = U[:, :K], U[:, K:]
    f = lambda W: a.m(a.of(W)).cpu().double()
    fa, fb = f(A), f(B)
    var = torch.cat((fa, fb)).var()

    def swap(*ks):
        W = A.clone()
        W[:, list(ks)] = B[:, list(ks)]
        return f(W)
    s = {k: swap(k) for k in range(K)}
    closed = lambda q: 1 - .5 * (fb - q).square().mean() / var                # Jansen: little noise also for small shares
    one = {a.names[k]: r3(closed(s[k])) for k in range(K)}
    tot = {a.names[k]: r3(.5 * (fa - s[k]).square().mean() / var) for k in range(K)}
    pair, more = {}, {}
    for x, y in (('pitch', 'side'), ('al', 'side'), ('d', 'side'), ('v', 'side'), ('pitch', 'clear'), ('d', 'close'), ('v', 'close'), ('v', 'delay'), ('d', 'al'), ('pitch', 'h'), ('clear', 'h'), ('pitch', 'al'), ('d', 'v'), ('vz', 'clear'), ('pitch', 'v')):
        i, j = a.names.index(x), a.names.index(y)
        q = swap(i, j)
        pair[f'{x} x {y}'] = r3(closed(q) - one[x] - one[y])
        more[f'{x} x {y}'] = r3(.25 * (fa - s[i] - s[j] + q).square().mean() / var)
    o = sorted(tot, key=lambda k: -tot[k])
    return dict(standard_deviation_of_the_rate=r3(var.sqrt()), mean_rate=r3(fa.mean()), alone={k: one[k] for k in o}, with_all_interactions={k: tot[k] for k in o}, pairs=dict(sorted(pair.items(), key=lambda t: -t[1])), pairs_with_all_that_contain_them=dict(sorted(more.items(), key=lambda t: -t[1])))


def tolerance(p, s, need=.9):
    """p [L, S] over the aim s [S]: widest connected stretch with p >= need: width, middle [L] (0, nan if none)."""
    ok = p >= need
    run, best, end = torch.zeros(len(p)), torch.zeros(len(p)), torch.zeros(len(p))
    for k in range(p.shape[1]):
        run = torch.where(ok[:, k], run + 1, 0.)
        w = run > best
        best, end = torch.where(w, run, best), torch.where(w, float(k), end)
    st = float(s[1] - s[0])
    mid = s[0] + st * (end - (best - 1) / 2)
    return best * st, torch.where(best > 0, mid, torch.nan)


def aims(a):
    s = torch.linspace(-.048, .048, 49)
    g = dict(d=(.02, .025, .03, .04, .05, .06), pitch=(0., 10., 20., 30., 45., 60.), al=(0., 20., 40., 60.), v=(.5, 1., 1.5), close=(.2, .4, .8))
    G = torch.meshgrid(*[torch.tensor(v) for v in g.values()], indexing='ij')
    F = {k: x.flatten() for k, x in zip(g, G)}
    L = len(F['d'])
    P = torch.stack([a.mean(n=48, clear=torch.full((L,), .015), side=torch.full((L,), float(x)), **F) for x in s], 1)
    w, mid = tolerance(P, s)
    best = P.max(1).values
    near = lambda c, e: torch.stack([torch.gather(P, 1, ((c + t - s[0]) / (s[1] - s[0])).round().long().clamp(0, len(s) - 1)[:, None])[:, 0] for t in (-e, 0., e)]).amin(0)
    rule = AIM * torch.sin(F['al'] * D)
    fit = torch.isfinite(mid) & (F['al'] > 0)
    c = float((mid[fit] * torch.sin(F['al'][fit] * D)).sum() / torch.sin(F['al'][fit] * D).square().sum())
    out = dict(note='aim = distance of the way of the TCP from the axis of the object, towards the side of travel; width: connected aims with at least 90 %, clearance 1.5 cm, mean over objects', coefficient_that_fits_the_middles_mm=round(1000 * c, 1), spread_of_the_middles_around_it_mm=round(1000 * float((mid[fit] - c * torch.sin(F['al'][fit] * D)).abs().median()), 1), by={}, table=[])
    q = lambda m, x: r3(x[m].median())
    for k, v in g.items():
        for t in v:
            m = (F[k] - t).abs() < 1e-6
            if k != 'close':
                m &= (F['close'] - .4).abs() < 1e-6
            out['by'][f'{k} {t}'] = dict(median_width_mm=round(1000 * float(w[m].median()), 1), some_aim_reaches_90=r3((best[m] >= .9).float().mean()), usual_aim_reaches_90=r3((near(rule, 0.)[m] >= .9).float().mean()), usual_aim_5_mm_wrong=r3((near(rule, .005)[m] >= .9).float().mean()), usual_aim_10_mm_wrong=r3((near(rule, .010)[m] >= .9).float().mean()), centre_reaches_90=r3((near(0 * rule, 0.)[m] >= .9).float().mean()))
    for j in ((F['close'] - .4).abs() < 1e-6).nonzero()[:, 0].tolist():
        if F['pitch'][j] in (0., 20., 45.):
            out['table'].append(dict(d_mm=round(1000 * float(F['d'][j])), pitch=float(F['pitch'][j]), al=float(F['al'][j]), v=float(F['v'][j]), best=r3(best[j]), width_mm=round(1000 * float(w[j]), 1), middle_mm=None if not math.isfinite(float(mid[j])) else round(1000 * float(mid[j]), 1)))
    return out, (F, P, s, w, mid)


def speed(a):
    """How fast? Conditions with pitch 5 .. 45 and |al| <= 45 deg; the usual aim, 5 mm wrong at worst, height 0.5 .. 3 cm."""
    out = {}
    U = torch.quasirandom.SobolEngine(3, scramble=True, seed=9).draw(160)
    pit, al, cl = 5 + 40 * U[:, 0], -45 + 90 * U[:, 1], .005 + .025 * U[:, 2]
    for d in (.02, .025, .03, .035, .04, .05, .06):
        r = {}
        for v in (.25, .5, .75, 1., 1.25, 1.5, 1.75, 2.):
            p = torch.stack([a.mean(n=48, d=d, v=v, pitch=pit, al=al, clear=cl, side=AIM * torch.sin(al * D) + e) for e in (-.005, 0., .005)]).amin(0)
            r[str(v)] = dict(mean=r3(p.mean()), share_of_the_conditions_at_least_90=r3((p >= .9).float().mean()))
        out[f'{round(1000 * d)} mm'] = r
    return out


def freedom(a):
    """Largest angle between travel and yaw (from 0 on without a gap, 2.5 deg steps, both sides) and range of pitch at angle 0 .. 20 with at least 90 %; the usual aim, 5 mm wrong at worst, height 1.5 cm."""
    al, out = torch.arange(0, 76, 2.5), {}
    pit = torch.arange(-20., 61., 5.)
    P_, A_ = (x.flatten() for x in torch.meshgrid(pit, al, indexing='ij'))
    for d in (.02, .025, .03, .04, .05, .06):
        for v in (.5, 1., 1.5):
            p = torch.stack([a.mean(n=48, d=d, v=v, pitch=P_, al=q * A_, clear=torch.full_like(P_, .015), side=q * AIM * torch.sin(A_ * D) + e) for e in (-.005, 0., .005) for q in (-1., 1.)]).amin(0).view(len(pit), len(al)) >= .9
            run = p[:, 2:].float().cumprod(1).sum(1)                         # from 5 deg on
            out[f'{round(1000 * d)} mm, {v} m/s'] = {str(int(t)): float(2.5 * (1 + n)) if n else 0. for t, n in zip(pit, run.tolist())}
    return out


def heights(a):
    """Vertical speed and height of the lowest point of the gripper: mean over angles 0, 20, 40 deg, pitch 20, 1 m/s; objects 6 .. 12 cm."""
    al, out = torch.tensor([0., 20., 40.]), {}
    q = lambda d, vz, cl: r3(a.mean(d=d, v=1., vz=vz, pitch=20., al=al, clear=cl, side=AIM * torch.sin(al * D)).mean())
    for d in (.02, .03, .04, .05):
        out[f'{round(1000 * d)} mm'] = dict(vertical_speed={str(z): q(d, z, .015) for z in (-.3, -.2, -.1, -.05, 0., .05, .1, .2, .3)}, height_mm={str(round(1000 * c)): q(d, 0., c) for c in (.003, .01, .02, .03, .04, .05, .06)})
    return out


def overlap(a):
    """Static whole-body poses (pitch -15 .. 30, all yaws, 3 boards, 7 depths) against grasps: usual aim, 5 mm wrong at worst, some direction of travel."""
    from ..common import tables
    A, G, _ = tables()
    names = list(A.CONDS)
    use = [k for k, p in enumerate(A.PITCHES) if p >= -15]
    pit, yaw, al = torch.tensor(A.PITCHES, dtype=torch.float32)[use], torch.tensor(A.YAWS, dtype=torch.float32), torch.arange(-75, 76, 15.)
    out, T = {}, {}
    pp, aa = (x.flatten() for x in torch.meshgrid(pit, al, indexing='ij'))
    for d in (.02, .03, .04, .05, .06):
        for v in (.5, 1., 1.5):
            P = torch.stack([a.mean(n=48, d=d, v=v, pitch=pp, al=aa, clear=torch.full_like(pp, .012), side=AIM * torch.sin(aa * D) + e) for e in (-.005, 0., .005)]).amin(0).view(len(pit), len(al)) >= .9
            T[d, v] = P
            o = out[f'{round(1000 * d)} mm, {v} m/s'] = {}
            for c in ('P15', 'free'):
                r = (G['count'][use][..., names.index(c)] > 0)               # [pitch, board, depth, yaw]
                g = P.any(1)[:, None, None, None].expand_as(r)
                along = torch.zeros(len(pit), len(yaw), dtype=torch.bool)    # hand travels along the edge
                for s in (90., -90.):
                    x = torch.remainder(s - yaw + 180, 360) - 180
                    k = ((x + 75) / 15).round().long()
                    along |= (x.abs() <= 75)[None] & P[:, k.clamp(0, len(al) - 1)]
                along = along[:, None, None].expand_as(r)
                o[c] = dict(poses_that_can_grasp=r3((r & g).float().sum() / r.float().sum()), graspable_orientations_with_a_pose=r3((r & g).float().sum() / g.float().sum().clamp_min(1)), poses_that_can_grasp_travelling_along_the_edge=r3((r & along).float().sum() / r.float().sum()))
    by = {str(int(p)): dict(pose=r3((G['count'][use[k]][..., names.index('free')] > 0).float().mean()), grasp={f'{round(1000 * d)} mm': r3(T[d, 1.][k].float().mean()) for d in (.02, .03, .04, .05, .06)}) for k, p in enumerate(pit)}
    return dict(note='share of the 11 directions of travel (-75 .. 75 deg) that grasp at 1 m/s, beside the share of places and yaws with a static pose', by_pitch=by, sets=out)


K_ = 'pairs_with_all_that_contain_them'


def pictures(run, a, w, aim, sp, ov):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    cm = LinearSegmentedColormap.from_list('b', ['#f3f4f6', '#a9c9ee', '#2a78d6', '#123a6b'])
    clean = lambda z: z.spines[['top', 'right']].set_visible(False)
    lab = dict(pitch='pitch', al='travel - yaw', v='speed', vz='vertical speed', clear='height', side='error of the aim', d='diameter', h='height of the object', m='mass', mu_f='friction finger', mu_t='friction table', edge='direction to the edge', depth='distance to the edge', close='closing speed', delay='delay', torque='torque limit')
    fig, ax = plt.subplots(figsize=(8, 5))
    k = list(w['with_all_interactions'])[::-1]
    ax.barh([lab[x] for x in k], [100 * w['with_all_interactions'][x] for x in k], color='#a9c9ee', label='with all interactions', height=.62)
    ax.barh([lab[x] for x in k], [100 * max(w['alone'][x], 0) for x in k], color='#2a78d6', label='alone', height=.62)
    ax.set_xlabel('share of the variance of the success rate [%]'), ax.legend(frameon=False), clean(ax), ax.grid(axis='x', alpha=.25)
    fig.tight_layout(), fig.savefig(run / 'figures/weights.png', dpi=120), plt.close(fig)
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.6), layout='constrained')
    N, base = 41, torch.quasirandom.SobolEngine(len(a.names), scramble=True, seed=21).draw(400)
    for z, (x, y) in zip(ax.flat, (('side', 'pitch'), ('side', 'al'), ('close', 'd'), ('close', 'v'), ('al', 'd'), ('h', 'pitch'))):
        i, j = a.names.index(x), a.names.index(y)
        g = torch.linspace(0, 1, N)
        M = torch.zeros(N, N)
        for r in range(N):
            U = base.repeat(N, 1)
            U[:, i], U[:, j] = g.repeat_interleave(len(base)), g[r]
            M[r] = a.m(a.of(U)).cpu().view(N, -1).mean(1)
        sc = dict(d=1000, side=1000, h=1000, clear=1000)
        rx, ry = ([t * sc.get(n, 1) for t in RANGE[n]] for n in (x, y))
        im = z.imshow(100 * M, origin='lower', extent=(*rx, *ry), aspect='auto', cmap=cm, vmin=0, vmax=100)
        un = dict(d='mm', side='mm', h='mm', pitch='deg', al='deg', v='m/s', close='m/s')
        z.set_xlabel(f'{lab[x]} [{un[x]}]'), z.set_ylabel(f'{lab[y]} [{un[y]}]'), z.set_title(f'both together: {100 * w[K_].get(f"{y} x {x}", w[K_].get(f"{x} x {y}", 0)):.1f} % of the variance', fontsize=10)
    fig.colorbar(im, ax=ax, shrink=.6, label='mean success over all other variables [%]')
    fig.savefig(run / 'figures/pairs.png', dpi=110, bbox_inches='tight'), plt.close(fig)
    F, P, s, wd, mid = aim
    fig, ax = plt.subplots(3, 4, figsize=(15, 8.6), sharex=True, sharey=True)
    for i, d in enumerate((.02, .03, .05)):
        for j, al in enumerate((0., 20., 40., 60.)):
            z = ax[i, j]
            for v, c in ((.5, '#8fb9e8'), (1., '#2a78d6'), (1.5, '#0d2f5c')):
                m = ((F['d'] - d).abs() < 1e-6) & (F['al'] == al) & (F['v'] == v) & (F['pitch'] == 20.) & ((F['close'] - .4).abs() < 1e-6)
                z.plot(1000 * s, 100 * P[m][0], color=c, lw=2, label=f'{v} m/s')
            z.axhline(90, color='#eb6834', lw=1, ls=':'), z.axvline(1000 * AIM * math.sin(al * D), color='#1baf7a', lw=1.4, ls='--'), z.grid(alpha=.25), clean(z)
            z.set_title(f'{round(1000 * d)} mm, travel - yaw {al:.0f} deg', fontsize=10)
    ax[0, 0].legend(frameon=False), [z.set_xlabel('aim beside the axis of the object [mm]') for z in ax[-1]], [z.set_ylabel('success [%]') for z in ax[:, 0]]
    fig.suptitle('Pitch 20 deg. Green: 42 mm x sin(angle). What matters is how wide the top is', y=.99)
    fig.tight_layout(), fig.savefig(run / 'figures/aim.png', dpi=110), plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
    for (d, r), c in zip(sp.items(), ('#f3b08f', '#eb6834', '#a33e12', '#8fb9e8', '#2a78d6', '#1b57a0', '#0d2f5c')):
        ax[0].plot([float(v) for v in r], [100 * q['share_of_the_conditions_at_least_90'] for q in r.values()], 'o-', ms=4, lw=2, color=c, label=d)
    ax[0].set_xlabel('speed [m/s]'), ax[0].set_ylabel('conditions with at least 90 % [%]'), ax[0].set_title('Pitch 5 .. 45, angle within 45 deg, usual aim 5 mm wrong at worst', fontsize=10), ax[0].legend(frameon=False, fontsize=8)
    b = ov['by_pitch']
    x = [int(k) for k in b]
    ax[1].plot(x, [100 * v['pose'] for v in b.values()], 'o-', color='#1baf7a', lw=2.4, label='static whole-body pose')
    for d, c in zip(('20 mm', '30 mm', '40 mm', '60 mm'), ('#eb6834', '#8fb9e8', '#2a78d6', '#0d2f5c')):
        ax[1].plot(x, [100 * v['grasp'][d] for v in b.values()], 'o-', ms=4, color=c, lw=1.8, label=f'grasp at 1 m/s, {d}')
    ax[1].set_xlabel('pitch at the grasp [deg]'), ax[1].set_ylabel('share of the places / directions [%]'), ax[1].legend(frameon=False, fontsize=8), ax[1].set_title('Where both are easy', fontsize=10)
    [(z.grid(alpha=.25), clean(z), z.set_ylim(0, 103)) for z in ax]
    fig.tight_layout(), fig.savefig(run / 'figures/overlap.png', dpi=115), plt.close(fig)


def region(run, a):
    """Pitch against the direction of travel, worst of three aims, with the pitches where the whole body has poses."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, BoundaryNorm
    pit, al = torch.linspace(-20, 60, 41), torch.linspace(-80, 80, 65)
    P_, A_ = (x.flatten() for x in torch.meshgrid(pit, al, indexing='ij'))
    lv = [0, .5, .8, .9, .95, 1.]
    cm = ListedColormap(['#f3f4f6', '#cfe0f5', '#8fb9e8', '#2a78d6', '#123a6b'])
    fig, ax = plt.subplots(3, 4, figsize=(15, 9), sharex=True, sharey=True, layout='constrained')
    for i, v in enumerate((.5, 1., 1.5)):
        for j, d in enumerate((.02, .03, .04, .06)):
            p = torch.stack([a.mean(n=48, d=d, v=v, pitch=P_, al=A_, clear=torch.full_like(P_, .015), side=AIM * torch.sin(A_ * D) + e) for e in (-.005, 0., .005)]).amin(0).view(len(pit), len(al))
            z = ax[i, j]
            im = z.pcolormesh(al, pit, p, cmap=cm, norm=BoundaryNorm(lv, cm.N), shading='nearest')
            z.axhline(5, color='#1baf7a', lw=1.6, ls='--'), z.axhline(25, color='#1baf7a', lw=1.6, ls='--')
            z.set_title(f'{round(1000 * d)} mm, {v} m/s', fontsize=10)
    [z.set_xlabel('direction of travel - yaw [deg]') for z in ax[-1]], [z.set_ylabel('pitch [deg], + = fingers down') for z in ax[:, 0]]
    fig.colorbar(im, ax=ax, shrink=.6, label='predicted success, aim 5 mm wrong at worst')
    fig.suptitle('Prediction of the function (checked at 980 conditions). Between the green lines: most static whole-body poses (pitch 5 .. 25)')
    fig.savefig(run / 'figures/region.png', dpi=105), plt.close(fig)


def judged(run):
    """The course on the monitoring trials and the final judgement."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    H, c, z = load(run / 'monitor.json'), load(run / 'cause.json')['table'], torch.load(run / 'final_measured.pt', weights_only=False)
    fig, ax = plt.subplots(1, 2, figsize=(13, 5), layout='constrained')
    ax[0].plot([h['trials'] / 1e6 for h in H], [h['border']['log_loss'] for h in H], 'o-', color='#2a78d6', lw=2, label='the function (6,903 numbers), as the search went on')
    for k, q, m in (('twice the knots', '#eb6834', 's'), ('network, all', '#1baf7a', 'D')):
        k_ = next(x for x in c if x.startswith(k))
        ax[0].plot([H[-1]['trials'] / 1e6], [c[k_]['log_loss_border']], m, color=q, ms=9, label=dict(network='gauge only: a network, same trials').get(k[:7], 'gauge only: 16,791 numbers, same trials'))
    ax[0].set_ylim(0.2, .42), ax[0].set_xlabel('trials [million]'), ax[0].set_ylabel('log loss near the border (monitoring trials)'), ax[0].legend(frameon=False, loc='lower left'), ax[0].set_title('More trials did not help: the form is the limit', fontsize=10)
    for w, q, lab in ((~z['free'], '#a9c9ee', 'called 90 % by the function'), (z['free'], '#eb6834', 'drawn without asking the function')):
        ax[1].plot(100 * z['said'][w], 100 * z['measured'][w], 'o', ms=4, alpha=.6, color=q, label=lab)
    ax[1].plot([0, 100], [0, 100], color='#6b7280', lw=1), ax[1].axhline(90, color='#6b7280', lw=1, ls=':'), ax[1].axvline(90, color='#6b7280', lw=1, ls=':')
    ax[1].set_xlabel('said [%]'), ax[1].set_ylabel('measured, 64 trials each [%]'), ax[1].legend(frameon=False, loc='upper center', bbox_to_anchor=(.5, -.12), ncols=2), ax[1].set_title('Final judgement: 980 new conditions', fontsize=10)
    [(q.grid(alpha=.25), q.spines[['top', 'right']].set_visible(False)) for q in ax]
    fig.savefig(run / 'figures/check.png', dpi=110), plt.close(fig)


def main(run, dev='cuda:0'):
    run = folder(run)
    a = Ask(Model.read(run / 'function.pt', dev))
    w = weights(a)
    (aim, raw), sp, ov = aims(a), speed(a), overlap(a)
    out = dict(note=__doc__, weights=w, aim=aim, speed=sp, freedom=freedom(a), height=heights(a), overlap=ov)
    f = run / 'final_aim.pt'
    if f.exists():
        out['aim_measured'] = measured_aim(run, a)
    json.dump(out, open(run / 'analysis.json', 'w'), indent=1)
    (run / 'figures').mkdir(exist_ok=True)
    pictures(run, a, w, raw, sp, ov)
    region(run, a)
    if (run / 'cause.json').exists():
        judged(run)
    for k, v in out.items():
        if k != 'note':
            print('##', k), [print('  ', x, json.dumps(y)) for x, y in v.items() if x != 'table']


def measured_aim(run, a):
    """245 conditions, 32 aims, 2 trials each: the width in physics against that of the function (3 neighbouring aims together, 6 trials)."""
    z = torch.load(run / 'final_aim.pt', weights_only=False)
    b = torch.load(run / f'data/{z["shard"]}/000.pt', weights_only=False)
    y, s = b['result']['success'].float().view(-1, 32, 2).mean(2), z['side']
    p = a.m(b['X']).cpu().view(-1, 32, 2).mean(2)
    st = float(s[1] - s[0])
    got, said = (y >= .99).float().sum(1) * st, (p >= .9).float().sum(1) * st
    X, i = z['X'], a.i
    al = X[:, i['al']]
    eq, eqs = y.sum(1) * st, p.sum(1) * st                                   # sum of the rates x step: no bias from the few trials
    mid = lambda q: (q * s[None]).sum(1) / q.sum(1).clamp_min(1e-6)
    ok = y.sum(1) >= 4
    al_, m_ = al[ok] * D, mid(y)[ok]
    c = float((m_ * torch.sin(al_)).sum() / torch.sin(al_).square().sum())
    out = dict(conditions=len(y), rate_measured=r3(y.mean()), rate_said=r3(p.mean()), log_loss=r3(-(y * p.clamp(.001, .999).log() + (1 - y) * (1 - p.clamp(.001, .999)).log()).mean()), width_measured_mm=[round(1000 * float(v), 1) for v in got.quantile(torch.tensor([.1, .25, .5, .75, .9]))], width_said_mm=[round(1000 * float(v), 1) for v in said.quantile(torch.tensor([.1, .25, .5, .75, .9]))], correlation_of_the_widths=r3(torch.corrcoef(torch.stack((got, said)))[0, 1]), coefficient_of_the_middle_mm=round(1000 * c, 1), distance_of_the_middle_from_it_mm=[round(1000 * float(v), 1) for v in (m_ - c * torch.sin(al_)).abs().quantile(torch.tensor([.5, .9]))], by={})
    for lab, w in dict(below_30_mm=X[:, i['d']] < .03, mm_30_45=(X[:, i['d']] >= .03) & (X[:, i['d']] < .045), over_45_mm=X[:, i['d']] >= .045, al_below_25=al.abs() < 25, al_25_50=(al.abs() >= 25) & (al.abs() < 50), al_over_50=al.abs() >= 50, slow_below_1=X[:, i['v']] < 1, fast_over_1=X[:, i['v']] >= 1, pitch_below_10=X[:, i['pitch']] < 10, pitch_10_40=(X[:, i['pitch']] >= 10) & (X[:, i['pitch']] < 40), pitch_over_40=X[:, i['pitch']] >= 40).items():
        out['by'][lab] = dict(conditions=int(w.sum()), width_measured_mm=round(1000 * float(got[w].median()), 1), width_said_mm=round(1000 * float(said[w].median()), 1), sum_of_rates_measured_mm=round(1000 * float(eq[w].mean()), 1), sum_of_rates_said_mm=round(1000 * float(eqs[w].mean()), 1))
    return out


if __name__ == '__main__':
    main(*sys.argv[1:])
