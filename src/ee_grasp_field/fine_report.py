"""Results of fine.py -> results/fine.json, figures/fine_{map,error,border,check}.png"""
import json
import math

import torch

from . import HERE
from . import fine as N
from .field_report import wilson
from .lookup import Field, Fine

r3 = lambda v: round(float(v), 3)


def spans(ok, axis):
    """Connected stretches of True along one line -> [[from, to], ..]"""
    out, a = [], None
    for k, v in enumerate(ok.tolist() + [False]):
        if v and a is None:
            a = k
        elif not v and a is not None:
            out.append([axis[a], axis[k - 1]])
            a = None
    return out


def report():
    m, f = torch.load(HERE / 'cache/fine_map.pt', weights_only=False), Fine()
    z1, z2 = N.data('fine_first'), N.data('fine_second')
    P, E, ax = m['p'], m['error'], m['axes']
    out = dict(note=N.__doc__, source='simulation; provisional friction, control and delay', trials=dict(first=len(z1['success']), second=len(z2['success'])), aim_mm='c sin|al|, c by diameter: ' + json.dumps({k: v[0] for k, v in N.aim_rate().items()}), bandwidths=m['bandwidths'], region={}, travel_minus_yaw={}, steepness={}, missed={}, sides={}, lattice_enough={}, check={})
    for i, d in enumerate(ax['diameter']):
        for j, v in enumerate(ax['speed']):
            k, p, e = f'{d} mm, {v} m/s', P[i, j], E[i, j]
            out['region'][k] = dict(share_at_least_90=r3((p >= .9).float().mean()), sure=r3((p - 1.96 * e >= .9).float().mean()), open=r3(((p - 1.96 * e < .9) & (p + 1.96 * e > .9)).float().mean()), median_error=r3(e.median()), largest_error=r3(e.max()))
            out['travel_minus_yaw'][k] = {str(q): spans(p[ax['pitch'].index(float(q))] >= .9, ax['al']) for q in (-5, 0, 2, 5, 10, 15, 20, 25, 30)}
            gp, ga = (p[2:] - p[:-2]).abs() / 2, (p[:, 2:] - p[:, :-2]).abs() / 2
            near = (p - .9).abs() < .1
            out['steepness'][k] = dict(per_deg_of_pitch_90_per_cent_quantile_at_the_border=r3(gp[near[1:-1]].quantile(.9)) if bool(near[1:-1].any()) else None, per_deg_of_al=r3(ga[near[:, 1:-1]].quantile(.9)) if bool(near[:, 1:-1].any()) else None)
    # nothing missed: random angles only (the last 1,000 of each set were random: they are not on the lattice)
    X, y = z1['X'], z1['success']
    rnd = ((X[:, 1] - N.P0) % 2 > 1e-3) & ((X[:, 2] - N.A0) % 2 > 1e-3)
    # a map without the random trials says what the lattice alone would have shown
    q = {}
    for i, d in enumerate(ax['diameter']):
        for j, v in enumerate(ax['speed']):
            w = (X[:, 0] == d) & (X[:, 3] == v)
            a, b = X[w & ~rnd][:, 1:3].to(N.DEV), y[w & ~rnd].to(N.DEV)
            p, e, _ = N.estimate(a, b, X[w & rnd][:, 1:3].to(N.DEV), m['bandwidths'][f'{d} mm, {v} m/s'])
            q.setdefault('p', []).append(p.cpu()), q.setdefault('y', []).append(y[w & rnd]), q.setdefault('x', []).append(X[w & rnd])
    p, t, x = (torch.cat(q[k]) for k in 'pyx')
    for lo, hi in ((0, .1), (.1, .3), (.3, .6), (.6, .8), (.8, .9), (.9, .95), (.95, 1.01)):
        w = (p >= lo) & (p < hi)
        c = wilson(t[w].sum(), torch.tensor(float(w.sum())))
        out['missed'][f'lattice says {lo} .. {min(hi, 1)}'] = dict(random_trials=int(w.sum()), expected=r3(p[w].mean()), grasped=r3(t[w].mean()), interval=[r3(v) for v in c])
    low = p < .3                                                             # islands: groups of random successes where the lattice sees nothing
    s = (x[:, None, 1:3] - x[None, :, 1:3]).abs()
    near = (s[..., 0] <= 3) & (s[..., 1] <= 3) & (x[:, None, 0] == x[None, :, 0]) & (x[:, None, 3] == x[None, :, 3])
    n, k = near.float().sum(1), (near.float() * t[None]).sum(1)
    out['missed']['places where the lattice says below 30 % and at least 4 random trials within 3 deg were mostly grasped'] = int((low & (n >= 4) & (k / n >= .7)).sum())
    # is the sign of al of no importance?
    Z = N.data('fine_first', 'fine_second')
    q = f(Z['X'][:, 0], Z['X'][:, 1], Z['X'][:, 2], Z['X'][:, 3])
    r = f(Z['X'][:, 0], Z['X'][:, 1], -Z['X'][:, 2], Z['X'][:, 3])
    df = (P - P.flip(-1))[..., :60]
    se = (E.square() + E.flip(-1).square()).sqrt()[..., :60]
    out['sides'] = dict(mean_difference_left_minus_right=r3(df.mean()), root_mean_square=r3(df.square().mean().sqrt()), expected_from_the_errors_alone=r3(se.square().mean().sqrt()), share_beyond_two_errors=r3((df.abs() > 1.96 * se).float().mean()), log_loss_own_side=r3(-(Z['success'] * q.clamp(.01, .99).log() + (1 - Z['success']) * (1 - q.clamp(.01, .99)).log()).mean()), log_loss_other_side=r3(-(Z['success'] * r.clamp(.01, .99).log() + (1 - Z['success']) * (1 - r.clamp(.01, .99)).log()).mean()))
    # which step would be enough? the map thinned out and joined by straight lines
    for st in (1, 2, 3, 5, 10, 20):
        ip = sorted({min(k, len(ax['pitch']) - 1) for k in range(0, len(ax['pitch']) + st, st)})
        ia = sorted({min(k, len(ax['al']) - 1) for k in range(0, len(ax['al']) + st, st)})
        g = object.__new__(Fine)
        g.axes, g.p = [f.axes[0], f.axes[1], f.axes[2][ip], f.axes[3][ia]], P[:, :, ip][..., ia]
        D_, V_, A_, B_ = torch.meshgrid(*f.axes, indexing='ij')
        h = g(D_.flatten(), A_.flatten(), B_.flatten(), V_.flatten()).view(P.shape)
        near = (P > .5) & (P < .97)
        out['lattice_enough'][f'{st} deg'] = dict(root_mean_square_at_the_border=r3((h - P)[near].square().mean().sqrt()), largest=r3((h - P).abs().max()), another_verdict_at_90=r3(((h >= .9) != (P >= .9)).float().mean()))
    try:
        checks(out, f)
    except FileNotFoundError:
        pass
    json.dump(out, open(HERE / 'results/fine.json', 'w'), indent=1)
    for k, v in out.items():
        if k != 'note':
            print('##', k), [print('  ', a, json.dumps(b)) for a, b in v.items()] if isinstance(v, dict) else print('  ', v)
    draw(m, out)


def checks(out, f):
    z = torch.load(HERE / 'cache/fine_check.pt', weights_only=False)
    X, k = z['X'].view(-1, 64, 4)[:, 0], z['success'].view(-1, 64).sum(1)
    p, n = k / 64, 64.
    q, e = f(*(X[:, i] for i in (0, 1, 2, 3))), f(*(X[:, i] for i in (0, 1, 2, 3)), error=True)
    c = Field()(X[:, 0], X[:, 1], X[:, 2], X[:, 3])                          # the coarse table (its own aims)
    part = torch.arange(len(X)) < 100
    for lab, w in (('a: tested diameters and speeds, other angles', part), ('b: new speed, tested diameter', ~part & torch.isin(X[:, 0], torch.tensor([30., 40., 50.]))), ('b: new diameter, tested speed', ~part & ~torch.isin(X[:, 0], torch.tensor([30., 40., 50.])) & torch.isin(X[:, 3], torch.tensor(N.SPEED))), ('b: new diameter and new speed', ~part & ~torch.isin(X[:, 0], torch.tensor([30., 40., 50.])) & ~torch.isin(X[:, 3], torch.tensor(N.SPEED))), ('b: all', ~part)):
        noise = (p[w] * (1 - p[w]) / (n - 1)).mean()
        s = lambda t: r3(((p[w] - t[w]).square().mean() - noise).clamp_min(0).sqrt())
        ok = torch.isfinite(c[w])
        out['check'][lab] = dict(points=int(w.sum()), error_without_the_noise=s(q), raw_error=r3((p[w] - q[w]).square().mean().sqrt()), noise_of_64_trials=r3(noise.sqrt()), mean_difference_measured_minus_map=r3((p[w] - q[w]).mean()), coarse_table_error=r3((((p[w] - c[w])[ok]).square().mean() - noise).clamp_min(0).sqrt()) if bool(ok.any()) else None, same_verdict_at_90=r3(((p[w] >= .9) == (q[w] >= .9)).float().mean()), coarse_same_verdict=r3(((p[w] >= .9) == (c[w] >= .9))[ok].float().mean()) if bool(ok.any()) else None,
                                 map_says_90_measured=[r3(p[w][q[w] >= .9].mean()), int((q[w] >= .9).sum())] if bool((q[w] >= .9).any()) else None, worst=r3((p[w] - q[w]).abs().max()))
    out['check_points'] = [dict(diameter=float(a[0]), pitch=r3(a[1]), al=r3(a[2]), speed=r3(a[3]), map=r3(b), measured=r3(d)) for a, b, d in zip(X, q, p)]


def draw(m, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    cm = LinearSegmentedColormap.from_list('b', ['#f3f4f6', '#a9c9ee', '#2a78d6', '#123a6b'])
    P, E, ax_ = m['p'], m['error'], m['axes']
    A, B = torch.tensor(ax_['al']), torch.tensor(ax_['pitch'])
    for name, V, lab in (('map', P, 'Success [%], smoothed. Orange line: 90 %; dashed: 90 % at the lower / upper end of the 95 % interval'), ('error', E, 'Standard error of the estimate [% points]')):
        fig, ax = plt.subplots(3, 5, figsize=(16.5, 9), sharex=True, sharey=True)
        for i, d in enumerate(ax_['diameter']):
            for j, v in enumerate(ax_['speed']):
                z = ax[i, j]
                im = z.pcolormesh(A, B, 100 * V[i, j], cmap=cm, vmin=0, vmax=100 if name == 'map' else 10, shading='nearest', rasterized=True)
                if name == 'map':
                    z.contour(A, B, P[i, j], levels=[.9], colors='#eb6834', linewidths=1.8)
                    for s in (-1.96, 1.96):
                        z.contour(A, B, P[i, j] + s * E[i, j], levels=[.9], colors='#eb6834', linewidths=.7, linestyles='--')
                z.set_title(f'{v} m/s', fontsize=10) if i == 0 else None
                z.set_ylabel(f'{d} mm\nPitch [deg]') if j == 0 else None
                z.set_xlabel('direction of travel - yaw [deg]', fontsize=9) if i == 2 else None
                z.set_xticks(range(-60, 61, 20)), z.set_yticks(range(-15, 31, 5)), z.tick_params(labelsize=8)
                [s.set_visible(False) for s in z.spines.values()]
        fig.colorbar(im, ax=ax, shrink=.6, pad=.01)
        fig.suptitle(f'{lab}. {m["trials"]} trials, new gripper model, simulation', y=.94, fontsize=11)
        fig.savefig(HERE / f'results/figures/fine_{name}.png', dpi=115, bbox_inches='tight'), plt.close(fig)
    # borders over the speed
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.4), sharey=True)
    for z, d, i in zip(ax, ax_['diameter'], range(3)):
        for j, (v, c) in enumerate(zip(ax_['speed'], ('#c9ddf4', '#8fb9e8', '#2a78d6', '#1b57a0', '#0d2f5c'))):
            z.contour(A, B, P[i, j], levels=[.9], colors=c, linewidths=1.9)
            z.plot([], [], color=c, lw=1.9, label=f'{v} m/s')
        z.set_title(f'{d} mm'), z.set_xlabel('direction of travel - yaw [deg]'), z.grid(alpha=.25), z.spines[['top', 'right']].set_visible(False)
    ax[0].set_ylabel('Pitch [deg]'), ax[0].legend(frameon=False, fontsize=8, loc='lower left')
    fig.suptitle('Border of 90 % success', y=.99)
    fig.tight_layout(), fig.savefig(HERE / 'results/figures/fine_border.png', dpi=115), plt.close(fig)
    if 'check_points' in out:
        fig, ax = plt.subplots(1, 2, figsize=(10, 4.8), sharey=True)
        for z, (a, b), lab in zip(ax, ((0, 100), (100, 200)), ('Other angles, tested speeds and diameters', 'New speeds (0.6, 0.85, 1.1 m/s) or diameters (35, 45 mm)')):
            q = out['check_points'][a:b]
            z.plot([0, 100], [0, 100], color='#6b7280', lw=1)
            y = [100 * c['measured'] for c in q]
            z.errorbar([100 * c['map'] for c in q], y, yerr=[196 * math.sqrt(max(c['measured'] * (1 - c['measured']), .01) / 64) for c in q], fmt='o', ms=4, color='#2a78d6', ecolor='#a9c9ee', lw=1)
            z.set_title(lab, fontsize=10), z.set_xlabel('map [%]'), z.grid(alpha=.25), z.spines[['top', 'right']].set_visible(False), z.axhline(90, color='#eb6834', lw=.8, ls=':'), z.axvline(90, color='#eb6834', lw=.8, ls=':')
        ax[0].set_ylabel('measured, 64 new trials [%]')
        fig.tight_layout(), fig.savefig(HERE / 'results/figures/fine_check.png', dpi=115), plt.close(fig)
