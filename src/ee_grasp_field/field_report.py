"""Results of field.py -> results/field.json, cache/field_table.pt, figures"""
import json
import math

import torch

from . import HERE
from . import field as F
from . import sim as S

NEW = 'v040'
r3 = lambda v: round(float(v), 3)
q3 = lambda x: [r3(v) for v in x[torch.isfinite(x)].float().quantile(torch.tensor([.1, .5, .9]))] if bool(torch.isfinite(x).any()) else None


def wilson(k, n, z=1.96):
    p, c = k / n, 1 + z * z / n
    h = z * (p * (1 - p) / n + z * z / (4 * n * n)).clamp_min(0).sqrt() / c
    return (p + z * z / (2 * n)) / c - h, (p + z * z / (2 * n)) / c + h


def load(names):
    """Trials of several files as one table; what every trial was is kept."""
    Z = [torch.load(HERE / f'cache/{n}.pt', weights_only=False) for n in names if (HERE / f'cache/{n}.pt').exists()]
    keys = [k for k in Z[0] if torch.is_tensor(Z[0][k])]
    return {k: torch.cat([z[k].float() for z in Z]) for k in keys} | dict(diameter=torch.cat([torch.full((len(z['pitch']),), float(z['diameter'])) for z in Z]))


def grid(X):
    """-> successes, trials [diameter, pitch, al, speed]"""
    ax = (F.DIAMETERS, F.PITCH, F.ALONG, F.SPEED)
    i = torch.zeros(len(X['pitch']), dtype=torch.long)
    for v, g in zip((X['diameter'], X['pitch'], X['al'], X['speed']), ax):
        i = i * len(g) + (v[:, None] - torch.tensor(g, dtype=torch.float32)).abs().argmin(1)
    n = [len(g) for g in ax]
    f = lambda w: torch.zeros(math.prod(n)).index_add_(0, i, w).view(n)
    return f(X['success']), f(torch.ones(len(i))), f((X['why'] == 1).float())


def whys(X, m):
    return {S.WHY[k]: r3((X['why'][m] == k).float().mean()) for k in range(7) if int((X['why'][m] == k).sum())}


def report():
    A = {g: load([f'field_{g}_{d}' for d in F.DIAMETERS] + ([f'field_{g}_{d}_edge' for d in F.DIAMETERS] if g == NEW else [])) for g in (NEW, 'old')}
    base = {g: load([f'field_{g}_{d}' for d in F.DIAMETERS]) for g in (NEW, 'old')}
    P, N, LO, out = {}, {}, {}, dict(note=F.__doc__, source='simulation; provisional friction, control and delay', trials={g: len(X['pitch']) for g, X in A.items()}, by_speed={}, by_diameter_and_speed={}, region={}, along={}, pitch={}, why={}, times={}, object={}, edge={}, offset={}, wide={})
    T = {}
    for g, X in A.items():
        k, n, t = grid(X)
        P[g], N[g], T[g] = torch.where(n >= 16, k / n.clamp_min(1), torch.nan), n, t / n.clamp_min(1)
        LO[g] = wilson(k, n.clamp_min(1))[0]
    X = load([f'aimed_{NEW}_{d}{e}' for d in F.DIAMETERS for e in ('', '_edge')])      # slanting ways with their own aim; straight ones from above
    k, n, t = grid(X)
    z = F.ALONG.index(0)
    P['aimed'], N['aimed'], T['aimed'] = torch.where(n >= 16, k / n.clamp_min(1), torch.nan), n.clone(), t / n.clamp_min(1)
    LO['aimed'] = wilson(k, n.clamp_min(1))[0]
    for q in (P, N, T, LO):
        q['aimed'][:, :, z] = q[NEW][:, :, z]
    out['trials']['aimed'], out['aim_mm'] = len(X['pitch']), {f'{d} mm': F.best_aim(NEW, d) for d in F.DIAMETERS}
    q = 'aimed'
    out['region'][q] = {str(d): {str(v): dict(cells_at_least_90=int((P[q][a, ..., i] >= .9).sum()), of=len(F.PITCH) * len(F.ALONG), sure=int(((P[q][a, ..., i] >= .9) & (LO[q][a, ..., i] >= .8)).sum())) for i, v in enumerate(F.SPEED)} for a, d in enumerate(F.DIAMETERS)}
    out['along'][q] = {str(d): {str(v): {str(p): [int(F.ALONG[j]) for j in range(len(F.ALONG)) if P[q][a, b, j, i] >= .9] for b, p in enumerate(F.PITCH)} for i, v in enumerate(F.SPEED)} for a, d in enumerate(F.DIAMETERS)}
    out['times']['aimed, |al| >= 20'] = {f'{d} mm': dict(beam_to_both_fingers_s=q3((X['t_both'] - X['t_ir'])[(X['success'] > 0) & (X['diameter'] == d)]), beam_to_hold_s=q3((X['t_hold'] - X['t_ir'])[(X['success'] > 0) & (X['diameter'] == d)])) for d in F.DIAMETERS}
    torch.save(dict(p=P, n=N, low=LO, table=T, axes=dict(diameter=F.DIAMETERS, pitch=F.PITCH, al=F.ALONG, speed=F.SPEED)), HERE / 'cache/field_table.pt')
    for g in A:
        k, n, _ = grid(base[g])                                              # rates over the whole grid: only the even base grid, not the extra trials at the border
        out['by_speed'][g] = {str(v): r3((k / n)[..., i].mean()) for i, v in enumerate(F.SPEED)}
        out['by_diameter_and_speed'][g] = {str(d): {str(v): r3((k / n)[a, ..., i].mean()) for i, v in enumerate(F.SPEED)} for a, d in enumerate(F.DIAMETERS)}
        out['region'][g] = {str(d): {str(v): dict(cells_at_least_90=int((P[g][a, ..., i] >= .9).sum()), of=len(F.PITCH) * len(F.ALONG), sure=int(((P[g][a, ..., i] >= .9) & (LO[g][a, ..., i] >= .8)).sum())) for i, v in enumerate(F.SPEED)} for a, d in enumerate(F.DIAMETERS)}
        out['along'][g] = {str(d): {str(v): {str(p): [int(F.ALONG[j]) for j in range(len(F.ALONG)) if P[g][a, b, j, i] >= .9] for b, p in enumerate(F.PITCH)} for i, v in enumerate(F.SPEED)} for a, d in enumerate(F.DIAMETERS)}
        X = base[g]
        out['why'][g] = {f'{d} mm': whys(X, X['diameter'] == d) for d in F.DIAMETERS} | {f'pitch {p}': whys(X, X['pitch'] == p) for p in F.PITCH} | {f'al {a}': whys(X, X['al'] == a) for a in F.ALONG} | {f'{v} m/s': whys(X, X['speed'] == v) for v in F.SPEED}
        ok = X['success'] > 0
        out['times'][g] = {f'{d} mm': dict(beam_to_command_s=q3((X['t_close'] - X['t_ir'])[ok & (X['diameter'] == d)]), beam_to_first_finger_s=q3((X['t_one'] - X['t_ir'])[ok & (X['diameter'] == d)]), beam_to_both_fingers_s=q3((X['t_both'] - X['t_ir'])[ok & (X['diameter'] == d)]), beam_to_hold_s=q3((X['t_hold'] - X['t_ir'])[ok & (X['diameter'] == d)]), way_of_the_gripper_from_beam_to_hold_mm=q3((1000 * (X['t_hold'] - X['t_ir']) * X['speed'])[ok & (X['diameter'] == d)]), slowest_share_of_the_speed=q3((X['slowest'] / X['speed'])[ok & (X['diameter'] == d)])) for d in F.DIAMETERS}
    # the object, inside of one diameter: only trials of cells in which it is neither sure nor hopeless
    X = A[NEW]
    k, n, _ = grid(X)
    p = (k / n.clamp_min(1))
    ix = [(X[a][:, None] - torch.tensor(b, dtype=torch.float32)).abs().argmin(1) for a, b in (('diameter', F.DIAMETERS), ('pitch', F.PITCH), ('al', F.ALONG), ('speed', F.SPEED))]
    mid = (p[tuple(ix)] > .2) & (p[tuple(ix)] < .97)
    for d in F.DIAMETERS:
        o = out['object'][f'{d} mm'] = dict(trials=int((mid & (X['diameter'] == d)).sum()))
        for q in ('h', 'm', 'mu', 'depth'):
            w = mid & (X['diameter'] == d)
            c = X[q][w].quantile(torch.tensor([1 / 3, 2 / 3]))
            o[{'h': 'height', 'm': 'mass', 'mu': 'friction of the object', 'depth': 'distance to the edge'}[q]] = dict(limits=[r3(v) for v in c], success_low_middle_high=[r3(X['success'][w & s].mean()) for s in (X[q] <= c[0], (X[q] > c[0]) & (X[q] <= c[1]), X[q] > c[1])])
    # yaw against the edge (0: straight into the table): does it matter for the gripper alone?
    X = base[NEW]
    for lab, q in (('yaw of the gripper', 'yaw_to_edge'), ('direction of travel', 'travel_to_edge')):
        y = X[q].abs() * 180 / math.pi
        w = X['al'].abs() <= 20
        out['edge'][lab] = {f'{a} .. {a + 45} deg': dict(success=r3(X['success'][w & (y >= a) & (y < a + 45)].mean()), table=r3((X['why'][w & (y >= a) & (y < a + 45)] == 1).float().mean()), n=int((w & (y >= a) & (y < a + 45)).sum())) for a in (0, 45, 90, 135)}
    for d in F.DIAMETERS:
        f = HERE / f'cache/offset_{NEW}_{d}.pt'
        if f.exists():
            z = torch.load(f, weights_only=False)
            r, c = z['success'].float().view(len(z['cells']), z['n']).mean(1), len(F.OFF)
            s, u = r[:c * len(F.SIDE)].view(c, -1), r[c * len(F.SIDE):].view(c, -1)
            room = 1000 * (.034388 + .0015 - d / 2000)
            out['offset'][f'{d} mm'] = dict(free_room_mm=round(room, 1), side_mm=[round(room * v, 1) for v in F.SIDE], up_mm=[round(1000 * v) for v in F.UP], cells={f'pitch {a}, al {b}, {v} m/s': dict(side=[r3(q) for q in s[i]], up=[r3(q) for q in u[i]]) for i, (a, b, v) in enumerate(F.OFF)})
    for d in (20, 25, 55, 60, 65):
        f = HERE / f'cache/wide_{NEW}_{d}.pt'
        if f.exists():
            z = torch.load(f, weights_only=False)
            r = z['success'].float().view(len(F.ALONG), 2, -1).mean(2)
            out['wide'][f'{d} mm'] = dict(free_room_each_side_mm=round(1000 * (.034388 + .0015) - d / 2, 1), al=list(F.ALONG), at_05=[r3(v) for v in r[:, 0]], at_10=[r3(v) for v in r[:, 1]], why=whys({k: v.float() if torch.is_tensor(v) else v for k, v in z.items()}, torch.ones(len(z['why']), dtype=torch.bool)))
    out['new minus old, same trials'] = {}
    for v in F.SPEED:
        w = base[NEW]['speed'] == v
        a, b = base[NEW]['success'][w], base['old']['success'][w]
        out['new minus old, same trials'][f'{v} m/s'] = dict(new=r3(a.mean()), old=r3(b.mean()), only_new=int((a > b).sum()), only_old=int((a < b).sum()), n=int(w.sum()))
    json.dump(out, open(HERE / 'results/field.json', 'w'), indent=1)
    for k in out:
        if k not in ('note', 'source'):
            print('##', k), [print('  ', a, json.dumps(b)) for a, b in out[k].items()]
    figures(P, N, out)


def figures(P, N, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    cm = LinearSegmentedColormap.from_list('b', ['#f3f4f6', '#a9c9ee', '#2a78d6', '#123a6b'])
    cm.set_bad('#ffffff')
    for g, lab in (('aimed', 'new gripper model, slanting ways aimed beside the object'), (NEW, 'new gripper model (0.40 m/s per finger), TCP passes through the object'), ('old', 'old gripper model (0.10 m/s per finger), TCP passes through the object')):
        fig, ax = plt.subplots(3, 5, figsize=(16, 9), sharex=True, sharey=True)
        for a, d in enumerate(F.DIAMETERS):
            for i, v in enumerate(F.SPEED):
                z, p, n = ax[a, i], P[g][a, ..., i], N[g][a, ..., i]
                im = z.imshow(p.numpy(), origin='lower', cmap=cm, vmin=0, vmax=1, aspect='auto')
                for b in range(len(F.PITCH)):
                    for j in range(len(F.ALONG)):
                        q = float(p[b, j])
                        z.text(j, b, '?' if q != q else f'{100 * q:.0f}', ha='center', va='center', fontsize=7.5, color='white' if q > .55 else '#374151', fontweight='bold' if q >= .9 else 'normal')
                        if q >= .9:
                            z.add_patch(plt.Rectangle((j - .47, b - .47), .94, .94, fill=False, ec='#eb6834', lw=1.3))
                z.set_xticks(range(len(F.ALONG)), F.ALONG, fontsize=8), z.set_yticks(range(len(F.PITCH)), F.PITCH, fontsize=8), z.tick_params(length=0)
                [s.set_visible(False) for s in z.spines.values()]
                z.set_title(f'{v} m/s', fontsize=10) if a == 0 else None
                z.set_ylabel(f'{d} mm\nPitch [deg]') if i == 0 else None
                z.set_xlabel('direction of travel - yaw [deg]', fontsize=8.5) if a == 2 else None
        fig.suptitle(f'Grasps that succeed [%], {lab}. Orange: at least 90 %. {int(N[g].min())} .. {int(N[g].max())} trials per cell, simulation', y=.995)
        fig.tight_layout(), fig.savefig(HERE / f'results/figures/field_{"centred" if g == NEW else g}.png', dpi=115), plt.close(fig)
    # diameter x speed
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.6))
    for z, g, lab in zip(ax, ('old', NEW), ('old model', 'new model')):
        m = torch.tensor([[out['by_diameter_and_speed'][g][str(d)][str(v)] for v in F.SPEED] for d in F.DIAMETERS])
        z.imshow(m, origin='lower', cmap=cm, vmin=0, vmax=1, aspect='auto')
        [z.text(j, i, f'{100 * float(m[i, j]):.0f}', ha='center', va='center', color='white' if m[i, j] > .55 else '#374151') for i in range(3) for j in range(5)]
        z.set_xticks(range(5), F.SPEED), z.set_yticks(range(3), F.DIAMETERS), z.set_title(f'{lab}: mean over all pitches and directions [%]', fontsize=10), z.set_xlabel('speed [m/s]'), z.set_ylabel('diameter [mm]'), z.tick_params(length=0)
        [s.set_visible(False) for s in z.spines.values()]
    fig.tight_layout(), fig.savefig(HERE / 'results/figures/diameter_speed.png', dpi=120), plt.close(fig)
    if out['offset']:
        fig, ax = plt.subplots(2, 4, figsize=(16, 6.6), sharey=True)
        for i, c in enumerate(k for k in next(iter(out['offset'].values()))['cells'] if 'al 0' in k):
            for d, col in zip(F.DIAMETERS, ('#1baf7a', '#2a78d6', '#eb6834')):
                o = out['offset'][f'{d} mm']
                ax[0, i].plot(o['side_mm'], [100 * v for v in o['cells'][c]['side']], color=col, marker='o', ms=4, lw=2, label=f'{d} mm')
                ax[1, i].plot(o['up_mm'], [100 * v for v in o['cells'][c]['up']], color=col, marker='o', ms=4, lw=2)
            ax[0, i].set_title(c, fontsize=10), ax[0, i].set_xlabel('beside the middle [mm]'), ax[1, i].set_xlabel('higher than usual [mm]')
        for z in ax.flat:
            z.axhline(90, color='#6b7280', lw=.8, ls=':'), z.grid(alpha=.25), z.spines[['top', 'right']].set_visible(False), z.set_ylim(0, 104)
        ax[0, 0].legend(frameon=False), ax[0, 0].set_ylabel('success [%]'), ax[1, 0].set_ylabel('success [%]')
        fig.tight_layout(), fig.savefig(HERE / 'results/figures/offset.png', dpi=115), plt.close(fig)
