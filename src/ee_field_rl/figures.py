"""Figures and films of the short check, drawn from what the simulator recorded (cache/round_V*.pt, cache/again.pt): python -m ee_field_rl.figures      No simulator. Films: top and side view, half of real time around the grasp."""
import math

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from . import config as F
from .check_report import read

import gripper as G
import pose as P

D, OUT, BLUE, ORANGE, GREEN, INK = math.pi / 180, F.RESULTS / 'figures', '#2a78d6', '#eb6834', '#1baf7a', '#374151'


def clean(ax):
    ax.grid(alpha=.25), ax.spines[['top', 'right']].set_visible(False)


def summary():
    a, b = read('round_V0'), read('round_V1')
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.4), layout='constrained')
    f = b['fine']
    z = ax[0, 0]
    z.scatter(b['alpha'][f] / D, b['grasp'][f, 4] / D, s=5, alpha=.35, color=BLUE, label='V1')
    z.plot([0], [0], 's', color=ORANGE, ms=9, label='V0: always here')
    z.set_xlabel('direction of travel - yaw at the grasp [deg]'), z.set_ylabel('pitch at the grasp [deg]'), z.legend(loc='upper right'), z.set_title('Orientations of the untrained policies')
    z = ax[0, 1]
    e = np.linspace(.0, 1.6, 33)
    for q, c, n in ((a, ORANGE, 'V0'), (b, BLUE, 'V1')):
        z.hist(q['judged']['v_hold'][q['got']], e, histtype='step', lw=2, color=c, label=n)
    z.set_xlabel('speed when the hold is confirmed [m/s]'), z.set_ylabel('motions'), z.legend(), z.set_title('Speed')
    z = ax[0, 2]
    for q, c, n in ((a, ORANGE, 'V0'), (b, BLUE, 'V1')):
        k = q['closed']
        for w, l in (('beam', '-'), ('both', '--'), ('shut', ':')):
            t = np.sort((q['judged'][w][k] - 1 - 100 * q['tg'][k]).numpy() * 10)
            z.plot(t, np.linspace(0, 100, len(t)), l, color=c, lw=1.8, label=f'{n} ' + dict(beam='beam', both='both fingers touch', shut='fingers still')[w])
    z.set_xlim(-260, 220), z.set_xlabel('time against the planned grasp [ms]'), z.set_ylabel('motions [%]'), z.legend(fontsize=8), z.set_title('When things happen')
    z = ax[1, 0]
    d = np.array([.03, .035, .04, .045, .0501])
    for m, (q, c, n) in enumerate(((a, ORANGE, 'V0'), (b, BLUE, 'V1'))):
        r = [[float(q[w][q['fine'] & (q['d'] >= x) & (q['d'] < y)].float().mean()) * 100 for x, y in zip(d, d[1:])] for w in ('held', 'got', 'flow')]
        x = np.arange(4) + (m - .5) * .38
        z.bar(x, r[0], .34, color=c, alpha=.25), z.bar(x, r[1], .34, color=c, alpha=.45), z.bar(x, r[2], .34, color=c, label=n)
    z.set_xticks(range(4), ['30-35', '35-40', '40-45', '45-50']), z.set_xlabel('diameter [mm]'), z.set_ylabel('motions that were run [%]'), z.legend(loc='lower right'), z.set_title('Held once (pale), to the end, and no stop (full)')
    z = ax[1, 1]
    e = np.linspace(0, 1, 41)
    for q, c, n in ((a, ORANGE, 'V0'), (b, BLUE, 'V1')):
        z.hist(q['said'][q['fine'] & q['trusted']], e, histtype='step', lw=2, color=c, label=n)
    z.set_yscale('log'), z.axvline(.9, color=INK, lw=1, ls=':'), z.set_xlabel('success that the field predicts'), z.set_ylabel('motions'), z.legend(loc='upper left'), z.set_title('V2 charges only left of 0.9')
    z = ax[1, 2]
    N, c_ = 8192, 91
    i = torch.arange(N)
    far = torch.maximum((i // c_ - (math.ceil(N / c_) - 1) / 2).abs(), (i % c_ - (c_ - 1) / 2).abs()) * 4.
    for m, (q, c, n) in enumerate(((a, ORANGE, 'V0'), (b, BLUE, 'V1'))):
        w, ok = far[m * 4096:(m + 1) * 4096], q['fine'] & (q['judged']['why'] == 0)
        x, y, s = [], [], []
        for lo, hi in ((0, 64), (64, 96), (96, 128), (128, 160), (160, 190)):
            k = ok & (w >= lo) & (w < hi)
            r = float((~q['got'][k]).float().mean())
            x.append((lo + hi) / 2 + 2 * m), y.append(100 * r), s.append(196 * (r * (1 - r) / int(k.sum())) ** .5)
        z.errorbar(x, y, s, color=c, marker='o', lw=2, capsize=3, label=n)
    z.axvline(128, color=INK, lw=1, ls=':'), z.set_xlabel('distance of the lane from the origin of the simulator [m]'), z.set_ylabel('held, then judged as lost [%]'), z.legend(loc='upper left'), z.set_title('Judged as lost (mostly short breaks of the contact)')
    [clean(q) for q in ax.flat]
    fig.savefig(OUT / 'check.png', dpi=105), plt.close(fig)


def pick():
    """The motion nearest to the middle of its group, not the prettiest."""
    z = torch.load(F.CACHE / 'again.pt', weights_only=False)
    z = {k: v.detach() if torch.is_tensor(v) else {q: x.detach() for q, x in v.items()} for k, v in z.items()}
    j, r, s = z['judged'], z['rows'], z['scene']
    import main5 as M5
    side = M5.side_of({k: v for k, v in s.items()})
    ok = j['held_after'].bool() & (j['slowest'] >= .2) & (j['turn'] <= 90)
    al, v, V1 = z['alpha'].abs() / D, j['v_hold'], r[:, 0] == 1
    around = torch.zeros(len(r), dtype=torch.bool)
    for m in (0, 1):
        i = (r[:, 0] == m).nonzero()[:, 0]
        around[i[-20:]] = True                                               # check.again puts them last
    g = dict(V0_usual=~V1 & ok & ~around, V1_slanting=V1 & ok & (al > 30) & (v > .7), V1_from_behind=V1 & ok & around, V1_lost_later=V1 & (r[:, 2] == 1) & ~j['held_after'].bool() & j['held_once'].bool())
    out = {}
    for k, m in g.items():
        i = m.nonzero()[:, 0]
        x = torch.stack((al[i] / 20, v[i] / .3, z['ticks'][i] / 300.), 1)
        out[k] = int(i[(x - x.median(0).values).square().sum(1).argmin()])
    return z, out


def outline(X, p, q):
    """Points of the gripper [K, 3] by part, for the hulls."""
    w = P.gripper_points(X, p[None], q[None])[0]
    return [w[m].numpy() for m in (X.s1 + X.s2 == 0, X.s1 != 0, X.s2 != 0)]


def hull(p):
    from scipy.spatial import ConvexHull
    return p[ConvexHull(p).vertices]


def still(z, picks):
    S, s, j = z['series'], z['scene'], z['judged']
    fig, ax = plt.subplots(len(picks), 3, figsize=(16, 4.1 * len(picks)), layout='constrained', gridspec_kw=dict(width_ratios=[1.1, 1, 1.25]))
    for a, (name, i) in zip(ax, picks.items()):
        e, b = int(z['ticks'][i]), int(j['beam'][i])
        p, o, t = S['p'][i, :e].numpy(), S['obj'][i, :e].numpy(), .01 * np.arange(1, e + 1)
        c, sn = math.cos(s['tyaw'][i]), math.sin(s['tyaw'][i])
        tab = np.array([[x * s['half'][i, 0], y * s['half'][i, 1]] for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1))]) @ np.array([[c, sn], [-sn, c]]) + s['centre'][i].numpy()
        a[0].fill(*tab.T, color='#e5e7eb'), a[0].plot(*p[:, :2].T, color=BLUE, lw=1.8), a[0].plot(*s['obj'][i, :2], 'o', color=GREEN, ms=6), a[0].plot(*p[0, :2], 's', color=INK, ms=6), a[0].plot(*s['region'][i], 'x', color=ORANGE, ms=8, mew=2)
        for k in range(0, e, 40):
            a[0].arrow(*p[k, :2], .16 * math.cos(p[k, 3]), .16 * math.sin(p[k, 3]), width=.004, head_width=.04, color=ORANGE, lw=0)
        a[0].set_aspect('equal'), a[0].set_title(f'{name}: from above (arrows: yaw)', fontsize=10), a[0].set_xlabel('x [m]'), a[0].set_ylabel('y [m]')
        w = slice(max(b - 60, 0), min(b + 90, e))
        way = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1))]
        a[1].plot(way[w] - way[b], 1000 * (p[w, 2] - float(s['top'][i])), color=BLUE, lw=2, label='TCP'), a[1].plot(way[w] - way[b], 1000 * (o[w, 2] - float(s['top'][i])), color=GREEN, lw=2, label='middle of the object'), a[1].axhline(0, color=INK, lw=1)
        a[1].set_xlabel('way of the gripper, 0: beam [m]'), a[1].set_ylabel('height above the board [mm]'), a[1].legend(fontsize=8), a[1].set_title('from the side, around the grasp', fontsize=10)
        v = np.linalg.norm(S['v'][i, :e, :2].numpy(), axis=1)
        a[2].plot(t, v, color=BLUE, label='speed [m/s]'), a[2].plot(t, p[:, 4] / D / 30, color=ORANGE, label='pitch / 30 deg'), a[2].plot(t, np.linalg.norm(z['jref'][i, :e, :3].numpy(), axis=1) / 20, color='#9ca3af', lw=1, label='jerk / 20 m/s3'), a[2].fill_between(t, 0, S['held'][i, :e].numpy() * .08, color=GREEN, lw=0, label='object held')
        a[2].axvline(.01 * b, color=INK, lw=1, ls=':'), a[2].axhline(.2, color=INK, lw=.8, ls='--'), a[2].set_xlabel('time [s] (dotted: beam, dashed: 0.2 m/s)'), a[2].legend(fontsize=8, ncols=2)
        a[2].set_title(f'{1000 * float(s["d"][i]):.0f} mm, travel - yaw {float(z["alpha"][i]) / D:.0f} deg, hold at {float(j["v_hold"][i]):.2f} m/s, slowest {float(j["slowest"][i]):.2f}', fontsize=10)
        [clean(q) for q in a]
    fig.savefig(OUT / 'motions.png', dpi=100), plt.close(fig)


def film(z, name, i):
    import imageio.v2 as imageio
    S, s, j = z['series'], z['scene'], z['judged']
    X, e, b = G.GripperPoints('cpu'), int(z['ticks'][i]), int(j['beam'][i])
    top, (cx, cy) = float(s['top'][i]), s['obj'][i, :2].tolist()
    c, sn = math.cos(s['tyaw'][i]), math.sin(s['tyaw'][i])
    tab = np.array([[x * s['half'][i, 0], y * s['half'][i, 1]] for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]) @ np.array([[c, sn], [-sn, c]]) + s['centre'][i].numpy()
    head = math.atan2(float(S['v'][i, b, 1]), float(S['v'][i, b, 0]))       # side view: across the direction of travel at the beam
    f = np.array([math.cos(head), math.sin(head)])
    P0, r = S['p'][i, :e, :2].numpy(), float(s['d'][i]) / 2
    ticks = [*range(0, max(b - 40, 0), 4), *range(max(b - 40, 0), min(b + 60, e)), *range(min(b + 60, e), min(e + 60, S['p'].shape[1]), 4)]      # real time (25 a second), a quarter of it around the grasp
    w = imageio.get_writer(OUT.parent / f'videos/{name}.mp4', fps=25, codec='libx264', macro_block_size=8, ffmpeg_params=['-crf', '22', '-preset', 'veryfast'])
    fig, ax = plt.subplots(1, 3, figsize=(16, 5.6), dpi=80)
    fig.subplots_adjust(left=.04, right=.99, top=.86, bottom=.09, wspace=.12)
    lo, hi = np.minimum(P0.min(0), tab.min(0)) - .2, np.maximum(P0.max(0), tab.max(0)) + .2
    for k in ticks:
        p, q, o = S['p'][i, k], S['q'][i, k], S['obj'][i, k].numpy()
        parts = outline(X, p, q)
        held = bool(S['held'][i, k])
        for a in ax:
            a.clear(), a.grid(alpha=.2)
        ax[0].fill(*tab.T, color='#e5e7eb'), ax[0].plot(*P0[:k + 1].T, color=BLUE, lw=1.5), ax[0].plot(*s['region'][i], 'x', color=ORANGE, ms=9, mew=2)
        ax[1].fill(*tab.T, color='#e5e7eb'), ax[2].axhspan(-60, 0, color='#e5e7eb')
        for m, g in enumerate(parts):
            col = ('#6b7280', BLUE, BLUE)[m]
            h = hull(g[:, :2])
            for a in ax[:2]:
                a.fill(*h.T, color=col, alpha=.75, lw=0)
            h = hull(np.c_[(g[:, :2] - [cx, cy]) @ f, 1000 * (g[:, 2] - top)])
            ax[2].fill(*h.T, color=col, alpha=.6, lw=0)
        g = np.linspace(0, 2 * math.pi, 40)
        for a in ax[:2]:
            a.fill(o[0] + r * np.cos(g), o[1] + r * np.sin(g), color=GREEN if held else '#f59e0b')
        x, h_ = float((o[:2] - [cx, cy]) @ f), 500 * float(s['h'][i])
        ax[2].fill([x - r, x + r, x + r, x - r], 1000 * (o[2] - top) + np.array([-h_, -h_, h_, h_]), color=GREEN if held else '#f59e0b', alpha=.8)
        ax[0].set_xlim(lo[0], hi[0]), ax[0].set_ylim(lo[1], hi[1]), ax[0].set_aspect('equal', 'datalim'), ax[0].set_title('from above')
        m = p[:2].numpy()
        ax[1].set_xlim(m[0] - .22, m[0] + .22), ax[1].set_ylim(m[1] - .22, m[1] + .22), ax[1].set_aspect('equal'), ax[1].set_title('from above, moves with the gripper')
        x = float((m - [cx, cy]) @ f)
        ax[2].set_xlim(x - .22, x + .22), ax[2].set_ylim(1000 * (float(p[2]) - top) - 220, 1000 * (float(p[2]) - top) + 220), ax[2].set_title('from the side, height above the board [mm]')
        fig.suptitle(f'{name.replace("_", " ")}    t {0.01 * (k + 1):5.2f} s    speed {float(S["v"][i, k, :2].norm()):.2f} m/s    pitch {float(p[4]) / D:+.0f} deg    {("open", "closing", "closed")[int(S["state"][i, k])]}{", object held" if held else ""}{"    (slow motion)" if b - 40 <= k < b + 60 else ""}', fontsize=13)
        fig.canvas.draw()
        w.append_data(np.asarray(fig.canvas.buffer_rgba())[..., :3])
    w.close(), plt.close(fig)


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True), (F.RESULTS / 'videos').mkdir(exist_ok=True)
    import sys
    summary()
    if 'summary' in sys.argv:
        sys.exit()
    z, picks = pick()
    still(z, picks)
    for k, i in picks.items():
        film(z, k, i)
        print('FILM', k, i, [round(float(v), 2) for v in (z['alpha'][i] / D, z['judged']['v_hold'][i], z['scene']['d'][i] * 1000)], flush=True)
