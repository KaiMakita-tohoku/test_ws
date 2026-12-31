"""Where the gripper can grasp AND a whole-body pose exists: tables of ee_whole_body/parallel.py (static poses, URDF, collision-free, limits; one straight edge) with the table of field.py.

  python -m ee_grasp_field.common      -> results/common.json, figures/{reach,common,ways,around}.png
Yaw to the edge: 0 = straight into the table, +-90 along it. A pose is static: no statement about a motion; counts and rates are never multiplied. Not found is not 'impossible'."""
import json
import math

import torch

from . import HERE, WHOLE
from .lookup import Field

CONDS = {'P15': 'base within 15 deg of the edge', 'P30': 'within 30 deg', 'free': 'any heading'}
r3 = lambda v: round(float(v), 3)


def tables():
    from ee_whole_body import parallel as A
    G, C = (torch.load(WHOLE / f'cache/parallel_{n}.pt', weights_only=False) for n in ('poses', 'carry'))
    return A, G, C


def report():
    A, G, C = tables()
    f = Field()
    yaws, pit = torch.tensor(A.YAWS, dtype=torch.float32), torch.tensor(A.PITCHES, dtype=torch.float32)
    use = [k for k, p in enumerate(A.PITCHES) if p >= -15]                   # pitches with physical trials
    names, there = list(A.CONDS), G['count'] > 0                             # [pitch, board, depth, yaw, heading of the base]
    drawn = G['drawn']
    out = dict(note=__doc__, poses_checked=int(drawn[..., names.index('free')].sum()), thin_cells={c: r3((drawn[use][..., names.index(c)] < 30).float().mean()) for c in CONDS}, reach={}, by_board_and_depth={}, common={}, along_the_edge={}, freedom={})
    for c in CONDS:
        i = names.index(c)
        out['reach'][c] = {str(A.PITCHES[k]): r3(there[k, ..., i].float().mean()) for k in range(len(pit))}
        out['by_board_and_depth'][c] = {f'{t} m': {f'{d} m': r3(there[use][:, a, b, :, i].float().mean()) for b, d in enumerate(A.DEPTHS)} for a, t in enumerate(A.TOPS)}
    # graspable whatever the direction of travel, straight ahead, and with the direction along the edge (base and hand travel the same way)
    pp, yy = torch.meshgrid(pit[use], yaws, indexing='ij')
    al = torch.arange(-60, 61, 5).float()
    fig = {}
    for d in (30, 40, 50):
        for v in (.5, .75, 1., 1.25):
            full = lambda x: torch.full_like(pp, float(x))
            P = torch.stack([f(full(d), pp, full(a), full(v)) for a in al], -1)      # [pitch, yaw, al]
            ways = {'straight ahead': P[..., list(al).index(0.)] >= .9, 'any tested direction': (P >= .9).any(-1)}
            for s, n in ((90., 'travel along the edge, +'), (-90., 'travel along the edge, -')):
                a = torch.remainder(s - yy + 180, 360) - 180
                q = f(full(d), pp, a, full(v))
                ways[n] = q >= .9
                if d == 40:
                    fig[v, n] = q
            o = out['common'][f'{d} mm, {v} m/s'] = {}
            for n, w in ways.items():
                o[n] = dict(graspable_of_the_yaws_and_pitches=r3(w.float().mean())) | {c: r3((w[:, None, None] & there[use][..., names.index(c)]).float().mean()) for c in CONDS}
            both = ways['travel along the edge, +'] | ways['travel along the edge, -']
            o['travel along the edge, either way'] = dict(graspable_of_the_yaws_and_pitches=r3(both.float().mean())) | {c: r3((both[:, None, None] & there[use][..., names.index(c)]).float().mean()) for c in CONDS}
            w = there[use][..., names.index('P15')].float().mean((1, 2))      # share of boards and depths with a pose
            out['along_the_edge'][f'{d} mm, {v} m/s'] = {str(int(pit[use[k]])): [int(y) for j, y in enumerate(yaws) if both[k, j] and w[k, j] >= .5] for k in range(len(use))}
    for c in CONDS:                                                          # how much of the orientation is left at one place (board, depth): yaws x pitches with a pose
        x = there[use][..., names.index(c)].float()
        n = x.sum((0, 3))
        out['freedom'][c] = dict(yaw_and_pitch_pairs_with_a_pose_of=x.shape[0] * x.shape[3], smallest=int(n.min()), median=int(n.median()), largest=int(n.max()), yaws_per_place=r3((x.sum(0) > 0).float().sum(-1).mean()), pitches_per_place_and_yaw=r3(x.sum(0)[x.sum(0) > 0].mean()))
    json.dump(out, open(HERE / 'results/common.json', 'w'), indent=1)
    for k, v in out.items():
        if k != 'note':
            print('##', k), [print('  ', a, json.dumps(b)) for a, b in v.items()] if isinstance(v, dict) else print('  ', v)
    draw(A, there, names, use, yaws, pit, f)


def draw(A, there, names, use, yaws, pit, f):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, ListedColormap
    from matplotlib.patches import Rectangle, Wedge
    cm = LinearSegmentedColormap.from_list('b', ['#f3f4f6', '#a9c9ee', '#2a78d6', '#123a6b'])
    clean = lambda z: [s.set_visible(False) for s in z.spines.values()]
    order = [k for k in range(len(yaws)) if -120 <= yaws[k] <= 120]
    # 5: reach by board and depth
    fig, ax = plt.subplots(3, len(A.DEPTHS), figsize=(18, 7.6), sharex=True, sharey=True)
    i = names.index('P15')
    for a, t in enumerate(A.TOPS):
        for b, d in enumerate(A.DEPTHS):
            z = ax[a, b]
            z.imshow(there[:, a, b][:, order, i].float() + there[:, a, b][:, order, names.index('free')].float(), origin='lower', cmap=ListedColormap(['#f3f4f6', '#a9c9ee', '#2a78d6']), vmin=0, vmax=2, aspect='auto')
            z.set_xticks(range(0, len(order), 4), [int(yaws[k]) for k in order[::4]], fontsize=8), z.set_yticks(range(0, 13, 3), A.PITCHES[::3], fontsize=8), clean(z)
            z.set_title(f'{round(100 * d)} cm behind the edge', fontsize=9) if a == 0 else None
            z.set_ylabel(f'board {t} m\nPitch [deg]') if b == 0 else None
            z.set_xlabel('Yaw to the edge [deg]', fontsize=8.5) if a == 2 else None
    fig.suptitle('Static whole-body poses found at the height of a grasp. Dark: base within 15 deg of the edge, light: only with another heading, grey: none found', y=.995)
    fig.tight_layout(), fig.savefig(HERE / 'results/figures/reach.png', dpi=110), plt.close(fig)
    # 6: both
    share = there[use][..., i].float().mean((1, 2))[:, order]
    fig, ax = plt.subplots(3, 4, figsize=(16, 8.6), sharex=True, sharey=True)
    pp, yy = torch.meshgrid(pit[use], yaws[order], indexing='ij')
    for a, d in enumerate((30, 40, 50)):
        for b, v in enumerate((.5, .75, 1., 1.25)):
            z, full = ax[a, b], lambda x: torch.full_like(pp, float(x))
            q = torch.stack([torch.nan_to_num(f(full(d), pp, torch.remainder(s - yy + 180, 360) - 180, full(v)), nan=-1.) for s in (90., -90.)]).amax(0)
            m = torch.zeros_like(q)
            m[share >= .5], m[q >= .9] = 1., 2.
            m[(q >= .9) & (share >= .5)] = 3.
            z.imshow(m, origin='lower', cmap=ListedColormap(['#f3f4f6', '#c9ced6', '#f6c9ae', '#2a78d6']), vmin=0, vmax=3, aspect='auto')
            z.contour(torch.isfinite(torch.where(q < 0, torch.nan, q)).float(), levels=[.5], colors='#6b7280', linewidths=.8, linestyles=':')
            z.set_xticks(range(0, len(order), 2), [int(yaws[k]) for k in order[::2]], fontsize=8), z.set_yticks(range(len(use)), [int(pit[k]) for k in use], fontsize=8), clean(z)
            z.set_title(f'{v} m/s', fontsize=10) if a == 0 else None
            z.set_ylabel(f'{d} mm\nPitch [deg]') if b == 0 else None
            z.set_xlabel('Yaw to the edge [deg]', fontsize=8.5) if a == 2 else None
    fig.suptitle('Hand travels along the edge. Blue: grasp at least 90 % and a static pose (base within 15 deg) in half of the places; orange: only the grasp; grey: only the pose. Dotted: tested range', y=.995, fontsize=11)
    fig.tight_layout(), fig.savefig(HERE / 'results/figures/common.png', dpi=115), plt.close(fig)
    # 7: heading of the base
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.9), sharey=True)
    for z, (c, lab) in zip(ax, CONDS.items()):
        m = there[..., names.index(c)].float().mean((1, 2))[:, order]
        z.imshow(m, origin='lower', cmap=cm, vmin=0, vmax=1, aspect='auto')
        [z.text(x, y, f'{100 * float(m[y, x]):.0f}', ha='center', va='center', fontsize=6.5, color='white' if m[y, x] > .55 else '#6b7280') for y in range(13) for x in range(len(order)) if m[y, x] > 0]
        z.set_xticks(range(0, len(order), 2), [int(yaws[k]) for k in order[::2]], fontsize=8), z.set_yticks(range(13), A.PITCHES, fontsize=8), clean(z), z.set_title(lab, fontsize=10), z.set_xlabel('Yaw to the edge [deg]')
    ax[0].set_ylabel('Pitch [deg]')
    fig.suptitle('Boards and depths (21) with a static pose [%]', y=.99)
    fig.tight_layout(), fig.savefig(HERE / 'results/figures/ways.png', dpi=115), plt.close(fig)
    # 1: seen from above. Around the object: direction from which the hand comes; fan: yaws that grasp when it travels that way
    fig, ax = plt.subplots(2, 3, figsize=(15.5, 10.4))
    for r, v in enumerate((.5, 1.)):
        for c, d in enumerate((30, 40, 50)):
            z = ax[r, c]
            z.add_patch(Rectangle((-.62, 0), 1.24, .62, fc='#efe6d6', ec='#b8a888', lw=1)), z.plot([-.62, .62], [0, 0], color='#8a7a5a', lw=2)
            o = (0., .15)                                                    # edge along x, table at y > 0, object 15 cm behind it
            for t in range(0, 360, 30):                                      # direction of travel in this picture
                w = math.radians(t)
                x, y = o[0] - .36 * math.cos(w), o[1] - .36 * math.sin(w)
                z.annotate('', (x + .075 * math.cos(w), y + .075 * math.sin(w)), (x - .055 * math.cos(w), y - .055 * math.sin(w)), arrowprops=dict(arrowstyle='-|>', color='#374151', lw=1.1))
                for a in range(-60, 60, 5):                                  # al = travel - yaw
                    yaw = t - (a + 2.5)
                    P = f(torch.tensor([float(d)] * 2), torch.tensor([0., 5.]), torch.tensor([a + 2.5] * 2), torch.tensor([v] * 2))
                    good = bool((P >= .9).any())
                    e = (yaw - 90 + 180) % 360 - 180                         # against the way into the table
                    k = int(torch.remainder(torch.round(torch.tensor(e / 15)), 24))
                    k = (k + 12) % 24
                    pose = bool(there[A.PITCHES.index(5), 1, 2, k, names.index('free')] | there[A.PITCHES.index(0), 1, 2, k, names.index('free')])
                    z.add_patch(Wedge((x, y), .085, yaw - 2.5, yaw + 2.5, fc='#2a78d6' if good and pose else '#f0a580' if good else '#e5e7eb', ec='none', alpha=.95))
            z.add_patch(plt.Circle(o, d / 2000, fc='#1baf7a', ec='none')), z.set_xlim(-.62, .62), z.set_ylim(-.42, .62), z.set_aspect('equal'), z.set_xticks([]), z.set_yticks([]), clean(z)
            z.set_title(f'{d} mm, {v} m/s', fontsize=11)
    fig.suptitle('Seen from above: arrow = direction of travel towards the object (green); fan = directions the fingers may point (pitch 0 .. 5 deg).\nBlue: grasp at least 90 % and a static whole-body pose (board 0.775 m, 15 cm behind the edge); orange: grasp only; light grey: tested, below 90 %. Not tested beyond +-60 deg: not drawn', y=.995, fontsize=11)
    fig.tight_layout(), fig.savefig(HERE / 'results/figures/around.png', dpi=115), plt.close(fig)
    # 2: seen from the side
    fig, ax = plt.subplots(3, 4, figsize=(15, 8.4))
    for a, d in enumerate((30, 40, 50)):
        for b, v in enumerate((.5, .75, 1., 1.25)):
            z = ax[a, b]
            z.add_patch(Rectangle((-.05, -.03), .4, .03, fc='#efe6d6', ec='#b8a888')), z.add_patch(Rectangle((.12 - d / 2000, 0), d / 1000, .08, fc='#1baf7a', ec='none'))
            for p in range(-15, 30, 1):
                P = f(torch.tensor([float(d)]), torch.tensor([p + .5]), torch.tensor([0.]), torch.tensor([v]))
                z.add_patch(Wedge((.12, .055), .16, 180 - p - 1, 180 - p, width=.07, fc='#2a78d6' if float(P) >= .9 else '#e5e7eb', ec='none'))
            [z.text(.12 - .175 * math.cos(math.radians(p)), .055 + .175 * math.sin(math.radians(p)), f'{p}', fontsize=7.5, ha='center', va='center', color='#374151') for p in (-15, 0, 15, 30)]
            z.set_xlim(-.09, .2), z.set_ylim(-.04, .16), z.set_aspect('equal'), z.set_xticks([]), z.set_yticks([]), clean(z), z.set_title(f'{d} mm, {v} m/s', fontsize=10)
    fig.suptitle('Seen from the side, travelling to the right, yaw = direction of travel: where the wrist may be (pitch, > 0: fingers point down). Blue: at least 90 % grasped; grey: less', y=.995, fontsize=11)
    fig.tight_layout(), fig.savefig(HERE / 'results/figures/side.png', dpi=115), plt.close(fig)


if __name__ == '__main__':
    report()
