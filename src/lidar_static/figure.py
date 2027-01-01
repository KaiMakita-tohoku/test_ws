"""One picture per kind of measurement."""
import numpy as np

BLUE, ORANGE, INK, GRID = '#2a78d6', '#eb6834', '#3d3d3a', '#e4e3dd'


def draw(kind, out, rows, file, synthetic=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'axes.edgecolor': GRID, 'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.axisbelow': True})
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
    for a in ax:
        a.grid(axis='y', color=GRID, lw=.8)
    if kind == 'mounting':
        for a, key, name in zip(ax, ('distance_mm', 'tilt'), ('distance from the reference [mm]', 'tilt against the reference [deg]')):
            for k, (c, l) in enumerate(((BLUE, 'before (URDF)'), (ORANGE, 'after calibration'))):
                x, lab = [], []
                for role in ('calibration', 'validation'):
                    for r in out['residuals'].get(f'{role}_{("before", "after")[k]}', []):
                        x.append(abs(r['distance_mm']) if key != 'tilt' else float(np.abs(r['tilt_deg']).max())), lab.append(f'{role[:3]} {r["reference"]}')
                a.plot(range(len(x)), x, 'o', ms=8, color=c, mec='white', label=l)
            a.set_xticks(range(len(lab)), lab, rotation=60, ha='right', fontsize=7), a.set_title(name, loc='left', color=INK), a.set_ylim(bottom=0)
        ax[0].legend(frameon=False)
    elif kind == 'distance':
        mats = sorted({r['material'] for r in rows})
        for c, m in zip((BLUE, ORANGE, INK), mats):
            q = [r for r in rows if r['material'] == m and r['window_s'] == 1. and r['mean'] is not None]
            ax[0].errorbar([r['distance_m'] for r in q], [r['mean'] for r in q], [r['mean_u95'] or 0 for r in q], fmt='o', ms=7, color=c, mec='white', label=m)
            for d in sorted({r['distance_m'] for r in rows if r['material'] == m}):
                w = [(r['window_s'], r['random_sd']) for r in rows if r['material'] == m and r['distance_m'] == d and r['role'] == rows[0]['role'] and r['random_sd']]
                if w:
                    ax[1].plot(*zip(*w), '-', lw=2, color=c, alpha=.35 + .65 / (1 + d))
                    ax[1].annotate(f'{d} m', w[0], fontsize=7, color=INK)
        ax[0].axhline(0, color=INK, lw=.8), ax[0].legend(frameon=False), ax[0].set_title('mean error of the range [mm], 1 s', loc='left', color=INK), ax[0].set_xlabel('distance [m]')
        ax[1].set_xscale('log'), ax[1].set_yscale('log'), ax[1].set_title('random error of a window [mm]', loc='left', color=INK), ax[1].set_xlabel('time gathered [s]')
    else:
        q = [(k, v) for k, v in out['conditions'].items() if v['mean'] is not None]
        for a, key, name in zip(ax, ('mean', 'random_sd'), ('mean error [mm]', 'random error of a window [mm]')):
            a.bar(range(len(q)), [v[key] or 0 for _, v in q], .5, color=BLUE), a.axhline(0, color=INK, lw=.8)
            a.set_xticks(range(len(q)), [k for k, _ in q], rotation=40, ha='right', fontsize=7), a.set_title(name, loc='left', color=INK)
    if synthetic:
        fig.suptitle('ARTIFICIAL POINTS, not the sensor', color='#b3261e', fontsize=10)
    fig.savefig(file, dpi=130), plt.close(fig)
