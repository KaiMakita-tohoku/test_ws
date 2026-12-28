"""python figures.py    pictures of results/ and cache/ -> figures/*.png (no calculation of poses)"""
import json
import math

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from collision import PARTS
from model import HERE
from workspace import H, LOW, NY, SHAPE

OUT = HERE / 'figures'
C = dict(C0='#8a8a8a', C1='#257de0', C2='#19a06e')
NAME = dict(C0='C0 level body', C1='C1 pitch', C2='C2 pitch + roll')
plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 9})
L = lambda f: torch.load(HERE / f'cache/{f}.pt', map_location='cpu', weights_only=False)


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f'{name}.png', dpi=110, bbox_inches='tight')
    plt.close(fig)


def workspace():
    K = L('workspace')
    ax = [LOW[i] + H * (np.arange(SHAPE[i]) + .5) for i in range(3)]
    ext = lambda i, j: (LOW[i], LOW[i] + H * SHAPE[i], LOW[j], LOW[j] + H * SHAPE[j])
    fig, a = plt.subplots(3, 5, figsize=(21, 11.5))
    for r, c in enumerate(C):
        y = K[c, 5.]['w3'].view(*SHAPE, NY).sum(-1).float() * 360 / NY     # reachable yaw range per place
        cuts = [(y[:, :, int((z - LOW[2]) / H)], f'height {z:.2f} m', (0, 1)) for z in (.70, .80, .90)] + [(y.amax(1), 'side view, best over y', (0, 2)), (y.amax(0), 'front view, best over x', (1, 2))]
        for q, (m, t, (i, j)) in zip(a[r], cuts):
            im = q.imshow(np.where(m.T > 0, m.T, np.nan), origin='lower', extent=ext(i, j), cmap='Blues', vmin=0, vmax=180)
            q.set_title(f'{c}: {t}'), q.set(xlabel='xyz'[i] + ' [m]', ylabel='xyz'[j] + ' [m]')
            q.set_facecolor('#f6f5f2')
    fig.colorbar(im, ax=a, shrink=.6, label='yaw range reached [deg], tilt <= 5 deg, free of itself')
    fig.suptitle('Arm alone, base standing at the origin, heading +x: where a level gripper gets to (white: not found)')
    save(fig, 'workspace_sections')
    fig, a = plt.subplots(1, 3, figsize=(16, 5.4), subplot_kw=dict(projection='3d'))
    for q, c in zip(a, C):
        w = K[c, 5.]['w3'].view(*SHAPE, NY).any(-1)
        i = w.nonzero().numpy()
        i = i[::max(1, len(i) // 6000)]
        q.scatter(ax[0][i[:, 0]], ax[1][i[:, 1]], ax[2][i[:, 2]], c=ax[2][i[:, 2]], s=4, cmap='viridis', alpha=.35, lw=0)
        q.set_title(f'{NAME[c]}: {float(w.sum()) * H ** 3:.2f} m3'), q.set(xlabel='x', ylabel='y', zlabel='z', zlim=(.2, 1.8))
    save(fig, 'workspace_3d')
    fig, a = plt.subplots(1, 2, figsize=(12, 4))
    W = json.load(open(HERE / 'results/workspace.json'))['conditions']
    t = [2, 5, 10, 20]
    for c in C:
        a[0].plot(t, [W[c][f'tilt <= {x}']['W3_volume_m3'] for x in t], color=C[c], lw=2, marker='o', label=NAME[c])
        a[1].plot(t, [100 * W[c][f'tilt <= {x}']['cells_with_yaw']['W3'] / (math.prod(SHAPE) * NY) for x in t], color=C[c], lw=2, marker='o', label=NAME[c])
    a[0].set(title='volume reached in some yaw [m3]', xlabel='tilt allowed [deg]', ylim=(0, None)), a[1].set(title='share of place x yaw cells reached [%]', xlabel='tilt allowed [deg]', ylim=(0, None))
    a[0].legend(frameon=False)
    save(fig, 'workspace_tilt')


def tables():
    K = L('table_edge')
    g, m, yaws, tops = K['grid'], K['margin'], K['yaws'], K['tops']

    def deep(c, h):
        out = []
        for y in yaws:
            i = ((g[:, 0] - h).abs() < 1e-3) & ((g[:, 2] - y).abs() < 1e-3) & (K[c]['score'] >= m)
            out.append(100 * float(g[i, 1].max()) if i.any() else 0.)
        return out
    fig, a = plt.subplots(2, 3, figsize=(15, 7.5), sharex=True, sharey=True)
    for q, h in zip(a.flat, tops):
        for c in C:
            q.plot(yaws, deep(c, h), color=C[c], lw=2, label=NAME[c])
        q.set_title(f'table top {h:.2f} m'), q.set_xticks(range(0, 181, 30)), q.grid(color='#eceae6')
        q.axhspan(3, 20, color='#e8a33d', alpha=.12, lw=0)
    a[0, 0].legend(frameon=False), a[1, 1].set_xlabel('gripper yaw to the inward normal of the edge [deg] (0: into the table, 90: along the edge, 180: out of it)'), a[0, 0].set_ylabel('deepest TCP found [cm]'), a[1, 0].set_ylabel('deepest TCP found [cm]')
    fig.suptitle('One long straight edge, base in front of it, tilt <= 5 deg, 1 cm clearance (shaded: objects of the EE training, 3 - 20 cm)')
    save(fig, 'table_depth_yaw')
    fig, a = plt.subplots(1, 3, figsize=(17, 4.6))
    X = np.array([deep('C0', h) for h in tops])
    im = a[0].imshow(X, origin='lower', aspect='auto', extent=(-3.75, 183.75, .625, .925), cmap='Blues')
    a[0].set(title='C0: deepest TCP [cm] by table height and yaw', xlabel='gripper yaw [deg]', ylabel='table top [m]'), fig.colorbar(im, ax=a[0])
    ok = K['C2']['score'] >= m
    from model import rz  # noqa: F401
    b = torch.rad2deg(K['C2']['base'][:, 2])
    b = torch.atan2(torch.sin(torch.deg2rad(b)), torch.cos(torch.deg2rad(b))) * 180 / math.pi
    a[1].scatter(g[ok, 2] + 2 * torch.randn(int(ok.sum())), b[ok], s=6, c=100 * g[ok, 1], cmap='viridis', lw=0)
    a[1].set(title='heading of the base in the best pose (C2; colour: depth)', xlabel='gripper yaw [deg]', ylabel='heading to the inward normal [deg]')
    import workspace as w_  # noqa: F401
    s = K['C2']['s']
    from model import Robot
    h_, p, r = Robot('cpu').attitude(s[ok].float())
    a[2].scatter(g[ok, 2] + 2 * torch.randn(int(ok.sum())), torch.rad2deg(p), s=6, c='#257de0', lw=0, label='pitch (nose down +)'), a[2].scatter(g[ok, 2] + 2 * torch.randn(int(ok.sum())), torch.rad2deg(r), s=6, c='#f47230', lw=0, label='roll')
    a[2].set(title='attitude of the body in the best pose (C2)', xlabel='gripper yaw [deg]', ylabel='deg'), a[2].legend(frameon=False)
    save(fig, 'table_height_heading_attitude')
    S = L('table_scenes')
    n = S['yaws']
    rel = torch.rad2deg(torch.atan2(torch.sin(S['info']['rel']), torch.cos(S['info']['rel']))).abs()
    fig, a = plt.subplots(1, 3, figsize=(17, 4.4))
    x = list(range(0, 181, 15))
    for c in C:
        ok = S[c]['score'] >= S['margin']
        a[0].plot(x, [100 * float(ok[(rel - v).abs() < 1].float().mean()) for v in x], color=C[c], lw=2, label=NAME[c])
        a[1].plot(x, [100 * float((S[c]['count'] / S[c]['tried'])[(rel - v).abs() < 1].mean()) for v in x], color=C[c], lw=2)
    a[0].set(title='real tables, base anywhere:\ngrasps reached [%]', xlabel='gripper yaw to the inward normal of the NEAREST edge [deg]', ylim=(0, 104)), a[0].legend(frameon=False)
    a[1].set(title='whole-body poses that fit [%]\n(how much choice is left)', xlabel='gripper yaw [deg]', ylim=(0, None))
    ok = S['C2']['score'] >= S['margin']
    P = S['C2']['parts'][~ok]
    k = P.argmin(1)
    v = [100 * float((k == i).float().mean()) for i in range(len(PARTS))]
    a[2].barh(list(PARTS), v, color='#c23a6b'), a[2].invert_yaxis(), a[2].set(title='grasps without a pose (C2):\npart deepest in the table, best attempt [%]')
    save(fig, 'table_scenes')


def speed():
    R = json.load(open(HERE / 'results/speed.json'))['rows']
    fig, a = plt.subplots(2, 3, figsize=(15, 7), sharex=True)
    for j, y in enumerate((0., 45., 90.)):
        for c, col in (('C0', C['C0']), ('C2', C['C2'])):
            r = next(x for x in R if x['condition'] == c and x['gripper_yaw_to_normal'] == y)['base']
            v = [float(k) for k in r]
            for k, ls in (('forward', '-'), ('sideways', '--')):
                q = np.array([r[str(x)][k]['quantiles_10_50_90'] for x in v])
                a[0, j].plot(v, q[:, 1], color=col, ls=ls, lw=2, marker='o', label=f'{NAME[c]}, {k}')
            q = np.degrees(np.array([r[str(x)]['yaw_rate_at_035']['quantiles_10_50_90'] for x in v]))
            a[1, j].plot(v, q[:, 1], color=col, lw=2, marker='o'), a[1, j].fill_between(v, q[:, 0], q[:, 2].clip(0, 900), color=col, alpha=.15, lw=0)
        a[0, j].axhline(.35, color='#c23a6b', lw=1), a[1, j].axhline(90, color='#c23a6b', lw=1), a[1, j].set_ylim(0, 900), a[0, j].set_ylim(0, 8)
        a[0, j].set_title(f'grasp yaw {y:.0f} deg: largest TCP speed, yaw kept [m/s]'), a[1, j].set_title('largest yaw rate at 0.35 m/s forwards [deg/s]'), a[1, j].set_xlabel('speed the base may use [m/s]')
    a[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle('Kinematic speed at grasps that exist (median; red: what the EE training uses at the grasp)')
    save(fig, 'speed')


def paths():
    R = json.load(open(HERE / 'results/paths.json'))
    fig, a = plt.subplots(1, 3, figsize=(17, 4.6))
    n = list(R)
    x = np.arange(len(n))
    for i, (k, c, l) in enumerate((('ee_success', '#c9c6c0', 'EE alone (simulated grasp)'), ('whole_body_C2', C['C2'], 'whole body, slides used'), ('whole_body_C0', C['C0'], 'whole body, level'))):
        a[0].bar_label(a[0].bar(x + .27 * (i - 1), [100 * R[q][k] for q in n], .25, color=c, label=l), fmt='%.0f', fontsize=8)
    a[0].set_xticks(x, n), a[0].set_ylim(0, 140), a[0].legend(frameon=False, loc='upper left', fontsize=8), a[0].set_title('episodes with one continuous motion [%]')
    b = [0, .1, .15, .2, .25, .3, .6]
    for q in n:
        D = L(f'paths_{q}')
        d, ok = D['stats']['depth_max'], D['C2']['ok'].float()
        m = [100 * float(ok[(d >= lo) & (d < hi)].mean()) if int(((d >= lo) & (d < hi)).sum()) > 7 else np.nan for lo, hi in zip(b, b[1:])]
        a[1].plot([100 * (lo + hi) / 2 for lo, hi in zip(b, b[1:-1] + [.4])], m, marker='o', lw=2, label=q)
        s = D['stats']['side_ir']
        e = [0, 45, 75, 105, 135, 181]
        a[2].plot([(lo + hi) / 2 for lo, hi in zip(e, e[1:])], [100 * float(ok[(s >= lo) & (s < hi)].mean()) if int(((s >= lo) & (s < hi)).sum()) > 7 else np.nan for lo, hi in zip(e, e[1:])], marker='o', lw=2, label=q)
    a[1].set(title='whole body found [%] by largest intrusion of the EE', xlabel='largest intrusion [cm]', ylim=(0, 102)), a[1].legend(frameon=False)
    a[2].set(title='whole body found [%] by side of the grasp', xlabel='gripper at the beam: angle to the outward normal [deg]', ylim=(0, 102))
    save(fig, 'paths')


def flowing():
    """Main measure per policy, quality of the evaluators, where the whole body is lost."""
    import torch
    R, S = json.load(open(HERE / 'results/flowing.json'))['first_96_starts'], json.load(open(HERE / 'results/sections.json'))
    E = L('evaluator')
    fig, a = plt.subplots(1, 3, figsize=(18, 5))
    n = list(R)
    x = np.arange(len(n))
    for i, (k, c, l) in enumerate((('ee_flowing', '#c9c6c0', 'EE alone: grasped without stopping or turning back'), ('whole_body_and_ee_flowing', '#8fd0b8', '+ whole body found'), ('MAIN_and_base_rolls', C['C2'], '+ base keeps rolling (lower bound)'))):
        a[0].bar_label(a[0].bar(x + .28 * (i - 1), [100 * R[q][k] for q in n], .26, color=c, label=l), fmt='%.0f', fontsize=8)
    a[0].set_xticks(x, n), a[0].set_ylim(0, 135), a[0].legend(frameon=False, loc='upper left', fontsize=8), a[0].set_title('same 96 starts, share of the episodes [%]')
    y = E['y']
    from evaluator import auc
    for (q, l), c in zip((('F0', 'F0 depth only'), ('F1_light', 'F1 static, light network'), ('F2_sampled', 'F2 joined over time')), ('#8a8a8a', '#2a78d6', C['C2'])):
        s = E['scores'][q]
        o = s.argsort(descending=True)
        a[1].plot(100 * (~y[o]).cumsum(0) / (~y).sum(), 100 * y[o].cumsum(0) / y.sum(), lw=2, color=c, label=f'{l}: AUC {auc(s, y):.2f}')
    a[1].set(title='does it recognise motions with a whole body? (1,666)', xlabel='said possible, but none found [% of not found]', ylabel='recognised [% of found]'), a[1].legend(frameon=False, loc='lower right')
    k = ('only_the_way_out_fails', 'grasp_itself_fails')
    w = ('only the\nway in', 'only the\nway out', 'both', 'neither alone,\nonly together')
    for i, p in enumerate(('R3', 'D4')):
        c = S[p]['cuts']
        v = [100 * c[q] for q in ('only_the_way_in_fails', 'only_the_way_out_fails', 'both_fail', 'both_halves_but_not_together')]
        a[2].bar_label(a[2].bar(np.arange(4) + .36 * (i - .5), v, .34, color=('#2a78d6', '#eb6834')[i], label=f"{p} ({S[p]['misses']} motions)"), fmt='%.0f', fontsize=8)
    a[2].set_xticks(np.arange(4), w), a[2].legend(frameon=False), a[2].set_title('motions without a whole body: which piece fails [%]')
    save(fig, 'flowing')


def reward():
    """Stage 15 before the training: which kind of motion a reward prefers; three known motions."""
    import torch
    from reward_check import FLOOR, TAU  # noqa: F401
    R = json.load(open(HERE / 'results/reward_check.json'))
    fig, a = plt.subplots(1, 2, figsize=(16, 4.8), width_ratios=(1.25, 1))
    n = dict(fast_not='no whole body,\nfast', lost_on_the_way_out='whole body lost\non the way out', shallow_not='no whole body,\nshallow', slow_whole='whole body,\nslow', stops_whole='whole body,\nstops / turns back')
    now, new = R['returns']['S0 (R3) bonus 8']['both']['fast_whole_minus'], R['threshold_and_weight']['tau 0.1 weight 10']['pairs']
    x = np.arange(len(n))
    for i, (p, c, l) in enumerate(((now, '#8a8a8a', 'S0: intrusion depth (now)'), (new, C['C2'], 'S1: room for the whole body (F1)'))):
        a[0].bar(x + .37 * (i - .5), [p[q][0] for q in n], .35, yerr=[2 * p[q][1] for q in n], color=c, label=l, error_kw=dict(lw=1, ecolor='#444'))
    a[0].axhline(0, color='#444', lw=.8), a[0].set_xticks(x, [f'{v}\n({new[q][2]} starts)' for q, v in n.items()], fontsize=8.5), a[0].legend(frameon=False, loc='upper left')
    a[0].set_title('points by which "fast, with a whole body" is worth more than .. (same starts, 2 s.e.)')
    d = L('reward_check')
    S, k = d['S'], d['k']
    for lane, c in ((833, C['C2']), (104, '#eb6834'), (993, '#4a3aa7')):
        i = int(((S['lane'] == lane) & (S['policy'] == 3)).nonzero()[0, 0])
        m = S['live'][i]
        a[1].plot((S['t'][0][m] - k['t_hold'][i]).numpy(), 100 * S['f'][i][m].numpy(), color=c, lw=2, label=f"R3 {lane}: whole body {'found' if S['found'][i] else 'not found'}")
    a[1].axhspan(0, 100 * TAU, color='#f6dede', zorder=0), a[1].axvline(0, color='#444', lw=.8, ls=':')
    a[1].set(xlabel='time after the hold [s]', title='share of whole-body poses that fit [%] (shaded: costs points)', ylim=(0, 102), xlim=(-3, 3)), a[1].legend(frameon=False, loc='center right')
    save(fig, 'reward')


def stage15():
    """S0 and S1 against R3, same 512 starts."""
    R = json.load(open(HERE / 'results/stage15.json'))['policies']
    fig, a = plt.subplots(1, 3, figsize=(18, 4.8), width_ratios=(1, 1.15, 1))
    col, lab = dict(R3='#c9c6c0', S0='#8a8a8a', S1=C['C2']), dict(R3='R3: where both began', S0='S0: intrusion depth, 8 M more', S1='S1: room for the whole body (F1), 8 M more')

    def bars(ax, get, ticks, title):
        x = np.arange(len(ticks))
        for i, n in enumerate(R):
            ax.bar_label(ax.bar(x + .27 * (i - 1), get(n), .25, color=col[n], label=lab[n]), fmt='%.0f', fontsize=8)
        ax.set_xticks(x, ticks), ax.set_title(title)
    w = ('all', 'front', 'side', 'behind')
    bars(a[0], lambda n: [100 * R[n][q]['whole'] for q in w], [f"{q}\n({R['R3'][q]['n']})" for q in w], 'whole body found, by direction of the start [%]')
    k = ('0.05', '0.1', '0.2', '0.3')
    bars(a[1], lambda n: [100 * R[n]['all'][f'whole_flows_{q}'] for q in k] + [100 * R[n]['all']['whole_flows_base_rolls_0.05']], [f'EE at least\n{q} m/s' for q in k] + ['EE and base\nat least 0.05'], 'whole body found and taken along without stop or turn [%]')
    bars(a[2], lambda n: [100 * R[n][q]['contact_after_hold'] for q in w], w, 'contact of the whole body after the hold [%] (less is better)')
    a[0].set_ylim(0, 118), a[0].legend(frameon=False, loc='upper left', fontsize=8)
    save(fig, 'stage15')


def seeds():
    """Three seeds of S0 and S1 against R3, and where the speed goes."""
    R, V = json.load(open(HERE / 'results/stage15_seeds.json')), json.load(open(HERE / 'results/speed15.json'))
    fig, a = plt.subplots(1, 3, figsize=(18, 4.8), width_ratios=(1.35, 1, 1))
    rows = [('all', 'whole', 'whole body\nfound'), ('behind', 'whole', 'the same,\nstart behind'), ('all', 'contact_after_hold', 'contact after\nthe hold'), ('all', 'whole_flows_0.1', 'whole body,\nEE >= 0.1 m/s'), ('all', 'whole_flows_0.2', 'whole body,\nEE >= 0.2 m/s'), ('all', 'whole_flows_base_rolls_0.05', 'whole body,\nbase rolls')]
    x = np.arange(len(rows))
    for i, (q, c, l) in enumerate((('S0', '#8a8a8a', 'S0: intrusion depth'), ('S1', C['C2'], 'S1: room for the whole body (F1)'))):
        s = np.array([[100 * v for v in R[q][w][k]['seeds']] for w, k, _ in rows])
        a[0].bar(x + .36 * (i - .5), s.mean(1), .34, color=c, label=f'{l}, mean of 3 seeds')
        for j in range(s.shape[1]):
            a[0].scatter(x + .36 * (i - .5) + .07 * (j - 1), s[:, j], s=16, color='white', edgecolor='#333', lw=.8, zorder=3)
    for j, (w, k, _) in enumerate(rows):
        a[0].plot([j - .4, j + .4], [100 * R['R3'][w][k]] * 2, color='#c0392b', lw=2, label='R3: where all began' if j == 0 else None)
    a[0].set_xticks(x, [r[2] for r in rows], fontsize=7.5), a[0].set_ylim(0, 108), a[0].legend(frameon=False, loc='upper right', fontsize=8), a[0].set_title('same 512 starts [%]; dots: seeds')
    t = np.arange(-2, 2.01, .1)
    for q, c in (('S0', '#8a8a8a'), ('S1', C['C2'])):
        for j, n in enumerate((q, f'{q}_1', f'{q}_2')):
            a[1].plot(t, 100 * np.array(V['change_from_R3'][n]['all']['speed_every_0_1_s']), color=c, lw=1.5, label=f'{q}, 3 seeds' if j == 0 else None)
    a[1].axhline(0, color='#444', lw=.8), a[1].axvspan(-.24, 0, color='#f3e3c3', zorder=0), a[1].set_xlim(-1, 1), a[1].set_ylim(-6, 10), a[1].legend(frameon=False, loc='upper right')
    a[1].set(title='speed of the EE, change from R3 [cm/s]', xlabel='time after the hold [s] (shaded: fingers close)')
    F = json.load(open(HERE.parent / 'ee_trajectory_far/results/stage15/speed.json'))['noisy']['points_per_0.1_m_s_at_the_hold']['all']
    k = [('progress', 'coming nearer\n(at once)'), ('in_depth', 'intrusion, S0 only\n(at once)'), ('jerk', 'jerk\n(at once)'), ('flow', 'speed kept\n(about 3 s later)')]
    v = [F[q][0] for q, _ in k]
    a[2].bar_label(a[2].bar(range(4), v, .6, color=['#c0392b' if z < 0 else C['C2'] for z in v], yerr=[2 * F[q][1] for q, _ in k], error_kw=dict(lw=1)), fmt='%+.2f', padding=3)
    a[2].axhline(0, color='#444', lw=.8), a[2].set_xticks(range(4), [q for _, q in k], fontsize=7.5), a[2].set_ylim(-.5, 1.), a[2].set_title('points for + 0.1 m/s at the hold (R3, same starts)')
    save(fig, 'stage15_seeds')


if __name__ == '__main__':
    import sys
    for f in (workspace, tables, speed, paths, flowing, reward, stage15, seeds):
        if len(sys.argv) < 2 or f.__name__ in sys.argv[1:]:
            f()
