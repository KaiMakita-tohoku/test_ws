"""Reward check, figures and videos of far_eval.py."""
import json
import math

import torch

import far_eval as FE
from far_base import Script
from far_config import LEVELS, asdict, make, parse_set, run_info
from far_env import REASONS, FarEnv


# ------------------------------------------------------------------ reward check
def motions(env):
    st = lambda *a, **k: (lambda: Script(env, *a, **k))
    zero = torch.zeros(env.N, 9, device=env.device)
    return {'straight (B0)': st('B0'), 'round, stops (B2)': st('B2'), 'round, smooth (B3)': st('B3'), 'grazes the edge': st('B3', margin=(.0, .06)), 'round, abrupt turns': st('B2', speed=.98, jerk=8., t_min=.25),
            'round, passes the grasp 0.3 m/s': st('B3', vg=.3), 'straight, gentle': st('B0', speed=.5), 'very slow (15 %)': st('B3', speed=.15), 'still': lambda: (lambda e: e.make_plan(zero))}


W0 = dict(in_time=1., in_depth=.5, jerk=4., time=.3)


def total(k, disc=True, **w):
    """Return with other weights: every cost is linear in its weight."""
    p = 'd_' if disc else 'r_'
    t = k['discounted'] if disc else k['return']
    return t + sum((w[q] / k['w_' + q] - 1) * k[p + q] for q in w)


def reward(a, runs):
    n, L = min(a.episodes, 1024), a.levels
    over = parse_set(a.set)
    back, out = FE.backend(make(**{**LEVELS[L[0]], 'num_envs': n, 'seed': FE.SEED, **over})), {}
    # forms of the intrusion cost; scaled so that a normal grasp from the front (B3) costs about the same in all three
    forms = {'P1 time': dict(in_time=2., in_depth=0.), 'P2 depth': dict(in_time=0., in_depth=1.2), 'P3 both': dict(in_time=1., in_depth=.5), 'P3 x2': dict(in_time=2., in_depth=1.)}
    for l in L:
        env, K = FarEnv(make(**{**LEVELS[l], 'num_envs': n, 'seed': FE.SEED, 'max_time': 25., **over}), FE.DEV, back, record=True), {}
        for m, mk in motions(env).items():
            env.gen.manual_seed(FE.SEED)
            with torch.inference_mode():
                k = FE.rollout(env, mk())
            c = env.cfg
            k.update(w_in_time=c.w_in_t, w_in_depth=c.w_in_d, w_jerk=c.w_jerk, w_time=c.w_time)
            K[m] = k
        side = K['straight (B0)']['i_side'].abs() * 180 / math.pi
        groups = {'all': side > -1, 'front': side < 45, 'back': side > 135}
        res = {}
        for m, k in K.items():
            ok = k['true_success'] > 0
            res[m] = dict(success=float(ok.float().mean()), time=float(k['time'][ok].mean()), jerk=float(k['jerk_int'][ok].mean()), depth=float(k['depth_max'][ok].mean()), in_time=float(k['in_time'][ok].mean()), parts={q[2:]: round(float(x.mean()), 3) for q, x in k.items() if q.startswith('r_')},
                          **{g: {f: round(float(total(k, **w)[i].mean()), 2) for f, w in forms.items()} for g, i in groups.items()}, jerk_weight={str(w): round(float(total(k, jerk=w).mean()), 2) for w in (1., 4., 10., 20.)})
            print('RES', l, f'{m:32s}', f"succ {res[m]['success']:.2f} time {res[m]['time']:.1f} jerk {res[m]['jerk']:.1f} depth {100 * res[m]['depth']:.0f}cm in {res[m]['in_time']:.1f}s", *(f'| {g} ' + ' '.join(f'{v:.2f}' for v in res[m][g].values()) for g in groups), '| w_jerk', *res[m]['jerk_weight'].values(), flush=True)
        ref = K['round, smooth (B3)']
        both = lambda k: (k['true_success'] > 0) & (ref['true_success'] > 0)
        res['round minus straight, paired, from behind'] = {f: round(float((total(ref, **w) - total(K['straight (B0)'], **w))[both(K['straight (B0)']) & groups['back']].mean()), 2) for f, w in forms.items()}
        print('RES', l, res['round minus straight, paired, from behind'])
        out[l] = res
    json.dump(dict(run=run_info(), forms=forms, order='all / front / back: discounted return for ' + ', '.join(forms), levels=out), open(FE.OUT / 'reward.json', 'w'), indent=1)
    FE.leave()


# ------------------------------------------------------------------ figures
def figures(a, runs):
    """From results/<name>.json and the training logs (--runs label=dir ...)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 9})
    R = json.load(open(FE.OUT / f'{a.name}.json'))['levels']
    ink, blue = '#191919', '#257de0'
    name = lambda m: {'B0': 'straight', 'B1': 'stops, straight', 'B2': 'round, stops', 'B3': 'round, smooth', 'D05': 'D0.5 (old)', 'D2A': 'D2-A (learned)'}.get(m, m)
    l = a.levels[-1]
    M = [m for m in ('B0', 'B3', 'D2A') if m in R[l]]
    # heat maps distance x direction
    fig, ax = plt.subplots(3, len(M), figsize=(4.6 * len(M) + .8, 9.6), squeeze=False, gridspec_kw=dict(hspace=.35))
    for r, (t, i, s, lo, hi, cm) in enumerate((('true success [%]', 1, 100, 0, 100, 'Blues'), ('largest intrusion depth, all episodes [cm]', 2, 100, 0, 60, 'Oranges'), ('squared jerk integral, successes [m2/s5]', 3, 1, 0, None, 'Purples'))):
        X = {m: np.array([[c[i] * s if len(c) > i and c[i] == c[i] else np.nan for c in row] for row in R[l][m]['grid']], float) for m in M}
        top = hi or np.nanmax(np.stack(list(X.values())))
        for c, m in enumerate(M):
            q = ax[r, c]
            im = q.imshow(X[m], origin='lower', cmap=cm, vmin=lo, vmax=top, aspect='auto')
            for y in range(X[m].shape[0]):
                for x in range(X[m].shape[1]):
                    if X[m][y, x] == X[m][y, x]:
                        q.text(x, y, f'{X[m][y, x]:.0f}' if s > 1 else f'{X[m][y, x]:.1f}', ha='center', va='center', fontsize=8, color='white' if X[m][y, x] > .6 * top else ink)
            q.set(xticks=range(6), xticklabels=[f'{30 * v}-{30 * v + 30}' for v in range(6)], yticks=range(4), yticklabels=['1-2', '2-3', '3-4', '4-5'], title=f'{name(m)}: {t}')
            q.title.set_fontsize(8)
            q.tick_params(labelsize=7)
            if c == 0:
                q.set_ylabel('start distance [m]')
            if r == 2:
                q.set_xlabel('start direction from the outward edge normal [deg]\n0 front, 90 side, 180 behind the table')
        fig.colorbar(im, ax=ax[r, :].tolist(), fraction=.03, pad=.02)
    fig.suptitle(f'{l}: {R[l][M[0]]["n"]} identical episodes per method', fontsize=10)
    fig.savefig(FE.OUT / f'heat_{l}.png', dpi=110, bbox_inches='tight')
    # comparison
    lv = [x for x in a.levels if x in R]
    P = (('true success [%]', lambda r: [100 * v for v in r['success']]), ('largest intrusion depth [cm]', lambda r: r['success_stats']['depth_max'] and [100 * r['success_stats']['depth_max'][0]]), ('intrusion time [s]', lambda r: r['success_stats']['in_time'] and [r['success_stats']['in_time'][0]]),
         ('squared jerk integral [m2/s5]', lambda r: r['success_stats']['jerk_int'] and [r['success_stats']['jerk_int'][0]]), ('time [s]', lambda r: r['success_stats']['time'] and [r['success_stats']['time'][0]]), ('speed at the IR reading [m/s]', lambda r: r['success_stats']['v_at_ir'] and [r['success_stats']['v_at_ir'][0]]))
    ms = [m for m in ('B0', 'B1', 'B2', 'B3', 'D05', 'D2A') if any(m in R[x] for x in lv)]
    fig, ax = plt.subplots(2, 3, figsize=(13, 7))
    mk = dict(zip(lv, 'osD^v'))
    for q, (t, f) in zip(ax.flat, P):
        for j, x in enumerate(lv):
            for i, m in enumerate(ms):
                if m in R[x] and (v := f(R[x][m])):
                    y = i + (j - (len(lv) - 1) / 2) * .18
                    q.plot(v[0], y, mk[x], color=blue if m == 'D2A' else '#666666', ms=7, label=x if i == 0 else None)
                    if len(v) == 3:
                        q.plot(v[1:], [y, y], color=blue if m == 'D2A' else '#666666', lw=1)
        q.set(yticks=range(len(ms)), yticklabels=[name(m) for m in ms])
        q.invert_yaxis()
        q.set_title(t, fontsize=10)
        q.grid(axis='x', color='#e8e7e3')
        q.set_xlim(left=0)
    ax[0, 0].legend(frameon=False, title='level')
    fig.suptitle('Same episodes for every method. All but success: means over the successful episodes of each method', fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, .97))
    fig.savefig(FE.OUT / 'compare.png', dpi=110)
    # learning curves
    rows = [{**json.loads(x), 'run': n} for n, d in runs for x in open(f'{d}/log.jsonl')]
    if rows:
        fig, ax = plt.subplots(1, 4, figsize=(16, 3.8))
        t = [r['transitions'] / 1e6 for r in rows]
        for q, ks, ttl in ((ax[0], ('success_true', 'held'), 'share of ended episodes with true success; share of lanes holding'), (ax[1], ('table', 'pushed', 'drop', 'outside', 'timeout'), 'failed episodes by reason (share)'), (ax[2], ('r_progress', 'r_in_depth', 'r_in_time', 'r_jerk', 'r_fail'), 'reward terms per rollout'), (ax[3], ('kept', 'braked', 'corrected', 'std'), 'plans continued / braked / stretched; action std')):
            for c, k in zip(('#257de0', '#f47230', '#19a06e', '#a04fc4', '#7a7a7a'), ks):
                q.plot(t, [r[k] for r in rows], color=c, label=k, lw=1.8)
            for r0, r1 in zip(rows, rows[1:]):
                if r0['run'] != r1['run']:
                    q.axvline(r0['transitions'] / 1e6, color=ink, lw=.8, ls=':')
            q.set_title(ttl, fontsize=9)
            q.set_xlabel('million transitions')
            q.grid(color='#e8e7e3')
            q.legend(frameon=False, fontsize=8)
        fig.suptitle('Training, one seed, with exploration noise. Level ' + ' - '.join(dict.fromkeys(r['level'] for r in rows)) + '. Dotted: continued with a changed reward', fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, .95))
        fig.savefig(FE.OUT / 'learning.png', dpi=110)
    print('figures in', FE.OUT)


def stage2(a, runs):
    """Learning by level and grasps in motion (results/stage2)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 9})
    D = FE.OUT / 'stage2'
    run = D / 'D2A_near'
    L, V = ([json.loads(x) for x in open(run / f)] for f in ('log.jsonl', 'eval.jsonl'))
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    t = [r['transitions'] / 1e6 for r in L]
    smooth = lambda k: np.convolve(np.pad([r[k] for r in L], 2, 'edge'), np.ones(5) / 5, 'valid')
    now, cur = [], None
    for v in V:                                                             # evaluations of the level being trained
        lv = next((r['level'] for r in reversed(L) if r['transitions'] <= v['transitions']), None)
        if v['level'] == lv:
            now.append(v)
    q = ax[0]
    for k, c, n in (('grasp', '#257de0', 'true grasp'), ('success', '#f47230', 'true success')):
        q.plot([v['transitions'] / 1e6 for v in now], [100 * v[k] for v in now], 'o-', color=c, ms=5, lw=1.8, label=n + ', mean action')
        q.plot(t, 100 * smooth('true_' + k), color=c, lw=1, alpha=.5, label=n + ', while exploring')
    q.set(title='share of episodes [%], level being trained', ylim=(0, 102))
    for k, c in (('table', '#257de0'), ('pushed', '#f47230'), ('empty', '#19a06e'), ('drop', '#a04fc4'), ('outside', '#7a7a7a'), ('timeout', '#c9a100')):
        ax[1].plot(t, 100 * smooth(k), color=c, lw=1.5, label=k)
    ax[1].set(title='failed episodes while exploring [%]')
    for k, c in (('r_progress', '#257de0'), ('r_grasp', '#19a06e'), ('r_in_depth', '#f47230'), ('r_jerk', '#a04fc4'), ('r_fail', '#7a7a7a')):
        ax[2].plot(t, smooth(k), color=c, lw=1.5, label=k)
    ax[2].set(title='reward terms per step')
    for q in ax:
        q.grid(color='#e8e7e3')
        q.set_xlabel('million transitions')
        q.legend(frameon=False, fontsize=7.5)
        for r0, r1 in zip(L, L[1:]):
            if r0['level'] != r1['level']:
                q.axvline(r0['transitions'] / 1e6, color='#191919', lw=.8, ls=':')
    y = 3
    for lv in dict.fromkeys(r['level'] for r in L):
        ax[0].text(next(r['transitions'] for r in L if r['level'] == lv) / 1e6, y, ' ' + lv, fontsize=9, color='#191919')
    fig.suptitle('D2-A, one seed, from near starts outwards. Dotted: next level', fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, .95))
    fig.savefig(D / 'learning.png', dpi=110)

    P = json.load(open(D / 'passing.json'))
    fig, ax = plt.subplots(2, 2, figsize=(10, 8))
    for q, (n, key, ttl) in zip(ax.flat, (('on_yaw', 'yaw', 'goes on, yaw error [deg]'), ('back_yaw', 'yaw', 'turns back, yaw error [deg]'), ('on_side', 'side_mm', 'goes on, lateral offset [mm]'), ('back_side', 'side_mm', 'turns back, lateral offset [mm]'))):
        X, Y = sorted({r[key] for r in P[n]}), sorted({r['speed'] for r in P[n]})
        Z = np.array([[next(100 * r['carried'] for r in P[n] if r[key] == x and r['speed'] == y_) for x in X] for y_ in Y])
        im = q.imshow(Z, origin='lower', cmap='Blues', vmin=0, vmax=100, aspect='auto')
        for i in range(len(Y)):
            for j in range(len(X)):
                q.text(j, i, f'{Z[i, j]:.0f}', ha='center', va='center', fontsize=8.5, color='white' if Z[i, j] > 60 else '#191919')
        q.set(xticks=range(len(X)), xticklabels=X, yticks=range(len(Y)), yticklabels=Y, title=ttl, ylabel='commanded speed [m/s]')
    fig.colorbar(im, ax=ax.ravel().tolist(), fraction=.03, pad=.02)
    fig.suptitle('Object still carried 0.5 s and longer after a grasp in motion [%]. Scripted diagnosis of the gripper, not a policy', fontsize=10)
    fig.savefig(D / 'passing.png', dpi=110, bbox_inches='tight')
    print('figures in', D)


def stage3(a=None, runs=None):
    """Learning of D2-A (continued) and D3-G; grasps in motion, intrusion and jerk by phase on the same L4 episodes (results/stage3)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 9})
    D, col = FE.OUT / 'stage3', {'D2A_cont': '#257de0', 'D3G': '#f47230', 'D2A_vfix': '#7a7a7a', 'B3': '#19a06e'}
    name = {'D2A_cont': 'D2-A, trained further', 'D3G': 'D3-G', 'D2A_vfix': 'D2-A before', 'B3': 'B3 smooth way round'}
    fig, ax = plt.subplots(1, 4, figsize=(17, 4.2))
    for m in ('D2A_cont', 'D3G'):
        L, V = ([json.loads(x) for x in open(D / m / f)] for f in ('log.jsonl', 'eval.jsonl'))
        t0 = 9.961472
        for lv, ls, q in (('L3', ':', 0), ('L4', '-', 0), ('L2', '-', 1)):
            v = [r for r in V if r['level'] == lv]
            x = [r['transitions'] / 1e6 - t0 for r in v]
            ax[q].plot(x, [100 * r['grasp'] for r in v], 'o' + ls, color=col[m], ms=4, lw=1.2, alpha=.45, label=f'{name[m]}, {lv}, grasp')
            ax[q].plot(x, [100 * r['success'] for r in v], 'o' + ls, color=col[m], ms=5, lw=2, label=f'{name[m]}, {lv}, success')
            if lv != 'L3':
                ax[2].plot(x, [r['jerk'] for r in v], 'o' + ('-' if lv == 'L4' else '--'), color=col[m], ms=4, lw=1.8, label=f'{name[m]}, {lv}')
    G = [json.loads(x) for x in open(D / 'D3G' / 'log.jsonl')]
    try1 = [json.loads(x) for x in open(D / 'D3G_try1' / 'log.jsonl')]
    for R, c, n in ((G, col['D3G'], 'D3-G, switch on at the start'), (try1, '#a04fc4', 'first try, switch off at the start')):
        y = np.convolve(np.pad([100 * r['committed'] / max(1 - r['held'], .01) for r in R], 3, 'edge'), np.ones(7) / 7, 'valid')
        ax[3].plot([r['transitions'] / 1e6 - t0 for r in R], y, color=c, lw=1.8, label=n)
    for q, ttl in zip(ax, ('L3 (dotted), L4: true grasp (pale), true success [%]', 'L2: true grasp (pale), true success [%]', 'squared jerk integral, mean of successes', 'open-gripper steps using the candidate [%]')):
        q.set(title=ttl, xlabel='additional million transitions')
        q.grid(color='#e8e7e3')
        q.legend(frameon=False, fontsize=7)
    ax[0].set_ylim(70, 101), ax[1].set_ylim(70, 101), ax[2].set_ylim(0), ax[3].set_ylim(0)
    fig.tight_layout()
    fig.savefig(D / 'learning.png', dpi=110)

    K = {m: torch.load(FE.EP / f'L4_{m}.pt', weights_only=False)['k'] for m in col}
    fig, ax = plt.subplots(1, 4, figsize=(17, 4.2))
    for m, k in K.items():
        ok = k['true_success'] > 0
        back = ok & (k['i_side'].abs() * 180 / math.pi >= 135)
        for q, x in ((0, k['v_at_hold'][ok]), (1, k['turn_grasp'][ok]), (2, 100 * k['depth_max'][back])):
            x = np.sort(x[x == x].numpy())
            ax[q].plot(x, np.linspace(0, 100, len(x)), color=col[m], lw=1.8, label=name[m])
    for q, ttl in zip(ax, ('speed when the hold is confirmed [m/s]', 'change of direction over the grasp [deg]', 'largest intrusion, starts from behind [cm]')):
        q.set(title=ttl, ylabel='share of successful episodes below [%]', ylim=(0, 100))
        q.grid(color='#e8e7e3')
        q.legend(frameon=False, fontsize=8)
    w = .2
    for i, (m, k) in enumerate(K.items()):
        ok = k['true_success'] > 0
        y = [float(torch.nan_to_num(k[f's_{s}_int'][ok]).mean()) for s in ('far', 'approach', 'closing', 'leaving')]
        b = ax[3].bar(np.arange(4) + (i - 1.5) * w, y, w * .9, color=col[m], label=name[m])
        ax[3].bar_label(b, fmt='%.0f', fontsize=7)
    ax[3].set(title='squared jerk integral by phase', xticks=range(4), xticklabels=('far', 'last 0.6 m', 'closing', 'leaving'))
    ax[3].legend(frameon=False, fontsize=8)
    fig.suptitle('L4, same 2048 starts, successful episodes', fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, .95))
    fig.savefig(D / 'compare.png', dpi=110)


def stage4(a=None, runs=None):
    """D3-G with the start along the gripper (F1) and correlated exploration: learning next to stage 3, intrusion, detours and jerk on the same L4 F1 episodes (results/stage4)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 9})
    D, t0 = FE.OUT / 'stage4', 9.961472
    col, name = {'D3G_corr': '#257de0', 'D3G': '#f47230', 'B3': '#19a06e'}, {'D3G_corr': 'stage 4: F1 + correlated noise', 'D3G': 'stage 3: independent noise', 'B3': 'B3 smooth way round'}
    new, old = D / 'D3G_F1_corr', FE.OUT / 'stage3/D3G'
    fig, ax = plt.subplots(1, 4, figsize=(17, 4.2))
    for p, m in ((new, 'D3G_corr'), (old, 'D3G')):
        L, V = ([json.loads(x) for x in open(p / f)] for f in ('log.jsonl', 'eval.jsonl'))
        for lv, ls in (('L3', ':'), ('L4', '-'), ('L2', '--')):
            v = [r for r in V if r['level'] == lv]
            x = [r['transitions'] / 1e6 - t0 for r in v]
            ax[0].plot(x, [100 * r.get('success_at_end', r['success']) for r in v], 'o' + ls, color=col[m], ms=4, lw=1.6, label=f'{name[m]}, {lv}')
            ax[1].plot(x, [100 * r['depth'] for r in v], 'o' + ls, color=col[m], ms=4, lw=1.6)
            ax[2].plot(x, [r['jerk'] for r in v], 'o' + ls, color=col[m], ms=4, lw=1.6)
        ax[3].plot([r['transitions'] / 1e6 - t0 for r in L], [r['std'] for r in L], color=col[m], lw=1.6)
    for q, ttl in zip(ax, ('true success at the proxy end (old definition) [%]', 'mean largest intrusion of the successes [cm]', 'squared jerk integral, mean of successes', 'learned std of the actions')):
        q.set(title=ttl, xlabel='additional million transitions')
        q.grid(color='#e8e7e3')
    ax[1].set_ylim(0), ax[2].set_ylim(0), ax[3].set_ylim(0)
    ax[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(D / 'learning.png', dpi=110)

    K = {m: torch.load(FE.EP / f'L4_{m}_F1.pt', weights_only=False)['k'] for m in col}
    fig, ax = plt.subplots(1, 4, figsize=(17, 4.2))
    for i, (m, k) in enumerate(K.items()):
        ok, sd = k['true_success'] > 0, k['i_side'].abs() * 180 / math.pi
        x = np.sort(100 * k['depth_max'][ok & (sd >= 135)].numpy())
        ax[0].plot(x, np.linspace(0, 100, len(x)), color=col[m], lw=1.8, label=name[m])
        b = range(0, 180, 30)
        ax[1].plot([q + 15 for q in b], [100 * float(k['depth_max'][ok & (sd >= q) & (sd < q + 30)].mean()) for q in b], 'o-', color=col[m], lw=1.8)
        ax[2].plot([q + 15 for q in b], [float(k['path_in'][ok & (sd >= q) & (sd < q + 30)].mean()) for q in b], 'o-', color=col[m], lw=1.8)
        y = [float(torch.nan_to_num(k[f's_{s}_int'][ok]).mean()) for s in ('far', 'approach', 'closing', 'leaving')]
        h = ax[3].bar(np.arange(4) + (i - 1) * .27, y, .25, color=col[m])
        ax[3].bar_label(h, fmt='%.0f', fontsize=7)
    ax[0].set(title='largest intrusion, starts from behind', xlabel='cm', ylabel='share of successes below [%]')
    ax[1].set(title='mean largest intrusion [cm]', xlabel='start direction from the edge normal [deg]', ylim=(0, None))
    ax[2].set(title='path until the beam [m]', xlabel='start direction from the edge normal [deg]', ylim=(0, None))
    ax[3].set(title='squared jerk integral by phase', xticks=range(4), xticklabels=('far', 'last 0.6 m', 'closing', 'leaving'))
    ax[0].legend(frameon=False, fontsize=8)
    for q in ax[:3]:
        q.grid(color='#e8e7e3')
    fig.suptitle('L4, departure F1, same 2048 starts, successful episodes', fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, .95))
    fig.savefig(D / 'compare.png', dpi=110)


def stage5(a=None, runs=None, new='D3G_g998'):
    """gamma 0.998 against 0.995 (results/stage5): learning, paths by start direction, intrusion."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 9})
    D, t0 = FE.OUT / 'stage5', 9.961472
    col, name = {new: '#257de0', 'D3G_corr': '#f47230', 'B3': '#19a06e'}, {new: 'stage 5: gamma 0.998', 'D3G_corr': 'stage 4: gamma 0.995', 'B3': 'B3 smooth way round'}
    E = {m: [json.loads(x) for x in open(p / 'eval.jsonl')] for m, p in ((new, D / 'D3G_g998'), ('D3G_corr', FE.OUT / 'stage4/D3G_F1_corr'))}
    L = [json.loads(x) for x in open(D / 'D3G_g998/log.jsonl')]
    fig, ax = plt.subplots(2, 4, figsize=(18, 7.6))
    for m, V in E.items():
        v = [r for r in V if r['level'] == 'L4']
        x = [r['transitions'] / 1e6 - t0 for r in v]
        for q, y in ((ax[0, 0], [100 * r['success'] for r in v]), (ax[0, 1], [100 * r['back_depth'] for r in v]), (ax[0, 2], [r['jerk'] for r in v])):
            q.plot(x, y, 'o-', color=col[m], ms=4, lw=1.7, label=name[m])
    v = [r for r in E[new] if r['level'] == 'L4']
    x = [r['transitions'] / 1e6 - t0 for r in v]
    ax[0, 3].plot(x, [100 * r['path_choice']['behind']['shallow_20cm'] for r in v], 'o-', color=col[new], label='intrusion below 20 cm')
    ax[0, 3].plot(x, [100 * r['path_choice']['behind']['enters_from_the_side'] for r in v], 'o--', color=col[new], label='comes in from the side')
    x = [r['transitions'] / 1e6 - t0 for r in L]
    for r in L:                                                             # right after an evaluation only early failures have ended
        if r['episode_return'] <= 5:
            r['episode_return'] = r['episode_discounted'] = float('nan')
    for q, y, c_, lb in ((ax[1, 0], 'episode_return', '#19191f', 'without discount'), (ax[1, 0], 'episode_discounted', '#257de0', 'gamma 0.998'), (ax[1, 1], 'value_explained', '#257de0', None), (ax[1, 2], 'adv_q05', '#8fb8ea', '5 %'), (ax[1, 2], 'adv_median', '#257de0', 'median'), (ax[1, 2], 'adv_q95', '#8fb8ea', '95 %'), (ax[1, 3], 'value_rmse', '#257de0', None)):
        q.plot(x, [r[y] for r in L], color=c_, lw=1.5, label=lb)
    for q, t in zip(ax.flat, ('true success L4 [%]', 'mean largest intrusion, starts from behind [cm]', 'squared jerk integral, L4', 'starts from behind, L4 [% of successes]', 'reward per episode with exploration (gaps: restarts)', 'critic: variance of the return explained', 'advantage (16 steps), quantiles', 'critic: rms difference to the 16-step return')):
        q.set(title=t, xlabel='additional million transitions'), q.grid(color='#e8e7e3')
    ax[0, 0].set_ylim(80, 101), ax[0, 1].set_ylim(0, 40), ax[0, 2].set_ylim(0), ax[0, 3].set_ylim(0, 100), ax[1, 0].set_ylim(0)
    for q in (ax[0, 0], ax[0, 3], ax[1, 0], ax[1, 2]):
        q.legend(frameon=False, fontsize=8)
    fig.tight_layout(), fig.savefig(D / 'learning.png', dpi=110)

    K = {m: torch.load(FE.EP / f'L4_{m}_F1.pt', weights_only=False)['k'] for m in col}
    fig, ax = plt.subplots(3, 6, figsize=(21, 12.5), sharex=True, sharey=True)
    for i, (m, k) in enumerate(K.items()):
        sd, ok = k['i_side'].abs() * 180 / math.pi, k['true_success'] > 0
        for j in range(6):
            q, g = ax[i, j], ok & (sd >= 30 * j) & (sd < 30 * j + 30) & (k['i_dist'] > 1.5)
            for n in g.nonzero()[:14, 0].tolist():
                s = 1 if k['i_side'][n] >= 0 else -1                        # all starts on one side
                e = max(int(float(k['t_ir'][n]) / .2), 1)
                t = k['track'][n].numpy() * [1, s]
                q.fill(*(k['table'][n].numpy() * [1, s]).T, color='#8a6d3b', alpha=.05, lw=0)
                q.plot(*t[:e + 1].T, color=col[m], lw=1.1, alpha=.8), q.plot(*t[e:].T, color='#9a9a9a', lw=.7, alpha=.6)
            q.plot(0, 0, 'o', color='#191919', ms=4), q.set_aspect('equal'), q.set(xlim=(-5, 4), ylim=(-3.5, 5))
            q.set_title(f'{30 * j}-{30 * j + 30} deg: {100 * float(k["depth_max"][g].mean()):.0f} cm', fontsize=9)
        ax[i, 0].set_ylabel(name[m])
    fig.suptitle('L4, F1: paths by start direction (0: open side, 180: behind the table). Object at the origin, nearest edge to the right [m]. Colour: until the beam, grey: leaving. Mean largest intrusion', fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, .97)), fig.savefig(D / 'paths.png', dpi=90)
    fig, ax = plt.subplots(1, 4, figsize=(18, 4.2))
    for i, (m, k) in enumerate(K.items()):
        ok, sd = k['true_success'] > 0, k['i_side'].abs() * 180 / math.pi
        x = np.sort(100 * k['depth_max'][ok & (sd >= 135)].numpy())
        ax[0].plot(x, np.linspace(0, 100, len(x)), color=col[m], lw=1.8, label=name[m])
        b = range(0, 180, 30)
        for q, y in ((ax[1], 'depth_max'), (ax[2], 'path_in')):
            q.plot([z + 15 for z in b], [float(k[y][ok & (sd >= z) & (sd < z + 30)].mean()) * (100 if y == 'depth_max' else 1) for z in b], 'o-', color=col[m], lw=1.8)
        y = [float(torch.nan_to_num(k[f's_{s}_int'][ok]).mean()) for s in ('far', 'approach', 'closing', 'leaving')]
        ax[3].bar_label(ax[3].bar(np.arange(4) + (i - 1) * .27, y, .25, color=col[m]), fmt='%.0f', fontsize=7)
    for q, t in zip(ax, ('from behind: share [%] below this intrusion [cm]', 'mean largest intrusion [cm] by start direction', 'path until the beam [m] by start direction', 'squared jerk integral by phase')):
        q.set(title=t), q.grid(color='#e8e7e3')
    ax[1].set_ylim(0), ax[2].set_ylim(0), ax[3].set(xticks=range(4), xticklabels=('far', 'last 0.6 m', 'closing', 'leaving'))
    ax[0].legend(frameon=False, fontsize=8)
    fig.tight_layout(), fig.savefig(D / 'compare.png', dpi=110)


# ------------------------------------------------------------------ videos
def pick(k, l):
    """Lanes for the videos asked for: closest start to the condition, a success if there is one."""
    ok, d, s, yaw = k['true_success'] > 0, k['i_dist'], k['i_side'].abs() * 180 / math.pi, k['i_yaw'].abs() * 180 / math.pi
    on = lambda x: torch.nan_to_num(x, nan=999.)
    want = {'front_5m': (d - 5).abs() + s / 45, 'side_3m': (d - 3).abs() + (s - 90).abs() / 45, 'back_3m': (d - 3).abs() + (180 - s) / 45, 'back_5m': (d - 5).abs() + (180 - s) / 45, 'yaw_180': (180 - yaw) / 45,
            'keeps_moving': on(k['turn_grasp']) / 45 - 5 * on(k['v_min_ir']).clamp_max(2.) * (k['v_min_ir'] == k['v_min_ir']), 'deep_intrusion': -k['depth_max']}
    if float(k['i_speed'].max()) > .1:
        want.update(fast_start=-k['i_speed'], starts_away=(180 - k['i_away'].abs() * 180 / math.pi) / 45 - k['i_speed'])
    if 'commit_first' in k:                                                 # D3-G: longest use, largest changes of the candidate
        want['candidate_changes'] = -(k['cand_yaw'] / k['cand_steps'].clamp_min(1)) - 100 * (k['committed'] > 8).float()
    out = {}
    for n, c in want.items():
        out[n] = int((c + 1000 * ~ok + 1e4 * torch.tensor([j in out.values() for j in range(len(d))])).argmin())
    for r in (2, 3, 4, 5, 6, 7):
        if ((k['reason'] == r) & ~ok).any():
            out['fail_' + REASONS[r]] = int(((k['reason'] == r) & ~ok).float().argmax())
    return out, ok


def pick4(k):
    """Stage 4: the scenes asked for. Seconds and cm are only used to choose the lanes."""
    ok, d, s, yaw = k['true_success'] > 0, k['i_dist'], k['i_side'].abs() * 180 / math.pi, k['i_yaw'].abs() * 180 / math.pi
    dep, n = 100 * k['depth_max'], k['cand_steps'].clamp_min(1) if 'cand_steps' in k else None
    turn, slow = torch.nan_to_num(k['turn_grasp'], nan=180.), torch.nan_to_num(k['v_min_ir'], nan=0.)
    want = {'faces_away': (180 - yaw) / 20 - k['i_speed'], 'from_behind': (180 - s) / 10 + (d - 3).abs(), 'fast_5m': (d - 5).abs() * 4 - k['v_max'] * 2, 'detour': 50. * (s < 135) + dep, 'over_the_edge': (dep - 6).abs() + 20. * (s < 90), 'keeps_moving': turn / 45 - 5 * slow,
            'deepest_success': -dep}
    if n is not None:
        moved = k['cand_yaw'] / n + 5 * k['cand_pos'] / n
        want.update(candidate_early=-k['commit_first'] + 3 * moved / moved.median(), candidate_changes=-moved - 5. * k['switches'].clamp_max(4) / 4)
    out = {}
    for q, c in want.items():
        out[q] = int((c + 1000 * ~ok + 1e4 * torch.tensor([j in out.values() for j in range(len(d))])).argmin())
    bad = (~ok).nonzero()[:, 0].tolist()
    seen = {}
    for i in bad:                                                           # up to two of every kind of failure
        r = REASONS[int(k['reason'][i])]
        if seen.get(r, 0) < 2:
            seen[r] = seen.get(r, 0) + 1
            out[f'fail_{r}_{seen[r]}'] = i
    return out, ok


def video(a, runs):
    n = min(a.episodes, 1024)
    back = None
    for l in a.levels:
        for m, p in runs:
            c = FE.cfg_of(m, p, {**LEVELS[l], 'num_envs': n, 'seed': FE.SEED, **parse_set(a.set)})
            back = back or FE.backend(c)
            env = FarEnv(c, FE.DEV, back, record=True)
            env.gen.manual_seed(FE.SEED)
            with torch.inference_mode():
                fn = FE.method(env, m, p)
                env.reset(torch.ones(n, dtype=torch.bool, device=FE.DEV))
                env.gen.manual_seed(FE.SEED)
                scene = {}

                def first(e, fn=fn):
                    if not scene:
                        scene.update({q: x.cpu() for q, x in e.scene.items()})
                    return fn(e)
                k, rec = FE.rollout(env, first, keep_frames=True)
            lanes, ok = pick4(k) if c.depart == 'front' else pick(k, l)
            d = FE.OUT / 'videos' / (a.name if a.name != 'report' else '') / f'{l}_{m}'                     # --name stage4: own folder
            d.mkdir(parents=True, exist_ok=True)
            for name, i in lanes.items():
                draw(env, scene, rec, i, d / f"{name}_{'ok' if ok[i] else REASONS[int(k['reason'][i])]}.mp4", f'{m} {l} {name}', k)
            print('RES', l, m, {q: (i, bool(ok[i])) for q, i in lanes.items()}, flush=True)
    FE.leave()


def draw(env, scene, rec, i, path, title, k, stride=5):
    import imageio.v2 as imageio
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    import gripper as G
    from trajectory import Planner
    s = {q: x[i].numpy() for q, x in scene.items()}
    F, plans = [], []
    for pl, fr, done in rec:
        if bool(done[i]):
            break
        T = pl['T1'] + pl['T2']
        u = torch.linspace(0, 1, 25, device=T.device)[None] * T[i:i + 1, None]
        plans.append((Planner.sample({q: pl[q][i:i + 1] for q in ('c1', 'c2', 'T1', 'T2')}, u)[0][0].cpu().numpy(), float(T[i])))
        F += [({q: x[i].cpu().numpy() for q, x in f.items()}, len(plans) - 1) for f in fr if bool(f['live'][i])]
    A = lambda q: np.stack([f[q] for f, _ in F])
    P, V, Aref, J, D, S = A('p'), A('v'), A('aref'), A('jref'), A('depth'), A('state')
    t = (np.arange(len(F)) + 1) * env.cfg.tick
    c_, s_ = math.cos(s['tyaw']), math.sin(s['tyaw'])
    tab = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]]) * s['half'] @ np.array([[c_, s_], [-s_, c_]]) + s['centre']
    allp = np.concatenate((P[:, :2], tab, s['region'][None]))
    mid, half = (allp.max(0) + allp.min(0)) / 2, max((allp.max(0) - allp.min(0)).max() / 2 + .3, .8)
    pts = G.GripperPoints('cpu')
    outline = lambda p, q: pts(torch.tensor(p[None]), torch.tensor(q[None]))[0].numpy()
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
    big, zoom, side = fig.add_axes([.04, .07, .43, .84]), fig.add_axes([.52, .50, .25, .42]), fig.add_axes([.52, .30, .25, .13])
    ser = [fig.add_axes([.82, y, .165, .13]) for y in (.79, .60, .41, .22)]
    txt = fig.text(.52, .235, '', va='top', family='monospace', fontsize=9.5)
    fig.text(.04, .96, title, fontsize=12)
    col = ('#7a7a7a', '#f47230', '#19a06e')
    i_ir, i_hold = (int(np.argmax(m)) if m.any() else len(F) for m in (A('ir') & (S < 2), S == 2))
    i_deep, g3 = int(np.argmax(D)), env.cfg.method == 'D3G'
    vh, jn = np.linalg.norm(V[:, :2], axis=1), np.linalg.norm(J[:, :3], axis=1)
    for q, y, n in zip(ser, (vh, np.linalg.norm(Aref[:, :2], axis=1), jn, 100 * D), ('speed [m/s]', 'acceleration [m/s2]', 'jerk [m/s3]', 'intrusion depth [cm]')):
        q.plot(t, y, color='#257de0', lw=1)
        q.set_title(n, fontsize=8)
        q.tick_params(labelsize=7)
        q.set_xlim(0, t[-1])
    cur = [q.axvline(0, color='#191919', lw=.8) for q in ser]
    w = imageio.get_writer(path, fps=round(1 / (stride * env.cfg.tick)), macro_block_size=8, codec='libx264', quality=7)
    ang = np.linspace(0, 2 * np.pi, 40)
    ids = list(range(0, len(F), stride)) + [len(F) - 1] * 20
    for n in ids:
        f, j = F[n]
        g = outline(f['p'], f['q'])
        for ax, lim in ((big, None), (zoom, .32)):
            ax.clear()
            ax.fill(tab[:, 0], tab[:, 1], color='#e3d2b8')
            ax.plot(tab[:, 0], tab[:, 1], color='#8a6d3b', lw=1)
            ax.add_patch(plt.Circle(s['region'], env.cfg.region_r, color='#19a06e', fill=bool(f['passed']), alpha=.6 if f['passed'] else 1, lw=1.5))
            ax.plot(P[:n + 1, 0], P[:n + 1, 1], color='#191919', lw=1.3)
            ax.plot(plans[j][0][:, 0], plans[j][0][:, 1], color='#c026a8', lw=2)
            ax.plot(*plans[j][0][-1, :2], 'D', color='#c026a8', ms=5)
            ax.plot(g[:, 0], g[:, 1], '.', color=col[int(f['state'])], ms=2 if lim is None else 5)
            ax.fill(f['obj'][0] + s['d'] / 2 * np.cos(ang), f['obj'][1] + s['d'] / 2 * np.sin(ang), color='#257de0')
            k_ = .35 if lim is None else .12                                # velocity over 0.35 / 0.12 s; line: yaw of the gripper
            ax.annotate('', f['p'][:2] + k_ * f['v'][:2], f['p'][:2], arrowprops=dict(arrowstyle='->', color='#d62f2f', lw=1.8))
            ax.plot(*np.stack((f['p'][:2], f['p'][:2] + (.25 if lim is None else .1) * np.array([math.cos(f['p'][3]), math.sin(f['p'][3])])), 1), color=col[int(f['state'])], lw=1.5)
            for i_, mk, c_m in ((i_ir, 'X', '#c9a100'), (i_hold, '*', '#19a06e')):
                if i_ <= n:
                    ax.plot(*P[i_, :2], mk, color=c_m, mec='#191919', mew=.6, ms=9, zorder=5)
            if g3 and int(f['state']) == 0:                                 # grasp candidate: place, yaw, entry velocity; filled while the plan runs through it
                q_ = f['cand']
                e_ = q_[:2] - (.22 if lim is None else .1) * np.array([math.cos(q_[3]), math.sin(q_[3])])
                ax.plot(*np.stack((e_, q_[:2]), 1), color='#0b8f9c', lw=2.5 if f['commit'] else 1, ls='-' if f['commit'] else ':')
                ax.plot(*q_[:2], 'o', mfc='#0b8f9c' if f['commit'] else 'none', color='#0b8f9c', ms=6)
            ax.set_aspect('equal')
            ax.tick_params(labelsize=7)
        big.plot(*P[0, :2], 'o', mfc='none', color='#191919', ms=8)
        big.set(xlim=(mid[0] - half, mid[0] + half), ylim=(mid[1] - half, mid[1] + half))
        zoom.set(xlim=(f['p'][0] - .32, f['p'][0] + .32), ylim=(f['p'][1] - .32, f['p'][1] + .32))
        big.set_title('top view [m]: black path so far, magenta current plan, green circle exit, red velocity,\nX beam, star hold' + (', teal grasp candidate (filled: in use)' if g3 else ''), fontsize=8.5)
        zoom.set_title('around the gripper', fontsize=9)
        side.clear()
        side.plot(t[:n + 1], P[:n + 1, 2] - s['top'], color='#191919', lw=1)
        side.plot(t[:n + 1], A('obj')[:n + 1, 2] - s['h'] / 2 - s['top'], color='#257de0', lw=1)
        side.axhline(0, color='#8a6d3b', lw=1)
        side.set(xlim=(0, t[-1]), ylim=(-.05, .5))
        side.set_title('height above the table [m]: TCP black, bottom of the object blue', fontsize=7.5)
        side.tick_params(labelsize=7)
        for x in cur:
            x.set_xdata([t[n]] * 2)
        end = n == len(F) - 1
        txt.set_text('\n'.join((f't {t[n]:5.2f} s     speed {vh[n]:4.2f} m/s  (limit {float(s["v_max"]):.2f})', f"gripper {('OPEN', 'CLOSING', 'HOLDING')[int(f['state'])]:8s} IR {'blocked' if f['ir'] else 'clear'}", f"held {'yes' if f['held'] else 'no '}     exit {'passed' if f['passed'] else 'not yet'}",
                                f'intrusion {100 * D[n]:4.1f} cm   largest so far {100 * D[:n + 1].max():4.1f} cm', f'plan duration {plans[j][1]:.2f} s', (f"RESULT: {'true success' if k['true_success'][i] > 0 else 'failed'} ({REASONS[int(k['reason'][i])]})" if end else ''))))
        fig.canvas.draw()
        w.append_data(np.asarray(fig.canvas.buffer_rgba())[..., :3])
    w.close()
    fig.savefig(str(path)[:-4] + '.png', dpi=80)                             # last frame with the time series
    plt.close(fig)


if __name__ == '__main__':
    stage3()
