"""Interim and final figures of a run: python -m ee_grasp_field.explore.report RUN -> <RUN>/{function.pt,report.json,figures/*.png}. The function is fitted to grid + Sobol + rounds, judged only by the check trials."""
import json
import math
import sys

import torch

from .model import DEV, Model, neighbours, scores
from .run import LEARN, folder, gate, read, shards
from .space import Space, load

D = math.pi / 180
NOMINAL = dict(vz=0., h=.09, m=.11, mu_f=.7, mu_t=.7, edge=0., depth=.12, close=.4, delay=.01, torque=1.3)
r3 = lambda v: round(float(v), 3)


def points(sp, n, **k):
    X = torch.zeros(n, len(sp.names))
    for a, j in sp.i.items():
        v = k.get(a, NOMINAL.get(a, 0.))
        X[:, j] = v
    return X


def best(m, sp, clears=(.005, .012, .02, .03, .04, .055), sides=25, **k):
    """Largest rate over the aim (side) and the height, both chosen by the caller of the gripper: k: tensors of one length. -> p, side, clear"""
    n, s = len(next(v for v in k.values() if torch.is_tensor(v))), torch.linspace(-.048, .048, sides)
    P = torch.stack([m(points(sp, n, side=float(a), clear=c, **k)) for c in clears for a in s], 1)
    v, i = P.max(1)
    return v.cpu(), s[i.cpu() % sides], torch.tensor(clears)[i.cpu() // sides]


def main(run):
    run = folder(run)
    conf = load(run / 'config.json')
    sp, z = Space(conf), shards(run)
    (run / 'figures').mkdir(exist_ok=True)
    X, y, w, s = read(run, LEARN)
    m = Model(conf).fit(X, y)
    m.save(run / 'function.pt')
    out = dict(trials={st: sum(q['done'] * q['lanes'] for q in z if q['stage'] == st) for st in ('grid', 'gate', 'sobol', 'adapt', 'check', 'old')}, numbers_in_the_function=len(m.c), gate=gate(run), learned_from=len(X), success_by_stage={}, why={}, check={}, learning={}, region={}, old={})
    from ..sim import WHY
    for st in LEARN:
        a = read(run, (st,))
        if len(a[1]):
            out['success_by_stage'][st] = r3(a[1].mean())
            out['why'][st] = {WHY[k]: r3((a[2] == k).float().mean()) for k in range(7)}
    C = read(run, ('check',))
    if len(C[1]):
        n = conf['lanes']
        part = (torch.arange(len(C[1])) // n) % 4 < 2
        p = m(C[0]).cpu()
        U, V = sp.unit(X).to(DEV), sp.unit(C[0]).to(DEV)
        # what the trials themselves say: 25 nearest neighbours; lengths of the axes by how much the function changes along them
        g = torch.stack([(m(sp.scale((sp.unit(X[:20000]) + e * .05).clamp(0, 1))) - m(X[:20000])).abs().mean() for e in torch.eye(len(sp.names))])
        q = neighbours(V, U[-600_000:], 25, scale=(g / g.max()).clamp_min(.03).sqrt())[1]
        knn = y.to(DEV)[-600_000:][q].mean(1).cpu()
        for lab, k in (('even over all ranges', part), ('near the border', ~part)):
            out['check'][lab] = scores(p[k], C[1][k]) | dict(nearest_25_trials={a: b for a, b in scores(knn[k], C[1][k]).items() if a in ('log_loss', 'auc', 'brier', 'calibration_error')})
        out['weight_of_the_variables'] = dict(sorted({a: r3(b / float(g.max())) for a, b in zip(sp.names, g.tolist())}.items(), key=lambda t: -t[1]))
        for f in (.1, .25, .5, 1.):                                          # does more help?
            i = torch.randperm(len(X), generator=torch.Generator().manual_seed(1))[:int(f * len(X))]
            e = Model(conf).fit(X[i], y[i])(C[0]).cpu()
            out['learning'][str(len(i))] = {lab: {a: scores(e[k], C[1][k])[a] for a in ('log_loss', 'auc')} for lab, k in (('even', part), ('border', ~part))}
        O = read(run, ('old',), grip='old')
        if len(O[1]):
            a, b, x = C[1][:len(O[1])], O[1], C[0][:len(O[1])]
            v = x[:, sp.i['v']]
            out['old'] = {f'{lo} .. {hi} m/s': dict(n=int(k.sum()), new=r3(a[k].mean()), old=r3(b[k].mean()), only_new=int((a[k] > b[k]).sum()), only_old=int((a[k] < b[k]).sum())) for lo, hi in ((.1, .5), (.5, 1.), (1., 1.5), (1.5, 2.)) for k in [(v >= lo) & (v < hi)]} | dict(note='the old gripper always closes with 0.10 m/s, whatever the trial says; delay as in the trial')
    # region by diameter: pitch x direction, best aim and height, nominal object
    ds, vs = (.020, .030, .040, .050, .060), (.25, .5, 1., 1.5)
    pit, al = torch.arange(-45, 91, 3.), torch.arange(-180, 181, 4.)
    pp, aa = (t.flatten() for t in torch.meshgrid(pit, al, indexing='ij'))
    M = torch.zeros(len(ds), len(vs), len(pit), len(al))
    for i, d in enumerate(ds):
        for j, v in enumerate(vs):
            p, _, _ = best(m, sp, pitch=pp, al=aa, d=d, v=v)
            M[i, j] = p.view(len(pit), len(al))
            a = (p >= .9).view(len(pit), len(al))
            row = lambda q: a[int((pit - q).abs().argmin())]
            out['region'][f'{round(1000 * d)} mm, {v} m/s'] = dict(share_at_least_90=r3(a.float().mean()), pitch_at_al_0=[float(t) for t in pit[a[:, int(al.abs().argmin())]][[0, -1]]] if bool(a[:, int(al.abs().argmin())].any()) else None, al_by_pitch={str(q): [float(t) for t in al[row(q)][[0, -1]]] if bool(row(q).any()) else None for q in (0, 15, 30, 45, 60, 90)})
    json.dump(out, open(run / 'report.json', 'w'), indent=1)
    figures(run, conf, sp, m, M, ds, vs, pit, al, X, y, out)
    e = out['check'].get('even over all ranges', {})
    print('trials learned from', len(X), '| check even: auc', e.get('auc'), 'log loss', e.get('log_loss'), 'of', e.get('log_loss_of_the_mean'), 'says 90 % ->', (e.get('where_it_says_90') or {}).get('grasped'), '| border: auc', out['check'].get('near the border', {}).get('auc'), 'says 90 % ->', (out['check'].get('near the border', {}).get('where_it_says_90') or {}).get('grasped'))


def figures(run, conf, sp, m, M, ds, vs, pit, al, X, y, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    cm = LinearSegmentedColormap.from_list('b', ['#f3f4f6', '#a9c9ee', '#2a78d6', '#123a6b'])
    fig, ax = plt.subplots(len(ds), len(vs), figsize=(15, 2.5 * len(ds)), sharex=True, sharey=True)
    for i, d in enumerate(ds):
        for j, v in enumerate(vs):
            z = ax[i, j]
            im = z.pcolormesh(al, pit, 100 * M[i, j], cmap=cm, vmin=0, vmax=100, shading='nearest', rasterized=True)
            z.contour(al, pit, M[i, j], levels=[.9], colors='#eb6834', linewidths=1.6)
            z.set_title(f'{v} m/s', fontsize=10) if i == 0 else None
            z.set_ylabel(f'{round(1000 * d)} mm\nPitch [deg]') if j == 0 else None
            z.set_xlabel('direction of travel - yaw [deg]', fontsize=9) if i == len(ds) - 1 else None
            z.set_xticks(range(-180, 181, 60)), z.set_yticks(range(-45, 91, 45)), z.tick_params(labelsize=8), [s.set_visible(False) for s in z.spines.values()]
    fig.colorbar(im, ax=ax, shrink=.5, pad=.01)
    fig.suptitle(f'Function fitted to {len(X)} trials: success [%] with the best aim and height; object 9 cm high, 110 g, friction 0.7, closing 0.40 m/s, level way. Orange: 90 %', y=.92, fontsize=11)
    fig.savefig(run / 'figures/region.png', dpi=105, bbox_inches='tight'), plt.close(fig)
    if out['check']:
        fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
        for z, (lab, c) in zip(ax, out['check'].items()):
            b = c['said_and_found']
            z.plot([0, 100], [0, 100], color='#6b7280', lw=1), z.plot([100 * q[0] for q in b], [100 * q[1] for q in b], 'o-', color='#2a78d6', lw=2, ms=5)
            [z.annotate(q[2], (100 * q[0], 100 * q[1]), textcoords='offset points', xytext=(5, -11), fontsize=7.5, color='#6b7280') for q in b]
            z.set_title(f'Check, {lab}: AUC {c["auc"]}', fontsize=10), z.set_xlabel('function says [%]'), z.set_ylabel('grasped in new trials [%]')
        for k, col in (('even', '#2a78d6'), ('border', '#eb6834')):
            ax[2].plot([int(n) for n in out['learning']], [v[k]['log_loss'] for v in out['learning'].values()], 'o-', color=col, lw=2, label=k)
        ax[2].set_xscale('log'), ax[2].set_title('Does more help? Log loss of the check', fontsize=10), ax[2].set_xlabel('trials learned from'), ax[2].legend(frameon=False)
        for z in ax:
            z.grid(alpha=.25), z.spines[['top', 'right']].set_visible(False)
        fig.tight_layout(), fig.savefig(run / 'figures/check.png', dpi=110), plt.close(fig)


if __name__ == '__main__':
    main(sys.argv[1])
