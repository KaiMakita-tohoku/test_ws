"""Result of a training of V0 and V1 (rules: knowledge/tasks/ee_field_rl.md, 9): python -m ee_field_rl.result RUN [U] -> results/result_<RUN>.json, figures/<RUN>_{learning,speed,freedom,behind}.png
The motion of the gripper itself and what the whole robot can do are kept apart. Nothing here runs the simulator."""
import json
import math
import sys

import torch

from ee_geometry_rl import config as K
from ee_whole_body import standard as ST

from . import config as F
from . import policy as PO
from . import trajectory as T
from . import whole as WH
from .check import r3
from .check_report import quant

import gripper as G
import pose as P
import train5 as T5

DEV, D, SIDES = F.DEV, math.pi / 180, ST.SIDES
Q5 = (.1, .25, .5, .75, .9)
NAMES = dict(pitch='pitch [deg]', alpha='travel - yaw [deg]', across='correction of the aim [mm]', speed='speed at the grasp [m/s]', low='lowest point above the board [mm]')


def ci(v):
    import evaluator5 as V
    return [round(100 * x, 1) for x in V.ci(v.float())]


def mean_ci(v):
    v = v[torch.isfinite(v)].float()
    return [r3(v.mean()), r3(1.96 * v.std() / len(v) ** .5)] if len(v) > 1 else None


# ------------------------------------------------------------------ room under the gripper over the board
def least_room(p, q, s, on, part=40):
    """Lowest place of any point of the gripper that is inside of the outline of the board, above its top [mm]; nan if the gripper is never over it. p [n, T, 5], q [n, T, 2], on [n, T]."""
    X, out = G.GripperPoints(DEV), []
    for a in range(0, len(p), part):
        x, y, w = p[a:a + part].to(DEV).float(), q[a:a + part].to(DEV).float(), on[a:a + part].to(DEV)
        z = {k: s[k][a:a + part].to(DEV) for k in ('centre', 'tyaw', 'half', 'top')}
        n, L = x.shape[:2]
        low = torch.full((n,), 9., device=DEV)
        for b in range(0, L, 100):
            u = P.gripper_points(X, x[:, b:b + 100].reshape(-1, 5), y[:, b:b + 100].reshape(-1, 2)).view(n, -1, len(X.p), 3)
            d = u[..., :2] - z['centre'][:, None, None]
            c, k = torch.cos(z['tyaw'])[:, None, None], torch.sin(z['tyaw'])[:, None, None]
            l = torch.stack((c * d[..., 0] + k * d[..., 1], -k * d[..., 0] + c * d[..., 1]), -1).abs()
            inside = (l < z['half'][:, None, None]).all(-1) & w[:, b:b + 100, None]
            low = torch.minimum(low, torch.where(inside, u[..., 2] - z['top'][:, None, None], 9.).flatten(1).amin(1))
        out.append(low.cpu())
    v = torch.cat(out)
    return torch.where(v < 8, 1000 * v, torch.nan)


class Set:
    """All that is known about the 128 motions of one policy."""

    def __init__(self, name):
        self.name, self.r = name, WH.rows(name)
        self.c, self.p = (torch.load(ST.OLD / f'cache/{f}_{name}.pt', map_location='cpu', weights_only=False) for f in ('cand', 'phys'))
        c, r, j = self.c, self.r, self.p['judged']
        five = lambda x: torch.nn.functional.pad(x, (0, 5 - x.shape[-1]))
        self.s, self.ref, self.v, n = c['scene'], five(c['motion']['pref']), five(c['motion']['vref']), torch.arange(128)
        self.ticks, L = c['ticks'].long(), self.ref.shape[1]
        self.t = torch.arange(L)[None]
        self.on = self.t < self.ticks[:, None]
        self.beam, self.shut = j['beam'].long(), torch.where(j['shut'] > 0, j['shut'], (c['t_grasp'] * 100).long() + 30).long()
        self.fine = c['some'].bool()
        until = self.on & (self.t <= self.shut[:, None]) & self.fine[:, None]
        open_ = torch.where(self.t[..., None] <= torch.where(self.beam >= 0, self.beam, self.shut)[:, None, None], G.TRAVEL, 0.).expand(128, L, 2)
        closed = ((self.s['d'] / 2 - G.PAD_Y0).clamp(0, G.TRAVEL))[:, None, None]
        r['room_plan'] = least_room(self.ref, torch.where(open_ > 0, open_, closed.expand(128, L, 2)), self.s, until)
        if 'series' in self.p:
            S = self.p['series']
            m = S['p'].shape[1]
            t = torch.arange(m)[None]
            r['room_real'] = least_room(S['p'], S['q'], self.s, (t < self.ticks[:, None]) & (t <= self.shut[:, None]) & self.fine[:, None])
        r['contact'] = (j['contact'] > 2) & self.fine
        r['turn'] = j['turn'].float()
        f = ST.HERE / f'cache/bf_track_{name}.pt'
        self.track = torch.load(f, weights_only=False) if f.exists() else None
        if self.track is not None:
            X, e = self.track, ST.tracked(name)[0]
            t = torch.arange(1, X['base'].shape[1] + 1)[None]
            p, _ = ST.pitch_of_axis(X['axis'], X['tcp_yaw'])
            x = torch.cat((X['tcp'], X['tcp_yaw'][..., None], (p * D)[..., None]), -1)
            v = least_room(x, X['finger'][..., None].expand(-1, -1, 2), e['scene'], (t <= e['hold'][:, None]) & (t <= e['last'][:, None] * 10))
            r['room_whole'] = torch.full((128,), torch.nan).index_copy_(0, X['item'], v)
        r['speed_now'] = self.v[..., :2].norm(dim=-1)
        r['around_no_stop'] = r['no_stop'].bool() & ~r['across'].bool()
        for q in F.SPEEDS:
            r[f'fast_{q}'] = r['grasp'].bool() & (r['slowest'] >= q) & (r['turn'] <= 90)
        self.kinds = c['kind']

    def sections(self):
        b, h = self.beam[:, None], self.shut[:, None]
        return dict(approach=self.on & (self.t < b - 30), grasp=self.on & (self.t >= b - 30) & (self.t <= h + 30), leaving=self.on & (self.t > h + 30))


def gripper(z, w=None):
    """The motion of the gripper itself."""
    r, f = z.r, z.fine
    w = torch.ones(128, dtype=torch.bool) if w is None else w
    g = r['grasp'].bool() & w
    sp = {k: dict(mean=quant(((r['speed_now'] * m).sum(1) / m.sum(1).clamp_min(1))[f & w & m.any(1)], (.1, .5, .9), 2), slowest=quant(torch.where(m, r['speed_now'], 9.).amin(1)[f & w & m.any(1)], (.1, .5, .9), 2)) for k, m in z.sections().items()}
    return dict(starts=int(w.sum()), strict_grasp=ci(r['grasp'][w]), grasp_no_stop=ci(r['no_stop'][w]), grasp_and_never_below={str(q): ci(r[f'fast_{q}'][w]) for q in F.SPEEDS}, outside_of_the_limits=ci(~f[w]), crossing_the_board_before_the_grasp=ci(r['across'][w].bool() & f[w]), table_contact=ci(r['contact'][w]),
                v_hold=quant(r['v_hold'][g], (.1, .5, .9), 2), slowest_around_the_grasp=quant(r['slowest'][g], (.1, .5, .9), 2), speed_by_section=sp, seconds=quant(r['seconds'][f & w], (.1, .5, .9), 2), **{k: quant(r[k][f & w], (.1, .5, .9), 2) for k in ('jerk', 'jerk_yaw', 'jerk_pitch', 'rear', 'deep')})


def interference(z):
    """Parts of the robot in the board in the best attempt of the search, by section; found ones keep clear of it, so these are the ones not found. Besides the parts that touch while the robot follows (diagnosis)."""
    import tables
    import whole as B
    from collision import PARTS
    d, _, _ = ST.motions(z.name)
    L = torch.load(ST.HERE / f'cache/bf_{z.name}.pt', weights_only=False)
    d, R, tot = ST.some(d, L['item']), tables.Reach(), {}
    M = B.Given('w', d['pref'], d['ticks'], d['hold'], d['beam'], d['scene'])
    Tb, h = M.boxes(True)
    x = L['x'].to(DEV)
    lost = (~L['ok']).nonzero()[:, 0].tolist()
    for m in lost:
        k = int(M.live[m].sum())
        y = x[m, :k]
        W = R.r.stand(y[:, :3], y[:, 3:5].clamp(0, .252))
        q, _ = R.S.box_distance(W, y[:, 5:], y[:, 3:5].clamp(0, .252), (Tb[m:m + 1].expand(k, -1, -1, -1), h[m:m + 1].expand(k, -1, -1)), each=True)
        t, b, g = torch.arange(k, device=DEV) * .1, float(d['beam'][m]) * .01, float(d['hold'][m]) * .01
        for w, o in dict(approach=t < b - .3, grasp=(t >= b - .3) & (t <= g + .3), leaving=t > g + .3).items():
            for i, p in enumerate(PARTS):
                tot.setdefault(w, {}).setdefault(p, 0)
                tot[w][p] += int(bool((q[o, i] < 0).any()))
            tot[w]['any'] = tot[w].get('any', 0) + int(bool((q[o] < 0).any()))
    kinds = z.r['conditions']
    only = {}
    for m in range(len(kinds)):
        bad = [k for k, v in zip(WH.W.KINDS, kinds[m]) if not v]
        if len(bad) == 1:
            only[bad[0]] = only.get(bad[0], 0) + 1
    return dict(searched=len(kinds), not_found=len(lost), in_the_board_by_section={w: {p: v for p, v in o.items() if v} for w, o in tot.items()}, conditions_broken={k: int((~kinds[:, i].bool()).sum()) for i, k in enumerate(WH.W.KINDS[:14])}, the_only_condition_broken=only,
                following_touches={p: int(v) for p, v in zip(PARTS, (z.r['touches_part'] < 0)[z.r['whole'].bool()].sum(0)) if v} if 'touches_part' in z.r else None)


def robot(z, w=None):
    r = z.r
    w = torch.ones(128, dtype=torch.bool) if w is None else w
    h = r['whole'].bool() & w
    return dict(whole=ci(r['whole'][w]), main=ci(r['main'][w]), around_and_main=ci(r['around_main'][w]), base_slowest=quant(r['base_slowest'][h], (.1, .5, .9), 2) if bool(h.any()) else None, base_mean=quant(r['base_mean'][h], (.1, .5, .9), 2) if bool(h.any()) else None, main_with_base_at_least={str(q): ci(r[f'main_{q}'][w]) for q in F.EVALUATION['forward']}, diagnosis_following={k: ci(r[k][w]) for k in ('success', 'rolls_on', 'end') if k in r})


def room(z):
    r, out = z.r, {}
    for how in ('room_plan', 'room_real'):
        if how not in r:
            continue
        o = out[how] = {}
        for a, b in ((-99, 3), (3, 6), (6, 11), (11, 999)):
            m = z.fine & (r[how] >= a) & (r[how] < b)
            c = lambda k: int(r[k][m].bool().sum())
            o[f'{a} .. {b} mm'.replace('-99 ..', 'below').replace(' .. 999', ' and more')] = dict(motions=int(m.sum()), grasp=c('grasp'), contact=c('contact'), no_stop=c('no_stop'), whole=c('whole'), main=c('main'), **(dict(followed=int((m & torch.isfinite(r['room_whole'])).sum()), hand_in_the_board_while_following=int((m & (r['room_whole'] < 0)).sum()), of_the_whole_found=int((m & r['whole'].bool() & (r['room_whole'] < 0)).sum())) if 'room_whole' in r else {}))
        o['never over the board'] = int((z.fine & ~torch.isfinite(r[how])).sum())
        o['quantiles'] = quant(r[how][z.fine & torch.isfinite(r[how])], Q5, 1)
    # were the ones not found too low, or something else?
    m = z.fine & torch.isfinite(r['room_plan']) & r['no_stop'].bool()
    out['found_against_not_mm'] = dict(found=quant(r['room_plan'][m & r['whole'].bool()], Q5, 1), not_found=quant(r['room_plan'][m & ~r['whole'].bool()], Q5, 1))
    return out


# ------------------------------------------------------------------ freedom of the grasp
def model(run, v, u):
    return PO.load(torch.load(F.CACHE / f'{run}_{v}_u{u}.pt', map_location=DEV, weights_only=False))


def grasp_numbers(a, f, s):
    """Most likely motion of every start: numbers of the grasp in units, kind; spread of ONE draw [same units]."""
    with torch.no_grad():
        o = T.observe(s)
        k, _, x = a.most_likely(o)
        p = T.plans(s, k, x, f)
        y, sd = T.T.to_plan(x), a.head.log_std.exp()[0]
    i = ((p['tg'] * 100).round().long() - 1).clamp(0, p['R'][1].shape[1] - 1)
    v = dict(pitch=p['grasp'][:, 4] / D, alpha=p['alpha'] / D, across=1000 * (f['ACROSS'] or 0) * y[:, T.G0 + 1], speed=p['R'][1][torch.arange(len(i), device=DEV), i, :2].norm(dim=-1), low=1000 * (p['grasp'][:, 2] - s['top'] - WH_lowest(p['grasp'][:, 4])))
    one = dict(pitch=float(sd[T.N_PITCH]) * 15 if f['PITCH'] else 0., alpha=float(sd[T.N_ALPHA]) * f['ALPHA'], across=float(sd[T.G0 + 1]) * 1000 * (f['ACROSS'] or 0), speed=float(sd[T.G0 + 5]) * (f['FAST'][1] - f['FAST'][0]) / 2)
    return {q: z.cpu() for q, z in v.items()}, k.cpu(), one, p['fine'].cpu(), o.cpu()


def WH_lowest(th):
    from ee_grasp_field.explore.space import lowest
    return lowest(th)


def explained(o, y, folds=5):
    """Share of the variance of y that a linear rule on what the policy sees explains on starts not used for it."""
    o = torch.cat(((o - o.mean(0)) / o.std(0).clamp_min(1e-3), torch.ones(len(o), 1)), 1).double()
    y, e = y.double(), torch.zeros(len(y)).double()
    if float(y.std()) < 1e-6:
        return None
    for k in range(folds):
        t = torch.arange(len(y)) % folds == k
        A = o[~t]
        w = torch.linalg.solve(A.T @ A + 3. * torch.eye(A.shape[1]).double(), A.T @ (y[~t] - y[~t].mean()))
        e[t] = y[t] - y[~t].mean() - o[t] @ w
    return r3(1 - e.square().mean() / y.var())


def freedom(run, u, sets):
    """2,560 starts of the training pools (no physics) for the first and the last model; and by side."""
    import main5 as M5
    S = [T5.ready(x) for x in torch.load(K.OLD_CACHE / 'main_starts_1.pt', weights_only=False)[:5]]      # starts that this training has not seen
    out, keep = {}, {}
    for v in ('V0', 'V1'):
        out[v] = {}
        for lab, q in (('before', 0), ('after', u)):
            a, f = model(run, v, q)
            Z = [grasp_numbers(a, f, s) for s in S]
            n = {k: torch.cat([z[0][k] for z in Z]) for k in Z[0][0]}
            kind, fine, o = (torch.cat([z[i] for z in Z]) for i in (1, 3, 4))
            side = torch.cat([M5.side_of(s).cpu() for s in S])
            out[v][lab] = dict(fine=r3(fine.float().mean()), via_states=[r3((kind == h).float().mean()) for h in range(3)], numbers={k: dict(quantiles=quant(x[fine], Q5, 2), spread_over_the_starts=r3(x[fine].std()), spread_of_one_draw=r3(Z[0][2].get(k, 0.)), explained_by_the_start=explained(o[fine], x[fine]), by_side={s: r3(x[fine & (side == i)].median()) for i, s in enumerate(SIDES)}) for k, x in n.items()})
            keep[v, lab] = {k: x[fine] for k, x in n.items()} | dict(side=side[fine])
    return out, keep


def draws(run, u):
    """What was tried and run in the first and the last round (4,096 motions each)."""
    out = {}
    for v in ('V0', 'V1'):
        L = [json.loads(x) for x in open(F.RESULTS / f'{run}_{v}/log.jsonl')]
        out[v] = {lab: L[i]['distribution'] | dict(strict_grasp=L[i]['all']['strict_grasp'], grasp_no_stop=L[i]['all']['grasp_no_stop'], reward=L[i]['all']['reward'], via_states=L[i]['all']['kinds']) for lab, i in (('first', 0), ('last', -1))}
    return out


# ------------------------------------------------------------------ pictures
BLUE, ORANGE, INK, GREEN = '#2a78d6', '#eb6834', '#374151', '#1baf7a'
COL = dict(V0=ORANGE, V1=BLUE)


def pictures(run, Z, keep):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    out = F.RESULTS / 'figures'
    clean = lambda a: (a.grid(alpha=.25), a.spines[['top', 'right']].set_visible(False))
    L = {v: [json.loads(x) for x in open(F.RESULTS / f'{run}_{v}/log.jsonl')] for v in ('V0', 'V1')}
    fig, ax = plt.subplots(2, 4, figsize=(18, 8), layout='constrained')
    get = [('reward', lambda l: l['all']['reward']), ('strict grasp [%]', lambda l: 100 * l['all']['strict_grasp']), ('grasp, no stop [%]', lambda l: 100 * l['all']['grasp_no_stop']), ('speed at the hold, median [m/s]', lambda l: l['distribution']['v_hold'][2]), ('rear over the board (cost, s)', lambda l: l['all']['rear']), ('behind: grasp without crossing [%]', lambda l: 100 * l['by_side']['behind']['around_and_grasped']), ('jerk (integral)', lambda l: l['jerk']), ('within the limits [%]', lambda l: 100 * l['fine'])]
    for a, (n, f) in zip(ax.flat, get):
        for v in L:
            a.plot([l['update'] + 1 for l in L[v]], [f(l) for l in L[v]], color=COL[v], lw=2, label=v)
        a.set_title(n, fontsize=11), a.set_xlabel('update'), clean(a)
    ax[0, 0].legend(frameon=False)
    fig.suptitle('Training rounds: 4,096 drawn motions per variant and update'), fig.savefig(out / f'{run}_learning.png', dpi=100), plt.close(fig)
    # speed around the grasp
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.8), layout='constrained')
    tt = np.arange(-250, 251)
    for v, z in Z.items():
        g = z.r['grasp'].bool().nonzero()[:, 0]
        i = z.beam[g][:, None] + torch.tensor(tt)[None]
        ok = (i >= 0) & (i < z.ticks[g][:, None])
        x = torch.where(ok, z.r['speed_now'][g].gather(1, i.clamp(0, z.t.shape[1] - 1)), torch.nan).numpy()
        q = np.nanpercentile(x, (10, 50, 90), axis=0)
        ax[0].fill_between(tt * .01, q[0], q[2], color=COL[v], alpha=.18, lw=0), ax[0].plot(tt * .01, q[1], color=COL[v], lw=2.2, label=f'{v} (median, 10 to 90 %)')
        ax[1].plot(F.SPEEDS, [100 * float(z.r[f'fast_{s}'].float().mean()) for s in F.SPEEDS], 'o-', color=COL[v], lw=2.2, label=v)
    ax[0].axvline(0, color=INK, lw=1, ls=':'), ax[0].set_xlabel('time against the beam [s]'), ax[0].set_ylabel('level speed of the gripper [m/s]'), ax[0].set_ylim(0), ax[0].legend(frameon=False), ax[0].set_title('Speed of the motions that grasped')
    ax[1].set_xlabel('slowest speed around the grasp at least [m/s]'), ax[1].set_ylabel('of all 128 starts [%]'), ax[1].set_ylim(0, 100), ax[1].legend(frameon=False), ax[1].set_title('Grasps that never get slower than ..')
    [clean(a) for a in ax]
    fig.savefig(out / f'{run}_speed.png', dpi=105), plt.close(fig)
    # freedom
    fig, ax = plt.subplots(2, 5, figsize=(19, 7.4), layout='constrained')
    for a, k in zip(ax[0], NAMES):
        x0, x1 = keep['V1', 'before'][k].numpy(), keep['V1', 'after'][k].numpy()
        e = np.linspace(min(x0.min(), x1.min()) - 1e-3, max(x0.max(), x1.max()) + 1e-3, 40)
        a.hist(x0, e, histtype='step', color='#9ca3af', lw=2, label='before'), a.hist(x1, e, color=BLUE, alpha=.55, label='after')
        a.set_xlabel(NAMES[k]), a.set_ylabel('starts'), clean(a)
    ax[0, 0].legend(frameon=False), ax[0, 2].set_title('V1: most likely grasp of 2,560 starts')
    r = Z['V1'].r
    for a, k in zip(ax[1], ('pitch_deg', 'alpha_deg', 'correction_mm', 'speed_planned', 'lowest_mm')):
        w, m = r['whole'].bool(), Z['V1'].fine & r['no_stop'].bool()
        e = np.linspace(float(r[k][m].min()) - 1e-3, float(r[k][m].max()) + 1e-3, 16)
        a.hist([r[k][m & w].numpy(), r[k][m & ~w].numpy()], e, color=[GREEN, '#d1d5db'], label=['whole body found', 'not found'], stacked=True)
        a.set_xlabel(dict(pitch_deg='pitch [deg]', alpha_deg='size of travel - yaw [deg]', correction_mm='correction of the aim [mm]', speed_planned='speed at the grasp [m/s]', lowest_mm='lowest point above the board [mm]')[k]), a.set_ylabel('of the 128 starts'), clean(a)
    ax[1, 0].legend(frameon=False), ax[1, 2].set_title('V1: the 128 test starts, grasped without a stop')
    fig.savefig(out / f'{run}_freedom.png', dpi=95), plt.close(fig)
    # from behind
    b = (Z['V0'].r['side'] == 2).nonzero()[:, 0].tolist()
    n = 8
    fig, ax = plt.subplots(math.ceil(len(b) / n), n, figsize=(2.5 * n, 2.6 * math.ceil(len(b) / n)), layout='constrained')
    [a.axis('off') for a in ax.flat]
    for a, i in zip(ax.flat, b):
        s = Z['V0'].s
        c, k = math.cos(s['tyaw'][i]), math.sin(s['tyaw'][i])
        q = np.array([[x * s['half'][i, 0], y * s['half'][i, 1]] for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]) @ np.array([[c, k], [-k, c]]) + s['centre'][i].numpy()
        a.fill(*q.T, color='#e5e7eb'), a.plot(*s['obj'][i, :2], 'o', color=GREEN, ms=5), a.plot(*s['p0'][i, :2], 's', color=INK, ms=4), a.plot(*s['region'][i], 'x', color=INK, ms=5)
        lab = []
        for v, z in Z.items():
            r, e = z.r, int(z.ticks[i])
            a.plot(*z.ref[i, :e, :2].T, color=COL[v], lw=1.7, ls='-' if bool(r['no_stop'][i]) else ':')
            lab.append(f'{v} ' + ('whole' if r['main'][i] else 'around' if r['around_no_stop'][i] else 'across' if r['across'][i] and r['grasp'][i] else 'stop' if r['grasp'][i] else 'fail'))
        a.set_aspect('equal'), a.set_title(' | '.join(lab), fontsize=8)
    fig.suptitle('Starts from behind, from above. Orange V0, blue V1; dotted: no grasp or a stop. whole: around or not, grasped without a stop, and a motion of the whole robot was found', fontsize=11)
    fig.savefig(out / f'{run}_behind.png', dpi=100), plt.close(fig)


def after_the_hold(Z):
    """NOT among the rules fixed before the training: added when the figure of the speeds showed that V1 brakes behind the window of `no_stop` (0.5 s after the fingers rest). Planned level speed of the motions that grasped."""
    out = {}
    for v, z in Z.items():
        r, b = z.r, z.beam[:, None]
        g, s, V = r['grasp'].bool(), r['speed_now'], z.v[..., :2]
        a = (V[:, 1:] - V[:, :-1]).norm(dim=-1) * 100
        at = lambda k: s.gather(1, (b + k).clamp(0, s.shape[1] - 1))[:, 0][g]
        top = lambda lo, hi: torch.where(z.on[:, 1:] & (z.t[:, 1:] >= b + lo) & (z.t[:, 1:] < b + hi), a, torch.zeros(1)).amax(1)[g]
        low = torch.where(z.on & (z.t >= b) & (z.t < b + 150), s, torch.full((1,), 9.)).amin(1)
        r['kept_moving'] = g & (r['turn'] <= 90) & (r['slowest'] >= .2) & (low >= .2)
        c = r['across'].bool()
        out[v] = dict(grasped=int(g.sum()), speed_at_the_beam=quant(at(0), (.1, .5, .9), 2), half_a_second_later=quant(at(50), (.1, .5, .9), 2), one_second_later=quant(at(100), (.1, .5, .9), 2), largest_acceleration_1_s_before=quant(top(-100, 0), (.1, .5, .9), 2), largest_acceleration_1_s_after=quant(top(0, 100), (.1, .5, .9), 2),
                      slowest_in_1_5_s_after=quant(low[g], (.1, .5, .9), 2), below_0_2_in_1_5_s_after=int((low[g] < .2).sum()), whole_found_crossing_or_around={k: [int(r['main'][g & m].sum()), int((g & m).sum())] for k, m in dict(crossing=c, around=~c).items()})
    a, b = Z['V0'].r, Z['V1'].r
    out['no_stop_until_1_5_s_after_the_beam'] = dict(V0=ci(a['kept_moving']), V1=ci(b['kept_moving']), V1_minus_V0=ci(b['kept_moving'].float() - a['kept_moving'].float()))
    m, n = a['main'].bool(), b['main'].bool()
    out['whole_found_in'] = dict(both=int((m & n).sum()), only_V0=int((m & ~n).sum()), only_V1=int((~m & n).sum()), none=int((~m & ~n).sum()))
    return out


def main(run, u=25):
    u = int(u)
    Z = {v: Set(f'G_{run}_{v}_{u}') for v in ('V0', 'V1')}
    a, b = Z['V0'].r, Z['V1'].r
    fr, keep = freedom(run, u, Z)
    pair = lambda k: dict(V0=round(100 * float(a[k].float().mean()), 1), V1=round(100 * float(b[k].float().mean()), 1), V1_minus_V0=ci(b[k].float() - a[k].float()))
    num = lambda k: (lambda m: dict(starts=int(m.sum()), V0=r3(a[k][m].float().mean()), V1=r3(b[k][m].float().mean()), V1_minus_V0=mean_ci((b[k] - a[k])[m])))(Z['V0'].fine & Z['V1'].fine & (a['grasp'].bool() & b['grasp'].bool() if k in ('v_hold', 'slowest') else torch.ones(128, dtype=torch.bool)))
    a['bad_plan'], b['bad_plan'] = ~Z['V0'].fine, ~Z['V1'].fine
    a['crossing'], b['crossing'] = a['across'].bool() & Z['V0'].fine, b['across'].bool() & Z['V1'].fine
    behind = a['side'] == 2
    out = dict(note=__doc__, limits='one seed, 128 development starts; V1 differs from V0 in alpha, pitch, speed, aim and height together', gripper_paired={k: pair(k) for k in ('grasp', 'no_stop', *(f'fast_{q}' for q in F.SPEEDS), 'around_no_stop', 'crossing', 'contact', 'bad_plan')} | {k: num(k) for k in ('v_hold', 'slowest', 'seconds', 'jerk', 'jerk_yaw', 'jerk_pitch', 'rear', 'deep')} | dict(behind_around_no_stop=dict(starts=int(behind.sum()), V0=ci(a['around_no_stop'][behind]), V1=ci(b['around_no_stop'][behind]), V1_minus_V0=ci(b['around_no_stop'][behind].float() - a['around_no_stop'][behind].float()))),
               robot_paired={k: pair(k) for k in ('whole', 'main', 'around_main', *(f'main_{q}' for q in F.EVALUATION['forward']), 'success', 'rolls_on', 'end') if k in a and k in b}, gripper={v: gripper(z) | dict(by_side={s: gripper(z, z.r['side'] == i) for i, s in enumerate(SIDES)}) for v, z in Z.items()}, robot={v: robot(z) | dict(by_side={s: robot(z, z.r['side'] == i) for i, s in enumerate(SIDES)}) for v, z in Z.items()}, interference={v: interference(z) for v, z in Z.items()}, freedom=fr, rounds=draws(run, u), room={v: room(z) for v, z in Z.items()},
               found_against_not={v: {k: dict(found=quant(z.r[k][z.fine & z.r['no_stop'].bool() & z.r['whole'].bool()], Q5, 2), not_found=quant(z.r[k][z.fine & z.r['no_stop'].bool() & ~z.r['whole'].bool()], Q5, 2)) for k in ('pitch_deg', 'alpha_deg', 'correction_mm', 'speed_planned', 'lowest_mm', 'v_hold', 'slowest', 'jerk', 'seconds', 'rear', 'deep')} | dict(via_states={h: [int((z.r['main'].bool() & (z.kinds == h)).sum()), int((z.kinds == h).sum())] for h in range(3)}) for v, z in Z.items()})
    out['after_the_hold'] = after_the_hold(Z)
    json.dump(out, open(F.RESULTS / f'result_{run}.json', 'w'), indent=1)
    pictures(run, Z, keep)
    from .check_report import show
    show(out)


if __name__ == '__main__':
    main(*sys.argv[1:])
