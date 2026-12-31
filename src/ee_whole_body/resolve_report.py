"""Results of resolve.py -> results/resolve.json, results/figures/resolve.png"""
import json
import math

import torch

from . import HERE
from . import plans as P
from . import resolve as Q
from .report import measure, wrap

DEV, SIDES, D = 'cuda:0', P.SIDES, math.pi / 180
q3 = lambda z: [round(float(v), 3) for v in z.float().quantile(torch.tensor([.1, .5, .9]))] if len(z) else None


def plan_numbers(d, g):
    """Of the plans alone: friction needed, least load, speeds and turning of the base, angle to the edge at the grasp."""
    x, last, sc = d['x'].to(DEV), d['last'].to(DEV), {k: v.to(DEV) for k, v in d['scene'].items()}
    end = last[:, None] * P.H
    t = (torch.arange(0, int(float(end.max()) * 50) + 1, device=DEV) * .02)[None].expand(len(x), -1)
    on = t < end - .05
    t = t.clamp_min(.05).minimum(end - .05)
    p, v, _ = P.at(x, last, t)
    f = g.along(x, last, t)
    fw = v[..., 0] * torch.cos(p[..., 2]) + v[..., 1] * torch.sin(p[..., 2])
    b, h = d['beam'].to(DEV)[:, None] * .01, d['hold'].to(DEV)[:, None] * .01
    near = (t >= b - .3) & (t <= h + .3) & on
    e = p[..., 2] - Q.edges(sc)[0][:, None]
    e = (torch.atan2(torch.sin(2 * e), torch.cos(2 * e)) / 2).abs() / D
    pe = d['pref'].to(DEV)
    k = d['beam'].to(DEV)
    r = torch.arange(len(x), device=DEV)
    u = (pe[r, (k + 5).minimum(d['ticks'].to(DEV) - 1), :2] - pe[r, (k - 5).clamp_min(0), :2])
    ang = torch.atan2(u[:, 1], u[:, 0]) - Q.edges(sc)[0]
    ang = (torch.atan2(torch.sin(2 * ang), torch.cos(2 * ang)) / 2).abs() / D
    top, avg = (lambda z, m: torch.where(m, z, 0.).amax(1)), (lambda z, m: (z * m).sum(1) / m.sum(1).clamp_min(1))
    turns = []
    for r_ in range(len(x)):                                                 # changes between forwards and backwards (beyond +-0.1 m/s)
        z = torch.sign(fw[r_][on[r_] & (fw[r_].abs() > .1)])
        turns.append(float((z[1:] != z[:-1]).sum()))
    turns = torch.tensor(turns, device=DEV)
    return {k: z.cpu() for k, z in dict(direction_changes=turns, never_turns_back=turns == 0, need=top(f['need'], on), need_grasp=top(f['need'], near), least=torch.where(on, f['least'], 999.).amin(1), speed_mean=avg(fw.abs(), on), speed_top=top(fw.abs(), on), speed_grasp=avg(fw.abs(), near), slowest_grasp=torch.where(near, fw.abs(), 9.).amin(1), turning_grasp=top(v[..., 2].abs(), near), sideways=top((fw * v[..., 2]).abs(), on), angle_grasp=top(e, near), reverses=((fw > .05) & on).any(1) & ((fw < -.05) & on).any(1), hand_to_edge=ang).items()}


def parts_of_the_error(X, d, i, r):
    """Largest error of the hand from 0.3 s before to 0.3 s after the beam [mm, 10 / 50 / 90 %], if only ONE group of the measured state replaces the plan."""
    L = X['base'].shape[1]
    tt, g = torch.arange(L)[None], d['beam'][i][:, None]
    near = (tt >= g - 30) & (tt <= g + 30)
    ref, act = X['ref'][i], torch.cat((X['base'][i], X['slides'][i], X['arm'][i]), 2)

    def tcp(y):
        y = y.reshape(-1, 10).to(DEV)
        return (r.stand(y[:, :3], y[:, 3:5].clamp(0, .252)) @ r.arm(y[:, 5:]))[:, :3, 3].view(len(i), L, 3).cpu()
    T, out = tcp(ref), {}
    for n, c in (('place of the base', [0, 1]), ('heading of the base', [2]), ('slides', [3, 4]), ('arm', [5, 6, 7, 8, 9])):
        y = ref.clone()
        y[..., c] = act[..., c]
        out[n] = q3(1000 * torch.where(near, (tcp(y) - T).norm(dim=2), 0.).amax(1))
    return out


def report():
    from model import Robot

    from .dynamics import Ground
    d, names, n = Q.together()
    g = Ground(Robot(DEV))
    m0 = plan_numbers(d, g)
    side = d['side'][:n]
    out = dict(note=Q.__doc__, design_friction=Q.DESIGN, checked_friction=Q.LIMIT, plans={}, simulator={})
    ok = {}
    for c, a in enumerate(names):
        i = slice(c * n, (c + 1) * n)
        o = out['plans'][a] = dict(motions=n)
        if a != 'A':
            z = torch.load(HERE / f'cache/resolved_{a}.pt', weights_only=False)
            ok[a] = z['ok']
            o |= dict(found=int(z['ok'].sum()), by_side={s: [int((z['ok'] & (side == j)).sum()), int((side == j).sum())] for j, s in enumerate(SIDES)}, conditions={k: int(v) for k, v in zip(Q.KINDS, z['kinds'].sum(0))}, kinematic_conditions_all_kept=int(z['kinds'][:, :10].all(1).sum()))
        else:
            ok[a] = (m0['need'][i] <= Q.LIMIT) & (m0['least'][i] >= Q.LEAST)
            o |= dict(keeps_friction_and_load=int(ok[a].sum()))
        o |= {k: q3(v[i]) if v.dtype != torch.bool else int(v[i].sum()) for k, v in m0.items()}
    pairs = lambda a, b: dict(both=int((a & b).sum()), only_first=int((a & ~b).sum()), only_second=int((~a & b).sum()))
    rows = {}
    for shape in ('ball', 'cylinder', 'ball_hand', 'cylinder_hand'):
        f = HERE / f'cache/followed_{shape}.pt'
        if not f.exists():
            continue
        X = torch.load(f, weights_only=False)
        m, _ = measure(X, d, X['item'])
        S = out['simulator'][shape] = {}
        for c, a in enumerate(names):
            i = torch.arange(c * n, (c + 1) * n)
            rows[shape, a] = {k: v[i] for k, v in m.items()}
            def some(w):
                r = i[w]
                return dict(motions=len(r), **{k: int(m[k][r].sum()) for k in ('success', 'upright', 'good_tcp', 'grasped', 'no_stop')}, touches_table=int((m['table'][r] < 0).sum()), tcp_grasp_mm=q3(1000 * m['tcp_grasp'][r]), base_grasp_mm=q3(1000 * m['base_grasp'][r]), base_largest_mm=q3(1000 * m['base_largest'][r]), base_speed_top=q3(m['speed'][r]), base_slowest=q3(m['base_slowest'][r]), hand_slowest=q3(m['ee_slowest'][r]))
            S[a] = dict(all=some(torch.ones(n, dtype=torch.bool)), plan_keeps_all_conditions=some(ok[a]), plan_does_not=some(~ok[a]), **{s: some(side == j) for j, s in enumerate(SIDES)})
            if ok[a].any():
                S[a]['parts_of_the_error_mm, plans that keep all conditions'] = parts_of_the_error(X, d, i[ok[a]], g.r)
        S['success, pairs'] = {f'{a} | {b}': pairs(rows[shape, a]['success'], rows[shape, b]['success']) for a, b in (('A', 'B'), ('B', 'C15'), ('B', 'C00'), ('B', 'Bp'), ('C15', 'C15p'), ('Bp', 'C15p')) if a in names and b in names}
    json.dump(out, open(HERE / 'results/resolve.json', 'w'), indent=1)
    torch.save(dict(plan=m0, ok=ok, rows=rows, names=names), HERE / 'cache/resolve_measured.pt')
    for a, o in out['plans'].items():
        print('PLAN', a, json.dumps(o))
    for shape, S in out['simulator'].items():
        for a, o in S.items():
            print('SIM', shape, a, json.dumps(o))
