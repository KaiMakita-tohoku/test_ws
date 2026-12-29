"""Analyses of finished whole-body searches (nothing is searched again; at most the check at 0.02 s is repeated for the kept solutions).

  python analysis5.py pitch     recorded motions, pitch only RELAXED (pitch_path.py): contacts by part and section, motions gained and lost, pitch rates -> results/pitch_detail.json
  python analysis5.py made      motions MADE with pitch (N2) against those made level (N1): the same tables, starts as units -> results/made_detail.json
  python analysis5.py check     the kept solutions of all candidates again with the common beam and hold (after judge5.py) -> cache/check_<name>.pt, used by candidates.py report
  python analysis5.py why       motions that F1 finds free and that have no whole-body motion: which condition is broken -> results/why_infeasible.json

Sections: approach until 0.3 s before the beam, grasp until 0.3 s after the fingers stand still, leaving. The numbers for motions that were not found are those of the best attempt."""
import json
import math
import sys

import torch

import evaluate5 as E
import whole as B
from pose import HERE
from whole import D, DEV, P_

NAMES = list(P_.PARTS)
GROUPS = dict(upper_arm=('upper_arm', 'shoulder'), elbow=('elbow',), forearm=('forearm', 'wrist'), gripper=('gripper', 'camera'), base=('base', 'lidar', 'slides'))
SEC = ('approach', 'grasp', 'leave')
r4 = lambda x: round(float(x), 4)


def table(dist, beam, held, live):
    """dist [N, F, parts] at 0.02 s -> contact [N, groups, sections]."""
    F = dist.shape[1]
    t = torch.arange(F)[None] * 2
    on = torch.arange(F)[None] <= (live.sum(1) - 1)[:, None] * 5
    b, h = beam[:, None], held[:, None]
    sec = [t < b - 30, (t >= b - 30) & (t <= h + 30), t > h + 30]
    hit = torch.stack([(dist[..., [NAMES.index(p) for p in g]] < 0).any(-1) for g in GROUPS.values()], -1)
    return torch.stack([(hit & (on & s)[..., None]).any(1) for s in sec], -1).float()


def rates(pitch, live):
    """Largest and rms rate, acceleration, jerk of the pitch [deg/s ..] from the knots (0.1 s)."""
    p = pitch[:, ::5] / D
    on = live[:, :p.shape[1]]
    o, x, h = {}, p, .1
    for n in ('rate', 'acceleration', 'jerk'):
        x = (x[:, 1:] - x[:, :-1]) / h
        m = on[:, on.shape[1] - x.shape[1]:]
        y = torch.where(m, x, 0.)
        o[f'{n}_largest'], o[f'{n}_rms'] = y.abs().amax(1), (y.square().sum(1) / m.sum(1).clamp_min(1)).sqrt()
    return o


def ci(d):
    return [r4(d.mean()), r4(1.96 * d.std() / len(d) ** .5)]


def pitch(n=256):
    import pitch_path as Q
    out = dict(note='x, y, z, yaw as recorded; only the pitch is relaxed. contact: share of motions whose best attempt touches; change against P0, same motions, 95 %. gained / lost: found with the condition and not with P0 / the other way round (the '
               'conditions that contain P0 cannot really lose a motion: the search has missed it)', policies={})
    for p in Q.SOURCE:
        R = {c: torch.load(f, weights_only=False) for c in Q.CONDITIONS if (f := HERE / f'cache/pitch_{p}_{c}_{n}.pt').exists()}
        if 'P0' not in R:
            continue
        cat = lambda r, k: [x[k] for x in r['parts']]
        T = {c: torch.cat([table(d, b, h, l) for d, b, h, l in zip(cat(r, 'dist'), cat(r, 'beam'), cat(r, 'held'), cat(r, 'live'))]) for c, r in R.items()}
        ok = {c: r['measures']['ok'] > 0 for c, r in R.items()}
        q = {}
        for c, r in R.items():
            g, l = ok[c] & ~ok['P0'], ok['P0'] & ~ok[c]
            tt = {}
            for i, a in enumerate(GROUPS):
                tt[a] = {s: dict(P0=r4(T['P0'][:, i, j].mean()), here=r4(T[c][:, i, j].mean()), change=ci(T[c][:, i, j] - T['P0'][:, i, j])) for j, s in enumerate(SEC)}
            z = [rates(a, b) for a, b in zip(cat(r, 'pitch'), cat(r, 'live'))]
            z = {k: torch.cat([x[k] for x in z]) for k in z[0]}
            f = ok[c]
            q[c] = dict(found=r4(ok[c].float().mean()), gained=int(g.sum()), lost=int(l.sum()), contact=tt, parts_that_touched_with_P0_in_the_gained={a: {s: int(T['P0'][g][:, i, j].sum()) for j, s in enumerate(SEC)} for i, a in enumerate(GROUPS)}, parts_that_touch_here_in_the_lost={a: {s: int(T[c][l][:, i, j].sum()) for j, s in enumerate(SEC)} for i, a in enumerate(GROUPS)},
                        pitch_of_the_found_median={k: round(float(v[f].median()), 1) for k, v in z.items()}, pitch_largest_deg={s: round(float(r['measures'][f'pitch_largest_{s}_deg'][f].median()), 1) for s in SEC})
        out['policies'][p] = q
        for c in q:
            print(p, c, 'found', q[c]['found'], 'gained', q[c]['gained'], 'lost', q[c]['lost'], {a: [q[c]['contact'][a][s]['change'] for s in SEC] for a in GROUPS} if c != 'P0' else {a: [q[c]['contact'][a][s]['P0'] for s in SEC] for a in GROUPS}, q[c]['pitch_of_the_found_median'])
    json.dump(out, open(HERE / 'results/pitch_detail.json', 'w'), indent=1)


def again(name):
    """The kept solutions checked again at 0.02 s with the beam and the hold of the common judgement (judge5.py): distances, base speeds and all measures by section. Nothing is searched. -> cache/check_<name>.pt"""
    f = HERE / f'cache/check_{name}.pt'
    W, (c, pref, held, beam) = torch.load(HERE / f'cache/whole_{name}.pt', weights_only=False), E.load(name)
    j = torch.load(HERE / f'cache/phys_{name}.pt', weights_only=False)['judged']
    b2 = torch.where(j['beam'] >= 0, j['beam'], beam)
    h2 = torch.minimum(torch.where(j['shut'] >= 0, j['shut'], b2 + 34), c['ticks'] - 1)
    if f.exists():
        return torch.load(f, weights_only=False), W, c, h2, b2
    level = not name.startswith('N2')
    P = P_.Path(B.tables.Reach()) if level else B.Path5(B.tables.Reach())
    out, a = [], 0
    for x, live in W['parts']:
        i = slice(a, a + len(x))
        a = i.stop
        M = B.Given(name, pref[i], c['ticks'][i], h2[i], b2[i], {k: v[i] for k, v in c['scene'].items()}, tol=(5 * D, 5 * D))
        if level:
            M.goal, M.fine = M.goal[..., :4], M.fine[..., :4]
        q, y, e = P.check(x.to(DEV), M.live, M.fine, M.boxes(), torch.full((len(x),), .1, device=DEV))
        N, F = y.shape[:2]
        z = y.reshape(-1, 10)
        ang = torch.cat([torch.stack(B.angles(B.from_g(P.r.stand(u[:, :3], u[:, 3:5].clamp(0, .252))[:, :3, :3] @ P.r.arm(u[:, 5:])[:, :3, :3])), 1) for u in z.split(60_000)])
        A = dict(q, fine=y, dist=e['dist'], pitch=ang[:, 1].view(N, F))
        d = e['dist'].cpu()
        near = d.view(N, F, -1)
        t = torch.arange(F)[None] * 2
        on = torch.arange(F)[None] <= (M.live.cpu().sum(1) - 1)[:, None] * 5
        gap = {f'clearance_{g}_{s}': torch.where((on & w)[..., None], near[..., [NAMES.index(p) for p in ps]], 9.).amin((1, 2)) for g, ps in GROUPS.items() for s, w in dict(approach=t < b2[i][:, None] - 30, grasp=(t >= b2[i][:, None] - 30) & (t <= h2[i][:, None] + 30), leave=t > h2[i][:, None] + 30).items()}
        out.append(dict(measures=B.measures(P.r, M, A), gap=gap, table=table(d, b2[i], h2[i], M.live.cpu()), rates=rates(A['pitch'].cpu(), M.live.cpu()), kinds=q['kinds'].cpu(), low=e['dist'].amin(-1).cpu(), moved=(torch.maximum((b2[i] - beam[i]).abs(), (h2[i] - held[i]).abs()))))
        torch.cuda.empty_cache()
    m = {k: torch.cat([x['measures'][k] for x in out]) for k in out[0]['measures']}
    old, mv = W['measures'], torch.cat([x['moved'] for x in out])
    n = len(mv)
    print('CHECK', name, 'same verdict as the search', r4((m['ok'] == old['ok'][:n]).float().mean()), '| beam or hold moved by more than 1 tick', int((mv > 1).sum()), 'of', n, '| base in the grasp >= 0.1 m/s before', r4((old['base_slowest_in_grasp'][:n] >= .1).float().mean()), 'now', r4((m['base_slowest_in_grasp'] >= .1).float().mean()), flush=True)
    torch.save(out, f)
    return out, W, c, h2, b2


def made():
    out, S = dict(note='N1 and N2: 8 motions per start, made from the same random numbers (N1 pitch 0), each chosen by its own quick cost. Shares per start, difference with 95 % over the starts. planned pitch: of the reference'), {}
    for q in ('N1', 'N2', 'S1b', 'S3a'):
        if not (HERE / f'cache/whole_{q}.pt').exists():
            continue
        a, W, c, held, beam = again(q)
        T, n = torch.cat([x['table'] for x in a]), c['starts']
        ok = W['measures']['ok'] > 0
        S[q] = T.view(-1, n, *T.shape[1:]).mean(0), ok.view(-1, n).float().mean(0)
        out[q] = dict(found=r4(ok.float().mean()), contact={g: {s: r4(T[:, i, j].mean()) for j, s in enumerate(SEC)} for i, g in enumerate(GROUPS)})
        if q == 'N2':
            m, L = c['motion'], c['motion']['pref'].shape[1]
            on = torch.arange(L)[None] < c['ticks'][:, None]
            for k, x in dict(rate='vref', acceleration='aref', jerk='jref').items():
                v = (m[x][..., 4] / D).abs() * on
                out[q][f'planned_pitch_{k}'] = dict(largest_median=round(float(v.amax(1).median()), 1), rms_median=round(float((v.square().sum(1) / on.sum(1)).sqrt().median()), 1))
            t = torch.arange(L)[None]
            for s, w in dict(approach=t < beam[:, None] - 30, grasp=(t >= beam[:, None] - 30) & (t <= held[:, None] + 30), leave=t > held[:, None] + 30).items():
                p = torch.where(on & w, m['pref'][..., 4] / D, torch.nan)
                z = p[~p.isnan()]
                out[q][f'planned_pitch_{s}_deg'] = [round(float(z[torch.randint(len(z), (200_000,))].quantile(x)), 1) for x in (.1, .5, .9)]
                b = torch.nan_to_num(p.abs(), 0.).amax(1)
                out[q][f'planned_largest_pitch_{s}_found_and_not'] = [round(float(b[ok].median()), 1), round(float(b[~ok].median()), 1)]
    for a, b in (('N2', 'N1'), ('N1', 'S1b')):
        if a in S and b in S:
            d = S[a][0] - S[b][0]
            out[f'{a} - {b}'] = dict(found=ci(S[a][1] - S[b][1]), contact={g: {s: ci(d[:, i, j]) for j, s in enumerate(SEC)} for i, g in enumerate(GROUPS)}, starts_with_a_motion_only_in_first=int(((S[a][1] > 0) & (S[b][1] == 0)).sum()), only_in_second=int(((S[a][1] == 0) & (S[b][1] > 0)).sum()))
    json.dump(out, open(HERE / 'results/made_detail.json', 'w'), indent=1)
    print(json.dumps(out))


CLASS = dict(joint_limits=('limits',), nonholonomic=('slip',), speed_or_acceleration=('speed', 'acceleration'), interference=('table', 'itself'), balance=('balance',), gripper_pose_not_met=('position', 'yaw', 'tilt'))


def why(free=.05):
    from reach5 import F1Pitch, along
    f1, out = F1Pitch(), dict(note=f'infeasible: the search found no whole-body motion. free: cost of F1 along the reference below {free} points. A motion can break several conditions (best attempt). discontinuous: it touches the table at moments at which F1 finds room '
                             '(share of poses that fit at least 0.1): poses exist for the moment, but none that is connected with the rest was found')
    for q in ('S1b', 'S3a', 'N1', 'N2'):
        if not (HERE / f'cache/whole_{q}.pt').exists():
            continue
        a, W, c, held, beam = again(q)
        cost, f = along(c, f1)                                              # f every 0.05 s
        K, bad = torch.cat([x['kinds'] for x in a]), W['measures']['ok'] == 0
        names = list(P_.KINDS)
        low = torch.zeros(len(bad), max(x['low'].shape[1] for x in a)) + 9.
        i = 0
        for x in a:
            low[i:i + len(x['low']), :x['low'].shape[1]] = x['low']
            i += len(x['low'])
        t = (torch.arange(low.shape[1]) * 2 // 5).clamp_max(f.shape[1] - 1)
        touch = low < 0
        room = (f[:, t] >= .1) & touch
        disc = (touch.any(1)) & (room.sum(1) >= .5 * touch.sum(1))
        r = {}
        for w, m in dict(free=bad & (cost < free), not_free=bad & (cost >= free)).items():
            v = {k: (~K[:, [names.index(z) for z in g]]).any(1) for k, g in CLASS.items()}
            v['discontinuous_in_time'] = disc
            alone = torch.stack([v[k] for k in CLASS]).sum(0) == 1
            r[w] = dict(motions=int(m.sum()), broken={k: r4(x[m].float().mean()) for k, x in v.items()}, only_this_broken={k: r4((x & alone)[m].float().mean()) for k, x in v.items() if k in CLASS})
        r['feasible_but_not_free'] = r4((cost[~bad] >= free).float().mean())
        r['infeasible_among_the_free'] = r4(bad[cost < free].float().mean())
        out[q] = r
        print('WHY', q, json.dumps(r), flush=True)
    json.dump(out, open(HERE / 'results/why_infeasible.json', 'w'), indent=1)


def check():
    for q in ('S1b', 'S3a', 'N1', 'N2', *E.SINGLE, 'N1r'):
        if (HERE / f'cache/whole_{q}.pt').exists() and (HERE / f'cache/phys_{q}.pt').exists():
            again(q)


if __name__ == '__main__':
    dict(check=check, pitch=pitch, made=made, why=why)[sys.argv[1]]()
