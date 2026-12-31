"""Results of free_pitch.py -> results/free_pitch.json, figures/free_pitch.png"""
import json
import math

import torch

from . import HERE
from . import compare as C
from . import forward as F
from . import plans as PL
from . import standard as S

DEV, D, SIDES = 'cuda:0', math.pi / 180, PL.SIDES
WAYS = ('P0', 'P1', 'P2')
JOINTS = ('Shoulder_Revolve', 'Shoulder_Bend', 'Elbow_Bend', 'Elbow_Twist', 'Wrist_Twist', 'Elbow_Motor_1', 'Elbow_Motor_2', 'slides')


def motion(name):
    """Of the solution every 0.02 s [n, T]: pitch, roll, room of every joint, body, speeds; sections."""
    from model import Robot

    from .dynamics import Ground
    r = Robot(DEV)
    e, own, L = S.tracked(name)
    x, last = e['x'].to(DEV), e['last'].to(DEV)
    T = int(last.max()) * 5 + 1
    t = (torch.arange(T, device=DEV) * .02)[None].expand(len(x), -1)
    on = t <= last[:, None] * .1 + 1e-6
    y, v, _ = PL.at(x, last, t.minimum(last[:, None] * .1))
    z = y.reshape(-1, 10)
    P, G = [], []
    for k in z.split(60000):
        W = r.stand(k[:, :3], k[:, 3:5].clamp(0, .252))
        H = W @ r.arm(k[:, 5:])
        P.append(torch.stack((*S.pitch_of_axis(H[:, :3, 2], torch.atan2(H[:, 1, 0], H[:, 0, 0])), H[:, 2, 3]), 1))
        _, bp, br = r.attitude(k[:, 3:5].clamp(0, .252))
        q, lo, hi = k[:, 5:], r.lo, r.hi
        m = torch.stack((q[:, 2] + q[:, 3], q[:, 2] - q[:, 3]), 1)
        G.append(torch.cat((torch.minimum(q - lo, hi - q), torch.minimum(m - r.motor[0], r.motor[1] - m), (torch.minimum(k[:, 3:5], .252 - k[:, 3:5]).amin(1, keepdim=True)) * 100, bp[:, None] / D, br[:, None] / D), 1))
    P, G = (torch.cat(a).view(len(x), T, -1).cpu() for a in (P, G))
    t, on = t.cpu(), on.cpu()
    b, h = e['beam'][:, None] * .01, e['hold'][:, None] * .01
    sec = dict(approach=on & (t < b - .3), grasp=on & (t >= b - .3) & (t <= h + .3), leaving=on & (t > h + .3))
    f = F.forward_speed(y, v).cpu()
    return dict(pitch=P[..., 0], roll=P[..., 1], height=P[..., 2] - e['scene']['top'][:, None], room=G[..., :8], body=G[..., 8:], speed=f, turning=v[..., 2].abs().cpu(), beam=e['beam'] * .01, t=t), sec, L['item']


def excess(L):
    """How far beyond its limit each condition is, in units of the limit (> 0: broken) [n, conditions]."""
    r = lambda v, lim: v / lim - 1
    z = dict(position=r(L['position'], .01), yaw=r(L['yaw'], 3 * D), slip=r(L['slip'], .05), speed=r(L['speed'], 1.02), acceleration=r(L['acceleration'], 1.1), table=-L['table'] / .01, itself=-L['itself'] / .01, limits=(-1e-3 - L['limit']) / .02, friction=r(L['need'], .7), load=(5. - L['least']) / 5., forward=-L['spare_speed'] / .1)
    if 'pitch_over' in L:
        z |= {'range of pitch and roll': torch.maximum(L['pitch_over'], L['roll_over']) / D - 1, 'jerk .. of the pitch': torch.stack((r(L['pitch_rate'], 1.02 * F.PITCH_LIM[0]), r(L['pitch_acceleration'], 1.1 * F.PITCH_LIM[1]), r(L['pitch_jerk'], 1.1 * F.PITCH_LIM[2]))).amax(0)}
    else:
        z['range of pitch and roll'] = r(L['tilt'], 6 * D)
    return list(z), torch.stack(list(z.values()), 1)


def report(name='G_g2_25'):
    import evaluator5 as V
    ci = lambda v: [round(100 * x, 1) for x in V.ci(v.float())]
    q3 = lambda v: [round(float(z), 2) for z in v[torch.isfinite(v)].float().quantile(torch.tensor([.1, .5, .9]))] if bool(torch.isfinite(v).any()) else None
    N = dict(P0=name, P1=name + '+P1', P2=name + '+P2')
    R, L, M, own = {}, {}, {}, {}
    for w, n in N.items():
        L[w] = torch.load(HERE / f'cache/bf_{n}.pt', weights_only=False)
        R[w], M[w] = S.rows(n), motion(n)
        own[w] = L[w] if w == 'P0' else torch.load(HERE / f'cache/bf_{n}_own.pt', weights_only=False)
        r = R[w]
        r['physical'] = r['whole'] & r['success'] & r['rolls_on'] if 'success' in r else None
    i = L['P0']['item']
    full = lambda v: torch.zeros(128, dtype=torch.bool).index_copy_(0, i, v)
    side = R['P0']['side']
    masks = dict(all=torch.ones(128, dtype=torch.bool), **{s: side == j for j, s in enumerate(SIDES)})
    out = dict(note=__doc__, ways={}, differences={}, sections={}, gained={})
    for w, r in R.items():
        k = L[w]
        rest = [c for c in range(14) if c != 5]
        base_acc = k['acceleration'] <= 1.1
        o = out['ways'][w] = dict(found_by_its_own_search=int(own[w]['ok'].sum()), found=int(k['ok'].sum()), found_without_the_limits_of_acceleration_and_jerk_of_the_pitch=int((k['kinds'][:, rest].all(1) & base_acc).sum()), share={a: {q: ci(r[q][m]) for q in ('whole', 'main', 'physical')} for a, m in masks.items()}, conditions={q: int(v) for q, v in zip(F.KINDS, k['kinds'][:, :14].sum(0))}, kept_without_any_slack_in_the_range=int((k['ok'] & (k['pitch_over'] <= 0) & (k['roll_over'] <= 0)).sum()) if 'pitch_over' in k else None)
        if 'taken_from' in k:
            o['solutions_from'] = {f'P{q}': int((k['ok'] & (k['taken_from'] == q)).sum()) for q in range(3)}
        f = r['whole']
        o['simulator, found ones'] = dict(motions=int(f.sum()), **{q: int((r[q] & f).sum()) for q in ('success', 'upright', 'good_tcp', 'grasped', 'rolls_on')}, touches_table=int(((r['touches_part'] < 0).any(1) & f).sum()), base_mean=q3(r['sim_mean'][f]), base_slowest=q3(r['sim_slowest'][f]), roll_real_grasp=q3(r['roll_real_grasp'][f]), pitch_real_minus_search_grasp=q3(r['pitch_real_minus_search_grasp'][f]), signed_real={s: q3(r[f'signed_real_{s}'][f]) for s in ('approach', 'grasp', 'leaving')})
        X = torch.load(HERE / f'cache/bf_track_{N[w]}.pt', weights_only=False)
        end = (S.tracked(N[w])[0]['last'][:, None] * 10)
        on = torch.arange(1, X['v'].shape[1] + 1)[None] <= end
        slip = torch.where(on, (X['wheels'].mean(-1) - X['v']).abs(), 0.)
        o['simulator, found ones'] |= dict(slides_over_01_m_s_share_of_the_time=q3(((slip > .1) & on).float().sum(1)[k['ok']] / on.sum(1)[k['ok']]), beam_seen=int(X['ir'].any(1)[k['ok']].sum()), closed_and_held_nothing_at_the_end=int(((X['state'] == 2).any(1) & ~r['grasped'][i].bool())[k['ok']].sum()))
        m, sec, _ = M[w]
        ok = k['ok']
        n_, z = excess(k)
        bad = (~ok).nonzero()[:, 0]
        o['largest breach of the not found'] = {a: int((z[bad].argmax(1) == j).sum()) for j, a in enumerate(n_) if int((z[bad].argmax(1) == j).sum())}
        lo = lambda v, s: torch.where(s, v, torch.tensor(1e3)).amin(1)
        hi = lambda v, s: torch.where(s, v, torch.tensor(-1e3)).amax(1)
        av = lambda v, s: (v * s).sum(1) / s.sum(1).clamp_min(1)
        out['sections'][w] = {s: dict(pitch_mean=q3(av(m['pitch'], g)[ok]), pitch_lowest=q3(lo(m['pitch'], g)[ok]), pitch_highest=q3(hi(m['pitch'], g)[ok]), share_fingers_down_over_2=round(float((av(m['pitch'], g)[ok] > 2).float().mean()), 2), share_fingers_up_over_2=round(float((av(m['pitch'], g)[ok] < -2).float().mean()), 2)) for s, g in sec.items()}
    pairs = lambda a, b: dict(both=int((a & b).sum()), only_first=int((a & ~b).sum()), only_second=int((~a & b).sum()))
    for a, b in (('P2', 'P1'), ('P2', 'P0'), ('P1', 'P0')):
        out['differences'][f'{a} - {b}'] = {s: {q: ci(R[a][q][m].float() - R[b][q][m].float()) for q in ('whole', 'main', 'physical')} for s, m in masks.items()} | dict(pairs={q: pairs(R[b][q], R[a][q]) for q in ('whole', 'main', 'physical')}, own_search_only=ci(full(own[a]['ok']).float() - full(own[b]['ok']).float()), without_acceleration_and_jerk_of_the_pitch=ci(*[full(L[a]['kinds'][:, [c for c in range(14) if c != 5]].all(1) & (L[a]['acceleration'] <= 1.1)).float() - full(L[b]['kinds'][:, [c for c in range(14) if c != 5]].all(1) & (L[b]['acceleration'] <= 1.1)).float()]))
    # what the freedom did: starts found with P2 and not with P1; and the same quantities for all found with both
    T = {w: C.touching(N[w]) for w in WAYS}
    for lab, w in (('found with P2, not with P1', L['P2']['ok'] & ~L['P1']['ok']), ('found with P1, not with P2', L['P1']['ok'] & ~L['P2']['ok']), ('found with both', L['P1']['ok'] & L['P2']['ok']), ('all searched', torch.ones(len(i), dtype=torch.bool))):
        o = out['gained'][lab] = dict(motions=int(w.sum()), starts=i[w].tolist())
        if not bool(w.any()):
            continue
        for p in ('P1', 'P2'):
            m, sec, _ = M[p]
            n_, z = excess(L[p])
            med = lambda v: round(float(v[w].median()), 3)
            o[p] = dict(pitch={s: med((m['pitch'] * g).sum(1) / g.sum(1).clamp_min(1)) for s, g in sec.items()}, least_room_of_the_joints_rad_or_cm={j: {s: med(torch.where(g, m['room'][..., a], torch.tensor(9.)).amin(1)) for s, g in sec.items()} for a, j in enumerate(JOINTS)},
                        body_pitch_deg=med(torch.where(sec['approach'] | sec['grasp'] | sec['leaving'], m['body'][..., 0].abs(), 0.).amax(1)), body_roll_deg=med(torch.where(sec['approach'] | sec['grasp'] | sec['leaving'], m['body'][..., 1].abs(), 0.).amax(1)), friction=med(L[p]['need']), least_load=med(L[p]['least']), base_mean=med(L[p]['mean_speed']), base_slowest=med(L[p]['slowest']), turning_mean=med((m['turning'] * (m['t'] >= 0)).sum(1) / (sec['approach'] | sec['grasp'] | sec['leaving']).sum(1)),
                        touches={q: int((v[i] & w).sum()) for q, v in T[p].items() if int((v[i] & w).sum())}, breaks={q: int((~L[p]['kinds'][w][:, a]).sum()) for a, q in enumerate(F.KINDS[:14]) if int((~L[p]['kinds'][w][:, a]).sum())}, largest_breach={a: int((z[w & ~L[p]['ok']].argmax(1) == j).sum()) for j, a in enumerate(n_) if int((z[w & ~L[p]['ok']].argmax(1) == j).sum())})
    g = lambda w: out['differences']['P2 - P1']['all'][w]
    out['reading'] = 'pitch to the whole body' if all(g(q)[0] > g(q)[1] for q in ('whole', 'physical')) else 'whole body better, physics not shown' if g('whole')[0] > g('whole')[1] else 'no difference shown between P1 and P2'
    json.dump(out, open(HERE / 'results/free_pitch.json', 'w'), indent=1)
    for w in WAYS:
        print(w, json.dumps(out['ways'][w])), print('   ', json.dumps(out['sections'][w]))
    for a, b in out['differences'].items():
        print(a, json.dumps(b))
    for a, b in out['gained'].items():
        print(a, json.dumps(b))
    print(out['reading'])
    figure(M, L)


def figure(M, L):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6), sharey=True)
    rel = torch.arange(-300, 251) * .02
    for z, w in zip(ax, WAYS):
        m, _, _ = M[w]
        ok = L[w]['ok']
        k = ((m['beam'][:, None] + rel[None]) / .02).round().long()
        use = (k >= 0) & (k <= (torch.where(m['t'] >= 0, torch.arange(m['t'].shape[1])[None], 0) * (m['room'][..., 0] == m['room'][..., 0])).amax(1)[:, None])
        last = (S.tracked('G_g2_25' + ('' if w == 'P0' else '+' + w))[0]['last'] * 5)[:, None]
        use &= k <= last
        v = torch.where(use, m['pitch'].gather(1, k.clamp(0, m['pitch'].shape[1] - 1)), torch.nan)[ok]
        for r in v:
            z.plot(rel, r, color='#9ca3af', lw=.6, alpha=.6)
        s = torch.isfinite(v).sum(0) >= .3 * len(v)
        z.plot(rel, torch.where(s, v.nanmedian(0).values, torch.nan), color='#2a78d6', lw=2.4, label='median')
        z.axvspan(0, .33, color='#1baf7a', alpha=.18, lw=0), z.axhline(0, color='#374151', lw=.8)
        z.set_title(dict(P0='P0: cone of 5 deg around level', P1='P1: -5 .. 5 deg, grasp 0 .. 5', P2='P2: -30 .. 30 deg, grasp 0 .. 5')[w] + f'  ({int(ok.sum())} found)'), z.set_xlabel('time from the beam [s]')
        z.spines[['top', 'right']].set_visible(False), z.grid(alpha=.25)
    ax[0].set_ylabel('Pitch chosen by the whole-body search [deg]\n(> 0: fingers down)'), ax[0].legend(frameon=False)
    fig.tight_layout(), fig.savefig(HERE / 'results/figures/free_pitch.png', dpi=120)
