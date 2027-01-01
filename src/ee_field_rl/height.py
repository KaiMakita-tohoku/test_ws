"""Height of the board measured again on the way, and the correction of the height. Calculation only: V8, its rewards and the stored physics stay as they are.

  before   loop.World.lidar() took the height from the side of the board as if every point showed the height exactly, and took the floor as known. Here only what can be seen:
  board    points on the side of the board near the object (lidar.board). A point on a vertical side does not tell the height, only the upper END of the points does: information about the upper end of a strip of unknown lower end, with the noise of the points (edge_info). Thickness not known, underside not used
  floor    a plane through the floor points of the same 0.07 s, so that mounting and tilt of the body cancel, whatever they are; its error carried to the place of the board. Floor seen from 5 deg downwards, up to 5 m; own body and table legs hide nothing (not known)
  fixed    range offset (acts on both), 2 mm (95 %) of floor that is not flat between the wheels and the board
  time     estimates contain all earlier points. Nothing new seen: the old estimate stays by itself

  python -m ee_field_rl.height see      -> results/height_see.json      how exact, when, on which way of the base
  python -m ee_field_rl.height study    -> results/height_study.json    A none | B 1.0 s | C 0.5 s | D both
  python -m ee_field_rl.height order    -> results/height_order.json    height, check in three dimensions, order of the two: taken apart
  python -m ee_field_rl.height single   -> results/height_single.json   with the limits of V8 only
  python -m ee_field_rl.height audit    -> results/height_audit.json    the corrected ways
  python -m ee_field_rl.height refuse   -> results/height_refuse.json   would not grasping have helped? stored physics of loop.py only
  python -m ee_field_rl.height clock    -> results/height_clock.json    time of the calculation
  python -m ee_field_rl.height again FILE   the study with measured errors (see knowledge/tasks/ee_v8_interface.md)"""
import json
import math
import sys
import time

import torch

from . import config as F
from . import drive as DR
from . import estimate as ES
from . import final as FI
from . import lidar as LI
from . import loop as LO
from . import need as ND
from . import outline as O
from . import wrist as WR
from .passage import DEV

D, DT = math.pi / 180, torch.double
FLOOR = .002                                                                 # m, 95 %
MODES = {'A start only': (False, False), 'B at 1.0 s': (True, False), 'C at 0.5 s': (False, True), 'D both': (True, True)}
save = lambda n, o: json.dump(o, open(F.RESULTS / f'height_{n}.json', 'w'), indent=1)
pct = WR.pct


def edge_info(sd, thick, n=4001):
    """Information of ONE point about the upper end of a strip [0, thick] when the lower end is not known either. sd, thick [..] in m -> [..] 1/m^2. Density: strip with soft ends."""
    if sd.dim() > 1 and len(sd) > 16:                                        # in parts: memory
        return torch.cat([edge_info(a, b, n) for a, b in zip(sd.split(16), thick.split(16))])
    x = (sd / thick).double()[..., None]
    z = torch.linspace(-1., 2., n, device=sd.device, dtype=DT) * (1 + 3 * x)
    dz = z[..., 1:2] - z[..., :1]
    g = lambda u: torch.exp(-u.square() / 2) / (x * math.sqrt(2 * math.pi))
    f = (DR.phi(z / x) - DR.phi((z - 1) / x)).clamp_min(1e-12)
    a, b = -g(z / x) + f, g((z - 1) / x) - f                                 # derivatives of f / (b - a) by the lower and the upper end, strip of length 1
    I = lambda p, q: (p * q / f * dz).sum(-1)
    return ((I(b, b) - I(a, b).square() / I(a, a)) / thick.double().square()).clamp_min(0)


def floor_plane(z0):
    """Information per second about the plane h = c0 + c1 x + c2 y (base frame, x ahead, y left, from the sensor) from the floor points, and the same sum for a range offset of 1 m."""
    dn = torch.arange(5., 90., .5, device=DEV, dtype=DT) * D
    az = torch.arange(-180., 180., 1., device=DEV, dtype=DT) * D
    d, a = torch.meshgrid(dn, az, indexing='ij')
    d, a = d.flatten(), a.flatten()
    u = torch.stack((d.cos() * a.cos(), d.cos() * a.sin(), -d.sin()), 1)
    L = z0 / d.sin()
    see = LI.in_field(u[None].float(), torch.zeros(1, device=DEV))[0] & (L < 5.)
    rate = LI.DENSITY * d.cos() * (.5 * D) * (1. * D) * see
    var = (d.sin() * LI.S_RANGE).square() + (d.cos() * L * LI.S_ANGLE).square()
    g = torch.stack((torch.ones_like(L), L * u[:, 0], L * u[:, 1]), 1)
    return torch.einsum('n,ni,nj->ij', rate / var, g, g), torch.einsum('n,ni->i', rate / var * u[:, 2], g), float(rate.sum())


class Heights:
    """Along one way of the base (drive.Way): information per second about the height against the floor, effect of a range offset [N, M]."""

    def __init__(self, W):
        s, self.W = W.s, W
        o = O.rectangle(s)
        z0 = float(W.eye[0, 0, 2])
        G, b, self.floor_points = floor_plane(z0)
        C = torch.linalg.inv(G)
        e, (N, M) = DR.frame(s)[2].double(), W.h.shape[:2]
        r = e[:, None] - W.eye[..., :2]
        x, y = (r * W.h).sum(-1), (r * DR.turned(W.h)).sum(-1)
        up, self.points = (s['top'] - s['thick'] / 2).double()[:, None] - z0, torch.zeros(N, M, device=DEV, dtype=DT)
        for i in range(M):
            self.points[:, i] = LI.board(s, o, W.eye[:, i].float(), torch.atan2(W.h[:, i, 1], W.h[:, i, 0]).float(), n=120)[2].double()
        L = (r.square().sum(-1) + up.square()).sqrt()
        uz = up / L
        sd = ((uz * LI.S_RANGE).square() + (1 - uz.square()) * (L * LI.S_ANGLE).square()).sqrt()
        I = self.points * edge_info(sd, s['thick'][:, None].expand(N, M))
        g = torch.stack((torch.ones_like(x), x, y), -1)
        self.var_board, self.var_floor = 1 / I.clamp_min(1e-9), torch.einsum('nmi,ij,nmj->nm', g, C, g)
        self.info = torch.where(self.points > 1e-3, 1 / (self.var_board + self.var_floor), 0.)      # per s, each 0.07 s with its own floor
        self.offset = uz - torch.einsum('nmi,i->nm', g, C @ b)

    def at(self, tau, v=1., since=None):
        """tau [N]: all seen until then (or only the last `since` s) -> information, effect of a range offset"""
        S, W = self.W.S[None], self.W
        on = (S >= v * tau[:, None]) & ((S < v * (tau[:, None] + since)) if since else True)
        w = on * self.info * W.step / v
        A = w.sum(1)
        return A, (w * self.offset).sum(1) / A.clamp_min(1e-9)


class World(LO.World):
    """loop.World with the height of the board at the three times. What was drawn there is drawn here too, the same numbers."""

    def __init__(self, *a, seed=41, **k):
        super().__init__(*a, seed=seed, **k)
        self.H = Heights(self.way)
        self.tops = torch.randn(3, self.B, generator=torch.Generator(device=DEV).manual_seed(seed + 1000), device=DEV, dtype=DT)

    def heights(self, grade='usual', compute=0., floor=FLOOR):
        """-> [3, B] heights as measured, sd of the random part [3, B]"""
        i, v = self.i, LO.SPEED
        H = Heights.__new__(Heights)
        H.W, H.info, H.offset = self.way, self.H.info[i], self.H.offset[i]
        j, A0, G, out, sd = DR.NAMES.index('range'), 0., 0., [], []
        fix = self.sys[0][:, j] * DR.levels(grade)[j]
        for n, tau in enumerate((self.tg0, *(t + LO.LAT_L + compute for t in LO.TAUS))):
            A, off = H.at(tau if torch.is_tensor(tau) else torch.full((self.B,), tau, device=DEV), v)
            G = G + (A - A0).clamp_min(0).sqrt() * self.tops[n]
            A0 = A
            e = G / A.clamp_min(1e-9) + off * fix + floor / 1.96 * self.floor
            e = torch.where(A > 100., e, .1 * self.tops[0])                  # nothing seen of the board: 10 cm
            out.append(self.s['top'] + e.float()), sd.append(A.clamp_min(1e-9).rsqrt())
        return torch.stack(out), torch.stack(sd)


def trial(w, way, mode, compute=0., margin=LO.MARGIN, tops=None, how={}, **o):
    o = LO.SET | o
    z, _ = w.lidar(o['lidar'], compute)
    top = w.heights(o['lidar'], compute)[0] if tops is None else tops
    o = o | dict(latency=o['latency'] + compute)
    P, k = LO.drive(w.c, w.s, z, top, way, lambda P, t, j: w.pictures(P, t, j, o)[0], MODES[mode], margin, **how)
    return P, k | dict(z=z, top=top)


def result(w, P, k):
    """loop.result and the heights. beam_below_the_end: how far the beam passes below the upper end of the object at the grasp; lowest: least height of the gripper over the real board (judge: clear) [mm]"""
    r = LO.result(w, P, k)
    p = WR.at(P, P['tg'][:, None])[0][:, 0]
    import gripper as G
    import pose as PO
    a, b = PO.ir_segment(p, torch.full((w.B, 2), G.TRAVEL, device=DEV))
    zb = (a[:, 2] + b[:, 2]) / 2
    r |= dict(top_off=1000 * (k['over'] - w.s['top']), know_off=1000 * (k['know'] - w.s['top']), beam_below_the_end=1000 * (w.s['top'] + w.s['h'] - zb), beam_over_the_board=1000 * (zb - w.s['top']), beam_missed=~ES.judge(P, w.s, w.c.field)['beam'] & P['fine'])
    for i, q in enumerate(k['steps']):
        if 'done_z' in q:
            r |= {f'done_z{i + 1}': 1000 * q['done_z'], f'z_cut{i + 1}': q['z_cut']}
    return r


Q = lambda x, *q: [float(y) for y in x.double().quantile(torch.tensor(q, device=DEV, dtype=DT))]


def put(r, w):
    f = r['fine']
    o = LO.put(r, w) | dict(top_off_mean_mm=float(r['top_off'][f].mean()), top_off_sd_mm=float(r['top_off'][f].std()), top_error_50_95_99_mm=Q(r['top_off'][f].abs(), .5, .95, .99), lowest_1_5_50_mm=Q(r['clear'][f], .01, .05, .5), board_hit=pct((r['board'] > 1)[f]), beam_missed=pct(r['beam_missed'][f]), beam_below_the_end_1_50_mm=Q(r['beam_below_the_end'][f], .01, .5))
    for k in ('z_cut1', 'z_cut2'):
        if k in r:
            o[k] = pct(r[k][f])
    return o


def see():
    """sd of the height [mm], random part, median and 90 % over the starts; the effect of a range offset of 10 mm; points."""
    s, c = DR.starts(256)
    out = dict(note=see.__doc__, ways={})
    for n in DR.WAYS:
        W = DR.Way(n, s)
        H = Heights(W)
        out['floor_points_per_s'] = H.floor_points
        out['ways'][n] = {}
        for tau in (5.8, 3.6, 2.2, 1.5, 1., .5, .3):
            t = torch.full((256,), tau, device=DEV)
            (A, off), (B, _) = H.at(t), H.at(t, since=.5)
            i = int((W.S - tau).abs().argmin())
            sd = lambda A: [float(x) if math.isfinite(x) else None for x in (1000 * torch.where(A > 100, A.clamp_min(1e-9).rsqrt(), torch.inf)).quantile(torch.tensor([.5, .9], device=DEV, dtype=DT), interpolation='lower')]
            out['ways'][n][str(tau)] = dict(all_so_far_mm=sd(A), only_the_last_half_second_mm=sd(B), nothing_in_the_last_half_second=pct(B <= 100), offset_10_mm_gives_mm=float(10 * off.median()), points_per_s=float(H.points[:, i].median()), share_of_the_floor_in_the_variance=float((H.var_floor / (H.var_floor + H.var_board))[:, i].median()))
        print(n, {k: FI.shown(v, 2) for k, v in out['ways'][n].items()})
    w = World(draws=8)
    top, sd = w.heights()
    old = w.lidar()[1]
    e = 1000 * (top - w.s['top'])
    out['in_the_trials'] = dict(sd_mm={n: float(e[i].std()) for i, n in enumerate(('start', '1.0 s', '0.5 s'))}, above_5_mm_too_low={n: pct(e[i] < -5) for i, n in enumerate(('start', '1.0 s', '0.5 s'))}, the_old_model_at_the_start_sd_mm=float(1000 * (old - w.s['top']).std()), closer_was_worse=pct((e[2].abs() > e[0].abs())))
    print(out['in_the_trials'])
    save('see', out)


def study(name='study', grades=('usual', 'good', 'rough'), how={}):
    w, out = World(draws=8), dict(note=__doc__, rows={})
    out['most_mm'] = dict(across=[1000 * x for x in LO.MOST], height=[1000 * x for x in LO.MOST_Z])
    R = lambda way, mode, **o: result(w, *trial(w, way, mode, how=how, **o))

    def row(n, r, base=None):
        o = out['rows'][n] = put(r, w) | (dict(against_A=LO.paired(r, base, w) | {k: FI.est(f(r).double().view(-1, w.n).mean(0) - f(base).double().view(-1, w.n).mean(0)) for k, f in dict(board_near=lambda r: r['near'], allowed=lambda r: r['fine']).items()}) if base is not None else {})
        print(n, {k: round(o[k], 1) for k in ('grasp', 'touched', 'board_near', 'board_hit', 'beam_missed', 'top_off_sd_mm')}, 'top', [round(x, 1) for x in o['top_error_50_95_99_mm']], 'lowest', [round(x, 1) for x in o['lowest_1_5_50_mm']], 'w4,10', [round(o['within'][k]) for k in ('4', '10')], 'cut', [round(o.get(k, 0), 1) for k in ('at_most1', 'at_most2', 'limits1', 'limits2', 'z_cut1', 'z_cut2')], {k: [round(y, 1) for y in x] for k, x in o.get('against_A', {}).items()}, flush=True)
    for g in grades:
        for way in 'LC':
            if g != 'usual' and way == 'L':
                continue
            a = R(way, 'A start only', lidar=g)
            for m in MODES:
                row(f'{g}, {way}, {m}', a if m[0] == 'A' else R(way, m, lidar=g), None if m[0] == 'A' else a)
    if name == 'study':
        a = R('C', 'A start only')
        true = w.s['top'][None].expand(3, -1)
        row('height known, C', R('C', 'A start only', tops=true), a), row('height known without margin, C', R('C', 'A start only', tops=true, margin=0.), a)
        for mm in (0, 2.5, 7.5, 10):
            for m in ('A start only', 'B at 1.0 s', 'D both'):
                row(f'margin {mm} mm, C, {m}', R('C', m, margin=mm / 1000), a)
        for ms in (10, 50, 85, 150):
            for m in ('B at 1.0 s', 'D both'):
                row(f'calculation takes {ms} ms, C, {m}', R('C', m, compute=ms / 1000), a)
    save(name, out)


def order():
    """What of the difference is the height, what is the check in three dimensions, what is the order? Calculated AFTER the numbers of study() were seen. `check only`: both corrections checked in three dimensions, height never changed (three times the height of the start)."""
    w, out = World(draws=8), dict(note=order.__doc__, rows={})
    R = lambda mode, **o: result(w, *trial(w, 'C', mode, **o))
    a, same = R('A start only'), w.heights()[0][:1].expand(3, -1)
    for n, r in {'A start only': a, 'check only, height not changed': R('D both', tops=same)}.items():
        out['rows'][n] = put(r, w) | dict(against_A=LO.paired(r, a, w))
    for m in list(MODES)[1:]:
        for first in ('height', 'across'):
            for space in (True, False):
                r = R(m, how=dict(first=first, space=space))
                out['rows'][f"{m}, {first} first, {'three dimensions' if space else 'one by one'}"] = put(r, w) | dict(against_A=LO.paired(r, a, w))
    for n, o in out['rows'].items():
        print(n, {k: round(o[k], 1) for k in ('grasp', 'touched', 'board_near', 'board_hit', 'top_off_sd_mm')}, 'w4,10', [round(o['within'][k]) for k in ('4', '10')], 'cut', [round(o.get(k, 0), 1) for k in ('limits1', 'limits2', 'z_cut1', 'z_cut2')], {k: [round(y, 1) for y in x] for k, x in o['against_A'].items()}, flush=True)
    save('order', out)


def single():
    """Height corrected with the limits that V8 has itself (level, vertical, yaw, pitch one by one), as study(). Calculated after order()."""
    w, out, how = World(draws=8), dict(note=single.__doc__, rows={}), dict(space=False)
    for g, way in (('usual', 'L'), ('usual', 'C'), ('good', 'C'), ('rough', 'C')):
        a = result(w, *trial(w, way, 'A start only', lidar=g))
        out['rows'][f'{g}, {way}, A start only'] = put(a, w)
        for m in list(MODES)[1:]:
            r = result(w, *trial(w, way, m, how=how, lidar=g))
            out['rows'][f'{g}, {way}, {m}'] = put(r, w) | dict(against_A=LO.paired(r, a, w))
    b = result(w, *trial(w, 'C', 'B at 1.0 s', how=how))
    d = result(w, *trial(w, 'C', 'D both', how=how))
    out['D_against_B'] = LO.paired(d, b, w)
    for ms in (10, 20, 30, 50, 100):
        r = result(w, *trial(w, 'C', 'D both', how=how, compute=ms / 1000))
        out['rows'][f'calculation takes {ms} ms, C, D both'] = put(r, w) | dict(against_no_delay=LO.paired(r, d, w))
    e, f = (1000 * (w.heights()[0][0] - w.s['top'])).abs(), d['fine']
    a, g = result(w, *trial(w, 'C', 'A start only')), lambda r, m: 100 * float(r['said'][f & m].mean())
    out['height_error_at_the_start_above_30_mm'] = dict(share=pct((e > 30)[f]), expected_grasp=dict(without=g(a, e > 30), both=g(d, e > 30)), expected_grasp_elsewhere=dict(without=g(a, e <= 30), both=g(d, e <= 30)), seconds_before_the_grasp_at_the_start=dict(there=float(w.tg0[f & (e > 30)].median()), elsewhere=float(w.tg0[f & (e <= 30)].median())))
    for n, o in out['rows'].items():
        print(n, {k: round(o[k], 1) for k in ('grasp', 'touched', 'board_near', 'board_hit', 'beam_missed')}, 'top', [round(x, 1) for x in o['top_error_50_95_99_mm']], 'w4,10', [round(o['within'][k]) for k in ('4', '10')], {h: {k: [round(y, 1) for y in x] for k, x in o[h].items()} for h in ('against_A', 'against_no_delay') if h in o}, flush=True)
    print('D-B', out['D_against_B'], out['height_error_at_the_start_above_30_mm'])
    save('single', out)


def audit():
    """The ways with both corrections; allowed plans, none left out. `one by one`: without the check in three dimensions."""
    w, out = World(draws=8), {}
    for m, how in [(m, {}) for m in MODES] + [('D both', dict(space=False))]:
        P, k = trial(w, 'C', m, how=how)
        m = m + (', one by one' if how else '')
        P0, f, v = k['first'], P['fine'], w.s['v_max']
        r = result(w, P, k)
        a, a0, b, b0 = LO.peaks(P, v), LO.peaks(P0, v), LO.both(P, v), LO.both(P0, v)
        on = (torch.arange(2, P['R'][0].shape[1] + 1, device=DEV)[None] <= P['ticks'][:, None])[..., None]
        step = lambda R, i: (((R[i][:, 1:] - R[i][:, :-1]) - .005 * (R[i + 1][:, 1:] + R[i + 1][:, :-1])).abs() * on)[..., :3].amax((1, 2))[f].max()
        at_ = lambda Q_: [x[:, 0] for x in WR.at(Q_, Q_['tg'][:, None])]
        (p1, v1), (p0, v0) = at_(P), at_(P0)
        n, e = torch.arange(w.B, device=DEV), P['ticks'] - 1
        q = lambda x: Q(x[f], .5, .95, 1.)
        jz = lambda R, t: LO.peaks(R, v, t - .02, t + .02)[:, 2, 1]
        o = out[m] = dict(motions=int(f.sum()), over_the_limits=[int((x.amax((1, 2)) > 1.001)[f].sum()) for x in (a, a0)], height_share=dict(zip(('speed', 'acceleration', 'jerk'), ([q(a[:, i, 1]), q(a0[:, i, 1])] for i in range(3)))), level_jerk_share=[q(a[:, 2, 0]), q(a0[:, 2, 0])], in_3d_share=dict(zip(('speed', 'acceleration', 'jerk'), ([q(b[:, i]), q(b0[:, i])] for i in range(3)))), above_1_in_3d=[pct((x > 1.001).any(1)[f]) for x in (b, b0)], grown_above_1_in_3d=pct(((b > 1.002) & (b > b0 + .003)).any(1)[f]),
                          jumps=dict(place_mm=[1000 * float(step(x, 0)) for x in (P['R'], P0['R'])], speed=[float(step(x, 1)) for x in (P['R'], P0['R'])], acceleration_tick=[float(((x[2][:, 1:] - x[2][:, :-1]).abs() * on)[..., :3].amax((1, 2))[f].max()) for x in (P['R'], P0['R'])]), height_jerk_share_between_the_two=[q(jz(x, x['tg'] - .5)) for x in (P, P0)],
                          grasp=dict(time_s=float((P['tg'] - P0['tg'])[f].abs().max()), speed_m_s=float((v1 - v0)[f][:, :3].norm(dim=-1).max()), yaw_pitch_deg=float((p1 - p0)[f][:, 3:].abs().max()) / D, height_mm=q(1000 * (p1 - p0)[:, 2].abs())), exit=dict(level_mm=float(1000 * (P['R'][0] - P0['R'][0])[n, e][f][:, :2].abs().max()), height_mm=q(1000 * (P['R'][0] - P0['R'][0])[n, e][:, 2].abs()), missed_mm=q(r['exit_missed'])), lowest_mm=Q(r['clear'][f], 0., .01, .05, .5), beam_below_the_end_mm=Q(r['beam_below_the_end'][f], 0., .01, .5), beam_over_the_board_mm=Q(r['beam_over_the_board'][f], 0., .01, .5))
        print(m, FI.shown(o, 2), flush=True)
    save('audit', out)


# ------------------------------------------------------------------ would it have helped not to grasp?
NEED_MM, MOST2_MM = 10., 20.                                                 # limits that were there before: what the grasp needs across (ee_field_need.md), most of the second correction


def auc(x, y, seed=0, n=1000):
    """Chance that a motion with the event has the larger number; 95 % from drawing the motions again."""
    def one(x, y):
        p, q = x[y], x[~y]
        return float(((p[:, None] > q[None]).double() + .5 * (p[:, None] == q[None]).double()).mean())
    g, v = torch.Generator().manual_seed(seed), []
    for _ in range(n):
        i = torch.randint(len(x), (len(x),), generator=g)
        if 0 < int(y[i].sum()) < len(x):
            v.append(one(x[i], y[i]))
    return [one(x, y), *[float(a) for a in torch.tensor(v).quantile(torch.tensor([.025, .975]))]]


def refuse():
    """Stored trials of loop.py (B and C, 256 each), numbers the robot has at the second correction. The ways are calculated again and compared with the stored ones. Rules with limits that were fixed before for other reasons; the sweep only shows how much hangs on the limit. Refused = counted as not done; falls `avoided` are an assumption, no avoiding motion was run."""
    Z, O_ = (torch.load(F.CACHE / f'loop_{k}.pt', map_location='cpu', weights_only=False) for k in ('plans', 'rows'))
    w, out = LO.World(), dict(note=refuse.__doc__, rows={})
    z, _ = w.lidar()
    sdL = []
    for tau in LO.TAUS:
        C, E, _, _, _ = w.way.at(LO.SPEED, tau + LO.LAT_L, prior=LO.SIZE_KNOWN)
        sdL.append(DR.spread(C, E, LO.across(w.c.P0).double(), DR.levels('usual'))[0])
    for name, way in zip(LO.SETS[1:3], 'LC'):
        P, k = LO.trial(w, way)
        assert float((P['R'][0].cpu() - Z['sets'][name]['motion']['pref']).abs().max()) < 1e-5, 'not the way that was run'
        o, e, r = O_[name], Z['expected'][name], O_[name]['ran']
        a, b = k['steps']
        mm = lambda x: (1000 * x.abs()).cpu().double()
        left = lambda q: mm(q['asked'] - q['done'])
        v = WR.at(P, P['tg'][:, None])[1][:, 0, :2].norm(dim=-1)
        X = {'asked 1': mm(a['asked']), 'done 1': mm(a['done']), 'not done 1': left(a), 'asked 2': mm(b['asked']), 'done 2': mm(b['done']), 'not done 2': left(b), 'most reached 1 or 2': (a['at_most'] | b['at_most']).cpu().double(), 'cut by the limits': (a['by_the_limits'] | b['by_the_limits']).cpu().double(), 'measured 2 against 1': mm(((b['place'] - a['place']) * k['left']).sum(1)), 'picture against LiDAR': torch.maximum(mm(a['apart']), mm(b['apart'])),
             'no picture 2': (~b['cam']).cpu().double(), 'sd of the LiDAR 2': mm(sdL[1]), 'diameter (small)': -1000 * w.s['d'].cpu().double(), 'alpha': (P['alpha'].abs() / D).cpu().double(), 'speed at the grasp': v.cpu().double(), 'DIAGNOSIS ONLY: real error left': e['off'].abs().double()}
        fail, fell = ~o['grasp'].bool(), o['fell'].bool()
        R = out['rows'][name] = dict(run=int(r.sum()), not_grasped=int((fail & r).sum()), fell=int((fell & r).sum()), touched=int((o['contact_before'] & r).sum()), auc={n: dict(not_grasped=auc(x[r], fail[r]), fell=auc(x[r], fell[r]), touched=auc(x[r], o['contact_before'][r].bool())) for n, x in X.items()}, rules={}, sweep={})

        def rule(no):
            no = no & r
            go = r & ~no
            ok = o['grasp'].bool()
            return dict(refused=int(no.sum()), falls_avoided=int((no & fell).sum()), failures_avoided=int((no & fail).sum()), good_ones_lost=int((no & ok).sum()), success_of_all=FI.wilson(ok & go), success_of_the_tried=FI.wilson(ok[go]), tried=100 * float(go.double().mean()), falls_left=int((go & fell).sum()), falls_of_all=FI.wilson(fell & go))
        L2, M21 = X['not done 2'], X['measured 2 against 1']
        for n, no in {'never refuse': r & False, 'R1 not done 2 > 10 mm': L2 > NEED_MM, 'R2 most reached 1 or 2': X['most reached 1 or 2'] > 0, 'R3 measured 2 against 1 > 20 mm': M21 > MOST2_MM, 'R1 or R3': (L2 > NEED_MM) | (M21 > MOST2_MM), 'DIAGNOSIS ONLY: real error > 10 mm': e['off'].abs() > NEED_MM, 'DIAGNOSIS ONLY: real error > 15 mm': e['off'].abs() > 15}.items():
            R['rules'][n] = rule(no)
        for x in (.5, 2, 5, 10, 15, 20):
            R['sweep'][f'not done 2 > {x} mm'] = rule(L2 > x)
        print(name, {k_: R[k_] for k_ in ('run', 'not_grasped', 'fell', 'touched')})
        for n, x in R['auc'].items():
            print('   ', n, {h: [round(y, 2) for y in q] for h, q in x.items()})
        for n, x in (R['rules'] | R['sweep']).items():
            print('   ', n, FI.shown(x, 1))
    save('refuse', out)


# ------------------------------------------------------------------ time of the calculation
def to(x, dev):
    return x.to(dev) if torch.is_tensor(x) else {k: to(v, dev) for k, v in x.items()} if isinstance(x, dict) else [to(v, dev) for v in x] if isinstance(x, list) else x


def clock(reps=200):
    """Milliseconds: median, 95 %, largest of `reps` calls after 20 to warm up. One robot and 256 at once; graphics card and one core of the CPU. ROBOT: also needed on the real machine, the rest only makes up the measurements."""
    out = dict(note=clock.__doc__, rows={}, torch_threads_on_the_cpu=1)

    def run(f, dev, n=reps):
        t = []
        for _ in range(n + 20):
            if dev == 'cuda':
                torch.cuda.synchronize()
            a = time.perf_counter()
            f()
            if dev == 'cuda':
                torch.cuda.synchronize()
            t.append(1000 * (time.perf_counter() - a))
        return [float(x) for x in torch.tensor(t[20:]).quantile(torch.tensor([.5, .95, 1.]))]
    was = WR.DEV, LO.DEV, torch.get_num_threads()
    for B in (1, 256):
        w = World(n=B, draws=1)
        P, k = trial(w, 'C', 'D both')
        q = w.pictures(k['first'], P['tg'] - .5, 2, LO.SET)[0]
        est, move, dz, place = dict(top=k['top'][1], d=w.s['d'], h=w.s['h']), torch.full((B,), .008, device=DEV), torch.full((B,), .004, device=DEV), k['z'][2]
        told = LO.told(w.s, k['z'][0], k['top'][0])
        r = out['rows'][f'{B}'] = {}
        r['world: LiDAR, place and height'] = dict(cuda=run(lambda: (w.lidar(), w.heights()), 'cuda', 40))
        r['world: pictures, projection and sight'] = dict(cuda=run(lambda: w.pictures(k['first'], P['tg'] - .5, 2, LO.SET), 'cuda'))
        r['ROBOT: V8 and its curve, once at the start'] = dict(cuda=run(lambda: ES.planned(w.c.actor, w.c.form, told, told), 'cuda', 60))
        for dev in ('cuda', 'cpu'):
            A = [to(x, dev) for x in (k['first'], est, place, q, move, dz, w.s['v_max'])]
            WR.DEV = LO.DEV = torch.device(dev)
            torch.set_num_threads(1 if dev == 'cpu' else was[2])
            p, e_, pl, q_, mv, z_, vm = A
            n = reps if B == 1 or dev == 'cuda' else 20
            shift = lambda: WR.over(LO.raised(p, z_, .5, .05), mv[:, None] * LO.across(p), .5, .05)
            for name, f in {'ROBOT: place from the box': lambda: LO.seen_by(p, e_, pl, q_), 'ROBOT: curve alone, across and height': shift, 'ROBOT: limits, one check': lambda: (WR.strain(p, vm, 0 * mv), LO.both(p, vm)), 'ROBOT: curve with all checks, across and height': lambda: LO.corrected(p, mv, .5, .05, .02, vm, z_, .015), 'ROBOT: one whole correction': lambda: (LO.seen_by(p, e_, pl, q_), LO.corrected(p, mv, .5, .05, .02, vm, z_, .015))}.items():
                r.setdefault(name, {})[dev] = run(f, dev, n)
        WR.DEV, LO.DEV = was[:2]
        torch.set_num_threads(was[2])
        R = P['R']
        r['ROBOT: way from the card to the CPU and back'] = dict(cuda=run(lambda: [x.to(DEV) for x in [y.cpu() for y in R]], 'cuda'))
    for b, r in out['rows'].items():
        for n, x in r.items():
            print(b, n, {d: [round(y, 2) for y in v] for d, v in x.items()})
    save('clock', out)


# ------------------------------------------------------------------ measured errors in the place of the assumed ones
def measured(file):
    """JSON: {"lidar": {mount_yaw: .., ..} as drive.GRADES, 95 %, mm / deg / ms / %; "camera": {yaw: .. deg, beside: .. mm, focal: .. %, clock: .. ms}; "set": {pixel, latency (s), jitter (s), rate}; "compute": s}. What is missing keeps the assumed value; unknown names are refused."""
    d = json.load(open(file))
    unit = dict(roll=D, pitch=D, yaw=D, ahead=.001, beside=.001, above=.001, focal=.01, clock=.001)
    bad = [k for k in d if k not in ('lidar', 'camera', 'set', 'compute', 'note')] + [k for k in d.get('lidar', {}) if k not in DR.NAMES] + [k for k in d.get('camera', {}) if k not in LO.CAMERA] + [k for k in d.get('set', {}) if k not in LO.SET or k in ('grade', 'lidar')]
    assert not bad, f'unknown names: {bad}'
    return DR.GRADES['usual'] | d.get('lidar', {}), LO.CAM95 | {k: v * unit[k] for k, v in d.get('camera', {}).items()}, d.get('set', {}), d.get('compute', 0.)


def again(file):
    DR.GRADES['measured'], LO.CAM95, more, compute = measured(file)
    LO.SET = LO.SET | more | dict(latency=(LO.SET | more)['latency'] + compute)
    study('measured', ('measured',), dict(space=False))                      # the limits of V8 one by one, as in single()


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
