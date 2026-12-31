"""Does the gripper keep moving until the object is out, where does it slow down and why, how much of the way lies over the board (rules: knowledge/tasks/ee_field_rl.md, 11). No simulator here, no training.

  python -m ee_field_rl.passage plan f1 25     plans of E0, E1, E2 -> results/passage_plan.json
  python -m ee_field_rl.passage report f1 25   with the physics of place.py -> results/passage.json, figures/passage_{speed,behind_E0,behind_E1,behind_E2}.png
  python -m ee_field_rl.passage film f1 25     -> results/videos/3d_E1_*.mp4 from the records"""
import json
import math
import sys

import torch

from ee_geometry_rl import config as K
from ee_geometry_rl import geometry as GE

from . import config as F
from . import place as L
from . import trajectory as T
from .check import r3
from .check_report import quant

import candidates as C
import motion as M

DEV, D, PI, EVERY = F.DEV, math.pi / 180, math.pi, ('E0', 'E1', 'E2')
Q = (.1, .5, .9)
unit, angle, wrap = T.unit, T.angle, T.wrap
q3 = lambda x, n=2: quant(x[torch.isfinite(x)].cpu(), Q, n)


def ci(v):
    import evaluator5 as V
    return [round(100 * x, 1) for x in V.ci(v.float().cpu())]


def load(run, u, v, e, physics=True):
    """-> scene on the GPU, cand, phys or None"""
    c, p = (K.OLD_CACHE / f'{k}_G_{run}_{v}_{u}.pt' if e == 'E0' and not (F.CACHE / f'cand_{run}_{v}_{u}_E0.pt').exists() else F.CACHE / f'{k}_{run}_{v}_{u}_{e}.pt' for k in ('cand', 'phys'))
    c = torch.load(c, map_location='cpu', weights_only=False)
    return L.scene(e), c, torch.load(p, map_location='cpu', weights_only=False) if physics and p.exists() else None


# ------------------------------------------------------------------ one motion from the grasp to the exit
def passage(P, V, ticks, beam, hold, obj, rad, s, A=None, J=None):
    """P, V [N, T, 5], obj [N, T, 3], rad [N, T]: how far the object reaches level from its middle; beam, hold: ticks (-1: never). Everything per motion; ticks count from 0, the same for plan and record."""
    N, n = P.shape[:2]
    t = torch.arange(n, device=DEV)[None]
    on, sp = t < ticks[:, None], V[..., :2].norm(dim=-1)
    b, h, end = beam[:, None], hold[:, None], ticks - 1
    ok = (beam >= 0) & (hold >= 0)
    first = lambda m: torch.where(m.any(1), m.float().argmax(1), -1)
    d = GE.board(obj[..., :2], s)[0] - rad
    clear = first((d > 0) & (t >= h) & on & ok[:, None])
    out = first((d > 0) & ((obj[..., :2] - s['region'][:, None]).norm(dim=-1) <= .15) & (t >= h) & on & ok[:, None])
    low = lambda a, z: torch.where(ok & (z >= 0), torch.where((t >= a[:, None]) & (t <= z[:, None]) & on, sp, 99.).amin(1), torch.nan)
    last = torch.where(out >= 0, out, end)
    w = (t >= b - 50) & (t <= last[:, None]) & on & ok[:, None]
    behind = (t >= b) & (t <= last[:, None]) & on & ok[:, None]
    o = dict(clear=clear, exit=out, reached=out >= 0, low_1=low(beam, beam + 100), low_1_5=low(beam, beam + 150), low_2=low(beam, beam + 200), low_to_clear=low(hold, clear), low_to_exit=low(hold, out), low_all=low(beam - 50, out), v_beam=sp[torch.arange(N, device=DEV), beam.clamp_min(0)])
    for q in (.2, .3, .5):
        o[f'slow_s_{q}'] = ((sp < q) & w).sum(1) * K.DT
    step = sp * K.DT
    for k, z in dict(clear=clear, exit=out).items():
        o[f'way_to_{k}'] = torch.where(z >= 0, (step * ((t > h) & (t <= z[:, None]))).sum(1), torch.nan)
        o[f'seconds_to_{k}'] = torch.where(z >= 0, (z - hold) * K.DT, torch.nan)
    head0 = (V[..., :2] * ((t > b - 10) & (t <= b))[..., None]).sum(1)
    dev = wrap(torch.atan2(V[..., 1], V[..., 0]) - torch.atan2(head0[:, 1], head0[:, 0])[:, None]).abs() / D
    o['turned_deg'] = torch.where(behind & (sp > .05), dev, 0.).amax(1)
    o['turned_back'] = o['turned_deg'] > 90
    i = torch.where(behind, sp, 99.).argmin(1)
    o['slowest_at'] = (i - beam) * K.DT
    o['slowest_tick'] = i
    if A is not None:
        c = lambda x: torch.where(behind, x, 0.)
        u = V[..., :2] / sp[..., None].clamp_min(.05)
        at, an = (A[..., :2] * u).sum(-1), (u[..., 0] * A[..., 1] - u[..., 1] * A[..., 0]).abs()
        o |= dict(brake=-torch.where(behind, at, 0.).amin(1), sideways=c(an).amax(1), curvature=c(an / sp.clamp_min(.1).square()).amax(1), acceleration=c(A[..., :2].norm(dim=-1)).amax(1), jerk_peak=c(J[..., :2].norm(dim=-1)).amax(1), jerk_leaving=(J[..., :3].square().sum(-1) * behind).sum(1) * K.DT)
    return {k: x.cpu() for k, x in o.items()}


def planned(s, c):
    """The plan alone: the time of the grasp stands for the beam, 0.2 s later for the hold; then the object goes with the TCP."""
    P, V, A, J = (c['motion'][k].to(DEV) for k in ('pref', 'vref', 'aref', 'jref'))
    g = (c['t_grasp'].to(DEV) * 100).round().long() - 1
    t = torch.arange(P.shape[1], device=DEV)[None, :, None]
    obj = torch.where(t <= g[:, None, None], s['obj'][:, None], P[..., :3])
    f = c['some'].to(DEV)
    return passage(P, V, c['ticks'].to(DEV).long(), torch.where(f, g, -1), torch.where(f, g + 20, -1), obj, (s['d'] / 2)[:, None].expand(P.shape[:2]), s, A, J)


def measured(s, c, p):
    S, j = p['series'], p['judged']
    P, V, O, ax = (S[k].to(DEV).float() for k in ('p', 'v', 'obj', 'ax'))
    cz = ax[..., 2].abs().clamp_max(1)
    rad = s['d'][:, None] / 2 * cz + s['h'][:, None] / 2 * (1 - cz.square()).clamp_min(0).sqrt()
    f = c['some']
    n = lambda k: torch.where(f, j[k].long(), -1).to(DEV)
    o = passage(P, V, c['ticks'].to(DEV).long(), n('beam'), n('hold'), O, rad, s)
    good = (f & j['held_after'].bool())
    o['grasp'] = good
    for q in (.2, .3, .5):
        o[f'carry_{q}'] = good & o['reached'] & (o['low_all'] >= q)
        for k in ('low_1', 'low_1_5', 'low_2', 'low_to_clear', 'low_to_exit'):
            o[f'{k}_{q}'] = good & (o[k] >= q)
    o['no_stop'] = good & (j['slowest'] >= .2) & (j['turn'] <= 90)
    # the object before the hold
    t = torch.arange(P.shape[1], device=DEV)[None]
    b, h = n('beam')[:, None], n('hold')[:, None]
    gone = (O - s['obj'][:, None]).norm(dim=-1)
    far = ((P[..., :3] - s['obj'][:, None]).norm(dim=-1) > .3) & (t < torch.where(b >= 0, b, P.shape[1])) & ((P[..., :3] - s['obj'][:, None]).norm(dim=-1).cummin(1).values > .3)
    o['still_mm'] = (1000 * torch.where(far, gone, 0.).amax(1)).cpu()
    o['pushed_mm'] = torch.where(b[:, 0] >= 0, 1000 * torch.where(t < b, gone, 0.).amax(1), torch.nan).cpu()
    never = torch.where(h >= 0, h, P.shape[1])
    o['fell_before_the_hold'] = ((O[..., 2] < s['top'][:, None]) & (t < never) & (t < c['ticks'].to(DEV)[:, None])).any(1).cpu() & f
    both = torch.where(f, torch.where(j['both'] >= 0, j['both'], j['hold']).long(), -1).to(DEV)[:, None]
    m = (t >= b) & (t <= both) & (b >= 0)                                    # beam .. both fingers touch: how far the object is taken along, how far it sinks behind the edge (added after the trials had been seen)
    o['taken_along_mm'], o['sunk_mm'] = (1000 * torch.where(m, x, 0.).amax(1).cpu() for x in (gone, s['obj'][:, None, 2] - O[..., 2]))
    o['contact'] = f & (j['contact'] > 2)
    o['why'] = torch.where(f, j['why'].long(), -1)
    o['bad_plan'] = ~f
    return o


# ------------------------------------------------------------------ knots of the leaving
def pieces(s, c):
    """The curves again from the actions. -> knots grasp, leaving, exit: P, V [N, 3, 5], T, S [N, 2], and the state the drawing of the knots starts from"""
    N, x, kind, f = 128, T.T.to_plan(c['action'].to(DEV)), c['kind'].to(DEV), {k: tuple(v) if isinstance(v, list) else v for k, v in c['form'].items()}
    still = s['v0'][:, :2].norm(dim=-1) < K.STILL
    o = dict(P=torch.zeros(N, 3, 5, device=DEV), V=torch.zeros(N, 3, 5, device=DEV), T=torch.ones(N, 2, device=DEV), S=torch.ones(N, 2, device=DEV), p=torch.zeros(N, 5, device=DEV), v=torch.zeros(N, 5, device=DEV), pg=torch.zeros(N, device=DEV), tg=torch.zeros(N, device=DEV))
    worst = 0.
    for k in range(3):
        for st in (False, True):
            i = ((kind == k) & (still == st)).nonzero()[:, 0]
            if len(i):
                q = C.tile(s, i)
                m, g, _, _, pg = T.curve(k, x[i], q, st, f)
                _, _, S = T.level(k, x[i], q, st, pg, f)
                for a, y in dict(P=m.P[:, g:], V=m.V[:, g:], T=m.T[:, g:], S=S[:, g:], p=m.P[:, int(st)], v=m.V[:, int(st)], pg=pg, tg=m.t[:, g]).items():
                    o[a][i] = y
                n = c['ticks'][i.cpu()].to(DEV)
                t = K.DT * torch.arange(1, int(n.max()) + 1, device=DEV)[None].expand(len(i), -1)
                w = c['some'][i.cpu()].to(DEV)[:, None] & (t <= n[:, None] * K.DT)
                worst = max(worst, float(((m.sample(t)[0][..., :2] - c['motion']['pref'].to(DEV)[i, :t.shape[1], :2]).norm(dim=-1) * w).max()))
    assert worst < 1e-4, worst
    return o | dict(x=x, kind=kind, f=f)


def least_times(P, V, L_):
    """Shortest time of the piece grasp -> leaving that every group of limits would need alone (accelerations 0 at both ends): level, vertical, yaw, pitch [N, 4]."""
    Ts = torch.linspace(.08, 5, 247, device=DEV)[None].expand(len(P), -1)
    e = lambda y: y[:, None].expand(-1, Ts.shape[1], -1)
    z = torch.zeros_like(P[:, 0])
    c = M.quintic(e(P[:, 0]), e(V[:, 0]), e(z), e(P[:, 1]), e(V[:, 1]), e(z), Ts)
    u = torch.linspace(0, 1, 24, device=DEV)
    d = M.poly(c, Ts[..., None] * u)[1:]
    r = torch.stack([(M.groups(x) / L_[:, i][:, None, None]).amax(-2) for i, x in enumerate(d)], -1).amax(-1)
    ok = r <= .98
    return torch.where(ok.any(1), Ts[0][ok.float().argmax(1)], 9.)


def leaving(P, V, S, L_, region):
    """Slowest level speed from the grasp until the TCP is 15 cm from the exit; within the limits; seconds. Pieces after the grasp are a curve of their own (acceleration 0 at the grasp), the approach does not matter."""
    m = M.build(P, V, torch.zeros_like(P[:, 0]), L_, S)
    n = 160
    t = m.t[:, -1:] * torch.linspace(0, 1, n, device=DEV)[None]
    p, v = m.sample(t)[:2]
    into = (p[..., :2] - region[:, None]).norm(dim=-1) <= .15
    stop = torch.where(into.any(1), into.float().argmax(1), n - 1)
    w = torch.arange(n, device=DEV)[None] <= stop[:, None]
    return torch.where(w, v[..., :2].norm(dim=-1), 99.).amin(1), m.ok & torch.isfinite(m.P).flatten(1).all(1), t[torch.arange(len(P), device=DEV), stop], m


def altered(k, s):
    """The same grasp, one property of the leaving changed. name -> (P, V, S)"""
    P, V, S = k['P'], k['V'], k['S']
    o, vg = P[:, 0, :2], V[:, 0, :2]
    head, sg = angle(vg), vg.norm(dim=-1)
    d = P[:, 1, :2] - o
    r, off = d.norm(dim=-1), wrap(angle(d) - head)
    ex = P[:, 2, :2]

    def put(r_=r, off_=off, yaw=False, speed=None, z=False, one=False, slower=None, smooth=False):
        p, v, q = P.clone(), V.clone(), torch.ones_like(S) if one else S
        p[:, 1, :2] = o + r_[:, None] * unit(head + off_)
        if yaw:
            p[:, 1, 3], p[:, 2, 3] = p[:, 0, 3], p[:, 0, 3]
        if z:
            p[:, 1, 2] = torch.minimum(p[:, 1, 2], s['top'] + .12)
        if slower is not None:
            v[:, 0, :2] = vg / sg[:, None] * sg.clamp_max(slower)[:, None]
        sp = v[:, 1, :2].norm(dim=-1) if speed is None else speed
        w = _n(_n(p[:, 1, :2] - o) + _n(ex - p[:, 1, :2])) if smooth else _n(v[:, 1, :2])      # smooth: half way between the way there and the way on
        v[:, 1, :2] = sp[:, None] * w
        return p, v, q
    return dict(as_planned=put(), yaw_stays=put(yaw=True), lift_only_12_cm=put(z=True), no_slowness=put(one=True), at_least_1_m_away=put(r_=r.clamp_min(1.)), straight_ahead=put(off_=0 * off, smooth=True), at_most_30_deg_aside=put(off_=off.clamp(-30 * D, 30 * D), smooth=True),
                fast_at_the_leaving_knot=put(speed=sg), grasp_at_most_0_75=put(slower=.75), ahead_1_m_fast=put(r_=r.clamp_min(1.), off_=off.clamp(-30 * D, 30 * D), speed=sg, one=True, smooth=True), ahead_1_m_fast_yaw_stays=put(r_=r.clamp_min(1.), off_=off.clamp(-30 * D, 30 * D), speed=sg, one=True, yaw=True, smooth=True))


_n = lambda y: y / y.norm(dim=-1, keepdim=True).clamp_min(1e-6)


def can(k, s, L_, n=512, seed=5):
    """What the curves can do: n random leavings for the SAME grasp, all numbers of the leaving within the range of the policy. -> slowest speed until the exit [128, n], 0 outside of the limits"""
    gen = torch.Generator(DEV).manual_seed(seed)
    g = lambda *a: 2 * torch.rand(*a, generator=gen, device=DEV) - 1
    top = []
    for a in range(0, n, 64):
        i = torch.arange(128, device=DEV).repeat_interleave(64)
        x = k['x'][i].clone()
        keep = x[:, T.N_ALPHA].clone()
        x[:, 2 * M.VIA:3 * M.VIA], x[:, T.E0:] = g(len(i), M.VIA), g(len(i), 37 - T.E0)
        x[:, T.N_ALPHA] = keep
        q = C.tile(s, i)
        P, V, S = torch.zeros(len(i), 3, 5, device=DEV), torch.zeros(len(i), 3, 5, device=DEV), torch.ones(len(i), 2, device=DEV)
        for kd in range(3):
            j = (k['kind'][i] == kd).nonzero()[:, 0]
            if len(j):
                p, v, w = T.knots(kd, x[j], k['p'][i][j], k['v'][i][j], C.tile(q, j), k['pg'][i][j], k['f'])
                P[j], V[j], S[j] = p[:, -3:], v[:, -3:], w[:, -2:]
        lo, ok, _, _ = leaving(P, V, S, L_[i], q['region'])
        top.append(torch.where(ok, lo, 0.).view(128, 64))
    return torch.cat(top, 1)


def cause(run, u):
    out = {}
    for v in ('V0', 'V1'):
        for e in EVERY:
            s, c, _ = load(run, u, v, e, False)
            f, k = c['some'].to(DEV), pieces(s, c)
            m, L_ = planned(s, c), M.limits(s['v_max'])
            P, V = k['P'], k['V']
            d = P[:, 1, :2] - P[:, 0, :2]
            sg, sl, se = (V[:, i, :2].norm(dim=-1) for i in range(3))
            r, off = d.norm(dim=-1), wrap(angle(d) - angle(V[:, 0, :2])).abs() / D
            lt = least_times(P, V, L_)
            alone = r / ((sg + sl) / 2)
            fi = f.cpu()
            low = m['low_to_exit'].to(DEV)
            g = lambda x: q3(x.to(DEV).float()[f])
            after = (m['slowest_tick'].to(DEV) + 1) * K.DT - k['tg']
            x = dict(speed_at_the_grasp=sg, distance_to_the_leaving_knot=r, angle_from_the_travel_to_the_leaving_knot_deg=off, speed_at_the_leaving_knot=sl, speed_at_the_exit=se, distance_leaving_to_exit=(P[:, 2, :2] - P[:, 1, :2]).norm(dim=-1), turn_of_the_yaw_to_the_leaving_knot_deg=(P[:, 1, 3] - P[:, 0, 3]).abs() / D, lift_m=P[:, 1, 2] - P[:, 0, 2],
                     seconds_of_the_piece=k['T'][:, 0], seconds_if_the_speed_only_went_over=alone, stretched=k['T'][:, 0] / alone, slowness_asked_for=k['S'][:, 0], distance_exit=(s['region'] - P[:, 0, :2]).norm(dim=-1))
            o = dict(within_the_limits=int(f.sum()), numbers={a: g(b) for a, b in x.items()} | {a: q3(m[a].float()[fi]) for a in ('low_1', 'low_1_5', 'low_2', 'low_to_clear', 'low_to_exit', 'way_to_clear', 'seconds_to_clear', 'way_to_exit', 'seconds_to_exit', 'turned_deg', 'slowest_at', 'brake', 'sideways', 'curvature', 'acceleration', 'jerk_peak', 'jerk_leaving')},
                     slowest_lies={'in the first piece behind the grasp': r3(((after > 0) & (after <= k['T'][:, 0]))[f].float().mean()), 'at the leaving knot (0.1 s around)': r3(((after - k['T'][:, 0]).abs() < .1)[f].float().mean()), 'later': r3((after > k['T'][:, 0] + .1)[f].float().mean())},
                     turned_back=ci(m['turned_back'][fi]), planned_until_the_exit_not_below={str(q): ci(m['reached'] & fi & (m['low_all'] >= q)) for q in (.2, .3, .5)},
                     time_of_the_first_piece_is_set_by={n: int(((lt.argmax(1) == i) & f).sum()) for i, n in enumerate(('level', 'vertical', 'yaw', 'pitch'))}, least_seconds_alone={n: g(lt[:, i]) for i, n in enumerate(('level', 'vertical', 'yaw'))})
            rank = lambda y: y[f].argsort().argsort().float()
            o['rank_correlation_with_the_slowest_speed_until_the_exit'] = {a: round(float(torch.corrcoef(torch.stack((rank(b.float()), rank(torch.nan_to_num(low))))) [0, 1]), 2) for a, b in x.items()}
            o['one_thing_changed'] = {}
            for a, (p_, v_, s_) in altered(k, s).items():
                lo, ok, sec, _ = leaving(p_, v_, s_, L_, s['region'])
                o['one_thing_changed'][a] = dict(slowest=g(lo), within_the_limits=int((ok & f).sum()), **{f'not_below_{q}': round(100 * float((ok & (lo >= q))[f].float().mean()), 1) for q in (.2, .5)}, seconds=g(sec))
            z = can(k, s, L_)[f]
            o['random_leavings_for_the_same_grasp'] = dict(tried_per_start=z.shape[1], best_slowest=g(torch.zeros(128, device=DEV).masked_scatter(f, z.amax(1))), starts_with_one_not_below={str(q): round(100 * float((z.amax(1) >= q).float().mean()), 1) for q in (.2, .5, .75, 1.)}, share_of_the_leavings_not_below={str(q): round(100 * float((z >= q).float().mean()), 1) for q in (.2, .5)})
            out[f'{v}_{e}'] = o
            torch.cuda.empty_cache()
    return out


# ------------------------------------------------------------------ the way over the board
def over(s, c):
    """Way, time and depth of the TCP inside of the outline of the board [N]; what the object asks for is its own depth."""
    p = dict(R=[c['motion'][k].to(DEV) for k in ('pref', 'vref')], ticks=c['ticks'].to(DEV), tg=c['t_grasp'].to(DEV))
    g = GE.costs(p, s)
    P, V = p['R']
    n = torch.arange(P.shape[1], device=DEV)[None]
    d, t, on = GE.board(P[..., :2], s)[0], (n + 1) * K.DT, n < p['ticks'][:, None]
    b, i = t <= p['tg'][:, None], torch.arange(128, device=DEV)
    k = ((p['tg'] * 100).round().long() - 1).clamp(0, P.shape[1] - 1)
    en = torch.atan2(s['edge_n'][:, 1], s['edge_n'][:, 0])
    head, yaw = angle(V[i, k, :2]), P[i, k, 3]
    o = dict(way_before=g['over_before'], way_behind=g['over_behind'], object_depth=g['object_depth'], extra=g['over_before'] - g['object_depth'], crossing=g['crossing'], deepest_before=torch.where(b & on, -d, 0.).amax(1).clamp_min(0), deepest_behind=torch.where(~b & on, -d, 0.).amax(1).clamp_min(0), seconds_before=((d < 0) & b & on).sum(1) * K.DT, seconds_behind=((d < 0) & ~b & on).sum(1) * K.DT,
             rear=g['rear'], deep=g['deep'], way_crossing_15_cm=g['over_before'] > .15 + g['object_depth'], way_over_30_cm=g['over_before'] > .30, travel_against_the_outward_normal_deg=wrap(head - en).abs() / D, yaw_against_the_outward_normal_deg=wrap(yaw - en).abs() / D, pitch_deg=P[i, k, 4] / D, alpha_deg=wrap(head - yaw) / D)
    o['deeper_than_the_object'] = torch.maximum(o['deepest_before'], o['deepest_behind']) - o['object_depth']
    for q in (.02, 0.):
        o[f'deep_if_{q}'] = GE.costs(p, s, spare=q)['deep']
    return {a: x.cpu() for a, x in o.items()}


def score(P, g):
    """Reward of g2 without the physics: as if every plan within the limits grasped; the slowest speed from 0.5 s before to 0.6 s behind the planned grasp stands for the measured one."""
    W, v, n = K.W, P['R'][1][..., :2].norm(dim=-1), torch.arange(P['R'][0].shape[1], device=DEV)[None]
    t, tg, on = (n + 1) * K.DT, P['tg'][:, None], (n < P['ticks'][:, None]).float()
    low = torch.where((t >= tg - .5) & (t <= tg + .6), v, 9.).amin(1)
    J = P['R'][3].square() * on[..., None]
    sat = lambda x, k: W[k] * x / (x + W[k + '_half'])
    return W['grasp'] + W['flow'] * (low / W['flow_full']).clamp(0, 1) - sat(g['rear'], 'rear') - sat(g['deep'], 'deep') - sat(g['back_approach'] + g['back_grasp'], 'back') - sat(J[..., :3].sum((1, 2)) * K.DT, 'jerk') - sat(J[..., 3:].sum((1, 2)) * K.DT, 'yaw') - W['time'] * P['ticks'] * K.DT, low


def ways(run, u, n=1024, part=1024):
    """Starts from behind: random actions of each number of via states, plans only. Is there a way around, and does the reward like it better than the best way across?"""
    out = {}
    for v in ('V0', 'V1'):
        form = F.VARIANTS[v]['form']
        for e in EVERY:
            s, c, _ = load(run, u, v, e, False)
            side = sides()
            b = (side == 2).nonzero()[:, 0].to(DEV)
            gen, o = torch.Generator(DEV).manual_seed(11), {}
            for kind in range(3):
                i = b.repeat_interleave(n)
                x = torch.randn(len(i), 37, generator=gen, device=DEV) * .5       # spread of the untrained policy
                R, A = torch.full((len(i),), -9., device=DEV), torch.zeros(len(i), dtype=torch.bool, device=DEV)
                for a in range(0, len(i), part):
                    j = i[a:a + part]
                    q = C.tile(s, j)
                    P = T.plans(q, torch.full((len(j),), kind, device=DEV), x[a:a + part], form)
                    g = GE.costs(P, q)
                    r, low = score(P, g)
                    good = P['fine'] & (low >= .2)
                    R[a:a + part], A[a:a + part] = torch.where(good, r, -9.), ~g['crossing']
                    del P, g
                R, A = R.view(-1, n), A.view(-1, n)
                ar, ac = torch.where(A, R, -9.).amax(1), torch.where(~A, R, -9.).amax(1)
                w = (ar > -9) & (ac > -9)
                o[f'{kind}_via'] = dict(starts=len(b), plans_per_start=n, starts_with_a_way_around=int((ar > -9).sum()), share_around_of_the_good_plans=r3((A & (R > -9)).float().sum() / (R > -9).float().sum()), best_reward_around=q3(ar[w]), best_reward_across=q3(ac[w]), around_is_better=int((ar > ac).sum()))
            P = dict(R=[c['motion'][k].to(DEV) for k in ('pref', 'vref', 'aref', 'jref')], ticks=c['ticks'].to(DEV), tg=c['t_grasp'].to(DEV))
            r, _ = score(P, GE.costs(P, s))
            o['the_policy'] = dict(reward=q3(r[b][c['some'].to(DEV)[b]]))
            out[f'{v}_{e}'] = o
            print('WAYS', v, e, json.dumps(o), flush=True)
    return out


def sides(s=None):
    """Of the starts as drawn (E0): the same group in all three places."""
    import main5 as M5
    return M5.side_of(L.scene('E0')).cpu()


if __name__ == '__main__':
    from .passage_report import film, plan, report
    dict(plan=plan, report=report, film=film)[sys.argv[1]](sys.argv[2], int(sys.argv[3]))
