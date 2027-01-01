"""The one evaluation on the 2,048 reserved starts (V4, V7, V8). Approved by the user on 2027-01-01, once. Design and rules: knowledge/tasks/ee_field_edge.md, 6.

  The starts exist only as a definition (ee_trajectory_far/results/stage16/new_starts.json: seed 90001, sizes 31); drawing them already opens them.
  Every start gets five places of the object: E0 as drawn, E1 0 mm, E2 5 mm, E3a 5 .. 10 mm, E3b 10 .. 20 mm. All versions, all places of a start run in the same simulation.
     A  as until now       mean of E0, E1, E2, E3. E3 (5 .. 20 mm, even) is E3a for a third of the starts and E3b for the others, drawn beforehand: no trial of its own
     B  at the edge        mean of E1, E2, E3a, E3b; E1 besides on its own
  2,048 starts x 5 places x 3 versions = 30,720 motions, 8 simulations of 256 starts.

  OPEN_RESERVED=yes python -m ee_field_rl.final starts          simulator only to draw them   -> cache/final_starts.pt, results/final_opened.json
  OPEN_RESERVED=yes python -m ee_field_rl.final plans                                         -> cache/final_plans_<i>.pt
  OPEN_RESERVED=yes python -m ee_field_rl.final phys I          I = 0 .. 7, one after the other, a process each -> cache/final_phys_<I>.pt
  OPEN_RESERVED=yes python -m ee_field_rl.final table, result, figures                        -> cache/final_rows.pt, results/final_result.json, figures/final_*.png
  All of it, goes on after a stop:  OPEN_RESERVED=yes bash ee_field_rl/final.sh"""
import contextlib
import json
import os
import sys
import time

import torch

from ee_geometry_rl import config as K

from . import HERE
from . import config as F
from . import near_edge as NE
from . import outline as O
from . import passage as A
from . import place as L
from . import trajectory as T
from .passage import DEV, q3

N, PART, SEED, SIZES = 2048, 256, 90001, 31
MODELS = dict(V4=('n1', 'V4', 25), V7=('n2', 'V7', 25), V8=('n3', 'V8', 25))
PLACES = ('E0', *NE.ZONES)
EDGE = tuple(NE.ZONES)
SHARES = (*NE.SHARES, 'held_to_the_exit', 'off_before_the_beam', 'pushed_then_held', 'sank_then_held', 'not_held_hardly_moved', 'around_and_grasped', 'held_and_detour_up_to_1')
NUMBERS = (*NE.NUMBERS, 'detour_whole_m')
SAME, NEARLY, MOST = .001, .05, 20                                          # m; starts that were used before: rule in `used_before`
GROUPS_LEAST = 100                                                           # starts of a group to be compared


def locked():
    if os.environ.get('OPEN_RESERVED') != 'yes':
        raise PermissionError('the reserved starts are opened only after the approval of the user')


def rooms(n, seed=SEED):
    """Gap of every place [n] in m, and which starts stand for E3 with E3a."""
    g = torch.Generator().manual_seed(seed)
    w, c = torch.rand(2, n, generator=g), torch.rand(n, generator=g) < 1 / 3
    return {e: a + (b - a) * (w[i - 2] if i > 1 else torch.zeros(n)) for i, (e, (a, b)) in enumerate(NE.ZONES.items())}, c


def placed(s, room):
    """Starts with the object `room` [n] from the edge it was drawn for; only its level place is changed. -> starts, valid"""
    if room is None:
        return s, O.rectangle(s).carries(s['obj'][:, :2], s['d'] / 2, 1e-5)
    x, _, ok = NE.put(O.rectangle(s), s['obj'][:, :2], s['d'], room.to(s['d']), s['edge_n'])
    return s | dict(obj=torch.cat((x, s['obj'][:, 2:]), 1)), ok


def rows(s, k):
    return {q: v[k] if torch.is_tensor(v) and v.dim() and len(v) == len(s['top']) else v for q, v in s.items()}


def planned(s, models=MODELS, seed=SEED, cache=F.CACHE):
    """{(version, place): dict like the stored cand files}; one motion each, the most likely one."""
    import train5 as T5
    from . import policy as PO
    from .train import observe
    room, _ = rooms(len(s['top']), seed)
    out = {}
    for v, (r, w, u) in models.items():
        a, form = PO.load(torch.load(cache / f'{r}_{w}_u{u}.pt', map_location=DEV, weights_only=False))
        for e in PLACES:
            q, ok = placed(s, room.get(e))
            q = T5.ready({h: y for h, y in q.items() if torch.is_tensor(y)})
            with torch.no_grad():
                k, _, x = a.most_likely(observe(F.VARIANTS[w], q))
                P = T.plans(q, k, x, form)
            out[v, e] = dict(motion={h: y.cpu() for h, y in zip(('pref', 'vref', 'aref', 'jref'), P['R'])}, ticks=P['ticks'].cpu(), t_grasp=P['tg'].cpu(), scene={h: y.cpu() for h, y in q.items() if torch.is_tensor(y) and y.dim() and len(y) == len(s['top'])}, action=x.cpu(), kind=k.cpu(), some=P['fine'].cpu(), form=form, alpha=P['alpha'].cpu(), valid=ok.cpu())
    return out


def joined(C):
    """Scene, motions and lengths of several sets one behind the other."""
    import train5 as T5
    C = list(C)
    s = T5.ready({k: torch.cat([c['scene'][k] for c in C]) for k in C[0]['scene'] if k != 'room'})
    n = max(c['motion']['pref'].shape[1] for c in C)
    R = [torch.cat([torch.nn.functional.pad(c['motion'][q], (0, 0, 0, n - c['motion'][q].shape[1])) for c in C]).to(DEV) for q in ('pref', 'vref', 'aref', 'jref')]
    return s, R, torch.cat([c['ticks'] for c in C]).to(DEV)


@contextlib.contextmanager
def instead(s, c, p):
    """The measuring code of n2 and n3 reads one version at one place with passage.load; here it gets these."""
    was = A.load
    A.load = lambda *a, **k: (s, c, p)
    try:
        yield
    finally:
        A.load = was


def judged(c, p):
    """Shares and numbers of one version at one place, by exactly the code of n2, n3 and near_edge. Starts without a valid place count for no version."""
    import train5 as T5
    from . import n3_report as R
    s = T5.ready(c['scene'])
    with instead(s, c, p):
        o, n, _ = R.one('V8', 'E1')                                          # the names only choose the files, which are given
        Z = NE.support('V8', 'E1')
        D = diagnosis(s, c, p)
    o |= {k: Z['kind'] == i for i, k in enumerate(('taken_in', 'pushed_then_held', 'sank_then_held', 'thrown_or_dropped', 'not_held_hardly_moved'))} | dict(off_before_the_beam=Z['off_before_the_beam'], ran=Z['ran']) | {k: D.pop(k) for k in STATES}
    return o, n | {k: torch.where(Z['ran'], Z[k].float(), torch.nan) for k in ('pushed_mm', 'sunk', 'outwards_deg', 'free_fall', 'speed', 'diameter', 'alpha', 'pitch')} | D


def sets(X, c):
    """X {(version, place): [n]} of one measure -> means per start: A as until now, B at the edge, each place. c: starts whose E3 is E3a."""
    f = lambda v, e: X[v, e].float()
    o = {}
    for v in {v for v, _ in X}:
        e3 = torch.where(c, f(v, 'E3a'), f(v, 'E3b'))
        o[v] = dict(A=(f(v, 'E0') + f(v, 'E1') + f(v, 'E2') + e3) / 4, B=sum(f(v, e) for e in EDGE) / 4, **{e: f(v, e) for e in PLACES})
    return o


def est(x):
    """Mean over the starts and half of its 95 % interval [%], not rounded. For means over several places and for paired differences. A difference of two events that never happen has the width 0 here: the shares of single places (wilson) show what that is worth."""
    x = x.double()
    return [100 * float(x.mean()), 196 * float(x.std()) / len(x) ** .5]


def wilson(x, z=1.96):
    """Share of a yes / no event among independent starts: [share, lower, upper end of the 95 % interval after Wilson] [%], not rounded. Right for 0 and for all of them too."""
    n, k = len(x), float(x.double().sum())
    assert n and bool(((x == 0) | (x == 1)).all()), 'not a yes / no event'
    q, d = k / n, 1 + z * z / n
    m, h = (q + z * z / (2 * n)) / d, z * (q * (1 - q) / n + z * z / (4 * n * n)) ** .5 / d
    return [100 * q, 100 * max(m - h, 0.) if k else 0., 100 * min(m + h, 1.) if k < n else 100.]


def decide(S):
    """S[measure][version][set] -> [n] per start. Rules of chapter 6, fixed before the starts were opened, judged with numbers that are not rounded. Single places: Wilson. V8 stays what it is whatever comes out; this says what was confirmed."""
    d = lambda k, a, b, q: est(S[k][a][q] - S[k][b][q])
    one = lambda k: wilson(S[k]['V8']['E1'])
    low, high = (lambda x: x[0] - x[1]), (lambda x: x[0] + x[1])
    a = dict(main_V4=d('main', 'V8', 'V4', 'A'), main_V7=d('main', 'V8', 'V7', 'A'), grasp_V4=d('grasp', 'V8', 'V4', 'A'), short_cut_V4=d('short_cut', 'V8', 'V4', 'A'), short_cut_V7=d('short_cut', 'V8', 'V7', 'A'), **{f'{k}_V7': d(k, 'V8', 'V7', 'A') for k in ('sunk_more_than_2_mm', 'moved_before_the_beam', 'fell')})
    b = dict(main_V4=d('main', 'V8', 'V4', 'B'), taken_in_V7=d('taken_in', 'V8', 'V7', 'B'), taken_in_V4=d('taken_in', 'V8', 'V4', 'B'), grasp_V8=est(S['grasp']['V8']['B']), taken_in_V8=est(S['taken_in']['V8']['B']))
    e = {f'{k}_V8_E1': one(k) for k in ('grasp', 'taken_in', 'off_before_the_beam', 'thrown_or_dropped')}
    return dict(A=a, A_rules={'main measure at least 10 above V4': low(a['main_V4']) >= 10, 'main measure not 3 below V7': low(a['main_V7']) >= -3, 'grasp not 3 below V4': low(a['grasp_V4']) >= -3, 'short cuts not 5 above V4': high(a['short_cut_V4']) <= 5, 'object not 2 worse than V7': all(high(a[f'{k}_V7']) <= 2 for k in ('sunk_more_than_2_mm', 'moved_before_the_beam', 'fell'))},
                B=b, B_single_place_wilson=e, B_rules={'main measure at least 10 above V4': low(b['main_V4']) >= 10, 'normally taken in not 3 below V7': low(b['taken_in_V7']) >= -3, 'grasp at the edge at least 90, and touching': min(low(b['grasp_V8']), e['grasp_V8_E1'][1]) >= 90, 'touching: pushed off the board before the beam at most 1': e['off_before_the_beam_V8_E1'][2] <= 1, 'touching: thrown or dropped at most 6': e['thrown_or_dropped_V8_E1'][2] <= 6})


def shown(x, n=2):
    """Rounded, only to be read."""
    return {k: shown(v, n) for k, v in x.items()} if isinstance(x, dict) else [shown(v, n) for v in x] if isinstance(x, (list, tuple)) else round(x, n) if isinstance(x, float) else x


# ------------------------------------------------------------------ groups, by the start as drawn (E0)
def groups(s):
    """{name: {group: [n]}} from the start conditions alone. Limits: round numbers, chosen with the 128 development starts."""
    from main5 import side_of
    from .leaving_study import geometry_class
    g = {k: v.cpu() for k, v in geometry_class(s).items()}
    side = side_of(s).cpu()
    cut = lambda x, e, f=1.: {f'{a} .. {b}': (x * f >= a) & (x * f < b) for a, b in zip(e, e[1:])}
    far = (s['p0'][:, :2] - s['obj'][:, :2]).norm(dim=-1).cpu()
    return dict(start={k: side == i for i, k in enumerate(('front', 'side', 'behind'))}, exit_against_the_outward_normal_deg=cut(g['exit_against_the_edge'], (0, 60, 120, 181)), exit_against_the_line_from_the_start_deg=cut(g['exit_against_the_line_from_the_start'], (0, 60, 120, 181)), diameter_mm=cut(s['d'].cpu(), (30, 35, 40, 45, 51), 1000),
                first_speed_m_s=cut(s['v0'][:, :2].norm(dim=-1).cpu(), (0, .25, .75, 1.25, 4)), distance_m=cut(far, (0, 2, 3, 4, 9)), top_m=cut(s['top'].cpu(), (0, .72, .78, .84, 2)))


DROP = dict(grasp=5, taken_in=10, main=15, **{'to_the_exit_0.5': 15})         # points below the other starts that are called much worse, if the whole interval is below 0


def by_group(S, G):
    """Every group against all other starts, and V8 against V4 and V7 inside of it. To be looked at, no rule."""
    out, bad = {}, []
    for n, q in G.items():
        for k, m in q.items():
            o = out.setdefault(n, {})[k] = dict(starts=int(m.sum()))
            if int(m.sum()) < GROUPS_LEAST or int((~m).sum()) < GROUPS_LEAST:
                continue
            for w in ('E1', 'B'):
                f = wilson if w == 'E1' else est
                o[w] = {v: {h: f(S[h][v][w][m]) for h in (*DROP, 'short_cut', 'sunk_more_than_2_mm', 'thrown_or_dropped')} for v in MODELS} | {f'V8 - {b}': {h: est((S[h]['V8'][w] - S[h][b][w])[m]) for h in (*DROP, 'short_cut')} for b in ('V4', 'V7')}
                for h, least in DROP.items():
                    a, b = est(S[h]['V8'][w][m]), est(S[h]['V8'][w][~m])
                    x = [a[0] - b[0], (a[1] ** 2 + b[1] ** 2) ** .5]
                    if x[0] <= -least and sum(x) < 0:
                        bad.append(dict(group=f'{n} {k}', places=w, measure=h, V8=a, against_the_other_starts=x))
                    for v in ('V4', 'V7'):
                        y = o[w][f'V8 - {v}'][h]
                        if h in ('grasp', 'taken_in') and y[0] <= -least and sum(y) < 0:
                            bad.append(dict(group=f'{n} {k}', places=w, measure=h, V8=a, **{f'against_{v}': y}))
    return out, bad


# ------------------------------------------------------------------ what carries the object between beam and hold
def diagnosis(s, c, p):
    """[n] each, nan where there is nothing. Middle beyond the edge and whole bottom off the board are two things; so are lying between the fingers (places only), being touched by both fingers (force of each > 0.05 N, the first time after the beam) and being held (both press and it moves with them). Which part touches first and the force of one finger alone were not recorded."""
    S, j, f = p['series'], p['judged'], c['some']
    X, P, pr = S['obj'].to(DEV).float(), S['p'].to(DEV).float(), S['pressed'].to(DEV).float()
    n, L_ = X.shape[:2]
    N, t = torch.arange(n, device=DEV), torch.arange(L_, device=DEV)[None]
    b, both, h = (torch.where(f, j[k].long(), -1).to(DEV) for k in ('beam', 'both', 'hold'))
    d = O.rectangle(s).sdf(X[..., :2])
    run = (t < c['ticks'].to(DEV)[:, None]) & (b >= 0)[:, None]
    first = lambda m: torch.where((m & run).any(1), (m & run).float().argmax(1), 10 ** 6)
    mid, bottom = first(d > 0), first(d >= s['d'][:, None] / 2)
    ok, held = (b >= 0) & (both >= 0), (b >= 0) & (h >= 0)
    at = lambda Y, i: Y[N, i.clamp(0, L_ - 1)]
    nan = lambda m, x: torch.where(m, x.float(), torch.nan).cpu()
    ms = 1000 * K.DT
    r = at(X, mid) - at(P, mid)[:, :3]
    yaw = at(P, mid)[:, 3]
    a, l = yaw.cos() * r[:, 0] + yaw.sin() * r[:, 1], -yaw.sin() * r[:, 0] + yaw.cos() * r[:, 1]
    return dict(beam_to_both_ms=nan(ok, (both - b) * ms), both_to_hold_ms=nan(ok & held, (h - both) * ms), level_way_until_both_mm=nan(ok, 1000 * (at(X, both) - at(X, b))[:, :2].norm(dim=-1)), middle_out_to_both_ms=nan(ok & (mid < both), (both - mid) * ms), bottom_off_to_both_ms=nan(ok & (bottom < both), (both - bottom) * ms),
                middle_out_before_both=(ok & (mid < both)).cpu(), bottom_off_before_both=(ok & (bottom < both)).cpu(), middle_out_before_hold=(held & (mid < h)).cpu(), bottom_off_before_hold=(held & (bottom < h)).cpu(), never_touched_by_both=((b >= 0) & (both < 0)).cpu(), between_when_the_middle_leaves=(ok & (mid < both) & (a.abs() < .0375) & (l.abs() < .036)).cpu(), both_press_when_the_middle_leaves=((mid < 10 ** 6) & (mid < torch.where(held, h, 10 ** 6)) & (at(pr, mid) > 0)).cpu())


TIMES = ('beam_to_both_ms', 'both_to_hold_ms', 'level_way_until_both_mm', 'middle_out_to_both_ms', 'bottom_off_to_both_ms', 'sunk', 'outwards_deg')
STATES = ('middle_out_before_both', 'bottom_off_before_both', 'middle_out_before_hold', 'bottom_off_before_hold', 'never_touched_by_both', 'between_when_the_middle_leaves', 'both_press_when_the_middle_leaves')
AGAINST = NE.BINS | dict(pitch=(-1, 10, 15, 20, 31))


def carried(o, n, run):
    """One version at one place: times, states, and how the events go with direction, speed, diameter, alpha, pitch. % of the motions that were run."""
    fin = lambda x, m: q3(x[m & torch.isfinite(x)], 2) if int((m & torch.isfinite(x)).sum()) > 2 else None
    ev = ('taken_in', 'pushed_then_held', 'sank_then_held', 'thrown_or_dropped', 'middle_out_before_both', 'bottom_off_before_both')
    return dict(motions=int(run.sum()), numbers={k: fin(n[k], run) for k in TIMES}, sunk_most_mm=float(n['sunk'][run].max()), states={k: int((o[k] & run).sum()) for k in STATES}, of_the_middle_out_before_both={k: int((o[k] & o['middle_out_before_both'] & run).sum()) for k in ('grasp', *ev[:4], 'between_when_the_middle_leaves')},
                against={k: {f'{a} .. {b}': dict(motions=int(m.sum()), **{h: wilson(o[h][m]) for h in ev}) for a, b in zip(e, e[1:]) if int((m := run & (n[k] >= a) & (n[k] < b)).sum()) >= 20} for k, e in AGAINST.items()})


# ------------------------------------------------------------------ the run
def store(x, f):
    torch.save(x, f.with_suffix('.tmp'))
    f.with_suffix('.tmp').rename(f)


def used_before(s, old):
    """Rule, fixed before the starts were drawn. The same start: board, object, gripper and exit all within 1 mm (half sides, places of object, gripper, exit). It is left out for every version and place, counted, not replaced; more than 20: the evaluation is not run. Within 5 cm: only counted. -> largest difference to the nearest old start [n]"""
    key = lambda x: torch.cat((x['half'], x['obj'], x['p0'][:, :3], x['region']), 1).float()
    a, best = key(s), torch.full((len(s['top']),), torch.inf)
    for x in old:
        best = torch.minimum(best, (a[:, None] - key(x)[None]).abs().amax(-1).amin(1))
    return best


def old_starts():
    for q in ('starts_T.pt', 'starts.pt', 'starts_train.pt', *(f'main_starts_{i}.pt' for i in range(4))):
        z = torch.load(K.OLD_CACHE / q, map_location='cpu', weights_only=False)
        yield from (z if isinstance(z, list) else [z])


def starts():
    locked()
    f, note = F.CACHE / 'final_starts.pt', F.RESULTS / 'final_opened.json'
    if f.exists():
        return print('STARTS done before')
    defined = json.load(open(HERE.parent / 'ee_trajectory_far/results/stage16/new_starts.json'))
    assert (defined['seed'], defined['sizes'], defined['starts']) == (SEED, SIZES, N)
    import candidates as C
    sys.path.insert(0, str(C.FAR))
    os.environ['EE_SIM_EVENTS'] = str(F.CACHE / 'sim_events.jsonl')
    import far_d5 as D5
    import far_eighteen as E
    import far_eval as FE
    c = D5.settings(N, 1, SIZES)
    env = E.env_of(c, FE.backend(c, tiles=1), 1, 'S1b', record=True)         # as starts_T.pt and the starts of the training were drawn
    env.gen.manual_seed(SEED), torch.manual_seed(0)
    env.reset(torch.ones(N, dtype=torch.bool, device=DEV))
    s = {k: env.scene[k].clone().cpu() for k in ('centre', 'tyaw', 'half', 'top', 'thick', 'obj', 'region', 'edge_n', 'd', 'h', 'm', 'v_max')} | {q: x.clone().cpu() for q, x in zip(('p0', 'v0', 'a0'), env.ref)}
    d = used_before(s, old_starts())
    store(dict(s, apart=d), f)
    json.dump(dict(opened=time.strftime('%F %T'), defined=defined, the_same_as_before=int((d < SAME).sum()), within_5_cm=int((d < NEARLY).sum()), smallest_largest_difference_m=float(d.min())), open(note, 'w'), indent=1)
    print('OPENED', open(note).read(), flush=True)
    FE.leave()


def plans():
    locked()
    import train5 as T5
    s = torch.load(F.CACHE / 'final_starts.pt', weights_only=False)
    apart = s.pop('apart')
    assert int((apart < SAME).sum()) <= MOST, 'too many starts were used before'
    files = [F.CACHE / f'final_plans_{i}.pt' for i in range(N // PART)]
    if all(f.exists() for f in files):
        return print('PLANS done before')
    C = planned(T5.ready(s))
    for i, f in enumerate(files):
        k = slice(PART * i, PART * (i + 1))
        store({q: {h: (rows(dict(x, top=s['top']), k) if h in ('motion', 'scene') else x[k].clone() if torch.is_tensor(x) else x) for h, x in c.items()} for q, c in C.items()}, f)
    print('PLANS within the limits', {' '.join(q): int(c['some'].sum()) for q, c in C.items()}, 'places that are not valid', {q[1]: int((~c['valid']).sum()) for q, c in C.items() if q[0] == 'V8'})


def phys(i):
    """One part; a part that is there is not run again, a part that stopped is run again as a whole with the same plans."""
    locked()
    f = F.CACHE / f'final_phys_{i}.pt'
    if f.exists():
        return print('PHYS', i, 'done before')
    from ee_grasp_field import sim as S
    from .train import World
    C = torch.load(F.CACHE / f'final_plans_{i}.pt', weights_only=False)
    s, R, ticks = joined(C.values())
    w = World(s)
    w.series = torch.arange(len(s['top']), device=DEV)
    j = w.run(s, R, ticks)
    assert all(bool(torch.isfinite(w.kept[k].float()).all()) for k in ('p', 'v', 'q', 'obj')), 'numbers of the simulator that are not finite'
    store({q: dict(judged={k: v[a].cpu() for k, v in j.items()}, grip=F.GRIP, series={k: v[a].clone() for k, v in w.kept.items() if torch.is_tensor(v)}) for h, q in enumerate(C) for a in [slice(PART * h, PART * (h + 1))]}, f)
    print('PHYS', i, len(s['top']), 'seconds', {k: round(v) for k, v in w.seconds.items()}, 'GPU GB', round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), flush=True)
    S.leave()


def valid(s, C):
    """Starts that count, and why not: the place itself cannot be made (bottom not on the board, or the asked gap to every edge not possible), or the start was used before. Plans that are not allowed are failures of the version and stay."""
    place = {e: ~C['V8', e]['valid'] for e in PLACES}
    old = s['apart'] < SAME
    return ~(torch.stack([*place.values(), old]).any(0)), dict(no_valid_place={e: int(x.sum()) for e, x in place.items()}, used_before=int(old.sum()))


def table():
    locked()
    from .n3_report import SETS
    import train5 as T5
    assert SETS == MODELS
    s = torch.load(F.CACHE / 'final_starts.pt', weights_only=False)
    X, Y, V = {}, {}, {}
    for i in range(N // PART):
        C, P = (torch.load(F.CACHE / f'final_{k}_{i}.pt', map_location='cpu', weights_only=False) for k in ('plans', 'phys'))
        for q in C:
            o, n = judged(C[q], P[q])
            X.setdefault(q, []).append(o), Y.setdefault(q, []).append(n), V.setdefault(q, []).append(C[q]['valid'])
        print('part', i, flush=True)
    X, Y = ({q: {k: torch.cat([y[k] for y in x]) for k in x[0]} for q, x in Z.items()} for Z in (X, Y))
    ok, why = valid(s, {q: dict(valid=torch.cat(v)) for q, v in V.items()})
    store(dict(X=X, Y=Y, valid=ok, why=why), F.CACHE / 'final_rows.pt')
    result()


def result():
    """From the stored rows; may be repeated."""
    locked()
    import train5 as T5
    from .near_edge import logit
    z = torch.load(F.CACHE / 'final_rows.pt', weights_only=False)
    s = torch.load(F.CACHE / 'final_starts.pt', weights_only=False)
    apart, ok = s.pop('apart'), z['valid']
    X, Y = ({q: {k: v[ok] for k, v in x.items()} for q, x in z[h].items()} for h in 'XY')
    c, room = rooms(N)[1][ok], rooms(N)[0]
    S = {k: sets({q: x[k] for q, x in X.items()}, c) for k in SHARES}
    kept = lambda v, e: X[v, e]['held_to_the_exit']
    G = {n: {k: m[ok] for k, m in q.items()} for n, q in groups(T5.ready(s)).items()}
    def pair(k, a, b, e):
        d = (Y[a, e][k] - Y[b, e][k])[kept(a, e) & kept(b, e)].double()
        d = d[torch.isfinite(d)]
        return [float(d.mean()), 1.96 * float(d.std()) / len(d) ** .5, float(d.median()), len(d)]
    grp, bad = by_group(S, G)
    out = dict(note=__doc__.split('\n')[0] + ' %: single places share, lower, upper end (Wilson 95 %); A, B and differences mean and half width over the starts. Not rounded', starts=int(ok.sum()), left_out=z['why'], plans_not_allowed={v: {e: int(X[v, e]['not_allowed'].sum()) for e in PLACES} for v in MODELS}, decision=decide(S),
               shares={k: {v: {q: (wilson if q in PLACES else est)(x) for q, x in S[k][v].items()} for v in MODELS} for k in SHARES}, differences={f'V8 - {b}': {k: {q: est(S[k]['V8'][q] - S[k][b][q]) for q in S[k]['V8']} for k in SHARES} for b in ('V4', 'V7')},
               numbers={v: {e: {k: q3(Y[v, e][k][kept(v, e) & torch.isfinite(Y[v, e][k])], 3) for k in NUMBERS} for e in PLACES} for v in MODELS}, number_differences={f'V8 - {b}': {e: {k: pair(k, 'V8', b, e) for k in NUMBERS} for e in PLACES} for b in ('V4', 'V7')},
               object={v: {e: carried(X[v, e], Y[v, e], X[v, e]['ran']) for e in PLACES} for v in MODELS}, sinking_goes_with={e: logit(Y['V8', e] | dict(start=torch.arange(len(c))), X['V8', e]['ran'] & torch.isfinite(Y['V8', e]['outwards_deg'])) for e in ('E1', 'E2')}, groups=grp, much_worse=bad,
               gaps={e: {f'{1000 * a:g} .. {1000 * b:g} mm': dict(starts=int(m.sum()), **{v: {k: wilson(X[v, e][k][m]) for k in ('grasp', 'taken_in', 'main', 'sunk_more_than_2_mm')} for v in MODELS}) for a, b in w if int((m := (room[e][ok] >= a) & (room[e][ok] < b)).sum()) >= GROUPS_LEAST} for e, w in dict(E3a=((.005, .0075), (.0075, .0101)), E3b=((.010, .015), (.015, .0201))).items()})
    json.dump(out, open(F.RESULTS / 'final_result.json', 'w'), indent=1)
    print(json.dumps(shown(out['decision']), indent=1))


# ------------------------------------------------------------------ figures
def figures():
    """Places, groups, and one failure of V8 at E1 of every kind: the start with the lowest number of each kind, nothing chosen by eye."""
    locked()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import train5 as T5
    from .n3_report import COL, MARK, board
    J, out = json.load(open(F.RESULTS / 'final_result.json')), F.RESULTS / 'figures'
    bare = lambda a: (a.grid(alpha=.25), a.spines[['top', 'right']].set_visible(False), a.set_axisbelow(True))
    e5 = ('E1', 'E2', 'E3a', 'E3b', 'E0')
    fig, ax = plt.subplots(1, 5, figsize=(21, 4.2), layout='constrained')
    for a, (k, t) in zip(ax, dict(main='main measure', grasp='strict grasp', taken_in='normally taken in', sunk_more_than_2_mm='sank over 2 mm before both fingers', short_cut='short cut across the board').items()):
        for i, v in enumerate(MODELS):
            q = [J['shares'][k][v][e] for e in e5]
            a.errorbar([h + .2 * (i - 1) for h in range(5)], [x[0] for x in q], [[x[0] - x[1] for x in q], [x[2] - x[0] for x in q]], fmt=MARK[v], color=COL[v], ms=6, lw=1.5, label=v)
        a.set_xticks(range(5), [f'{e}\n{w}' for e, w in zip(e5, ('0', '5', '5-10', '10-20', 'as drawn'))]), a.set_title(t, fontsize=11), a.set_xlabel('gap between object and edge [mm]'), a.set_ylim(*dict(main=(0, 100), grasp=(70, 101), taken_in=(70, 101)).get(k, (0, 50))), bare(a)
    ax[0].set_ylabel(f"of {J['starts']} starts [%]"), ax[0].legend(frameon=False)
    fig.savefig(out / 'final_places.png', dpi=95), plt.close(fig)
    rows_ = [(f"{n.replace('_', ' ')}: {k}  ({x['starts']})", x['E1']) for n, q in J['groups'].items() for k, x in q.items() if 'E1' in x]
    fig, ax = plt.subplots(1, 4, figsize=(20, 9), layout='constrained', sharey=True)
    for a, (k, t) in zip(ax, dict(main='main measure', grasp='strict grasp', taken_in='normally taken in', short_cut='short cut').items()):
        for i, v in enumerate(MODELS):
            q = [x[v][k] for _, x in rows_]
            a.errorbar([x[0] for x in q], [h + .22 * (i - 1) for h in range(len(q))], xerr=[[x[0] - x[1] for x in q], [x[2] - x[0] for x in q]], fmt=MARK[v], color=COL[v], ms=5, lw=1.3, label=v)
        a.set_title('E1: ' + t, fontsize=11), a.set_xlabel('[%]'), bare(a)
    ax[0].set_yticks(range(len(rows_)), [r[0] for r in rows_], fontsize=8), ax[0].invert_yaxis(), ax[0].legend(frameon=False)
    fig.savefig(out / 'final_groups.png', dpi=90), plt.close(fig)
    z = torch.load(F.CACHE / 'final_rows.pt', weights_only=False)
    o = z['X']['V8', 'E1']
    fast = o['held_to_the_exit'] & ~o['to_the_exit_0.5']
    kinds = {'thrown or dropped': o['thrown_or_dropped'], 'sank, then held': o['sank_then_held'], 'pushed, then held': o['pushed_then_held'], 'held, slower than 0.5 m/s': fast, 'held, detour over 1 m': o['to_the_exit_0.5'] & ~o['held_and_detour_up_to_1'], 'held, short cut': o['to_the_exit_0.5'] & o['short_cut']}
    fig, ax = plt.subplots(2, 6, figsize=(24, 8), layout='constrained')
    for (a, b), (k, m) in zip(ax.T, kinds.items()):
        i = (m & z['valid']).nonzero()[:, 0]
        if not len(i):
            a.set_title(f'{k}: none'); continue
        i = int(i[0])
        C, P = (torch.load(F.CACHE / f'final_{q}_{i // PART}.pt', map_location='cpu', weights_only=False)['V8', 'E1'] for q in ('plans', 'phys'))
        h, s = i % PART, T5.ready(C['scene'])
        t, j, n = P['series'], P['judged'], int(C['ticks'][h])
        board(a, s, h), a.plot(*t['p'][h, :n, :2].float().T, color=COL['V8'], lw=2), a.set_aspect('equal'), a.set_title(f'{k} ({int(m.sum())})\nstart {i}', fontsize=10), a.spines[['top', 'right']].set_visible(False)
        b0 = max(int(j['beam'][h]), 0)
        w = range(max(b0 - 10, 0), min(b0 + 30, n))
        b.plot([10 * (q - b0) for q in w], [1000 * float(t['obj'][h, q, 2] - t['obj'][h, 0, 2]) for q in w], color='#2a78d6', lw=2), b.axvline(0, color='#374151', lw=1, ls=':'), b.axhline(0, color='#9ca3af', lw=1)
        if int(j['both'][h]) >= 0:
            b.axvline(10 * (int(j['both'][h]) - b0), color='#1baf7a', lw=1.5, ls='--')
        b.set_xlabel('after the beam [ms] (dashed: both touch)', fontsize=9), bare(b)
    ax[1, 0].set_ylabel('height of the object against its place [mm]')
    fig.savefig(out / 'final_failures.png', dpi=80), plt.close(fig)


if __name__ == '__main__':
    dict(starts=starts, plans=plans, phys=phys, table=table, result=result, figures=figures)[sys.argv[1]](*[int(a) for a in sys.argv[2:]])
