"""The one evaluation on the 2,048 reserved starts (V4, V7, V8). PREPARED, NOT RUN: needs the approval of the user. Design and rules: knowledge/tasks/ee_field_edge.md, 6.

  The starts exist only as a definition (ee_trajectory_far/results/stage16/new_starts.json: seed 90001, sizes 31); drawing them already opens them.
  Every start gets five places of the object: E0 as drawn, E1 0 mm, E2 5 mm, E3a 5 .. 10 mm, E3b 10 .. 20 mm. All versions, all places of a start run in the same simulation.
     A  as until now       mean of E0, E1, E2, E3. E3 (5 .. 20 mm, even) is E3a for a third of the starts and E3b for the others, drawn beforehand: no trial of its own
     B  at the edge        mean of E1, E2, E3a, E3b; E1 besides on its own
  2,048 starts x 5 places x 3 versions = 30,720 motions, 8 simulations of 256 starts.

  OPEN_RESERVED=yes python -m ee_field_rl.final starts          simulator only to draw them   -> cache/final_starts.pt, results/final_opened.json
  OPEN_RESERVED=yes python -m ee_field_rl.final plans                                         -> cache/final_plans_<i>.pt
  OPEN_RESERVED=yes python -m ee_field_rl.final phys I          I = 0 .. 7, one after the other, a process each -> cache/final_phys_<I>.pt
  OPEN_RESERVED=yes python -m ee_field_rl.final table                                         -> results/final_result.json"""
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
SHARES = (*NE.SHARES, 'held_to_the_exit', 'off_before_the_beam', 'off_before_both')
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
    o |= dict(taken_in=Z['kind'] == 0, thrown_or_dropped=Z['kind'] == 3, off_before_the_beam=Z['off_before_the_beam'], off_before_both=Z['off_before_both'])
    return o, n | {k: torch.where(Z['ran'], Z[k].float(), torch.nan) for k in ('pushed_mm', 'sunk', 'outwards_deg', 'free_fall')}


def sets(X, c):
    """X {(version, place): [n]} of one measure -> means per start: A as until now, B at the edge, each place. c: starts whose E3 is E3a."""
    f = lambda v, e: X[v, e].float()
    o = {}
    for v in {v for v, _ in X}:
        e3 = torch.where(c, f(v, 'E3a'), f(v, 'E3b'))
        o[v] = dict(A=(f(v, 'E0') + f(v, 'E1') + f(v, 'E2') + e3) / 4, B=sum(f(v, e) for e in EDGE) / 4, **{e: f(v, e) for e in PLACES})
    return o


def est(x):
    return [round(100 * float(x.mean()), 2), round(196 * float(x.std()) / len(x) ** .5, 2)]


def decide(S):
    """S[measure][version][set] -> [n] per start. Rules of chapter 6, fixed before the starts were opened. V8 stays what it is whatever comes out; this says what was confirmed."""
    d = lambda k, a, b, q: est(S[k][a][q] - S[k][b][q])
    low, high = (lambda x: x[0] - x[1]), (lambda x: x[0] + x[1])
    a = dict(main_V4=d('main', 'V8', 'V4', 'A'), main_V7=d('main', 'V8', 'V7', 'A'), grasp_V4=d('grasp', 'V8', 'V4', 'A'), short_cut_V4=d('short_cut', 'V8', 'V4', 'A'), short_cut_V7=d('short_cut', 'V8', 'V7', 'A'), **{f'{k}_V7': d(k, 'V8', 'V7', 'A') for k in ('sunk_more_than_2_mm', 'moved_before_the_beam', 'fell')})
    b = dict(main_V4=d('main', 'V8', 'V4', 'B'), taken_in_V7=d('taken_in', 'V8', 'V7', 'B'), taken_in_V4=d('taken_in', 'V8', 'V4', 'B'), grasp_V8=est(S['grasp']['V8']['B']), grasp_V8_E1=est(S['grasp']['V8']['E1']), off_before_the_beam_V8_E1=est(S['off_before_the_beam']['V8']['E1']), thrown_V8_E1=est(S['thrown_or_dropped']['V8']['E1']))
    return dict(A=a, A_rules={'main measure at least 10 above V4': low(a['main_V4']) >= 10, 'main measure not 3 below V7': low(a['main_V7']) >= -3, 'grasp not 3 below V4': low(a['grasp_V4']) >= -3, 'short cuts not 5 above V4': high(a['short_cut_V4']) <= 5, 'object not 2 worse than V7': all(high(a[f'{k}_V7']) <= 2 for k in ('sunk_more_than_2_mm', 'moved_before_the_beam', 'fell'))},
                B=b, B_rules={'main measure at least 10 above V4': low(b['main_V4']) >= 10, 'normally taken in not 3 below V7': low(b['taken_in_V7']) >= -3, 'grasp at the edge at least 90, and touching': min(low(b['grasp_V8']), low(b['grasp_V8_E1'])) >= 90, 'touching: pushed off the board before the beam at most 1': high(b['off_before_the_beam_V8_E1']) <= 1, 'touching: thrown or dropped at most 6': high(b['thrown_V8_E1']) <= 6})


# ------------------------------------------------------------------ the run
def starts():
    locked()
    f, note = F.CACHE / 'final_starts.pt', F.RESULTS / 'final_opened.json'
    assert not f.exists() and not note.exists()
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
    torch.save(s, f)
    near = {}
    for q in ('starts_T.pt', 'starts_train.pt', *(f'main_starts_{i}.pt' for i in range(4))):
        z = torch.load(K.OLD_CACHE / q, map_location='cpu', weights_only=False)
        near[q] = round(min(float((torch.cdist(x['half'], s['half']) + torch.cdist(x['obj'], s['obj']) + torch.cdist(x['p0'][:, :3], s['p0'][:, :3])).min()) for x in (z if isinstance(z, list) else [z])), 4)
    json.dump(dict(opened=time.strftime('%F %T'), defined=defined, smallest_difference_to_starts_used_before=near), open(note, 'w'), indent=1)
    print('OPENED', near, flush=True)
    FE.leave()


def plans():
    locked()
    import train5 as T5
    s = torch.load(F.CACHE / 'final_starts.pt', weights_only=False)
    C = planned(T5.ready(s))
    for i in range(N // PART):
        f, k = F.CACHE / f'final_plans_{i}.pt', slice(PART * i, PART * (i + 1))
        assert not f.exists()
        torch.save({q: {h: (rows(dict(x, top=s['top']), k) if h in ('motion', 'scene') else x[k] if torch.is_tensor(x) else x) for h, x in c.items()} for q, c in C.items()}, f)
    print('PLANS within the limits', {q: int(c['some'].sum()) for q, c in C.items()}, 'places that are not valid', {q: int((~c['valid']).sum()) for q, c in C.items() if q[0] == 'V8'})


def phys(i):
    locked()
    from ee_grasp_field import sim as S
    from .train import World
    f = F.CACHE / f'final_phys_{i}.pt'
    assert not f.exists()
    C = torch.load(F.CACHE / f'final_plans_{i}.pt', weights_only=False)
    s, R, ticks = joined(C.values())
    w = World(s)
    w.series = torch.arange(len(s['top']), device=DEV)
    j = w.run(s, R, ticks)
    torch.save({q: dict(judged={k: v[a].cpu() for k, v in j.items()}, grip=F.GRIP, series={k: v[a].clone() for k, v in w.kept.items() if torch.is_tensor(v)}) for h, q in enumerate(C) for a in [slice(PART * h, PART * (h + 1))]}, f)
    print('PHYS', i, len(s['top']), flush=True)
    S.leave()


def table():
    locked()
    from .n3_report import SETS
    assert SETS == MODELS
    X, Y, ok = {}, {}, []
    for i in range(N // PART):
        C, P = (torch.load(F.CACHE / f'final_{k}_{i}.pt', map_location='cpu', weights_only=False) for k in ('plans', 'phys'))
        for q in C:
            o, n = judged(C[q], P[q])
            X.setdefault(q, []).append({k: o[k] for k in SHARES}), Y.setdefault(q, []).append(n)
        ok.append(torch.stack([c['valid'] for c in C.values()]).all(0))
    ok, (_, c) = torch.cat(ok), rooms(N)
    X, Y = ({q: {k: torch.cat([y[k] for y in x])[ok] for k in x[0]} for q, x in Z.items()} for Z in (X, Y))
    S = {k: sets({q: x[k] for q, x in X.items()}, c[ok]) for k in SHARES}
    out = dict(note=__doc__.split('\n')[0], starts=int(ok.sum()), not_valid=int((~ok).sum()), decision=decide(S), shares={k: {v: {q: est(x) for q, x in S[k][v].items()} for v in MODELS} for k in SHARES}, differences={f'V8 - {b}': {k: {q: est(S[k]['V8'][q] - S[k][b][q]) for q in S[k]['V8']} for k in SHARES} for b in ('V4', 'V7')},
               numbers={v: {e: {k: q3(x[torch.isfinite(x) & (X[v, e]['held_to_the_exit'] if k not in ('pushed_mm', 'sunk', 'outwards_deg', 'free_fall') else torch.ones_like(x, dtype=torch.bool))], 3) for k, x in Y[v, e].items()} for e in PLACES} for v in MODELS})
    json.dump(out, open(F.RESULTS / 'final_result.json', 'w'), indent=1)
    torch.save(dict(X=X, Y=Y, E3_is_E3a=c, valid=ok), F.CACHE / 'final_rows.pt')      # for the groups of chapter 6
    print(json.dumps(out['decision'], indent=1))


if __name__ == '__main__':
    dict(starts=starts, plans=plans, phys=phys, table=table)[sys.argv[1]](*[int(a) for a in sys.argv[2:]])
