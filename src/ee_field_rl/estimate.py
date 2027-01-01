"""What becomes of the finished policy when it is told something wrong? The true world and the world as estimated are two scenes. No training, no physics; final.py, train.py, trajectory.py and the weights stay as they are.

  s_true   board, object, state of the gripper as they are: only for the judgement (`judge`)
  s_est    what sensors and localisation say: for the observation AND for the curve (T.plans), in the frame of the localisation. Made by `estimated` from a list of allowed values, so nothing else can get through
  command  exit and v_max: given by the user in the map, no estimate. A wrong localisation does not change the command, it changes where the robot really goes
  hidden   mass, thickness, edge_n: in no planner input at all

  A  observation true, curve true    B  observation estimated, curve true    C  observation true, curve estimated    D  both estimated (the real robot)

Frames. The localisation is off by E (turn by `turn` about the gripper, then `shift`), the same during the whole motion. Everything the robot sees from itself is carried into the map with E; the plan made there is really driven as E^-1 (plan), so it starts where the gripper is. An error between gripper and object (calibration, drift between looking and grasping) is the error `obj`.

  python -m ee_field_rl.estimate check       -> results/told_check.json: is `judge` worth anything? against stored physics, no error
  python -m ee_field_rl.estimate sense       -> results/told.json: single errors, A .. D
  python -m ee_field_rl.estimate together    -> results/told_together.json: errors at the same time
  python -m ee_field_rl.estimate figure      -> results/figures/told.png"""
import json
import math
import sys

import torch

from ee_geometry_rl import config as K

from . import config as F
from . import detour as DT
from . import final as FI
from . import outline as O
from . import passage as A
from . import place as PL
from . import policy as PO
from . import shortcut as SC
from . import trajectory as T
from .field import Field
from .passage import DEV

SEEN, OWN, COMMAND, HIDDEN = ('centre', 'tyaw', 'half', 'top', 'obj', 'd', 'h'), ('p0', 'v0', 'a0'), ('region', 'v_max'), ('m', 'thick', 'edge_n')
GRIPPER = ('low', 'ir_x', 'room', 'X')                                       # of train5.ready: gripper alone (low, ir_x, X) and from d (room)
CASES = dict(A=(0, 0), B=(1, 0), C=(0, 1), D=(1, 1))                         # observation, curve: 1 = estimated
LIMIT_LOSS, LIMIT_TOGETHER = 2., 5.                                          # points of the expected grasps: rules of ee_field_estimate.md
D = math.pi / 180


def frame(s, e):
    """E: turn [N], shift [N, 2], about the place of the gripper."""
    z = torch.zeros_like(s['top'])
    return e.get('turn', z), e.get('shift', torch.zeros_like(s['region'])), s['p0'][:, :2]


def there(q, E):
    a, t, c = E
    c, t = (x.view(len(x), *([1] * (q.dim() - 2)), 2) for x in (c, t))
    return PL.turn(a.view(-1, *([1] * (q.dim() - 2))), q - c) + c + t


def back(q, E):
    a, t, c = E
    c, t = (x.view(len(x), *([1] * (q.dim() - 2)), 2) for x in (c, t))
    return PL.turn(-a.view(-1, *([1] * (q.dim() - 2))), q - c - t) + c


def estimated(s, e):
    """s_true, errors [N, ..] in the true frame: obj (2), top, h, d, centre (2), grow (2: half sides), board_yaw, v0 (4), turn, shift (2) -> s_est, ready for observation and curve. Derived values are made again from the estimates; what is hidden is not in it."""
    import train5 as T5
    E, z = frame(s, e), torch.zeros_like(s['top'])
    a = E[0]
    roll = lambda q: torch.cat((PL.turn(a, q[:, :2]), q[:, 2:]), 1)
    top, h = s['top'] + e.get('top', z), s['h'] + e.get('h', z)
    half = s['half'] + e.get('grow', 0.)
    q = dict(top=top, h=h, d=s['d'] + e.get('d', z), half=half, centre=there(s['centre'] + e.get('centre', 0.), E), tyaw=s['tyaw'] + a + e.get('board_yaw', z), obj=torch.cat((there(s['obj'][:, :2] + e.get('obj', 0.), E), (top + h / 2)[:, None]), 1),
             p0=torch.cat((there(s['p0'][:, :2], E), s['p0'][:, 2:3], s['p0'][:, 3:] + a[:, None]), 1), v0=roll(s['v0']) + e.get('v0', 0.), a0=roll(s['a0']), region=s['region'].clone(), v_max=s['v_max'].clone())
    assert set(q) == {*SEEN, *OWN, *COMMAND}
    return T5.ready(q)


def driven(P, E, s=None):
    """The plan as it is really driven. s: besides, a wrong first speed is led into the plan within 0.5 s (quintic), the place has no jump."""
    import motion as M
    a = E[0]
    p, v, acc, j = P['R']
    roll = lambda q: torch.cat((PL.turn(-a[:, None], q[..., :2]), q[..., 2:]), -1)
    R = [torch.cat((back(p[..., :2], E), p[..., 2:3], p[..., 3:4] - a[:, None, None], p[..., 4:]), -1), *map(roll, (v, acc, j))]
    o = dict(P, R=R, exit=back(P['exit'], E))
    if s is not None:
        pad = lambda q: torch.nn.functional.pad(q, (0, 1))
        first = lambda q: pad(torch.cat((PL.turn(-a, q[:, :2]), q[:, 2:]), 1))
        z = torch.zeros_like(pad(s['p0']))
        dv, da = pad(s['v0']) - first(P['v0']), pad(s['a0']) - first(P['a0'])
        c, t = M.quintic(z, dv, da, z, z, z, torch.full_like(s['top'], .5)), K.DT * torch.arange(1, p.shape[1] + 1, device=p.device)[None].expand(len(p), -1)
        o['R'] = [x + y * (t <= .5)[..., None] for x, y in zip(R, M.poly(c, t.clamp_max(.5)))]
        lim = M.limits(s['v_max'])
        on = (t <= .5) & (t <= P['ticks'][:, None] * K.DT)
        o['joined'] = torch.stack([(M.groups(x) * on[..., None] / lim[:, i, None]).amax((1, 2)) for i, x in enumerate(o['R'][1:])], 1)      # largest share of the limits for speed, acceleration, jerk
    return o


def load(cache=F.CACHE, name='n3_V8_u25'):
    return PO.load(torch.load(cache / f'{name}.pt', map_location=DEV, weights_only=False))


def planned(actor, form, told, drawn):
    """Observation from `told`, curve from `drawn`; the two functions of the evaluation, unchanged."""
    from .train import observe
    with torch.no_grad():
        k, _, x = actor.most_likely(observe(F.VARIANTS['V8'], told))
        P = T.plans(drawn, k, x, form)
    return P | dict(kind=k, x=x, v0=drawn['v0'], a0=drawn['a0'])


def case(actor, form, s, est, e, which):
    o, c = CASES[which]
    P = planned(actor, form, est if o else s, est if c else s)
    return driven(P, frame(s, e if c else {}), s)


# ------------------------------------------------------------------ against the true world
FINGER = (-.0375, .0375, .0359, .0607)                                       # fingers at the height of the pads in the frame of the gripper: x from, to; |y| from, to (open), from the points of the mesh


def judge(P, s, field, part=512):
    """The driven motion in the true world, object at rest, gripper open until the beam trips. -> dict [N]. Geometry, and the function of the search (field.py) for the grasp: an expectation, no physics.
      board     [mm] how deep any point of the gripper gets into the board (beam tripped or not, first 0.3 s after the beam included)
      touched   a finger meets the object before the beam trips
      beam      the beam meets the object
      said      probability of the search for the pass as it is; 0 if the plan is not allowed, the board is hit by more than 1 mm, or the beam never trips"""
    import gripper as G
    import pose as PO_
    N, L = P['R'][0].shape[:2]
    out = []
    for i in torch.arange(N, device=DEV).split(part):
        p, v = P['R'][0][i], P['R'][1][i]
        q = {k: x[i] if torch.is_tensor(x) and x.dim() and len(x) == N else x for k, x in s.items()}
        n, t = len(i), torch.arange(L, device=DEV)[None]
        on = (t < P['ticks'][i, None]) & P['fine'][i, None]
        r = q['obj'][:, None, :2] - p[..., :2]
        near = on & (r.norm(dim=-1) < .16)
        c, z = torch.cos(p[..., 3]), torch.sin(p[..., 3])
        a, l = (c * r[..., 0] + z * r[..., 1]) / torch.cos(p[..., 4]).clamp_min(.5), -z * r[..., 0] + c * r[..., 1]
        w, m = near.nonzero(as_tuple=True)
        beam = torch.zeros(n, L, dtype=torch.bool, device=DEV)
        A_, B_ = PO_.ir_segment(p[w, m], torch.full((len(w), 2), G.TRAVEL, device=DEV))
        mid = torch.cat((q['obj'][:, :2], (q['top'] + q['h'] / 2)[:, None]), 1)[w]
        beam[w, m] = G.segment_cylinder(A_, B_, mid, torch.tensor([0., 0., 1.], device=DEV).expand_as(mid), q['d'][w] / 2, q['h'][w])
        b = torch.where(beam.any(1), beam.float().argmax(1), L)
        x0, x1, y0, y1 = FINGER
        gap = torch.stack(((x0 - a).clamp_min(0) + (a - x1).clamp_min(0), (y0 - l.abs()).clamp_min(0) + (l.abs() - y1).clamp_min(0)), -1).norm(dim=-1) - q['d'][:, None] / 2
        level = p[..., 2] - .03 < (q['top'] + q['h'])[:, None]                # fingers are 6 cm high
        hit = near & level & (t < b[:, None])
        over = torch.where(hit, -gap, -1.).amax(1)
        o = O.rectangle(q)
        pts = on & (t <= torch.where(b < L, b + 30, L)[:, None]) & (o.sdf(p[..., :2]) < .15) & (p[..., 2] - q['low'](p[..., 4]) + .011 < (q['top'] + .0005)[:, None])
        deep = torch.zeros(n, L, device=DEV)
        w, m = pts.nonzero(as_tuple=True)
        for h in torch.arange(len(w), device=DEV).split(20000):
            W = PO_.gripper_points(q['X'], p[w[h], m[h]], torch.full((len(h), 2), G.TRAVEL, device=DEV))
            l_ = A_local(W[..., :2], q, w[h])
            inside = (l_.abs() < q['half'][w[h], None]).all(-1) & (W[..., 2] > (q['top'] - q['thick'])[w[h], None])
            deep[w[h], m[h]] = torch.where(inside, q['top'][w[h], None] - W[..., 2], 0.).amax(1).clamp_min(0)
        pl = {k: ([y[i] for y in x] if k == 'R' else x[i]) for k, x in P.items() if k in ('R', 'tg', 'ticks', 'fine')}
        n_, ok, _ = field.local(pl['R'][0], pl['R'][1], pl['tg'], q)
        inside = {k: y.clamp(*field.sp.v[k]['range']) for k, y in n_.items()}
        said = field.m(field.inputs(inside))
        good = P['fine'][i] & (deep.amax(1) < .001) & (b < L)
        g = (P['tg'][i] / K.DT).round().long().clamp(1, L) - 1
        out.append(dict(fine=P['fine'][i], beam=b < L, touched=over > .0005, touched_mm=1000 * over.clamp_min(0), board=1000 * deep.amax(1), said=torch.where(good, said, 0.), trusted=ok & P['fine'][i], side=1000 * n_['side'], clear=1000 * n_['clear'],
                        at=p[torch.arange(n, device=DEV), g], alpha=n_['al']))
    o = {k: torch.cat([x[k] for x in out]) for k in out[0]}
    t = torch.arange(1, L + 1, device=DEV)[None] * K.DT
    on, off = t <= P['ticks'][:, None] * K.DT, (P['R'][0][..., :2] - s['region'][:, None]).norm(dim=-1)
    m = DT.measure(P, s, y=DT.yardstick(s))
    w = SC.measure(dict(P), O.rectangle(s), s)['saved'] > SC.CUT
    behind = on & (t > P['tg'][:, None])
    end = torch.where(m['reached'], ((off <= .15) & behind).float().argmax(1), P['ticks'] - 1)[:, None]      # the way ends 15 cm before the exit, as in detour.measure
    k = torch.arange(L, device=DEV)[None]
    low = torch.where((t >= P['tg'][:, None] - .5) & (k <= end), P['R'][1][..., :2].norm(dim=-1), 99.).amin(1)
    return o | dict(excess=m['excess'], short_cut=w & P['fine'], slowest=low, exit_missed_mm=1000 * torch.where(behind, off, 99.).amin(1), good_way=P['fine'] & m['reached'] & (low >= .5) & (m['excess'] <= 1) & ~w)


def A_local(W, q, i):
    c, n = torch.cos(q['tyaw'][i])[:, None], torch.sin(q['tyaw'][i])[:, None]
    d = W - q['centre'][i][:, None]
    return torch.stack((c * d[..., 0] + n * d[..., 1], -n * d[..., 0] + c * d[..., 1]), -1)


def scene(e='E1', name='final_starts.pt'):
    """The 2,048 starts (opened on 2027-01-01, not unused any more) with the object at place e."""
    import train5 as T5
    s = torch.load(F.CACHE / name, map_location=DEV, weights_only=False)
    s.pop('apart', None)
    room, _ = FI.rooms(len(s['top']))
    q, ok = FI.placed(s, room.get(e))
    assert bool(ok.all())
    return T5.ready(q)


# ------------------------------------------------------------------ is the judgement worth anything?
def auc(p, y):
    r = torch.empty(len(p), dtype=torch.double)
    u, i, n = p.unique(return_inverse=True, return_counts=True)
    r = ((n.cumsum(0) - n).double() + (n + 1) / 2)[i]
    a, b = int(y.sum()), int((~y).sum())
    return float((r[y].sum() - a * (a + 1) / 2) / max(a * b, 1))


def check():
    """No error. Stored physics: 20,480 drawn motions of the last 5 rounds of the training of V8 (numbers with noise: other places beside the object, heights, speeds) and the final evaluation at E1, E0."""
    import train5 as T5
    from .train import drawn
    field, (actor, form), out, X = Field(), load(), dict(note=check.__doc__), []
    for u in range(20, 25):
        z = torch.load(F.CACHE / f'n3_rounds/{u}.pt', map_location='cpu', weights_only=False)['rounds']['V8']
        s = drawn(F.VARIANTS['V8'], T5.ready(torch.load(K.OLD_CACHE / z['starts'][0], weights_only=False)[z['starts'][1]]), u)
        import candidates as C
        q = C.tile(s, torch.arange(len(s['top']), device=DEV).repeat_interleave(K.GROUP))
        with torch.no_grad():
            P = T.plans(q, z['kind'].to(DEV), z['action'].to(DEV), form)
        o = judge(P, q, field)
        assert bool((P['fine'].cpu() == z['fine']).all())
        X.append({k: v.cpu() for k, v in o.items()} | dict(grasp=z['judged']['held_after'].bool(), contact=z['judged']['contact'], pushed=torch.nan_to_num(z['judged']['pushed_mm'])))
    X = {k: torch.cat([x[k] for x in X]) for k in X[0]}

    def compare(X):
        f = X['fine']
        y, p = X['grasp'][f], X['said'][f]
        e = (0, .2, .5, .7, .8, .9, .95, .98, 1.001)
        bad = (X['board'] > 1)[f]
        return dict(motions=int(f.sum()), grasped=100 * float(y.float().mean()), expected=100 * float(p.mean()), auc=auc(p, y), trusted=100 * float(X['trusted'][f].float().mean()), said_and_found={f'{a:g} .. {b:g}': [int(m.sum()), 100 * float(p[m].mean()), 100 * float(y[m].float().mean())] for a, b in zip(e, e[1:]) if int((m := (p >= a) & (p < b)).sum()) >= 20},
                    beam_trips=100 * float(X['beam'][f].float().mean()), board_hit=dict(motions=int(bad.sum()), grasped=100 * float(y[bad].float().mean()) if bool(bad.any()) else None), touched_before_the_beam=dict(motions=int((X['touched'][f]).sum()), really_moved_over_half_a_mm=100 * float((X['pushed'][f] > .5)[X['touched'][f]].float().mean()) if bool(X['touched'][f].any()) else None, others_moved=100 * float((X['pushed'][f] > .5)[~X['touched'][f]].float().mean())))
    out['training'] = compare(X)
    rows = torch.load(F.CACHE / 'final_rows.pt', weights_only=False)
    for e in ('E1', 'E2', 'E3b', 'E0'):
        s = scene(e)
        o, r = judge(planned(actor, form, s, s), s, field), rows['X']['V8', e]
        o = {k: v.cpu() for k, v in o.items()}
        out[f'final_{e}'] = compare(o | dict(grasp=r['grasp'], pushed=torch.nan_to_num(rows['Y']['V8', e]['pushed_mm']))) | dict(good_way=100 * float(o['good_way'].float().mean()), main_in_the_physics=100 * float(r['main'].float().mean()), the_same=100 * float((o['good_way'] == r['main']).float().mean()), short_cut_the_same=100 * float((o['short_cut'] == r['short_cut']).float().mean()), exit_missed_mm_median=float(o['exit_missed_mm'].median()))
    json.dump(out, open(F.RESULTS / 'told_check.json', 'w'), indent=1)
    print(json.dumps(FI.shown(out), indent=None))


# ------------------------------------------------------------------ errors
def errors(n, seed=7):
    """{item: {level: errors}}. One item at a time. The same random directions for all levels of an item: the levels differ in size only. Signed items: the estimate is larger (+) or smaller (-) than the truth."""
    g = torch.Generator().manual_seed(seed)
    way = lambda: (lambda a: torch.stack((torch.cos(a), torch.sin(a)), 1))(2 * math.pi * torch.rand(n, generator=g)).to(DEV)
    sign = lambda: (torch.randint(0, 2, (n,), generator=g) * 2. - 1).to(DEV)
    one = torch.ones(n, device=DEV)
    o, b, v, s, yb, ye = way(), way(), way(), way(), sign(), sign()
    pm = lambda *q: [y for x in q for y in (x, -x)]
    return {'object, level place [mm]': {x: dict(obj=.001 * x * o) for x in (2, 5, 10, 15, 20, 30)}, 'height of the board [mm]': {x: dict(top=.001 * x * one) for x in pm(2, 5, 10, 15, 20)}, 'height of the object [mm]': {x: dict(h=.001 * x * one) for x in pm(5, 10, 20, 30)},
            'diameter [mm]': {x: dict(d=.001 * x * one) for x in pm(3, 5, 10)}, 'board, level place [mm]': {x: dict(centre=.001 * x * b) for x in (5, 10, 20, 50, 100)}, 'size of the board, every edge [mm]': {x: dict(grow=.001 * x) for x in pm(5, 10, 20, 50)},
            'yaw of the board [deg]': {x: dict(board_yaw=x * D * yb) for x in (1, 2, 5, 10)}, 'first speed [m/s]': {x: dict(v0=torch.nn.functional.pad(x * v, (0, 2))) for x in (.02, .05, .1, .2)}, 'localisation, yaw [deg]': {x: dict(turn=x * D * ye) for x in (.5, 1, 2, 5)}, 'localisation, place [mm]': {x: dict(shift=.001 * x * s) for x in (10, 30, 100)}}


def against(o, a):
    """o - a of the same starts: [mean, half width] in points, and what moved."""
    f = o['fine'] & a['fine']
    m = lambda x, q=(.5, .9): [float(v) for v in torch.quantile(x[f].double(), torch.tensor(q, device=DEV, dtype=torch.double))]
    d = lambda k: FI.est((o[k].double() - a[k].double()))
    return dict(said=d('said'), good_way=d('good_way'), touched=d('touched'), short_cut=d('short_cut'), board_hit=FI.est((o['board'] > 1).double() - (a['board'] > 1).double()), beam_missed=FI.est((~o['beam']).double() - (~a['beam']).double()), not_allowed=FI.est((~o['fine']).double() - (~a['fine']).double()),
                grasp_moved_mm=m(1000 * (o['at'] - a['at'])[:, :2].norm(dim=-1)), yaw_moved_deg=m(T.wrap(o['at'] - a['at'])[:, 3].abs() / D), height_moved_mm=m(1000 * (o['at'] - a['at'])[:, 2], (.1, .5, .9)), beside_moved_mm=m((o['side'] - a['side']).abs()), exit_missed_mm=m(o['exit_missed_mm']), trusted=100 * float(o['trusted'][f].float().mean()))


def within(x):
    """Rules 1 .. 3 of ee_field_estimate.md for one comparison D - A."""
    return x['said'][0] - x['said'][1] >= -LIMIT_LOSS and x['touched'][0] + x['touched'][1] <= LIMIT_LOSS and x['good_way'][0] - x['good_way'][1] >= -3.


def sense(e='E1'):
    (actor, form), field, s = load(), Field(), scene(e)
    a = judge(case(actor, form, s, estimated(s, {}), {}, 'A'), s, field)
    out = dict(note='V8, 2,048 starts, ' + e + '. Differences against A in points, mean and half of the 95 % interval over the starts. said: expected grasps (geometry and the function of the search), no physics', A=dict(said=FI.est(a['said']), **{k: FI.wilson(a[k].float()) for k in ('good_way', 'touched', 'short_cut', 'fine')}), items={}, enough={})
    for n, q in errors(len(s['top'])).items():
        out['items'][n] = {}
        for x, err in q.items():
            est = estimated(s, err)
            r = out['items'][n][str(x)] = {}
            for c in 'BCD':
                P = case(actor, form, s, est, err, c)
                r[c] = against(judge(P, s, field), a)
                if 'v0' in err and c == 'D':
                    r[c]['share_of_the_limits_while_joining'] = [float(v) for v in torch.quantile(P['joined'][P['fine']].amax(1).double(), torch.tensor([.5, .9], device=DEV, dtype=torch.double))]
        size = sorted({abs(float(x)) for x in q})
        ok = {z: all(within(r['D']) for x, r in out['items'][n].items() if abs(float(x)) == z) for z in size}
        out['enough'][n] = max((z for z in size if all(ok[y] for y in size if y <= z)), default=0.)
        print(n, 'enough', out['enough'][n], flush=True)
        for x, r in out['items'][n].items():
            print('   ', x, {c: {k: [round(v, 1) for v in r[c][k]] for k in ('said', 'good_way', 'touched', 'board_hit', 'grasp_moved_mm')} for c in 'BCD'}, 'D exit', round(r['D']['exit_missed_mm'][0], 1), r['D'].get('share_of_the_limits_while_joining', ''))
    json.dump(out, open(F.RESULTS / 'told.json', 'w'), indent=1)


def drawn_errors(n, sd, seed=11):
    """Normal errors at the same time. sd: {item: standard deviation}, per axis for places."""
    g = torch.Generator().manual_seed(seed)
    z = {k: torch.randn(n, *q, generator=g).to(DEV) for k, q in dict(obj=(2,), top=(), h=(), d=(), centre=(2,), grow=(2,), board_yaw=(), v0=(2,), turn=(), shift=(2,)).items()}
    o = {k: z[k] * sd.get(k, 0.) for k in z}
    return o | dict(v0=torch.nn.functional.pad(o['v0'], (0, 2)))


def levels():
    """The limits found one by one, read as 95 % of the errors (sd = half), half and twice of that; and the sensor as it is sold without any averaging (2 cm)."""
    J = json.load(open(F.RESULTS / 'told.json'))['enough']
    r = dict(zip(('obj', 'top', 'h', 'd', 'centre', 'grow', 'board_yaw', 'v0', 'turn', 'shift'), (x * u / 2 for x, u in zip(J.values(), (1e-3, 1e-3, 1e-3, 1e-3, 1e-3, 1e-3, D, 1., D, 1e-3)))))
    for k in ('obj', 'centre', 'v0', 'shift'):                               # a radius -> per axis: 95 % of the radii within 2.45 sd
        r[k] *= 2 / 2.45
    f = lambda c: {k: v * c for k, v in r.items()}
    one = dict(obj=.02, top=.02, h=.02, d=.02, centre=.02, grow=.02, board_yaw=D, v0=.02, turn=.5 * D, shift=.02)
    return {'half of the limits': f(.5), 'the limits': f(1.), 'twice the limits': f(2.), '2 cm, one look': one, '2 cm, object 3 mm': one | dict(obj=.003, top=.003, h=.003, d=.003), 'limits, object 2 cm': f(1.) | dict(obj=.02)}


def together():
    (actor, form), field = load(), Field()
    out = dict(note='V8, 2,048 starts, all errors at once, normal. D - A, points', sd=levels(), places={})
    for e in ('E1', 'E2', 'E3b', 'E0'):
        s = scene(e)
        a = judge(case(actor, form, s, estimated(s, {}), {}, 'A'), s, field)
        o = out['places'][e] = dict(A=FI.est(a['said']))
        for n, sd in out['sd'].items():
            err = drawn_errors(len(s['top']), sd)
            est = estimated(s, err)
            o[n] = {c: against(judge(case(actor, form, s, est, err, c), s, field), a) for c in ('BCD' if e == 'E1' else 'D')}
            x = o[n]['D']
            o[n]['enough'] = x['said'][0] - x['said'][1] >= -LIMIT_TOGETHER
            print(e, n, {c: {k: [round(v, 1) for v in o[n][c][k]] for k in ('said', 'good_way', 'touched', 'board_hit')} for c in o[n] if c in 'BCD'}, o[n]['enough'], flush=True)
    json.dump(out, open(F.RESULTS / 'told_together.json', 'w'), indent=1)


def figure():
    """What the errors cost (told.json) and what the LiDAR could know at best (lidar.json)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    J, S = json.load(open(F.RESULTS / 'told.json'))['items'], json.load(open(F.RESULTS / 'lidar.json'))
    hue = dict(B=('#2a78d6', 'o', 'B: only the observation is wrong'), D=('#eb6834', 's', 'D: observation and curve are wrong'))
    fig, ax = plt.subplots(1, 4, figsize=(21, 4.6), layout='constrained')
    for a, n, k, t in ((ax[0], 'object, level place [mm]', 'said', 'expected grasps against no error [points]'), (ax[1], 'object, level place [mm]', 'touched', 'finger touches before the beam, more than without error [points]'), (ax[2], 'height of the board [mm]', 'said', 'expected grasps against no error [points]')):
        q = sorted(J[n].items(), key=lambda x: float(x[0]))
        for c, (h, m, l) in hue.items():
            a.errorbar([float(x) for x, _ in q], [r[c][k][0] for _, r in q], [r[c][k][1] for _, r in q], color=h, marker=m, ms=7, lw=2, label=l)
        a.set_title(t, fontsize=10), a.set_xlabel(dict(object='error of the place of the object [mm]', height='estimated minus true height of the board [mm]')[n.split()[0].strip(',')])
    ax[0].legend(frameon=False, loc='lower left')
    W, a = S['way']['E1'], ax[3]
    for b, h, m in ((0, '#2a78d6', 'o'), (90, '#1baf7a', 'D')):
        x = (0, 20, 45, 90)
        q = [W[f'bearing {b}, heading {k}']['centre_95_mm'] for k in x]
        a.plot(x, [v[1] for v in q], color=h, marker=m, ms=7, lw=2, label=f'base comes from {"the front of the edge" if b == 0 else "the side (edge 90 deg away)"}')
    a.axhline(5, color='#374151', lw=1, ls='--'), a.text(91, 5.3, '5 mm', fontsize=9, ha='right'), a.set_ylim(0, 75), a.set_xticks(x)
    a.set_title('LiDAR, best possible 95 % error of the object after 2.2 s [mm], median', fontsize=10), a.set_xlabel('base looks this far beside the object [deg]'), a.legend(frameon=False)
    for a in ax:
        a.grid(alpha=.25), a.spines[['top', 'right']].set_visible(False), a.set_axisbelow(True)
    fig.savefig(F.RESULTS / 'figures/told.png', dpi=85), plt.close(fig)


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
