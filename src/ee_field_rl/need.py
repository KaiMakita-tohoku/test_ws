"""How exact must the perception be for V8, in which direction, and for what? Weights, final.py, train.py, estimate.py and their results stay as they are; always D of estimate.py (observation and curve from the estimate), judged in the true world. Rules: knowledge/tasks/ee_field_need.md, fixed before the numbers.

  directions   made from the plan WITHOUT error, so they do not turn with the error:  travel, left (of the travel of the gripper at the planned grasp) | front, left (of the gripper: its yaw) | outwards, along (edge of the board)
  P1 grasp and hold | P2 besides not pushed, sunk, dropped | P3 besides no contact before the beam

  python -m ee_field_rl.need split      errors by direction, no physics                       -> results/need_split.json
  python -m ee_field_rl.need spread     fixed distance against normal errors                  -> results/need_spread.json
  python -m ee_field_rl.need height     margins for the height of the board                   -> results/need_height.json
  python -m ee_field_rl.need lidar      smallest error of the LiDAR by direction of travel    -> results/need_lidar.json
  python -m ee_field_rl.need plans | phys | table     6 x 256 motions in the simulator, once  -> cache/need_plans.pt, cache/need_phys.pt, results/need_physics.json
  python -m ee_field_rl.need figure     -> results/figures/need.png"""
import json
import math
import sys
import time

import torch

from . import config as F
from . import estimate as ES
from . import final as FI
from . import trajectory as T
from .passage import DEV, q3

D = math.pi / 180
SIZES = (2, 5, 10, 15, 20, 30)                                               # mm, both signs
LOSS = dict(said=-2., good_way=-3., pushed=5., touched=2.)                   # geometry, points, whole 95 % interval
RULES = dict(P1=dict(grasp=(-2, -5), held_to_the_exit=(-2, -5)), P2=dict(taken_in=(-5, -10), thrown_or_dropped=(1, 3), off_before_the_beam=(1, 3)), P3=dict(contact_before=(2, 5)))      # physics, points: mean, far end of the 95 % interval
N, SEED = 256, 20270102                                                      # starts 0 .. 255 of the opened 2,048
CONDITIONS = {'no error': {}, 'object 5 mm': dict(obj=.005), 'object 10 mm': dict(obj=.010), 'object 15 mm': dict(obj=.015), 'board 5 mm too low': dict(top=-.005), 'board 10 mm too high': dict(top=.010)}
TOUCH, LITTLE, PUSHED, TIPPED = .05, .5, 2., 20.                             # N (as `both` of train.py), mm, mm (as n3: pushed), deg

unit = lambda a: torch.stack((torch.cos(a), torch.sin(a)), 1)
left = lambda u: torch.stack((-u[:, 1], u[:, 0]), 1)


def directions(P0, s):
    """{frame: {axis: unit vectors [N, 2]}} from the plan without error. The travel at the grasp is yaw + alpha (also defined for plans that are not allowed)."""
    go, yaw = unit(P0['grasp'][:, 3] + P0['alpha']), unit(P0['grasp'][:, 3])
    return dict(travel=dict(travel=go, left=left(go)), gripper=dict(front=yaw, left=left(yaw)), edge=dict(outwards=s['edge_n'], along=left(s['edge_n'])))


class Case:
    """V8 at one place with the plan without error."""

    def __init__(self, e='E1', s=None):
        self.actor, self.form = ES.load()
        self.field, self.s = ES.Field(), ES.scene(e) if s is None else s
        self.P0 = self.plan({})
        self.a = self.judge(self.P0)
        self.way = directions(self.P0, self.s)

    def plan(self, err, lift=None):
        """lift [N]: the curve alone gets a board that is higher by this (the network does not know)."""
        est = ES.estimated(self.s, err)
        drawn = est if lift is None else ES.estimated(self.s, err | dict(top=err.get('top', 0.) + lift))
        return ES.driven(ES.planned(self.actor, self.form, est, drawn), ES.frame(self.s, err), self.s)

    def judge(self, P):
        o = ES.judge(P, self.s, self.field)
        return o | dict(pushed=o['touched_mm'] > PUSHED)

    def told(self, err, lift=None):
        return self.judge(self.plan(err, lift))

    def against(self, os):
        """Paired differences against no error, points. os: one result, or several draws for the same starts (mean per start)."""
        os = os if isinstance(os, list) else [os]
        m = lambda f: FI.est(torch.stack([f(o).double() - f(self.a).double() for o in os]).mean(0))
        return dict(said=m(lambda o: o['said']), good_way=m(lambda o: o['good_way']), pushed=m(lambda o: o['pushed']), touched=m(lambda o: o['touched']), board_hit=m(lambda o: o['board'] > 1), beam_missed=m(lambda o: ~o['beam']), not_allowed=m(lambda o: ~o['fine']))


def enough(r):
    """Which of P1, P2, P3 does one comparison fulfil? Geometry: `pushed` is the depth of the overlap with an object that stays, an estimate; sinking and falling are not in it."""
    p1 = r['said'][0] - r['said'][1] >= LOSS['said'] and r['good_way'][0] - r['good_way'][1] >= LOSS['good_way']
    p2 = p1 and r['pushed'][0] + r['pushed'][1] <= LOSS['pushed']
    return dict(P1=p1, P2=p2, P3=p2 and r['touched'][0] + r['touched'][1] <= LOSS['touched'])


def largest(R):
    """{level: result}, signs together -> largest level up to which everything is enough."""
    size = sorted({abs(float(x)) for x in R})
    return {p: max((z for z in size if all(enough(r)[p] for x, r in R.items() if abs(float(x)) <= z)), default=0.) for p in ('P1', 'P2', 'P3')}


def save(name, out):
    json.dump(out, open(F.RESULTS / f'need_{name}.json', 'w'), indent=1)


def split(e='E1'):
    c = Case(e)
    W = c.way | {'travel, by the sign of alpha': dict(left=c.way['travel']['left'] * torch.sign(c.P0['alpha'])[:, None])}      # + : to the side to which the gripper is NOT turned (travel = yaw + alpha)
    out = dict(note='V8, D, 2,048 starts, ' + e + ', geometry and function of the search, no physics; points against no error. + : the object is believed too far in this direction', no_error={k: 100 * float(c.a[k].double().mean()) for k in ('said', 'good_way', 'pushed', 'touched')}, frames={}, enough={}, groups={})
    al, d = c.P0['alpha'].abs() / D, 1000 * c.s['d']
    G = {f'alpha {a} .. {b}': (al >= a) & (al < b) for a, b in ((0, 15), (15, 30), (30, 45), (45, 51))} | {f'diameter {a} .. {b}': (d >= a) & (d < b) for a, b in ((30, 35), (35, 40), (40, 45), (45, 51))}
    for f, q in W.items():
        for k, u in q.items():
            R = {}
            for x in [0, *(z * y for z in SIZES for y in (1, -1))]:
                o = c.told(dict(obj=.001 * x * u))
                R[str(x)] = c.against(o)
                if f == 'travel' and abs(x) in (10, 20):
                    out['groups'].setdefault(k, {})[str(x)] = {g: [int(m.sum())] + [round(100 * float((o[h].double() - c.a[h].double())[m].mean()), 1) for h in ('said', 'touched')] for g, m in G.items()}
            assert all(v == [0., 0.] for v in R['0'].values())
            out['frames'][f'{f}: {k}'], out['enough'][f'{f}: {k}'] = R, largest(R)
            print(f'{f}: {k}', out['enough'][f'{f}: {k}'], {x: [round(r[h][0], 1) for h in ('said', 'pushed', 'touched', 'good_way')] for x, r in R.items()}, flush=True)
    save('split', out)


K95 = math.sqrt(-2 * math.log(.05))                                          # 2.448: radius with 95 % of a round normal distribution, in sd per axis


def spread(draws=8):
    """The same number of mm read in two ways: always exactly this far (errors() of estimate.py), or 95 % of the normal errors within it (drawn_errors() with sd = radius / 2.448)."""
    c, g = Case(), torch.Generator().manual_seed(SEED)
    n, go = len(c.s['top']), c.way['travel']
    z = torch.randn(draws, n, 2, generator=g).to(DEV)
    w = 2 * math.pi * torch.rand(draws, n, generator=g).to(DEV)
    zt = torch.randn(draws, n, generator=g).to(DEV)
    plane = lambda a, b: a[:, None] * go['travel'] + b[:, None] * go['left']
    out = dict(note=spread.__doc__, per_axis_to_radius_95=K95, in_estimate_py={'errors()': 'distance = the level', 'levels() -> drawn_errors()': 'sd per axis = limit / 2.45, so 95 % radius = limit', '2 cm, one look': 'sd 20 mm per axis = 95 % radius 49 mm', '2 cm, object 3 mm': 'sd 3 mm per axis = 95 % radius 7.3 mm'}, object={}, along_one_direction={}, height={}, everything={})
    for r in (2, 3, 4, 5, 7.5, 10, 12.5, 15, 20, 30):
        x = .001 * r
        out['object'][str(r)] = dict(fixed_distance=c.against([c.told(dict(obj=x * unit(w[i]))) for i in range(draws)]), normal_95_within=c.against([c.told(dict(obj=x / K95 * z[i])) for i in range(draws)]))
        out['along_one_direction'][str(r)] = {k: c.against([c.told(dict(obj=plane(*((x / 1.96 * z[i, :, 0], 0 * w[i]) if k == 'travel' else (0 * w[i], x / 1.96 * z[i, :, 1]))))) for i in range(draws)]) for k in ('travel', 'left')}
    for r in (2, 5, 7.5, 10, 12.5, 15, 20):
        out['height'][str(r)] = dict(fixed=c.against([c.told(dict(top=.001 * r * y * torch.ones(n, device=DEV))) for y in (1, -1)]), normal_95_within=c.against([c.told(dict(top=.001 * r / 1.96 * zt[i])) for i in range(draws)]))
    sd = ES.levels()['the limits']
    for a, b in ((2, 5), (5, 5), (7.5, 5), (10, 5), (12.5, 5), (15, 5), (10, 7.5), (10, 10)):      # object and board, everything else at the limits of estimate.py
        r = out['everything'][f'object {a}, height {b}'] = c.against([c.told(ES.drawn_errors(n, sd | dict(obj=.001 * a / K95, top=.001 * b / 1.96), seed=100 + i)) for i in range(draws)])
        r['loss_at_most_5'] = r['said'][0] - r['said'][1] >= -ES.LIMIT_TOGETHER
    out['enough'] = {f'object, {k}': largest({x: r[k] for x, r in out['object'].items()}) for k in ('fixed_distance', 'normal_95_within')} | {f'{k}, normal': largest({x: r[k] for x, r in out['along_one_direction'].items()}) for k in ('travel', 'left')} | {f'height, {k}': largest({x: r[k] for x, r in out['height'].items()}) for k in ('fixed', 'normal_95_within')}
    save('spread', out)
    for k, v in out['enough'].items():
        print(k, v)
    for q in ('object', 'along_one_direction', 'height'):
        for x, r in out[q].items():
            print(q, x, {k: [round(v[h][0], 1) for h in ('said', 'pushed', 'touched')] for k, v in r.items()})
    print({k: [round(v, 1) for v in r['said']] + [r['loss_at_most_5']] for k, r in out['everything'].items()})


GRID = [-25 + 2.5 * i for i in range(23)]                                    # mm, -25 .. 30: believed minus true height, margin included


def height():
    """Three ways to be on the safe side with the height of the board. Everything is made from one table: expected grasps of every start against the height the plan is made for.
      margin    estimate + m (network and curve)          least    curve lifted until the lowest point of the gripper is planned at least c above the board          by sd    m = k x sd"""
    c = Case()
    n, one = len(c.s['top']), torch.ones(len(c.s['top']), device=DEV)
    grid = torch.tensor(GRID, device=DEV)
    keys = ('said', 'hit', 'missed', 'touched')
    pick = lambda o: torch.stack((o['said'], (o['board'] > 1).float(), (~o['beam']).float(), o['touched'].float())).double()
    full = torch.stack([pick(c.told(dict(top=.001 * x * one))) for x in GRID], -1)      # [4, n, G]
    clear = c.a['clear']
    least = {m: torch.stack([pick(c.told(dict(top=.001 * x * one), .001 * (m - clear).clamp_min(0))) for x in GRID], -1) for m in (6, 8, 10, 12, 15)}
    base = pick(c.a)

    def mean(Y, sd, m):
        """Normal errors with sd mm, margin m: expectation over the error, by interpolation in the table."""
        e = torch.linspace(-3.5, 3.5, 141, device=DEV, dtype=torch.double)
        w = torch.exp(-e.square() / 2)
        x = ((e * sd + m).clamp(GRID[0], GRID[-1]) - GRID[0]) / 2.5
        i = x.floor().long().clamp(0, len(GRID) - 2)
        y = Y[..., i] + (x - i) * (Y[..., i + 1] - Y[..., i])
        return (y * w).sum(-1) / w.sum()
    show = lambda y: {k: FI.est(y[j] - base[j]) for j, k in enumerate(keys)}
    out = dict(note=height.__doc__, table={str(x): show(full[..., i]) for i, x in enumerate(GRID)}, clear_planned_mm=q3(clear[c.P0['fine']], 2), normal={}, least={}, by_height_of_the_object={}, stored={})
    for q, lim in (('loss up to 2 points', -2.), ('loss up to 5 points', -5.)):
        ok = [x for x in GRID if sum((out['table'][str(x)]['said'][0], -out['table'][str(x)]['said'][1])) >= lim]
        out[q] = dict(heights_mm=[min(ok), max(ok)], best_margin_mm=(min(ok) + max(ok)) / 2, allowed_error_then_mm=(max(ok) - min(ok)) / 2)
    for sd in (1, 2, 2.5, 3.5, 5, 7.5, 10):
        r = {str(m): show(mean(full, sd, m)) for m in (0, 2.5, 5, 7.5, 10, 12.5, 15)}
        k = {f'{k} sd': show(mean(full, sd, k * sd)) for k in (1, 1.645, 2)}
        out['normal'][str(sd)] = dict(error_95_mm=1.96 * sd, margin=r, by_sd=k, best=max(r, key=lambda m: r[m]['said'][0]))
        out['least'][str(sd)] = {str(m): show(mean(Y, sd, 0)) for m, Y in least.items()}
        print('sd', sd, 'margin', {m: [round(x[h][0], 1) for h in ('said', 'hit')] for m, x in r.items()}, 'k sd', {m: round(x['said'][0], 1) for m, x in k.items()}, 'least', {m: round(x['said'][0], 1) for m, x in out['least'][str(sd)].items()}, flush=True)
    h = 1000 * c.s['h']
    for a, b in ((60, 70), (70, 80), (80, 90), (90, 101)):
        m = (h >= a) & (h < b)
        out['by_height_of_the_object'][f'{a} .. {b}'] = {str(x): [round(100 * float((full[j, m, i] - base[j, m]).mean()), 1) for j in (0, 2)] for i, x in enumerate(GRID) if x in (-5, 5, 10, 15, 20, 25, 30)}
    out['stored'] = stored_clear()
    save('height', out)
    print({k: out[k] for k in ('loss up to 2 points', 'loss up to 5 points', 'clear_planned_mm', 'by_height_of_the_object', 'stored')})
    print({x: [round(v[k][0], 1) for k in keys] for x, v in out['table'].items()})


def stored_clear():
    """Stored physics, no new trials: grasps against the clearance really planned, last 5 rounds of the training of V8 (drawn motions)."""
    import candidates as C
    import train5 as T5
    from ee_geometry_rl import config as K
    from .train import drawn
    fld, (_, form), X = ES.Field(), ES.load(), []
    for u in range(20, 25):
        z = torch.load(F.CACHE / f'n3_rounds/{u}.pt', map_location='cpu', weights_only=False)['rounds']['V8']
        s = drawn(F.VARIANTS['V8'], T5.ready(torch.load(K.OLD_CACHE / z['starts'][0], weights_only=False)[z['starts'][1]]), u)
        q = C.tile(s, torch.arange(len(s['top']), device=DEV).repeat_interleave(K.GROUP))
        with torch.no_grad():
            o = ES.judge(T.plans(q, z['kind'].to(DEV), z['action'].to(DEV), form), q, fld)
        X.append((o['clear'].cpu(), z['judged']['held_after'].bool(), z['judged']['contact'] > 2, z['fine']))
    a, g, t, f = (torch.cat(x) for x in zip(*X))
    return {f'{lo} .. {hi} mm': dict(motions=int(m.sum()), grasped=FI.wilson(g[m]), on_the_board=FI.wilson(t[m])) for lo, hi in ((0, 4), (4, 6), (6, 8), (8, 10), (10, 12), (12, 14), (14, 17), (17, 21)) if int((m := f & (a >= lo) & (a < hi)).sum()) >= 50}


def lidar(n=512, v=1., start=3., stop=.8, steps=45):
    """lidar.py with its assumptions (even points, 2 cm, independent, perfectly registered, 3 m -> 0.8 m at 1 m/s), split by the direction of the travel of the gripper. 95 % of each direction on its own = 1.96 sd. SMALLEST possible errors, not what a real LiDAR reaches."""
    import candidates as C
    from . import lidar as LI
    from . import outline as O
    c = Case()
    i = torch.arange(n, device=DEV)
    s, go = C.tile(c.s, i), {k: u[i].double() for k, u in c.way['travel'].items()}
    o = O.rectangle(s)
    back = (torch.atan2(-go['travel'][:, 1], -go['travel'][:, 0]) - torch.atan2(s['edge_n'][:, 1], s['edge_n'][:, 0]).double()).float() / D
    need, out = (2, 5, 10, 15), dict(note=lidar.__doc__, ways={})
    for name, b in {'front of the edge': 0., 'front, 45 deg': 45., 'side of the edge': 90., 'behind the gripper (opposite to its travel)': back}.items():
        for head in (0, 20, 45):
            dt, I = (start - stop) / v / steps, torch.zeros(n, 3, 3, device=DEV, dtype=torch.double)
            for k in range(steps):
                eye, h = LI.place(s, start - (k + .5) * v * dt, b, head)
                free = o.sdf(eye[:, None, :2])[:, 0] > .05
                I = I + (LI.object_(s, o, eye, h)[2] * (dt * free)[:, None, None]).double()
            r = {}
            for kind, prior in (('diameter known', None), ('diameter unknown', .01)):
                A = I[:, :2, :2] if prior is None else I + torch.diag(torch.tensor([0, 0, prior ** -2], dtype=torch.double, device=DEV))
                ok = torch.linalg.eigvalsh(A)[:, 0] > 1.
                S = torch.linalg.inv(torch.where(ok[:, None, None], A, torch.eye(A.shape[-1], dtype=torch.double, device=DEV)))[:, :2, :2]
                e = {k: torch.where(ok, 1960 * torch.einsum('ni,nij,nj->n', u, S, u).sqrt(), torch.inf) for k, u in go.items()}
                r[kind] = {k: dict(mm_95=q3(x.clamp_max(9999.).float(), 1), **{f'within_{m}': FI.wilson(x <= m) for m in need}) for k, x in e.items()}
            out['ways'][f'{name}, looks {head} deg beside'] = r
            print(name, head, {q: {k: (x['mm_95'], [round(x[f'within_{m}'][0]) for m in need]) for k, x in y.items()} for q, y in r.items()}, flush=True)
    save('lidar', out)


# ------------------------------------------------------------------ simulator
def pushes(n=N, seed=SEED):
    """Which way the object is believed to be off: +travel, -travel, +left, -left, 64 starts each, drawn once and the same for 5, 10, 15 mm."""
    return torch.arange(n)[torch.randperm(n, generator=torch.Generator().manual_seed(seed))] % 4


def plans():
    import candidates as C
    f = F.CACHE / 'need_plans.pt'
    if f.exists():
        return print('PLANS done before')
    c = Case(s=C.tile(ES.scene('E1'), torch.arange(N, device=DEV)))
    w = pushes().to(DEV)
    u = (torch.where((w < 2)[:, None], c.way['travel']['travel'], c.way['travel']['left'])) * (1 - 2. * (w % 2))[:, None]
    out = dict(way=w.cpu(), unit=u.cpu(), frames={a: {b: x.cpu() for b, x in q.items()} for a, q in c.way.items()}, sets={}, expected={})
    for k, q in CONDITIONS.items():
        err = {h: x * u if h == 'obj' else torch.full((N,), x, device=DEV) for h, x in q.items()}
        P = c.plan(err)
        out['expected'][k] = {h: x.cpu() for h, x in c.judge(P).items()}
        out['sets'][k] = dict(motion={h: y.cpu() for h, y in zip(('pref', 'vref', 'aref', 'jref'), P['R'])}, ticks=P['ticks'].cpu(), t_grasp=P['tg'].cpu(), scene={h: y.cpu() for h, y in c.s.items() if torch.is_tensor(y) and y.dim() and len(y) == N}, action=P['x'].cpu(), kind=P['kind'].cpu(), some=P['fine'].cpu(), form=c.form, alpha=P['alpha'].cpu())
    FI.store(out, f)
    print('PLANS', {k: int(q['some'].sum()) for k, q in out['sets'].items()}, 'expected', {k: round(100 * float(x['said'].mean()), 1) for k, x in out['expected'].items()}, 'ways', torch.bincount(out['way']).tolist())


class Notes:
    """Reads, after every tick, what the simulator has worked out anyway. Writes nothing to it."""

    def __init__(self, back):
        self.b, self.step, self.rows = back, back.advance, []
        back.advance = self

    def __call__(self, *a):
        self.step(*a)
        b = self.b
        force = torch.stack([x.data.force_matrix_w.torch.reshape(b.cfg.num_envs, 2, 3)[:, 0] for x in b.sensors[1:]], 1)
        self.rows.append(dict(touch=b.touch_body.clone(), board=b.contact_max.clone(), force=force.clone(), quat=b.object.data.root_link_quat_w.torch.clone(), axis=b.obj_axis.clone()))

    def stacked(self):
        self.b.advance = self.step
        return {k: torch.stack([r[k] for r in self.rows], 1).cpu() for k in self.rows[0]}


def phys():
    f = F.CACHE / 'need_phys.pt'
    if f.exists():
        return print('PHYS done before')
    from ee_grasp_field import sim as S
    from .train import World
    C = torch.load(F.CACHE / 'need_plans.pt', weights_only=False)['sets']
    s, R, ticks = FI.joined(C.values())
    assert len(s['top']) == 6 * N
    t = time.time()
    w = World(s)
    note = Notes(w.back)
    w.series = torch.arange(len(s['top']), device=DEV)
    j = w.run(s, R, ticks)
    X = note.stacked()
    assert X['touch'].shape[1] == w.kept['p'].shape[1], (X['touch'].shape, w.kept['p'].shape)
    assert all(bool(torch.isfinite(w.kept[k].float()).all()) for k in ('p', 'v', 'q', 'obj')), 'numbers of the simulator that are not finite'
    FI.store({q: dict(judged={k: v[a].cpu() for k, v in j.items()}, grip=F.GRIP, series={k: v[a].clone() for k, v in w.kept.items() if torch.is_tensor(v)}, notes={k: v[a].clone() for k, v in X.items()}) for h, q in enumerate(C) for a in [slice(N * h, N * (h + 1))]}, f)
    print('PHYS', len(s['top']), 'motions, seconds', {k: round(v) for k, v in w.seconds.items()}, 'all', round(time.time() - t), 'GPU GB', round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), flush=True)
    S.leave()


KINDS = ('no contact before the beam', 'touched, hardly moved, held', 'moved, taken in normally', 'pushed or sunk, then held', 'beam tripped, not held', 'beam never tripped, not held', 'off the board', 'tipped over')


def contact(c, p):
    """[N] each, from the forces (measured: largest force of each finger and of the base on the object within every 10 ms) and the places (measured). Estimated: which part of the finger it was, from the direction of the force and the place of the object in the hand."""
    S, Q, j, f = p['series'], p['notes'], p['judged'], c['some']
    X, P = S['obj'].float(), S['p'].float()
    n, L = X.shape[:2]
    k, t = torch.arange(n), torch.arange(L)[None]
    run = t < c['ticks'][:, None]
    first = lambda m: torch.where(m.any(1) & f, m.float().argmax(1), -1)
    beam = torch.where(f, j['beam'].long(), -1)
    end = torch.where(beam >= 0, beam, L)[:, None]
    hit = (Q['touch'] > TOUCH) & run[..., None]
    any_, finger = first(hit.any(-1)), first(hit[..., 1:].any(-1))
    both = first(hit[..., 1:].all(-1))
    before = (hit.any(-1) & (t < end)).any(1) & f
    gone = 1000 * (X - c['scene']['obj'][:, None]).norm(dim=-1)
    moved = torch.where(run & (t < end), gone, 0.).amax(1)
    tilt = torch.rad2deg(torch.acos(Q['axis'][..., 2].clamp(-1, 1)))
    hold = torch.where(f, j['hold'].long(), -1)
    free = run & (t < torch.where(hold >= 0, hold, L)[:, None])
    q = Q['quat']
    spin = torch.rad2deg(2 * torch.atan2(q[..., 2], q[..., 3]))
    spin = torch.remainder(spin + 180, 360) - 180
    i = finger.clamp_min(0)
    r, yaw = (X - P[..., :3])[k, i], P[k, i, 3]
    a, l = yaw.cos() * r[:, 0] + yaw.sin() * r[:, 1], -yaw.sin() * r[:, 0] + yaw.cos() * r[:, 1]
    w = Q['force'][k, i].sum(1)
    fa, fl = (yaw.cos() * w[:, 0] + yaw.sin() * w[:, 1]).abs(), (-yaw.sin() * w[:, 0] + yaw.cos() * w[:, 1]).abs()
    known = (fa + fl > TOUCH) & (finger >= 0)
    ms = lambda x: torch.where((x >= 0) & (beam >= 0), 10. * (x - beam), torch.nan)
    return dict(contact_before=before, base_before=(hit[..., 0] & (t < end)).any(1) & f, same_tick=f & (any_ == beam) & (beam >= 0), beam=beam >= 0, beam_at_ms=torch.where(beam >= 0, 10. * beam, torch.nan), first_finger_ms=ms(finger), both_fingers_ms=ms(both), force_before_N=torch.where(run & (t < end), Q['touch'].amax(-1), 0.).amax(1),
                moved_before_mm=moved, tilt_before_deg=torch.where(run & (t < end), tilt, 0.).amax(1), tilt_deg=torch.where(free, tilt, 0.).amax(1), spin_before_deg=torch.where(run & (t < end), spin.abs(), 0.).amax(1), board_N=torch.where(run, Q['board'], 0.).amax(1),
                by_the_front=before & known & (fa > fl), by_the_inner_side=before & known & (fa <= fl), direction_unknown=before & ~known, ahead_at_contact_mm=torch.where(finger >= 0, 1000 * a, torch.nan), beside_at_contact_mm=torch.where(finger >= 0, 1000 * l, torch.nan))


def kinds(o, n, k):
    """One kind for every motion that was run, in this order of importance: off the board without being held, tipped, no beam, not held, and for the held ones by what happened before the beam."""
    g, b = o['grasp'], k['contact_before']
    push, sunk = torch.nan_to_num(k['moved_before_mm']), torch.nan_to_num(n['sunk'])
    x = torch.where(push <= LITTLE, 1, torch.where((push <= PUSHED) & (sunk <= 2), 2, 3))
    x = torch.where(b, torch.where((x == 1) & (sunk > 2), 3, x), 0)
    bad = torch.where(o['fell'], 6, torch.where(k['tilt_deg'] > TIPPED, 7, torch.where(k['beam'], 4, 5)))
    return torch.where(o['ran'], torch.where(g, x, bad), -1)


SHARES = ('ran', 'grasp', 'taken_in', 'held_to_the_exit', 'no_stop_as_before', 'to_the_exit_0.5', 'main', 'table_contact', 'beam', 'contact_before', 'base_before', 'moved_before', 'pushed_2', 'pushed_5', 'pushed_10', 'tipped_before', 'sunk_more_than_2_mm', 'off_before_the_beam', 'thrown_or_dropped', 'fell')


def table():
    Z, Y = (torch.load(F.CACHE / f'need_{k}.pt', map_location='cpu', weights_only=False) for k in ('plans', 'phys'))
    O_, N_, out = {}, {}, dict(note='V8, E1, starts 0 .. 255, D, physics. Shares in % with Wilson 95 %; differences against no error for the same starts, points', rules=RULES, conditions={}, differences={}, by_direction={}, enough={})
    for k, c in Z['sets'].items():
        o, n = FI.judged(c, Y[k])
        q = contact(c, Y[k])
        o |= {h: x for h, x in q.items() if x.dtype == torch.bool} | dict(moved_before=q['moved_before_mm'] > LITTLE, tipped_before=q['tilt_before_deg'] > TIPPED, **{f'pushed_{x}': q['moved_before_mm'] > x for x in (2, 5, 10)})
        n |= {h: x for h, x in q.items() if x.dtype != torch.bool}
        o['kind'] = kinds(o, n, q)
        O_[k], N_[k] = o, n
        b, r = o['contact_before'], o['ran']
        fin = lambda x, m: q3(x[m & torch.isfinite(x)].float(), 2) if int((m & torch.isfinite(x)).sum()) > 2 else None
        e = Z['expected'][k]
        out['conditions'][k] = dict(shares={h: FI.wilson(o[h]) for h in SHARES}, expected_without_physics=dict(grasp=100 * float(e['said'].mean()), contact_before=100 * float(e['touched'].float().mean())), kinds={x: int((o['kind'] == i).sum()) for i, x in enumerate(KINDS)}, not_run=int((~r).sum()),
                                    of_the_touched_before=dict(motions=int(b.sum()), grasped=int((b & o['grasp']).sum()), taken_in=int((b & o['taken_in']).sum()), held_to_the_exit=int((b & o['held_to_the_exit']).sum()), by_the_front=int(o['by_the_front'].sum()), by_the_inner_side=int(o['by_the_inner_side'].sum()), direction_unknown=int(o['direction_unknown'].sum()), by_the_base=int(o['base_before'].sum()), numbers={h: fin(n[h], b) for h in ('moved_before_mm', 'first_finger_ms', 'force_before_N', 'tilt_before_deg', 'spin_before_deg', 'sunk', 'ahead_at_contact_mm')}),
                                    numbers={h: fin(n[h], r) for h in ('moved_before_mm', 'first_finger_ms', 'both_fingers_ms', 'beam_at_ms', 'sunk', 'tilt_before_deg', 'tilt_deg', 'board_N')}, most=dict(moved_before_mm=float(n['moved_before_mm'][r].max()), sunk_mm=float(torch.nan_to_num(n['sunk'][r]).max())))
    a, w = O_['no error'], Z['way']
    diff = lambda o, h, m=slice(None): FI.est((o[h].float() - a[h].float())[m])
    good = lambda x, r: (x[0] >= r[0] and x[0] - x[1] >= r[1]) if r[0] < 0 else (x[0] <= r[0] and x[0] + x[1] <= r[1])
    for k, o in O_.items():
        if k == 'no error':
            continue
        d = out['differences'][k] = {h: diff(o, h) for h in SHARES}
        p, P = True, {}
        for q, r in RULES.items():
            P[q] = p = p and all(good(d[h], x) for h, x in r.items())
        out['enough'][k] = P
        if k.startswith('object'):
            out['by_direction'][k] = {x: dict(starts=int(m.sum()), shares={h: FI.wilson(o[h][m]) for h in SHARES}, differences={h: diff(o, h, m) for h in SHARES}, kinds={y: int((o['kind'][m] == i).sum()) for i, y in enumerate(KINDS)}) for x, m in dict(travel=w < 2, left_or_right=w >= 2, too_far=w == 0, too_near=w == 1, too_far_left=w == 2, too_far_right=w == 3).items()}
    out['same_starts_in_the_final_evaluation'] = again(O_['no error'])
    FI.store(dict(O=O_, N=N_, way=w), F.CACHE / 'need_rows.pt')
    save('physics', out)
    for k, x in out['conditions'].items():
        print(k, {h: round(v[0], 1) for h, v in x['shares'].items()}, x['kinds'], x['of_the_touched_before'], x['numbers'], x['most'], x['expected_without_physics'])
    print({k: {h: [round(v, 1) for v in d[h]] for h in SHARES} for k, d in out['differences'].items()}), print(out['enough'])
    print({k: {x: {h: [round(v, 1) for v in y['differences'][h]] for h in ('grasp', 'taken_in', 'held_to_the_exit', 'main', 'contact_before', 'pushed_2', 'pushed_5', 'sunk_more_than_2_mm')} for x, y in q.items()} for k, q in out['by_direction'].items()})
    print(out['same_starts_in_the_final_evaluation'])


def again(o):
    """Does the recording, or the other company in the simulator, change something? The same 256 starts of V8 at E1 in the final evaluation (the same plans)."""
    X = torch.load(F.CACHE / 'final_rows.pt', weights_only=False)['X']['V8', 'E1']
    return {h: dict(then=100 * float(X[h][:N].float().mean()), now=100 * float(o[h].float().mean()), the_same=100 * float((X[h][:N].bool() == o[h].bool()).float().mean())) for h in ('ran', 'grasp', 'taken_in', 'held_to_the_exit', 'main', 'fell', 'sunk_more_than_2_mm')}


def more():
    """Looked up AFTER the trials had been seen, stored records only: why a board believed 5 mm too low costs more than the geometry said; what the trials say about normal errors; can the camera on the gripper see the object early enough?"""
    Z, Y, W = (torch.load(F.CACHE / f'need_{k}.pt', map_location='cpu', weights_only=False) for k in ('plans', 'phys', 'rows'))
    out = dict(note=more.__doc__, board={}, geometry_against_physics={}, normal_errors={}, camera={})
    from ee_grasp_field.explore.space import lowest
    for k in ('no error', 'board 5 mm too low', 'board 10 mm too high'):
        c, p, o = Z['sets'][k], Y[k], W['O'][k]
        j, f, b = p['judged'], c['some'], p['notes']['board']
        t = torch.arange(b.shape[1])[None]
        on = t < c['ticks'][:, None]
        over = (b > 2) & on
        first = torch.where(over.any(1), over.float().argmax(1), -1)
        beam = torch.where(f, j['beam'].long(), -1)
        P, Q = p['series']['p'].float(), p['series']['pref'].float()
        h, hp = (x[..., 2] - lowest(x[..., 4]) - c['scene']['top'][:, None] for x in (P, Q))      # open gripper, real and asked for
        from .outline import rectangle
        s = {q: x.to(DEV) for q, x in c['scene'].items()}
        above = rectangle(s).sdf(P[..., :2].to(DEV)).cpu() < .05
        w = on & above & (beam >= 0)[:, None] & ((t - beam[:, None]).abs() <= 15)
        least, asked = (1000 * torch.where(w, x, 9.).amin(1) for x in (h, hp))
        hit = o['ran'] & over.any(1)
        bins = {f'{a} .. {e} mm': [int(m.sum()), int((m & hit).sum()), int((m & o['grasp']).sum())] for a, e in ((-9, 0), (0, 1), (1, 2), (2, 3), (3, 5), (5, 8), (8, 30)) if int((m := o['ran'] & (asked >= a) & (asked < e)).sum())}
        out['board'][k] = dict(on_the_board=int(hit.sum()), failed=int((o['ran'] & ~o['grasp']).sum()), failed_and_on_the_board=int((hit & ~o['grasp']).sum()), first_force_after_the_beam_ms=q3((10. * (first - beam))[hit & (beam >= 0)], 1) if int(hit.sum()) > 2 else None, least_clearance_asked__motions_on_the_board_grasped=bins, really_lower_than_asked_mm=q3((asked - least)[o['ran'] & (asked < 90)], 2),
                               still_held_when_the_board_is_not_counted=int((hit & ~o['grasp'] & j['held_once']).sum()), deepest_by_the_geometry_mm=q3(Z['expected'][k]['board'][hit].float(), 2) if int(hit.sum()) > 2 else None)
    way, a = W['way'], W['O']['no error']
    side = way >= 2
    D_ = {}
    for h in ('grasp', 'held_to_the_exit', 'taken_in', 'contact_before', 'pushed_2', 'pushed_5', 'thrown_or_dropped'):
        D_[h] = {q: [0.] + [100 * float((W['O'][f'object {x} mm'][h].float() - a[h].float())[m].mean()) for x in (5, 10, 15)] for q, m in (('left_or_right', side), ('travel', ~side))}
    e0 = Z['expected']['no error']
    for x in (5, 10, 15):
        e = Z['expected'][f'object {x} mm']
        out['geometry_against_physics'][f'{x} mm'] = {q: dict(contact=[100 * float((e['touched'].float() - e0['touched'].float())[m].mean()), D_['contact_before'][q][x // 5]], pushed_over_2_mm=[100 * float((e['pushed'].float() - e0['pushed'].float())[m].mean()), D_['pushed_2'][q][x // 5]], grasp=[100 * float((e['said'] - e0['said'])[m].mean()), D_['grasp'][q][x // 5]]) for q, m in (('left_or_right', side), ('travel', ~side))}
    u = torch.linspace(-4, 4, 1601, dtype=torch.double)
    g = torch.exp(-u.square() / 2)
    for r in (2, 3, 4, 5, 7.5, 10, 12.5):                                    # straight lines between 0, 5, 10, 15 mm; more than 15 mm counts like the line goes on
        x = (u * r / 1.96).abs()
        i = (x / 5).floor().long().clamp(0, 2)
        out['normal_errors'][str(r)] = {h: float((g * (torch.tensor(D_[h]['left_or_right'], dtype=torch.double)[i] + (x / 5 - i) * torch.tensor(D_[h]['left_or_right'], dtype=torch.double).diff()[i])).sum() / g.sum()) for h in D_}
    out['camera'] = camera()
    save('more', out)
    for k, v in out.items():
        print(k, json.dumps(FI.shown(v) if isinstance(v, dict) else v))


def camera():
    """Is the middle of the object inside the picture of the camera that is there (C270 on the gripper, from the URDF: 88.6 mm behind and 70 mm above the TCP, looks along the gripper, +-24.4 x +-14.3 deg)? Planned motions without error, 2,048 starts at E1. Sight only: no detection, blur, light, hidden parts."""
    c = Case()
    P, s = c.P0, c.s
    p, f = P['R'][0], P['fine']
    d = torch.cat((s['obj'][:, :2], (s['top'] + s['h'] / 2)[:, None]), 1)[:, None] - p[..., :3]
    cy, sy, ct, st = p[..., 3].cos(), p[..., 3].sin(), p[..., 4].cos(), p[..., 4].sin()
    a, l = cy * d[..., 0] + sy * d[..., 1], -sy * d[..., 0] + cy * d[..., 1]
    x, z = ct * a - st * d[..., 2] + .0886, st * a + ct * d[..., 2] - .070    # place in the frame of the gripper, then of the camera (z up)
    see = (x > .05) & ((l / x).abs() < math.tan(24.4 * D)) & ((z / x).abs() < math.tan(14.3 * D))
    flat = (x > .05) & ((l / x).abs() < math.tan(24.4 * D))
    t = (torch.arange(p.shape[1], device=DEV)[None] + 1) * .01 - P['tg'][:, None]
    al = P['alpha'].abs() / D
    G = {'all': f} | {f'alpha {u} .. {v}': f & (al >= u) & (al < v) for u, v in ((0, 15), (15, 30), (30, 45), (45, 51))}
    far = d[..., :2].norm(dim=-1)
    out = {}
    for name, (u, v) in {'1.0 .. 0.5 s before the grasp': (-1., -.5), '0.5 .. 0.3 s': (-.5, -.3), '0.3 .. 0.1 s': (-.3, -.1)}.items():
        w = (t >= u) & (t < v)
        n = w.sum(1).clamp_min(1)
        out[name] = dict(distance_m=q3(((far * w).sum(1) / n)[f], 2), **{g: dict(motions=int(m.sum()), seen_for_0_1_s=100 * float(((see & w).sum(1) >= 10)[m].float().mean()), seen_sideways_only=100 * float(((flat & w).sum(1) >= 10)[m].float().mean())) for g, m in G.items()})
    w = (t >= -1.5) & (t < -.3)
    out['any 0.1 s between 1.5 and 0.3 s before'] = {g: 100 * float(((see & w).sum(1) >= 10)[m].float().mean()) for g, m in G.items()}
    return out


def figure():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    S, Y, H, L = (json.load(open(F.RESULTS / f'need_{k}.json')) for k in ('split', 'physics', 'height', 'lidar'))
    blue, orange, green, ink = '#2a78d6', '#eb6834', '#1baf7a', '#374151'
    fig, ax = plt.subplots(1, 4, figsize=(21, 4.8), layout='constrained')
    for k, c, m, l in (('travel: travel', blue, 'o', 'along the travel of the gripper'), ('travel: left', orange, 's', 'across it')):
        q = sorted(S['frames'][k].items(), key=lambda x: float(x[0]))
        ax[0].errorbar([float(x) for x, _ in q], [r['said'][0] for _, r in q], [r['said'][1] for _, r in q], color=c, marker=m, ms=7, lw=2, label=l)
    ax[0].set_title('geometry: expected grasps against no error [points]', fontsize=10), ax[0].set_xlabel('error of the place of the object [mm]'), ax[0].legend(frameon=False, loc='lower center')
    x = (0, 5, 10, 15)
    for h, c, m, l in (('grasp', blue, 'o', 'grasped'), ('taken_in', green, 'D', 'taken in normally (moved and sunk at most 2 mm)'), ('contact_before', orange, 's', 'contact before the beam')):
        q = [Y['differences'] and [0., 0.]] + [Y['by_direction'][f'object {v} mm']['left_or_right']['differences'][h] for v in x[1:]]
        ax[1].errorbar(x, [v[0] for v in q], [v[1] for v in q], color=c, marker=m, ms=7, lw=2, label=l)
    ax[1].set_title('physics, error across the travel (128 starts): against no error [points]', fontsize=10), ax[1].set_xlabel('distance of the error [mm]'), ax[1].set_xticks(x), ax[1].legend(frameon=False, loc='upper left')
    q = [(float(k), v['said']) for k, v in H['table'].items() if -12 <= float(k) <= 20]
    ax[2].errorbar([a for a, _ in q], [v[0] for _, v in q], [v[1] for _, v in q], color=blue, marker='o', ms=7, lw=2, label='geometry (2,048 starts)')
    z = [(-5, Y['differences']['board 5 mm too low']['grasp']), (10, Y['differences']['board 10 mm too high']['grasp'])]
    ax[2].errorbar([a for a, _ in z], [v[0] for _, v in z], [v[1] for _, v in z], color=orange, marker='s', ms=9, lw=0, elinewidth=2, label='physics (256 starts)')
    ax[2].set_ylim(-60, 5), ax[2].set_title('board: grasps against no error [points]', fontsize=10), ax[2].set_xlabel('believed minus true height of the board [mm]'), ax[2].legend(frameon=False, loc='lower right')
    names = {'front of the edge': 'from the front\nof the edge', 'front, 45 deg': '45 deg from\nthe front', 'behind the gripper (opposite to its travel)': 'behind the\ngripper', 'side of the edge': 'from the side\nof the edge'}
    for i, (k, c, l) in enumerate((('travel', blue, 'along the travel'), ('left', orange, 'across the travel'))):
        v = [L['ways'][f'{n}, looks 45 deg beside']['diameter unknown'][k]['mm_95'][1] for n in names]
        b = ax[3].bar([j + .2 * (2 * i - 1) for j in range(4)], v, .37, color=c, label=l)
        ax[3].bar_label(b, fmt='%.1f', fontsize=9, color=ink)
    ax[3].axhline(10, color=ink, lw=1, ls='--'), ax[3].text(-.45, 10.3, '10 mm', fontsize=9, color=ink), ax[3].set_xticks(range(4), names.values())
    ax[3].set_title('LiDAR, smallest possible 95 % error, median [mm]\n(base looks 45 deg beside, diameter unknown)', fontsize=10), ax[3].legend(frameon=False, loc='upper left')
    for a in ax:
        a.grid(alpha=.25, axis='y'), a.spines[['top', 'right']].set_visible(False), a.set_axisbelow(True)
    fig.savefig(F.RESULTS / 'figures/need.png', dpi=85), plt.close(fig)


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
