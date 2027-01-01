"""What can the LiDAR know on ways a differential drive can really drive, and what do mounting, time and localisation cost? Calculation only; lidar.py and need.lidar (sensor moved towards the object while the body looks aside: no wheeled base does that) stay as lower bounds of a thought sensor. These ways are for this question alone: in no reward, no policy.

  ways     heading = direction of travel, no slipping. Axle 0.60 m from the edge next to the object at the moment of the grasp (A: in front of it, looking at it)
             A straight at the object | B along the edge | C straight, 30 deg towards the edge | D quarter circle of 1.5 m that ends along the edge | E from behind the board around its corner (circle of 0.6 m), then along the edge
           drivable: speed <= 3 m/s, turn <= 3 rad/s, sideways acceleration <= 3 m/s^2 (ee_reachability/settings.json, provisional); others are only for reference
  object   information of the points as in lidar.py (2 cm, 0.15 deg, independent), everything seen until `tau` before the grasp, diameter only known to 20 mm (sd of the radius 10 mm)
  errors   every wrong number (mounting, body, clock, range, odometry) moves the object as it is believed at the grasp; first order, weighted like the points. A constant error of the localisation moves object and gripper alike: no effect (test)
  known direction of the grasp: across the travel of V8 | not known yet: the worst level direction

  python -m ee_field_rl.drive ways     -> results/drive.json
  python -m ee_field_rl.drive static   -> results/drive_static.json     what the tests on the real sensor should give at best
  python -m ee_field_rl.drive height   -> results/drive_height.json     board height with and without margin"""
import json
import math
import sys

import torch

from . import config as F
from . import lidar as LI
from . import outline as O
from .passage import DEV

D, DT = math.pi / 180, torch.double
SLIDE = (.1442, (.34202, 0., -.93969))                                       # level body
GAP, STEP, LENGTH = .60, .07, 14.
WAYS = ('A', 'B', 'C', 'D', 'E')
SPEEDS = (.5, 1., 1.5, 2., 3.)
TAUS = (3.6, 2., 1.5, 1., .5, .3, .1)                                        # s before the grasp; 3.6: where V8 makes its plan (median)
WITHIN = (2, 4, 5, 7.5, 10, 15)
MOST = dict(v=3., w=3., a=3.)
NAMES = ('mount_x', 'mount_y', 'mount_z', 'mount_roll', 'mount_pitch', 'mount_yaw', 'body_roll', 'body_pitch', 'body_height', 'clock', 'range', 'odometry_scale', 'odometry_turn')
UNIT = dict(zip(NAMES, ('mm', 'mm', 'mm', 'deg', 'deg', 'deg', 'deg', 'deg', 'mm', 'ms', 'mm', '%', 'deg/m')))
SI = dict(zip(NAMES, (1e-3, 1e-3, 1e-3, D, D, D, D, D, 1e-3, 1e-3, 1e-3, 1e-2, D)))
TRY = dict(mm=(1, 2, 5, 10, 20), deg=(.05, .1, .2, .5, 1.), ms=(1, 2, 5, 10, 20, 50))
TRY |= {'%': (.5, 1, 2, 5), 'deg/m': (.05, .1, .2, .5)}
GRADES = dict(good=dict(mount_x=1, mount_y=1, mount_z=1, mount_roll=.1, mount_pitch=.1, mount_yaw=.1, body_roll=.1, body_pitch=.1, body_height=1, clock=1, range=5, odometry_scale=.5, odometry_turn=.05),
              usual=dict(mount_x=2, mount_y=2, mount_z=2, mount_roll=.2, mount_pitch=.2, mount_yaw=.2, body_roll=.3, body_pitch=.3, body_height=3, clock=5, range=10, odometry_scale=1, odometry_turn=.1),
              rough=dict(mount_x=5, mount_y=5, mount_z=5, mount_roll=.5, mount_pitch=.5, mount_yaw=.5, body_roll=.5, body_pitch=.5, body_height=5, clock=10, range=20, odometry_scale=2, odometry_turn=.2))      # 95 % of each error; guesses, to be replaced by measurements


def sensor():
    """Forward of the axle, above the floor [m]."""
    axle = float(LI.pose('Left_Wheel_Link')[0, 3]) + SLIDE[0] * SLIDE[1][0]
    o = LI.mount()[0]
    return float(o[0]) - axle, float(o[2])


def segments(way, s):
    """[(length [N], curvature)] backwards from the grasp, pose there (along, out, heading) in the frame: along = the way the gripper travels along the edge, out = outward normal, origin = edge next to the object."""
    N, z = len(s['top']), torch.zeros_like(s['top'])
    far = z + 99.
    if way == 'A':
        return [(far, 0.)], (0., GAP, -math.pi / 2)
    if way == 'B':
        return [(far, 0.)], (0., GAP, 0.)
    if way == 'C':
        return [(far, 0.)], (0., GAP, -30 * D)
    if way == 'D':
        return [(z + 1.5 * math.pi / 2, 1 / 1.5), (far, 0.)], (0., GAP, 0.)
    a, n, e = frame(s)                                                       # E: lengths from the board of each start
    R = lambda u: torch.stack((torch.cos(s['tyaw']) * u[:, 0] + torch.sin(s['tyaw']) * u[:, 1], -torch.sin(s['tyaw']) * u[:, 0] + torch.cos(s['tyaw']) * u[:, 1]), 1)
    al, el = R(a), R(e - s['centre'])
    half = (al.abs() * s['half']).sum(1)
    corner = (half + (al * el).sum(1)).clamp_min(0)                          # from the edge point back to the corner
    side = 2 * (R(n).abs() * s['half']).sum(1)
    q = z + GAP * math.pi / 2
    return [(corner, 0.), (q, TURN), (side, 0.), (q, TURN), (far, 0.)], (0., GAP, 0.)


TURN = -1 / GAP                                                              # around the corner: the board is at the side -out of the way, the base turns towards it


def frame(s):
    """Unit vectors along (as the gripper travels), outwards; edge point next to the object."""
    n = s['edge_n']
    t = torch.stack((-n[:, 1], n[:, 0]), 1)
    sg = torch.where((s['go'] * t).sum(1) < 0, -1., 1.)[:, None]
    return t * sg, n, s['obj'][:, :2] + (s['d'] / 2 + s.get('gap', torch.zeros_like(s['d'])))[:, None] * n


def poses(way, s, S):
    """Axle, heading (unit), curvature at the path lengths S [M] before the grasp -> [N, M, 2], [N, M, 2], [N, M] (turn to the left of the frame along x out)."""
    seg, (x, y, th) = segments(way, s)
    N, M = len(s['top']), len(S)
    X, Y, H, K = (torch.full((N, M), v, device=DEV, dtype=DT) for v in (x, y, th, 0.))
    left = S[None].expand(N, M).clone()
    for l, k in seg:
        u = torch.minimum(left, l[:, None].double())
        on = left > 0
        h = H - k * u
        if k:
            X, Y = X - (torch.sin(H) - torch.sin(h)) / k, Y - (-torch.cos(H) + torch.cos(h)) / k
        else:
            X, Y = X - u * torch.cos(H), Y - u * torch.sin(H)
        K = torch.where(on, torch.full_like(K, k), K)
        H, left = h, left - u
    a, n, e = (v.double() for v in frame(s))
    w = lambda p, q: p[..., None] * a[:, None] + q[..., None] * n[:, None]
    flip = (a[:, 0] * n[:, 1] - a[:, 1] * n[:, 0]).sign()                    # the frame (along, out) may be left-handed: curvature in the world
    return e[:, None] + w(X, Y), w(torch.cos(H), torch.sin(H)), K * flip[:, None]


def turned(v):
    return torch.stack((-v[..., 1], v[..., 0]), -1)


def drivable(way, v):
    k = {'D': 1 / 1.5, 'E': 1 / GAP}.get(way, 0.)
    return v <= MOST['v'] and k * v <= MOST['w'] and k * v * v <= MOST['a']


class Way:
    """Everything along one way, without speed: information per second and effect of one unit of every error."""

    def __init__(self, way, s, step=STEP, length=LENGTH):
        self.way, self.s = way, s
        fwd, z0 = sensor()
        self.S = S = step / 2 + step * torch.arange(round(length / step), device=DEV, dtype=DT)
        o, N, M = O.rectangle(s), len(s['top']), len(S)
        B, h, k = poses(way, s, S)
        Bg, hg, _ = poses(way, s, torch.zeros(1, device=DEV, dtype=DT))
        eye = torch.cat((B + fwd * h, torch.full((N, M, 1), z0, device=DEV, dtype=DT)), -1)
        self.B, self.h, self.k, self.eye, self.step = B, h, k, eye, step
        self.I, self.H, self.rate = torch.zeros(N, M, 3, 3, device=DEV, dtype=DT), torch.zeros(N, M, device=DEV, dtype=DT), torch.zeros(N, M, device=DEV)
        for i in range(M):
            a = torch.atan2(h[:, i, 1], h[:, i, 0]).float()
            r, _, I = LI.object_(s, o, eye[:, i].float(), a, n=41, m=17)
            q = LI.board(s, o, eye[:, i].float(), a, n=120)[3]
            self.rate[:, i], self.I[:, i], self.H[:, i] = r, I.double(), torch.where(torch.isfinite(q), (1.96 / q.clamp_min(1e-9)).square(), 0.).double()
        mid = torch.cat((s['obj'][:, :2], (s['top'] + s['h'] / 2)[:, None]), 1).double()
        edge = torch.cat((frame(s)[2], (s['top'] - s['thick'] / 2)[:, None]), 1).double()
        self.obj, self.board = (self.effects(p, B, h, k, eye, Bg, step) for p in (mid, edge))      # [N, M, K, 3]

    @staticmethod
    def effects(p, B, h, k, eye, Bg, step):
        pad = lambda q, z=0.: torch.cat((q, torch.full_like(q[..., :1], z)), -1)
        r, f = p[:, None] - eye, pad(h)
        rb = p[:, None] - pad(B)
        l, u = pad(turned(h)), torch.zeros_like(f)
        u[..., 2] = 1
        x = lambda a, b: torch.linalg.cross(a, b)
        go = f + k[..., None] * x(u, rb)                                     # per m of way: apparent shift when the pose is taken a little too late
        # odometry from the observation to the grasp: scale, and a heading that drifts with the way
        rel = Bg - B                                                         # what is still to be driven
        M = h.shape[1]
        L = step / 2 + step * torch.arange(M, device=DEV, dtype=DT)
        # shift of the believed base at the grasp per rad/m: integral of (way since the observation) x left(h) = J (sum_{j<i} (L_i - L_j) h_j ds)
        c0, c1 = (h * step).cumsum(1), (h * (L * step)[None, :, None]).cumsum(1)
        dB = turned(L[None, :, None] * c0 - c1)
        end = L[None, :, None] * turned(p[:, None, :2] - Bg)                 # the object is carried in the frame of the base: it turns with the wrong heading
        return torch.stack((f, l, u, x(f, r), x(l, r), x(u, r), x(f, rb), x(l, rb), u, go, r / r.norm(dim=-1, keepdim=True), pad(-rel), pad(-dB - end)), 2)

    def at(self, v, tau, prior=.01):
        """All seen until tau before the grasp at speed v. -> covariance of the place from the points [N, 2, 2], effects on the place per SI unit [N, K, 2], sd of the height [N], effects on it [N, K], seen [N]"""
        on = ((self.S >= v * tau) * self.step / v).double()
        A = torch.einsum('m,nmij->nij', on, self.I)
        ok = torch.linalg.eigvalsh(A[:, :2, :2])[:, 0] > 1.
        A = A + torch.diag(torch.tensor([1e-9, 1e-9, prior ** -2], device=DEV, dtype=DT))
        C = torch.linalg.inv(torch.where(ok[:, None, None], A, torch.eye(3, device=DEV, dtype=DT)))
        scale = torch.ones(len(NAMES), device=DEV, dtype=DT)
        scale[NAMES.index('clock')] = v                                      # a wrong clock counts with the speed
        g = torch.einsum('m,nmij,nmkj->nki', on, self.I[:, :, :, :2], self.obj[..., :2])
        E = torch.einsum('nij,nkj->nki', C, g)[..., :2] * scale[None, :, None]
        Z = torch.einsum('m,nm->n', on, self.H)
        z = torch.einsum('m,nm,nmk->nk', on, self.H, self.board[..., 2]) / Z.clamp_min(1e-9)[:, None] * scale
        return C[:, :2, :2], E, torch.where(Z > 1, Z.clamp_min(1e-9).rsqrt(), torch.inf), z, ok


phi = lambda x: .5 * (1 + torch.erf(x / math.sqrt(2)))
inside = lambda x, m, sd: phi((x - m) / sd) - phi((-x - m) / sd)


def levels(g):
    return torch.tensor([GRADES[g][k] * SI[k] / 1.96 if g else 0. for k in NAMES], device=DEV, dtype=DT)


FIXED = [k in ('mount_x', 'mount_y', 'mount_z', 'mount_roll', 'mount_pitch', 'mount_yaw', 'range', 'clock') for k in NAMES]      # the same in every run of one robot


def spread(C, E, u, sd):
    """sd [m] of the error along u [N, 2] (None: along the worst direction): all, points alone, the part that is the same in every run."""
    T_ = torch.einsum('nki,nkj,k->nij', E, E, sd.square())
    fix = torch.einsum('nki,nkj,k->nij', E, E, (sd * torch.tensor(FIXED, device=DEV)).square())
    f = (lambda Q: torch.einsum('ni,nij,nj->n', u, Q, u)) if u is not None else (lambda Q: torch.linalg.eigvalsh(Q)[:, 1])
    return tuple(f(q).clamp_min(0).sqrt() for q in (C + T_, C, fix))


def summary(sd, ok, within=WITHIN, seed=0):
    """sd: (all, points, fixed) [m]. Shares of all starts x errors; those without sight count as not reached."""
    a, p, f = (1000 * x[ok] for x in sd)
    if int(ok.sum()) < 5:
        return dict(seen=100 * float(ok.double().mean()))
    z = (a[:, None] * torch.randn(len(a), 400, generator=torch.Generator(device=DEV).manual_seed(seed), device=DEV, dtype=DT)).abs().flatten()
    return dict(seen=100 * float(ok.double().mean()), sd_median_mm=float(a.median()), points_alone_sd_mm=float(p.median()), same_in_every_run_sd_mm=float(f.median()), error_50_90_95_99_mm=[float(x) for x in z.quantile(torch.tensor([.5, .9, .95, .99], device=DEV, dtype=DT))],
                within={str(x): 100 * float((inside(x, 0., a).sum()) / len(ok)) for x in within})


def starts(n=256, e='E1'):
    import candidates as C
    from . import estimate as ES
    from . import need as ND
    c = ND.Case(s=C.tile(ES.scene(e), torch.arange(n, device=DEV)))
    return c.s | dict(go=c.way['travel']['travel']), c


def ways(n=256):
    s, c = starts(n)
    left, go = c.way['travel']['left'].double(), c.way['travel']['travel'].double()
    f, z = sensor()
    out = dict(note=__doc__, starts=n, sensor=dict(before_the_axle_m=f, above_the_floor_m=z), grades_95=GRADES, drivable={w: {str(v): drivable(w, v) for v in SPEEDS} for w in WAYS}, ways={}, effect={}, allowed={}, times={}, height={})
    fine = [round(6 - .1 * i, 1) for i in range(61)]
    for w in WAYS:
        W = Way(w, s)
        T, H = out['ways'][w], out['height'][w] = {}, {}
        for v in SPEEDS:
            T[str(v)], H[str(v)] = {}, {}
            for tau in TAUS:
                C, E, hz, ez, ok = W.at(v, tau)
                r = T[str(v)][str(tau)] = {}
                q = H[str(v)][str(tau)] = {}
                for g in ('', 'good', 'usual', 'rough'):
                    sd = levels(g)
                    r[g or 'points alone'] = {k: summary(spread(C, E, u, sd), ok) for k, u in (('across', left), ('along', go), ('any direction', None))}
                    h = (hz.square() + (ez.square() * sd.square()).sum(1)).sqrt()
                    floor = (hz.square() + (ez.square() * (sd * torch.tensor([k in ('range', 'clock') for k in NAMES], device=DEV)).square()).sum(1) + (.002 / 1.96) ** 2).sqrt()      # against the floor seen in the same points (2 mm uneven)
                    good = torch.isfinite(hz)
                    q[g or 'points alone'] = {k: summary((x, hz, x), good, (3, 5, 10)) for k, x in (('from the mounting', h), ('from the floor', floor))}
            # first and last moment
            X = {}
            lat = torch.stack([torch.where((a := W.at(v, t))[4], 1.96 * spread(a[0], a[1], left, levels('usual'))[0], torch.inf) for t in fine], 1) * 1000
            for need in (4, 5, 10):
                hit = lat <= need
                first = torch.where(hit.any(1), torch.tensor(fine, device=DEV)[hit.float().argmax(1)], torch.nan)
                X[f'first_s_before_within_{need}'] = [100 * float(hit.any(1).double().mean()), float(first.nanmedian()) if bool(hit.any()) else None]
            sec = W.S / v
            see = W.rate > 20
            X['last_seen_s_before'] = [float(x) for x in torch.where(see.any(1), sec[see.float().argmax(1)], torch.nan).nanquantile(torch.tensor([.5, .9], device=DEV, dtype=DT))] if bool(see.any()) else None
            X['seen_share_of_the_last_2_s'] = 100 * float(see[:, sec <= 2].double().mean())
            out['times'].setdefault(w, {})[str(v)] = X
        for v in (1., 2.):
            for tau in (3.6, .5):
                C, E, hz, ez, ok = W.at(v, tau)
                if int(ok.sum()) < 5:
                    continue
                a = (E * left[:, None]).sum(-1)[ok]
                sd = spread(C, E, left, levels(''))[0][ok]
                key = f'{w}, {v} m/s, {tau} s'
                out['effect'][key] = {k: dict(unit=UNIT[k], across_mm=[float(x) for x in (1000 * SI[k] * a[:, i].abs()).quantile(torch.tensor([.5, .95], device=DEV, dtype=DT))], height_mm=float((1000 * SI[k] * ez[ok][:, i].abs()).median())) for i, k in enumerate(NAMES)}
                base = {x: 100 * float(inside(x / 1000, 0., sd).mean()) for x in (4, 10)}
                out['allowed'][key] = dict(no_error=base, **{k: {str(x): {str(l): 100 * float(inside(x / 1000, a[:, i] * l * SI[k], sd).mean()) for l in TRY[UNIT[k]]} for x in (4, 10)} for i, k in enumerate(NAMES)})
        print(w, {v: {t: [round(T[v][t][g]['across'].get('within', {}).get('10', 0)) for g in T[v][t]] for t in ('3.6', '1.0', '0.5')} for v in T}, out['times'][w]['1.0'], flush=True)
    json.dump(out, open(F.RESULTS / 'drive.json', 'w'), indent=1)


def static():
    """One standing sensor, body level, upright cylinder 100 mm high at the edge of a board of 0.75 m, 30 mm thick, 45 deg beside the front. Smallest sd after 1 s, and seconds until the sd is 1 mm."""
    out = {}
    for d in (.03, .04, .05):
        for r in (.5, 1, 1.5, 2, 3, 4, 5):
            x = lambda v: torch.tensor([v], device=DEV)
            s = dict(half=torch.tensor([[.5, .4]], device=DEV), centre=torch.zeros(1, 2, device=DEV), tyaw=x(0.), top=x(.75), thick=x(.03), d=x(d), h=x(.1), edge_n=torch.tensor([[1., 0.]], device=DEV), obj=torch.tensor([[.5 - d / 2, 0., .8]], device=DEV))
            eye, h = LI.place(s, float(r), 0, 45)
            o = O.rectangle(s)
            n, _, I = LI.object_(s, o, eye, h)
            b = LI.board(s, o, eye, h)
            sd = lambda A: 1000 * float(torch.linalg.inv(A.double())[0, 1, 1].sqrt())      # across the line of sight
            deep = lambda A: 1000 * float(torch.linalg.inv(A.double())[0, 0, 0].sqrt())
            P = I + torch.diag(torch.tensor([0, 0, 1e4], device=DEV))
            out[f'{1000 * d:.0f} mm, {r} m'] = dict(points_per_s=float(n), across_sd_mm=sd(I[:, :2, :2]), along_sd_mm=deep(I[:, :2, :2]), along_sd_mm_diameter_unknown=deep(P), seconds_for_1_mm_across=sd(I[:, :2, :2]) ** 2, board_height_sd_mm=1000 * float(b[3]) / 1.96, board_points_per_s=float(b[2]))
    json.dump(out, open(F.RESULTS / 'drive_static.json', 'w'), indent=1)
    for k, v in out.items():
        print(k, {a: round(b, 2) for a, b in v.items()})


def height(n=256, draws=6):
    """Estimated height = truth + error from `ways` (way B, 1 m/s, seen until 1 s before the grasp) + margin. In the true world: gripper nearer than 1 mm to the board or in it (that is where the physics of need.py had contacts), beam that misses the object, expected grasp."""
    s, c = starts(n)
    W, g = Way('B', s), torch.Generator().manual_seed(3)
    _, _, hz, ez, ok = W.at(1., 1.)
    out = dict(note=height.__doc__, without_error=dict(board_near_or_hit=100 * float(near(c.a).double().mean()), beam_missed=100 * float((~c.a['beam'] & c.a['fine']).double().mean())), rows={})
    print(out['without_error'])
    sd = {k: (hz.square() + (ez.square() * levels(k).square()).sum(1)).sqrt().float() for k in GRADES} | {'4 mm': torch.full((n,), .004, device=DEV), '7.5 mm': torch.full((n,), .0075, device=DEV)}
    z = torch.randn(draws, n, generator=g).to(DEV)
    base = c.a
    for k, x in sd.items():
        x = torch.where(torch.isfinite(x), x, .01)
        r = out['rows'][k] = dict(sd_mm=float(1000 * x.median()))
        for m, y in {'A none': 0 * x, 'B 5 mm': 0 * x + .005, 'C 1.645 sd': 1.645 * x, 'C2 larger of 5 mm and sd': x.clamp_min(.005)}.items():
            os = [c.told(dict(top=x * z[i] + y)) for i in range(draws)]
            f = lambda q: 100 * float(torch.stack([q(o).double() for o in os]).mean())
            r[m] = dict(grasp=f(lambda o: o['said'] * ~near(o)), against_no_error=f(lambda o: o['said'] * ~near(o)) - 100 * float((base['said'] * ~near(base)).double().mean()), board_near_or_hit=f(near), beam_missed=f(lambda o: ~o['beam'] & o['fine']), plan_not_allowed=f(lambda o: ~o['fine']))
        print(k, {a: {q: round(b, 1) for q, b in v.items()} if isinstance(v, dict) else round(v, 2) for a, v in r.items()}, flush=True)
    json.dump(out, open(F.RESULTS / 'drive_height.json', 'w'), indent=1)


def limits():
    """From drive.json: the largest tried error that takes at most 5 points from the share within 10 mm (and within 4 mm), each alone. None: already the smallest one takes more."""
    d = json.load(open(F.RESULTS / 'drive.json'))
    d['limits'] = {k: dict(within_10_without_error=a['no_error']['10'], **{n: [UNIT[n]] + [max([float(l) for l, x in a[n][m].items() if x >= a['no_error'][m] - 5], default=None) for m in ('10', '4')] for n in NAMES}) for k, a in d['allowed'].items()}
    json.dump(d, open(F.RESULTS / 'drive.json', 'w'), indent=1)
    for k, v in d['limits'].items():
        print(k, {a: round(b, 1) if isinstance(b, float) else b[1:] for a, b in v.items()})


def near(o):
    return o['fine'] & ((o['clear'] < 1.) | (o['board'] > 0.))


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
