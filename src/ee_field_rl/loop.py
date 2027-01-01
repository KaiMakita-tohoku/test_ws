"""The late corrections once more, with what the robot can really know. V8, its curve, the rewards and the old evaluations stay as they are. wrist.chain() had three faults: the camera looked along the plan WITHOUT error, the direction of the correction came from that plan too, and every error was drawn anew at every look.

  World   the truth. Used for: what the sensors measure, the physics, the judgement
  robot   told, aim, seen_by, corrected: get measurements, the map, the dimensions of the object (given beforehand, as V8 gets them) and their own plan. No true place of the object or the board's height goes in (test: same measurements, other truth -> same way, bit by bit)

  order   LiDAR at the start -> V8 -> pictures along THIS plan -> correction 1.0 s before the planned grasp -> pictures along the corrected way -> correction 0.5 s before -> judgement
  picture taken at t, usable at t + latency; only usable ones count, none older than 0.25 s besides. Pose of the gripper: own way at the time stamp
  box     left and right end of the cylinder in the picture (as a detector would give it); place beside the line of sight = where the box of the known cylinder, computed with the nominal camera, has the same middle. Distance from the LiDAR
  doubt   no detection, box at the border of the picture, width more than 20 % off the expected: not used -> LiDAR
  errors  fixed in one trial: mounting, body, range, clock, odometry, camera angles / place / focal length / clock. New each time: points of the LiDAR (kept: later estimates contain the earlier points), pixels, jitter of the time stamp
  the base drives along the edge with 1 m/s (drive.py, way B); the LiDAR is asked when the gripper starts, 2.2 .. 5.8 s before the grasp

  python -m ee_field_rl.loop study 0..3   -> results/loop_study_<i>.json    no physics
  python -m ee_field_rl.loop audit        -> results/loop_audit.json        the corrected ways themselves
  python -m ee_field_rl.loop plans | phys | table  -> 4 x 256 motions in the simulator, once; results/loop_physics.json
  python -m ee_field_rl.loop why          -> results/loop_why.json          after the trials: what is left of the loss"""
import json
import math
import sys
import time

import torch

from . import config as F
from . import drive as DR
from . import estimate as ES
from . import final as FI
from . import need as ND
from . import wrist as WR
from .passage import DEV

D, DT, N, K = math.pi / 180, torch.double, 256, len(DR.NAMES)
TAUS, MOST, MOST_Z = (1., .5), (.04, .02), (.03, .015)                       # s before the planned grasp; m across, m up or down
MARGIN, LAT_L, OLD, SPEED = .005, .05, .25, 1.                               # m; s of the LiDAR; s; m/s of the base
SIZE_KNOWN = .001                                                            # m, sd of the radius as the LiDAR's fit takes it
CAMERA = ('roll', 'pitch', 'yaw', 'ahead', 'beside', 'above', 'focal', 'clock')
CAM95 = dict(roll=.3 * D, pitch=.3 * D, yaw=.3 * D, ahead=.002, beside=.002, above=.002, focal=.005, clock=.005)
SET = dict(pixel=3., latency=.05, jitter=.002, rate=1., burst=0., hidden=0., grade='usual', lidar='usual')      # pixel, jitter: 95 %; fixed for the physics
BORDER, WIDTH_OFF = 2., .2
save = lambda n, o: json.dump(o, open(F.RESULTS / f'loop_{n}.json', 'w'), indent=1)
pct = WR.pct


# ------------------------------------------------------------------ geometry of the box; used by the world (with errors) and by the robot (without)
def box(p, obj, top, d, h, e=None):
    """p [B, K, 5], obj [B, K, 2] -> left, right, upper, lower end in px [B, K, 4] (not cut off), all of it ahead. e: errors of the camera {name: [B]}"""
    B, K_ = p.shape[:2]
    a = torch.arange(48, device=DEV) / 48 * 2 * math.pi
    ring = (d / 2)[:, None, None] * torch.stack((a.cos(), a.sin()), -1)
    rim = lambda z: torch.cat((obj[:, :, None] + ring[:, None], z[:, None, None, None].expand(B, K_, 48, 1)), -1)
    c = WR.to_camera(WR.into_gripper(p, torch.cat((rim(top), rim(top + h)), 2)))
    f = WR.FOCAL
    if e is not None:
        g = {k: v[:, None, None] for k, v in e.items()}
        c = c - torch.stack([g[k].expand(c.shape[:3]) for k in ('ahead', 'beside', 'above')], -1)
        w = torch.stack([g[k].expand(c.shape[:3]) for k in ('roll', 'pitch', 'yaw')], -1)
        c, f = c - torch.linalg.cross(w, c), f * (1 + g['focal'])
    x = c[..., 0].clamp_min(.03)
    u, v = -f * c[..., 1] / x, -f * c[..., 2] / x
    return torch.stack((u.amin(-1), u.amax(-1), v.amin(-1), v.amax(-1)), -1), (c[..., 0] > .03).all(-1)


# ------------------------------------------------------------------ the world: truth and sensors
class World:
    """n starts x `draws` sets of errors; the same seed gives the same errors for every way of correcting."""

    def __init__(self, n=N, draws=1, seed=41, redrawn=False, e='E1'):
        import candidates as C
        self.s0, self.c = DR.starts(n, e)
        self.way = DR.Way('B', self.s0)
        i = self.i = torch.arange(n, device=DEV).repeat(draws)
        self.s, self.B, self.n, self.redrawn = C.tile(self.c.s, i), n * draws, n, redrawn
        g = torch.Generator(device=DEV).manual_seed(seed)
        r = lambda *z: torch.randn(*z, generator=g, device=DEV, dtype=DT)
        self.sys = r(self.B, K)[None].expand(3, -1, -1) if not redrawn else r(3, self.B, K)
        self.points, self.top_, self.floor = r(3, self.B, 3), r(self.B), r(self.B)
        self.cam = r(3, self.B, len(CAMERA)).float() if redrawn else r(self.B, len(CAMERA)).float()[None].expand(3, -1, -1)
        self.noise, self.jit = r(self.B, 220).float(), r(self.B, 220).float()
        u = lambda *z: torch.rand(*z, generator=g, device=DEV)
        self.luck, self.phase, self.when, self.side = u(self.B, 220), u(self.B) / WR.HZ, u(self.B), u(self.B) < .5
        self.tg0 = self.c.P0['tg'][i]                                        # when the gripper starts, in s before the grasp: where the base is then
        self.radius_off = .0005 * r(self.B)

    def lidar(self, grade='usual', compute=0.):
        """-> place of the object as the LiDAR says it, at the start and at the two corrections [3, B, 2]; height of the board at the start [B]"""
        W, i, v = self.way, self.i, SPEED
        sd = DR.levels(grade)
        scale = torch.ones(K, device=DEV, dtype=DT)
        scale[DR.NAMES.index('clock')] = v
        pri = torch.diag(torch.tensor([1e-9, 1e-9, SIZE_KNOWN ** -2], device=DEV, dtype=DT))
        A0, G, out = 0., 0., []
        for j, tau in enumerate((self.tg0, *(t + LAT_L + compute for t in TAUS))):
            tau = tau if torch.is_tensor(tau) else torch.full((self.B,), tau, device=DEV)
            on = ((W.S[None] >= v * tau[:, None]) * W.step / v).double()
            A = torch.einsum('bm,bmij->bij', on, W.I[i])
            L = torch.linalg.cholesky((A if self.redrawn else A - A0) + 1e-6 * torch.eye(3, device=DEV, dtype=DT))
            add = torch.einsum('bij,bj->bi', L, self.points[j])
            G = add if self.redrawn else G + add                             # what all points so far say: later looks contain the earlier ones
            A0, Cov = A, torch.linalg.inv(A + pri)
            E = torch.einsum('bij,bkj->bki', Cov, torch.einsum('bm,bmij,bmkj->bki', on, W.I[i][..., :2], W.obj[i][..., :2]))[..., :2] * scale[None, :, None]
            e = torch.einsum('bij,bj->bi', Cov, G + torch.einsum('ij,b->bi', pri[:, 2:], self.radius_off))[:, :2] + torch.einsum('bki,bk->bi', E, self.sys[j] * sd)
            out.append(self.s['obj'][:, :2] + e.float())
            if j == 0:                                                       # height: against the floor in the same points, so mounting and body cancel
                H = torch.einsum('bm,bm->b', on, W.H[i]).clamp_min(1e-9)
                z = torch.einsum('bm,bm,bmk->bk', on, W.H[i], W.board[i][..., 2]) / H[:, None] * scale
                keep = torch.tensor([k in ('range', 'clock') for k in DR.NAMES], device=DEV)
                top = self.s['top'] + (self.top_ * H.rsqrt() + (z * self.sys[0] * sd * keep).sum(1) + .002 / 1.96 * self.floor).float()
        return torch.stack(out), top

    def pictures(self, P, t_use, stage, o):
        """Pictures along the way P that is really driven, usable at t_use [B]. -> what the robot gets: box [B, J, 4], there, time stamp; newest first"""
        newest = torch.floor((t_use - o['latency'] - self.phase) * WR.HZ + 1e-4).long()
        k = newest[:, None] - torch.arange(math.ceil(OLD * WR.HZ), device=DEV)[None]
        t = self.phase[:, None] + k / WR.HZ
        q = k.clamp(0, 219)
        sd = {n: CAM95[n] / 1.96 * dict(good=1 / 3, usual=1., rough=2.)[o['grade']] for n in CAMERA}
        e = {n: self.cam[stage][:, j] * sd[n] for j, n in enumerate(CAMERA)}
        p = WR.at(P, t.clamp_min(.01))[0]
        b, ahead = box(p, self.s['obj'][:, None, :2].expand(-1, k.shape[1], 2), self.s['top'], self.s['d'], self.s['h'], e)
        w = o['hidden'] * (b[..., 1] - b[..., 0])                            # something in front of one side
        b = torch.stack((torch.where(self.side[:, None], b[..., 0] + w, b[..., 0]), torch.where(self.side[:, None], b[..., 1], b[..., 1] - w), b[..., 2], b[..., 3]), -1)
        cut = torch.stack((b[..., 0].clamp(-640, 640), b[..., 1].clamp(-640, 640), b[..., 2].clamp(-360, 360), b[..., 3].clamp(-360, 360)), -1)
        part = lambda a, z: (cut[..., z] - cut[..., a]) / (b[..., z] - b[..., a]).clamp_min(1e-6)
        seen = ahead & (t >= .01) & (k >= 0) & (part(0, 1) > .3) & (part(2, 3) > 1 / 3)
        blind = P['tg'] - 1.1 + self.when * 1.                               # one interval without detection, begins 1.1 .. 0.1 s before the grasp
        found = seen & (self.luck.gather(1, q) < o['rate']) & ~((t >= blind[:, None]) & (t < blind[:, None] + o['burst']))
        cut = cut + torch.nn.functional.pad((self.noise.gather(1, q) * o['pixel'] / 1.96)[..., None].expand(-1, -1, 2), (0, 2))
        return dict(box=cut, found=found, stamp=t + e['clock'][:, None] + self.jit.gather(1, q) * o['jitter'] / 1.96), dict(seen=seen, taken=t)


# ------------------------------------------------------------------ the robot: only measurements, map, dimensions, own plan
MAP = ('centre', 'tyaw', 'half', 'd', 'h', 'p0', 'v0', 'a0', 'region', 'v_max')


def told(m, place, top):
    import train5 as T5
    return T5.ready({k: m[k] for k in MAP} | dict(top=top, obj=torch.cat((place, (top + m['h'] / 2)[:, None]), 1)))


def across(P):
    """Left of the travel of the own plan at its grasp."""
    return ND.left(ND.unit(P['grasp'][:, 3] + P['alpha']))


def seen_by(P, z, place, q):
    """Newest picture that can be trusted + distance of `place` (LiDAR) -> place [B, 2], is there one, its index, why not (0 good, 1 no detection, 2 border, 3 width)"""
    B, J = q['found'].shape
    p = WR.at(P, q['stamp'].clamp_min(.01))[0]
    r = place[:, None] - WR.eye_of(p)[..., :2]
    n = ND.left((r / r.norm(dim=-1, keepdim=True).clamp_min(1e-3)).flatten(0, 1)).view(B, J, 2)
    want, x = q['box'][..., :2].mean(-1), torch.zeros(B, J, device=DEV)
    f = lambda x: box(p, place[:, None] + x[..., None] * n, z['top'], z['d'], z['h'])[0]
    for _ in range(4):
        b, b2 = f(x), f(x + .001)
        m, m2 = b[..., :2].mean(-1), b2[..., :2].mean(-1)
        slope = (m2 - m) / .001
        x = (x + (want - m) / torch.where(slope.abs() < 50, -WR.FOCAL * torch.ones_like(slope), slope)).clamp(-.3, .3)
    b = f(x)
    wide, expect = q['box'][..., 1] - q['box'][..., 0], b[..., 1] - b[..., 0]
    edge = (q['box'][..., 0] < -640 + BORDER + 8) | (q['box'][..., 1] > 640 - BORDER - 8)      # 8 px: noise
    why = torch.where(~q['found'], 1, torch.where(edge, 2, torch.where((wide / expect - 1).abs() > WIDTH_OFF, 3, 0)))
    good = why == 0
    i = good.float().argmax(1)                                               # newest first
    k = torch.arange(B, device=DEV)
    return (place[:, None] + x[..., None] * n)[k, i], good.any(1), i, torch.where(good.any(1), 0, why[:, 0])


def raised(P, dz, tau, until):
    """Shift of the height, same curve as over(), but kept to the end: the way out was planned over the old board, so going back to it could touch a board that is higher than believed. Place and speed of the exit in the plane stay; its height is no command."""
    L = P['R'][0].shape[1]
    t, tg = (torch.arange(1, L + 1, device=dz.device) * .01)[None], P['tg'][:, None]
    on = t <= P['ticks'][:, None] * .01
    return dict(P, R=[torch.cat((R[..., :2], (R[..., 2] + x * dz[:, None] * on)[..., None], R[..., 3:]), -1) for R, x in zip(P['R'], WR.blend(t, tg - tau, tg - until))])


def both(P, v_max):
    """Largest share of speed, acceleration and jerk in three dimensions [B, 3]: root of (level / limit)^2 + (height / limit)^2. Stricter than the limits of V8, which are kept one by one: a plan of V8 may be above 1 here."""
    import motion as M
    on = (torch.arange(1, P['R'][0].shape[1] + 1, device=v_max.device) * .01)[None] <= P['ticks'][:, None] * .01
    lim = M.limits(v_max)
    return torch.stack([((M.groups(x)[..., :2] / lim[:, i, None, :2]).norm(dim=-1) * on).amax(1) for i, x in enumerate(P['R'][1:])], 1)


def corrected(P, move, tau, until, most, v_max, dz=None, most_z=0., first='height', space=True):
    """Shift across the own travel, at most `most`, and as much of it as the limits of the motion allow (tried on the own plan). dz: besides a shift of the height. first: 'height' or 'across', which of the two is tried first; the other gets what is left of the limits. space: then the three-dimensional share must not pass 1 either, or, where the plan was above 1 already, not grow."""
    left, more = across(P), {}
    top = both(P, v_max).clamp_min(1.) + .001 if dz is not None and space else None

    def fits(Q):
        ok = WR.strain(Q, v_max, 0 * move).amax(1) <= 1.001
        return ok if top is None else ok & (both(Q, v_max) <= top).all(1)

    def most_of(P, put, want):
        share = torch.zeros_like(move)
        for f in (1., .75, .5, .25):
            share = torch.where((share == 0) & fits(put(P, f * want)), f, share)
        return put(P, share * want), share
    level, height = (lambda P, x: WR.over(P, x[:, None] * left, tau, until)), (lambda P, x: raised(P, x, tau, until))
    want = move.clamp(-most, most)
    if dz is not None and first == 'height':
        P, s = most_of(P, height, dz.clamp(-most_z, most_z))
    P, share = most_of(P, level, want)
    if dz is not None and first == 'across':
        P, s = most_of(P, height, dz.clamp(-most_z, most_z))
    if dz is not None:
        more = dict(asked_z=dz, done_z=s * dz.clamp(-most_z, most_z), z_cut=(dz.abs() > most_z) | (s < 1))
    return P, dict(asked=move, done=share * want, at_most=move.abs() > most, by_the_limits=share < 1) | more


def drive(c, m, z, top, way, looks=None, tall=(False, False), margin=MARGIN, **how):
    """One trial of the robot. z [3, B, 2]: LiDAR. top: height of the board from the LiDAR, [B] at the start or [3, B] also at the two corrections. way: '' none | 'L' LiDAR | 'C' picture, else LiDAR. tall: take a new height at the first, second correction. how: first, space of corrected(). looks(P, t, stage) -> pictures. -> plan, notes
    Two heights, never mixed up: `know` is the best estimate (for the picture), the way is planned over it + margin."""
    top = top if top.dim() == 2 else top[None].expand(3, -1)
    est = told(m, z[0], top[0] + margin)
    P0 = P = ES.planned(c.actor, c.form, est, est)
    aim, left, notes, know, over_ = z[0], across(P), [], top[0], top[0]      # over_: height the way is made for, without margin
    for j, tau in enumerate(TAUS if way else ()):
        place, cam, why = z[j + 1], torch.zeros(len(know), dtype=torch.bool, device=DEV), torch.zeros(len(know), dtype=torch.long, device=DEV)
        know = top[j + 1] if tall[j] else know
        apart = 0 * know
        if way == 'C':
            q = looks(P, P['tg'] - tau, j + 1)
            new, cam, i, why = seen_by(P, dict(top=know, d=m['d'], h=m['h']), place, q)      # the height as measured, without the margin
            apart = torch.where(cam, ((new - place) * left).sum(1), 0.)
            place = torch.where(cam[:, None], new, place)
        until = WR.SETTLE if j == 1 else TAUS[1]
        if tall[j]:
            P, k = corrected(P, ((place - aim) * left).sum(1), tau, until, MOST[j], m['v_max'], know - over_, MOST_Z[j], **how)
            over_ = over_ + k['done_z']
        else:
            P, k = corrected(P, ((place - aim) * left).sum(1), tau, until, MOST[j], m['v_max'])
        aim = aim + k['done'][:, None] * left
        notes.append(k | dict(cam=cam, why=why, place=place, apart=apart))
    return P, dict(first=P0, aim=aim, left=left, steps=notes, over=over_, know=know)


def trial(w, way, **o):
    """-> judged in the true world, with the notes of the robot and what the truth says about them."""
    o = SET | o
    z, top = w.lidar(o['lidar'])
    tape = []

    def looks(P, t, j):
        q, x = w.pictures(P, t, j, o)
        tape.append(q | x)
        return q
    P, k = drive(w.c, w.s, z, top, way, looks)
    return P, k | dict(z=z, top=top, tape=tape)


def result(w, P, k):
    """[B] each. The truth judges."""
    j = ES.judge(P, w.s, w.c.field)
    off = lambda q: 1000 * ((q - w.s['obj'][:, :2]) * k['left']).sum(1)
    near = DR.near(j)
    r = dict(said=j['said'].double() * ~near, touched=j['touched'] & P['fine'], near=near, fine=P['fine'], off=off(k['aim']), first_off=off(k['z'][0]), good_way=j['good_way'], exit_missed=j['exit_missed_mm'], clear=j['clear'], board=j['board'])
    for i, q in enumerate(k['steps']):
        r |= {f'cam{i + 1}': q['cam'], f'done{i + 1}': 1000 * q['done'], f'at_most{i + 1}': q['at_most'], f'limits{i + 1}': q['by_the_limits'], f'why{i + 1}': q['why'], f'place_off{i + 1}': off(q['place'])}
    return r


def put(r, w):
    """Shares in %: all starts for the grasp, allowed plans for the errors."""
    f = r['fine']
    a = r['off'][f].abs().double()
    o = dict(grasp=100 * float(r['said'].mean()), touched=pct(r['touched']), good_way=pct(r['good_way']), board_near=pct(r['near']), allowed=pct(f), within={str(x): pct(a <= x) for x in (4, 5, 7.5, 10, 15)}, off_50_90_95_99_mm=[float(x) for x in a.quantile(torch.tensor([.5, .9, .95, .99], device=DEV, dtype=DT))])
    for k in ('cam1', 'cam2', 'at_most1', 'at_most2', 'limits1', 'limits2'):
        if k in r:
            o[k] = pct(r[k][f])
    if 'cam1' in r:
        n = r['cam1'].long() + r['cam2'].long()
        o['pictures_used'] = [pct((n == i)[f]) for i in range(3)]
    return o


def paired(a, b, w):
    """a - b for the same starts and errors: mean over the draws per start, then the 95 % interval over the starts, points."""
    m = lambda x: x.double().view(-1, w.n).mean(0)
    return {k: FI.est(m(f(a)) - m(f(b))) for k, f in dict(grasp=lambda r: r['said'], touched=lambda r: r['touched'], within_4=lambda r: (r['off'].abs() <= 4) & r['fine'], within_10=lambda r: (r['off'].abs() <= 10) & r['fine']).items()}


def study(part):
    """8 sets of errors for each of the 256 starts."""
    part, w = int(part), World(draws=8)
    out = dict(note=__doc__, set=SET, camera_95=CAM95, lidar_95=DR.GRADES, rows={})
    R = lambda way, w=w, **o: result(w, *trial(w, way, **o))
    L = R('L')
    def row(n, r, base=L, w=w, show=True):
        out['rows'][n] = put(r, w) | (dict(against_LiDAR=paired(r, base, w)) if base is not None else {})
        if show:
            q = out['rows'][n]
            print(n, {k: round(q[k], 1) for k in ('grasp', 'touched')}, [round(x) for x in q['within'].values()], [round(x, 1) for x in q['off_50_90_95_99_mm']], [round(x) for x in q.get('pictures_used', [])], {k: [round(y, 1) for y in x] for k, x in q.get('against_LiDAR', {}).items()}, flush=True)
    if part == 0:
        true = result(w, w_true(w), dict(aim=w.s['obj'][:, :2], left=across(w.c.P0)[w.i], z=w.s['obj'][None, :, :2], steps=[]))
        row('no error', true, None), row('no correction', R(''), None), row('LiDAR', L, None), row('picture or LiDAR', R('C'))
        v = World(draws=8, redrawn=True)
        b = R('L', v)
        row('errors drawn anew: no correction', R('', v), None, v), row('errors drawn anew: LiDAR', b, None, v), row('errors drawn anew: picture or LiDAR', R('C', v), b, v)
        for g in ('good', 'rough'):
            b = R('L', lidar=g)
            row(f'LiDAR {g}', b, None), row(f'LiDAR {g}, picture usual', R('C', lidar=g), b), row(f'LiDAR {g}, picture {g}', R('C', lidar=g, grade=g), b)
        row('picture good', R('C', grade='good')), row('picture rough', R('C', grade='rough'))
        r = R('C')
        al, d = w.c.P0['alpha'].abs()[w.i] / D, 1000 * w.s['d']
        out['groups'] = {n: dict(motions=int(m.sum()), picture=100 * float(r['said'][m].mean()), LiDAR=100 * float(L['said'][m].mean()), touched=[pct(r['touched'][m]), pct(L['touched'][m])], within_10=[pct((x['off'].abs() <= 10)[m]) for x in (r, L)], pictures_used=[pct((r['cam1'].long() + r['cam2'].long() == i)[m]) for i in range(3)]) for n, m in {**{f'alpha {a} .. {b}': r['fine'] & (al >= a) & (al < b) for a, b in ((0, 15), (15, 30), (30, 45), (45, 51))}, 'diameter < 35': r['fine'] & (d < 35), **{f'{i} pictures used': r['fine'] & (r['cam1'].long() + r['cam2'].long() == i) for i in range(3)}}.items()}
        out['why_not'] = {f'correction {i}': {n: pct((r[f'why{i}'] == j)[r['fine']]) for j, n in enumerate(('used', 'not seen or not detected', 'at the border', 'width does not fit'))} for i in (1, 2)}
        # how wrong was the view along the plan without error?
        P, k = trial(w, 'C')
        z0 = {q: (x[w.i] if torch.is_tensor(x) else [y[w.i] for y in x] if q == 'R' else x) for q, x in w.c.P0.items() if q in ('R', 'tg')}
        out['view'] = {}
        for i, tau in enumerate(TAUS):
            a, b = k['tape'][i]['seen'][:, 0], w.pictures(z0, z0['tg'] - tau, i + 1, SET)[1]['seen'][:, 0]
            out['view'][str(tau)] = dict(own_way=pct(a), way_without_error=pct(b), not_the_same=pct(a != b))
        print(FI.shown(out['groups'], 1)), print(FI.shown(out['why_not'], 1)), print(FI.shown(out['view'], 1))
    if part == 1:
        for px in (0, 1, 2, 3, 5, 10):
            for ms in (0, 33, 50, 100, 150):
                row(f'{px} px, {ms} ms', R('C', pixel=float(px), latency=ms / 1000))
    if part == 2:
        for a in (100, 95, 90, 80, 50):
            row(f'detected {a} %', R('C', rate=a / 100))
        for b in (.1, .2, .3, .5):
            row(f'no detection for {b} s', R('C', burst=b))
        for h in (0, .05, .1, .15, .2, .3):
            row(f'{100 * h:.0f} % of the width hidden', R('C', hidden=h))
        for j in (0, 5, 10, 20):
            row(f'time stamp jitter {j} ms', R('C', jitter=j / 1000))
        row('poor: 10 px, 150 ms, 80 %, 20 % hidden', R('C', pixel=10., latency=.15, rate=.8, hidden=.2))
    save(f'study_{part}', out)


def w_true(w):
    P = w.c.P0
    return {q: ([y[w.i] for y in x] if q == 'R' else x[w.i] if torch.is_tensor(x) and x.dim() and len(x) == w.n else x) for q, x in P.items()}


# ------------------------------------------------------------------ the corrected ways themselves
def peaks(P, v_max, a=None, b=None):
    """Largest share of the limits [B, 3, 4]: speed, acceleration, jerk x level, height, yaw, pitch; between the times a and b [B]."""
    import motion as M
    t = (torch.arange(1, P['R'][0].shape[1] + 1, device=DEV) * .01)[None]
    on = t <= P['ticks'][:, None] * .01
    if a is not None:
        on = on & (t >= a[:, None]) & (t <= b[:, None])
    lim = M.limits(v_max)
    return torch.stack([(M.groups(x) * on[..., None] / lim[:, i, None]).amax(1) for i, x in enumerate(P['R'][1:])], 1)


def audit(draws=8):
    """Is the corrected way still a way? Every allowed plan is counted, also one over the limits."""
    w, out = World(draws=draws), {}
    q3 = lambda x: [float(y) for y in x.double().quantile(torch.tensor([.5, .95, 1.], device=DEV, dtype=DT))]
    for way in 'LC':
        P, k = trial(w, way)
        P0, f, v, r = k['first'], P['fine'], w.s['v_max'], result(w, P, k)
        r0 = result(w, P0, k | dict(aim=k['z'][0], steps=[]))
        R, R0, on = P['R'], P0['R'], (torch.arange(2, P['R'][0].shape[1] + 1, device=DEV)[None] <= P['ticks'][:, None])[..., None]
        step = lambda Q, i: (((Q[i][:, 1:] - Q[i][:, :-1]) - .005 * (Q[i + 1][:, 1:] + Q[i + 1][:, :-1])).abs() * on)[..., :2].amax((1, 2))      # what is left when the change is explained by the next derivative
        a, a0 = peaks(P, v), peaks(P0, v)
        tg = P['tg']
        names = [f'{x}, {y}' for x in ('speed', 'acceleration', 'jerk') for y in ('level', 'height', 'yaw', 'pitch')]
        at_ = lambda Q: [x[:, 0] for x in WR.at(Q, Q['tg'][:, None])]
        (p1, v1), (p0, v0) = at_(P), at_(P0)
        e, n = P['ticks'] - 1, torch.arange(w.B, device=DEV)
        moved = (R[0] - R0[0])[..., :2].norm(dim=-1)
        o = out[way] = dict(allowed=int(f.sum()), over_the_limits=int((a.amax((1, 2)) > 1.001)[f].sum()), over_before=int((a0.amax((1, 2)) > 1.001)[f].sum()), share_of_the_limits={m: dict(after=q3(a.flatten(1)[f][:, i]), before=q3(a0.flatten(1)[f][:, i])) for i, m in enumerate(names)},
                            jumps=dict(place_mm=[1000 * float(step(x, 0)[f].max()) for x in (R, R0)], speed_m_s=[float(step(x, 1)[f].max()) for x in (R, R0)], acceleration_from_tick_to_tick=[float(((x[2][:, 1:] - x[2][:, :-1]).abs() * on)[..., :2].amax((1, 2))[f].max()) for x in (R, R0)]),
                            jerk_level_within_20_ms_of={n_: dict(after=q3(peaks(P, v, t - .02, t + .02)[f][:, 2, 0]), before=q3(peaks(P0, v, t - .02, t + .02)[f][:, 2, 0])) for n_, t in (('begin of the first', tg - 1.), ('between the two', tg - .5), ('end of the second', tg - .05), ('way back begins', tg + .25))},
                            grasp=dict(time_s=float((P['tg'] - P0['tg'])[f].abs().max()), speed_m_s=float((v1 - v0)[f][:, :3].norm(dim=-1).max()), height_mm=1000 * float((p1 - p0)[f][:, 2].abs().max()), yaw_pitch_deg=float((p1 - p0)[f][:, 3:].abs().max()) / D),
                            largest_shift_of_the_way_mm=q3(1000 * moved.amax(1)[f]), clearance_to_the_board_change_mm=q3((r['clear'] - r0['clear'])[f].abs()), board_hit=[pct((x['board'] > 1)[f]) for x in (r, r0)],
                            exit=dict(missed_mm=q3(r['exit_missed'][f]), before=q3(r0['exit_missed'][f]), end_of_the_way_moved_mm=float(1000 * moved[n, e][f].max())), good_way=[pct(x['good_way']) for x in (r, r0)],
                            asked_mm=[q3(1000 * s_['asked'][f].abs()) for s_ in k['steps']], cut_by_the_most=[pct(s_['at_most'][f]) for s_ in k['steps']], cut_by_the_limits=[pct(s_['by_the_limits'][f]) for s_ in k['steps']], left_over_mm=q3(r['off'][f].abs()))
        print(way, FI.shown(o, 3))
    one = World(n=1, draws=1)
    z, top = one.lidar()
    P, k = trial(one, 'C')
    q = k['tape'][1]
    est = dict(top=top, d=one.s['d'], h=one.s['h'])

    def clock(fn):
        t = []
        for _ in range(25):
            torch.cuda.synchronize()
            a = time.time()
            fn()
            torch.cuda.synchronize()
            t.append(1000 * (time.time() - a))
        return [float(x) for x in torch.tensor(t[5:]).quantile(torch.tensor([.5, 1.]))]
    out['milliseconds_50_max'] = dict(place_from_the_box=clock(lambda: seen_by(k['first'], est, z[2], q)), curve_with_limits=clock(lambda: corrected(k['first'], torch.full((1,), .01, device=DEV), .5, .05, .02, one.s['v_max'])))
    print(out['milliseconds_50_max'])
    save('audit', out)


# ------------------------------------------------------------------ physics: once, 4 x 256
SETS = ('A no correction', 'B LiDAR', 'C picture or LiDAR', 'D no error')


def plans():
    f = F.CACHE / 'loop_plans.pt'
    if f.exists():
        return print('PLANS done before')
    w = World()
    out = dict(sets={}, expected={}, set=SET, camera_95=CAM95)
    for n, way in zip(SETS, ('', 'L', 'C', None)):
        P, k = (w_true(w), dict(aim=w.s['obj'][:, :2], left=across(w.c.P0), z=w.s['obj'][None, :, :2], steps=[])) if way is None else trial(w, way)
        r = result(w, P, k)
        a = peaks(P, w.s['v_max'])
        out['expected'][n] = {h: x.cpu() for h, x in r.items()} | dict(share_acceleration=a[:, 1].amax(1).cpu(), share_jerk=a[:, 2].amax(1).cpu())
        out['sets'][n] = dict(motion={h: y.cpu() for h, y in zip(('pref', 'vref', 'aref', 'jref'), P['R'])}, ticks=P['ticks'].cpu(), t_grasp=P['tg'].cpu(), scene={h: y.cpu() for h, y in w.s.items() if torch.is_tensor(y) and y.dim() and len(y) == N}, action=P['x'].cpu(), kind=P['kind'].cpu(), some=P['fine'].cpu(), form=w.c.form, alpha=P['alpha'].cpu())
    FI.store(out, f)
    print('PLANS', {k: int(q['some'].sum()) for k, q in out['sets'].items()}, {k: round(100 * float(x['said'].mean()), 1) for k, x in out['expected'].items()})


def phys():
    f = F.CACHE / 'loop_phys.pt'
    if f.exists():
        return print('PHYS done before')
    from ee_grasp_field import sim as S
    from .train import World as Sim
    C = torch.load(F.CACHE / 'loop_plans.pt', weights_only=False)['sets']
    s, R, ticks = FI.joined(C.values())
    assert len(s['top']) == 4 * N
    t = time.time()
    w = Sim(s)
    note = ND.Notes(w.back)
    w.series = torch.arange(len(s['top']), device=DEV)
    j = w.run(s, R, ticks)
    X = note.stacked()
    assert X['touch'].shape[1] == w.kept['p'].shape[1]
    assert all(bool(torch.isfinite(w.kept[k].float()).all()) for k in ('p', 'v', 'q', 'obj')), 'numbers of the simulator that are not finite'
    FI.store({q: dict(judged={k: v[a].cpu() for k, v in j.items()}, grip=F.GRIP, series={k: v[a].clone() for k, v in w.kept.items() if torch.is_tensor(v)}, notes={k: v[a].clone() for k, v in X.items()}) for h, q in enumerate(C) for a in [slice(N * h, N * (h + 1))]}, f)
    print('PHYS', len(s['top']), 'motions, seconds', {k: round(v) for k, v in w.seconds.items()}, 'all', round(time.time() - t), 'GPU GB', round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), flush=True)
    S.leave()


def table():
    Z, Y = (torch.load(F.CACHE / f'loop_{k}.pt', map_location='cpu', weights_only=False) for k in ('plans', 'phys'))
    O, out = {}, dict(note='V8, E1, starts 0 .. 255, one set of errors. Shares in % with Wilson 95 %, not allowed plans count as failed; differences for the same starts, points with half of the 95 % interval', set=Z['set'], rows={}, differences={}, groups={})
    for k, c in Z['sets'].items():
        o, n = FI.judged(c, Y[k])
        q, e = ND.contact(c, Y[k]), Z['expected'][k]
        o |= {h: x for h, x in q.items() if x.dtype == torch.bool} | {f'pushed_{x}': q['moved_before_mm'] > x for x in (2, 5, 10)}
        O[k], r = o, o['ran']
        fin = lambda x: FI.shown(ND.q3(x[r & torch.isfinite(x)].float(), 2))
        out['rows'][k] = dict(shares={h: FI.wilson(o[h]) for h in ND.SHARES if h in o}, pushed_mm=fin(q['moved_before_mm']), most_pushed_mm=float(q['moved_before_mm'][r].max()), sunk_mm=fin(n['sunk']), largest_acceleration_share=fin(e['share_acceleration']), largest_jerk_share=fin(e['share_jerk']), left_over_mm=[float(x) for x in e['off'][r].abs().quantile(torch.tensor([.5, .95, 1.]))], within_10=pct((e['off'].abs() <= 10)[r]), expected_grasp=100 * float(e['said'].mean()), expected_touched=pct(e['touched']))
        if 'done1' in e:
            out['rows'][k] |= dict(shift_mm=[fin(e[f'done{i}'].abs()) for i in (1, 2)], camera_used=[pct(e[f'cam{i}'][r]) for i in (1, 2)], fallback_to_LiDAR=[pct(~e[f'cam{i}'][r]) for i in (1, 2)], cut=[pct((e[f'at_most{i}'] | e[f'limits{i}'])[r]) for i in (1, 2)])
    A, B, C, D_ = (O[k] for k in SETS)
    diff = lambda a, b, h, m=slice(None): FI.est((a[h].float() - b[h].float())[m])
    for n, a, b in (('C - B', C, B), ('C - A', C, A), ('B - A', B, A), ('C - D', C, D_), ('B - D', B, D_), ('A - D', A, D_)):
        out['differences'][n] = {h: diff(a, b, h) for h in ND.SHARES if h in a}
    e, c = Z['expected'][SETS[2]], Z['sets'][SETS[3]]
    u = e['cam1'].long() + e['cam2'].long()
    al, d = c['alpha'].abs() / D, 1000 * c['scene']['d']
    keys = ('grasp', 'taken_in', 'held_to_the_exit', 'contact_before', 'pushed_2', 'main')
    for n, m in {'both pictures used': u == 2, 'one picture used': u == 1, 'no picture used': u == 0, 'alpha >= 45': al >= 45, 'alpha < 30': al < 30, 'diameter < 35': d < 35}.items():
        out['groups'][n] = dict(starts=int(m.sum()), **{k: {h: FI.wilson(O[k][h][m]) for h in keys} for k in SETS}, C_minus_B={h: diff(C, B, h, m) for h in keys})
    out['discordant_C_B'] = {h: [int((C[h] & ~B[h]).sum()), int((B[h] & ~C[h]).sum())] for h in keys}
    FI.store(O, F.CACHE / 'loop_rows.pt')
    save('physics', out)
    for k, x in out['rows'].items():
        print(k, {h: [round(y, 1) for y in v] for h, v in x['shares'].items()}, {h: FI.shown(v, 1) for h, v in x.items() if h != 'shares'})
    for k, x in out['differences'].items():
        print(k, {h: [round(y, 1) for y in v] for h, v in x.items()})
    for k, x in out['groups'].items():
        print(k, x['starts'], {q[0]: {h: round(v[0]) for h, v in x[q].items()} for q in SETS}, {h: [round(y, 1) for y in v] for h, v in x['C_minus_B'].items()})
    print(out['discordant_C_B'])


def why():
    """Looked up AFTER the trials, no new ones: what is left of the loss? Errors ALONG the travel (never corrected) and across it, in the stored trials; and by geometry, 8 sets of errors, what it would bring to take parts of the error away (not a method: the truth is used)."""
    Z, O = (torch.load(F.CACHE / f'loop_{k}.pt', map_location='cpu', weights_only=False) for k in ('plans', 'rows'))
    out = dict(note=why.__doc__, trials={}, geometry={})
    w = World()
    z, _ = w.lidar()
    P, k = trial(w, '')
    go = -ND.left(k['left'])
    along = (1000 * ((z[0] - w.s['obj'][:, :2]) * go).sum(1)).cpu()
    for n in SETS[1:3]:
        o, e = O[n], Z['expected'][n]
        x, r = e['off'].abs(), o['ran']
        out['trials'][n] = {f'{a}: {b} .. {c} mm': dict(motions=int(m.sum()), not_grasped=int((m & ~o['grasp']).sum()), fell=int((m & o['fell']).sum()), touched=int((m & o['contact_before']).sum()), no_beam=int((m & ~o['beam']).sum())) for a, v in (('across', x), ('along', along.abs())) for b, c in ((0, 5), (5, 10), (10, 15), (15, 30), (30, 200)) for m in [r & (v >= b) & (v < c)]}
        both = r & (x < 10)
        out['trials'][n]['across < 10'] = {f'along {b} .. {c} mm': [int((both & (along.abs() >= b) & (along.abs() < c)).sum()), int((both & (along.abs() >= b) & (along.abs() < c) & ~o['grasp']).sum())] for b, c in ((0, 15), (15, 30), (30, 200))}
        out['trials'][n]['least_at_most_reached'] = dict(motions=int((r & (e['at_most1'] | e['at_most2'])).sum()), not_grasped=int((r & (e['at_most1'] | e['at_most2']) & ~o['grasp']).sum()))
    w = World(draws=8)
    z, top = w.lidar()
    true = w.s['obj'][:, :2]
    go = (ND.unit(w.c.P0['grasp'][:, 3] + w.c.P0['alpha']))[w.i]
    al, ac = (((z - true) * u).sum(-1, keepdim=True) * u for u in (go, ND.left(go)))
    sees = lambda P, t, j: w.pictures(P, t, j, SET)[0]
    for n, (Z_, tp) in {'as it is': (z, top), 'no error along': (true + ac, top), 'first plan: no error across': (torch.cat((true[None] + al[:1], z[1:])), top), 'first plan without error, corrections as they are': (torch.cat((true[None], z[1:])), top), 'corrections without error': (torch.cat((z[:1], true[None].expand(2, -1, -1))), top), 'board without error': (z, w.s['top'])}.items():
        for way in 'LC':
            r = result(w, *(lambda P, k: (P, k | dict(z=Z_)))(*drive(w.c, w.s, Z_, tp, way, sees)))
            q = put(r, w)
            out['geometry'][f'{n}, {way}'] = {h: q[h] for h in ('grasp', 'touched', 'within', 'board_near', 'allowed')}
            print(n, way, FI.shown(out['geometry'][f'{n}, {way}'], 1), flush=True)
    a = (1000 * al[0].norm(dim=-1))[...].double()
    out['first_error_along_50_95_99_mm'] = [float(x) for x in a.quantile(torch.tensor([.5, .95, .99], device=DEV, dtype=DT))]
    save('why', out)
    print(out['first_error_along_50_95_99_mm'])
    for n, x in out['trials'].items():
        print(n, json.dumps(x))


def figure():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'Noto Sans CJK JP', 'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#898781', 'axes.grid': True, 'grid.color': '#e1e0d9', 'grid.linewidth': .6, 'axes.axisbelow': True, 'figure.facecolor': '#fcfcfb', 'axes.facecolor': '#fcfcfb'})
    d = json.load(open(F.RESULTS / 'loop_physics.json'))
    fig, ax = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw=dict(width_ratios=(1.55, 1)))
    keys = {'grasp': '把持', 'taken_in': '正常な取り込み', 'main': '従来の主評価', 'contact_before': 'IR反応前\nの接触', 'pushed_2': '2 mm超の\n押し出し', 'fell': '落下'}
    a = ax[0]
    for i, (k, n, c) in enumerate(zip(SETS, ('A 補正なし', 'B LiDARで2回補正', 'C 画像＋LiDARで2回補正', 'D 誤差なし'), ('#898781', '#2a78d6', '#eb6834', '#1baf7a'))):
        v = [d['rows'][k]['shares'][h] for h in keys]
        x = [j + (i - 1.5) * .2 for j in range(len(keys))]
        a.bar(x, [q[0] for q in v], width=.18, color=c, label=n)
        a.errorbar(x, [q[0] for q in v], yerr=[[max(q[0] - q[1], 0) for q in v], [max(q[2] - q[0], 0) for q in v]], fmt='none', ecolor='#52514e', lw=.9)
        for u, q in zip(x, v):
            a.text(u, q[2] + 1.2, f'{q[0]:.0f}', ha='center', fontsize=8, color='#0b0b0b')
    a.set_xticks(range(len(keys)), keys.values()), a.grid(axis='x', visible=False)
    a.set(ylim=(0, 118), ylabel='割合 [%]（棒の線は95 %区間）', title='物理試行 256条件 × 4方式'), a.legend(frameon=False, ncol=4, loc='upper center', fontsize=9, columnspacing=1.2)
    a = ax[1]
    q = [d['differences']['C - B'][h] for h in keys]
    y = range(len(keys))
    a.axvline(0, color='#52514e', lw=1)
    a.errorbar([v[0] for v in q], y, xerr=[v[1] for v in q], fmt='o', ms=8, color='#eb6834', lw=2)
    for i, v in enumerate(q):
        a.text(v[0], i - .2, f'{v[0]:+.1f} ± {v[1]:.1f}', ha='center', va='bottom', fontsize=9, color='#0b0b0b')
    a.set_yticks(y, keys.values()), a.set(ylim=(len(keys) - .5, -.7), xlim=(-14, 11), xlabel='C − B、同じ開始条件の差 [ポイント]', title='カメラを足した効果')
    fig.tight_layout(w_pad=2)
    fig.savefig(F.RESULTS / 'figures' / 'loop.png', dpi=140)


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
