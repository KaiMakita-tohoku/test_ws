"""From recordings to numbers. numpy and scipy, no ROS. Results: OUT/KIND.json (everything), OUT/KIND.csv, OUT/KIND.png.

  python3 -m lidar_static.analyse mounting REC .. --out DIR
  python3 -m lidar_static.analyse height   REC .. --out DIR [--pose DIR/mounting.json]
  python3 -m lidar_static.analyse distance REC .. --out DIR [--pose ..]
  python3 -m lidar_static.analyse cylinder REC .. --out DIR [--pose ..]

What counts as one measurement: points of the same moment share errors, so they are never counted one by one. Windows of a given time inside a recording give the random part; recordings in which everything was set up again give the spread of what is constant within one. Uncertainty of a mean: from the recordings."""
import argparse
import csv
import json
import math
import pathlib
import sys

import numpy as np
from scipy import optimize, special, stats

from . import data as DA
from . import geometry as GE
from .check import cut

D, NotEnough = GE.D, GE.NotEnough
WINDOWS = (.1, .25, .5, 1., 2., 5.)                                          # s


# ------------------------------------------------------------------ statistics
def summary(groups, failed=0, sd_truth=None):
    """groups: for each recording the errors of its windows (independent recordings of one condition) -> numbers in the unit that came in. A number that the data cannot give is None, with the reason in `missing`."""
    groups = [np.asarray(g, float) for g in groups if len(g)]
    e, n = np.concatenate(groups) if groups else np.zeros(0), sum(len(g) for g in groups)
    o = dict(recordings=len(groups), windows=n, failed_share=failed / max(n + failed, 1), missing={})
    lack = lambda k, why: o.__setitem__(k, None) or o['missing'].__setitem__(k, why)
    for k, f in dict(mean=np.mean, median=np.median, rmse=lambda x: math.sqrt(np.mean(x ** 2))).items():
        o[k] = float(f(e)) if n else lack(k, 'no window')
    o['sd'] = float(e.std(ddof=1)) if n > 1 else lack('sd', 'one window')
    for q, need in ((50, 2), (90, 10), (95, 20), (99, 100)):
        o[f'abs{q}'] = float(np.quantile(np.abs(e), q / 100)) if n >= need else lack(f'abs{q}', f'{n} windows, {need} needed')
    w = [g.var(ddof=1) for g in groups if len(g) > 1]
    o['random_sd'] = float(math.sqrt(np.mean(w))) if w else lack('random_sd', 'no recording with two windows')
    m = np.array([g.mean() for g in groups])
    o['of_recordings'] = [float(x) for x in m]
    if len(m) > 1:
        o['between_sd'] = float(m.std(ddof=1))
        o['mean_u95'] = float(stats.t.ppf(.975, len(m) - 1) * o['between_sd'] / math.sqrt(len(m)))      # of the systematic error, without the reference
    else:
        lack('between_sd', 'one recording: set up again and record again'), lack('mean_u95', 'one recording')
    o['reference_sd'] = sd_truth
    return o


def windows(t, seconds, length):
    """[(from, to)] that do not overlap and lie whole in the recording."""
    return [(i * length, (i + 1) * length) for i in range(int((seconds + 1e-6) / length))]


def same(recs):
    """Calibration and check must be different data: same points under two names count as the same."""
    role = {}
    for r in recs:
        role.setdefault(r.meta['sha256'], set()).add(r.condition['role'])
    if any(len(x) > 1 for x in role.values()):
        raise ValueError('the same recording is used for calibration and for validation')
    by = {}
    for r in recs:
        by.setdefault(r.condition['setup'], set()).add(r.condition['role'])
    both = [k for k, x in by.items() if len(x) > 1]
    if both:
        raise ValueError(f'setups {both} are used for calibration and for validation: the same error of the reference would be in both')


def driver(rec):
    e = rec.extrinsics()
    if e:
        raise ValueError(f'{rec.name}: the driver had a mounting entered ({e}); the points are not those of the sensor')
    return [f'{rec.name}: settings of the driver not stored, a turned cloud cannot be excluded'] if e is None else []


def view(rec, pose=None):
    """T of a recording: calibrated pose, else nominal with its own floor."""
    T, floor, spin, rest = GE.start(rec.p)
    return (pose if pose is not None else T), floor, spin, rest


# ------------------------------------------------------------------ mounting
NAMES = ('mount_roll', 'mount_pitch', 'mount_yaw', 'mount_x', 'mount_y', 'mount_z')
SCALE = np.array([D, D, D, .01, .01, .01])                                   # what counts as equally large: 1 deg, 10 mm
OUT = np.array([1 / D, 1 / D, 1 / D, 1e3, 1e3, 1e3])


class Plane:
    """Reference in V: n . p = d, e, f directions in it, `inside` the part that is used."""

    def __init__(self, name, n, at, e, f, half, sd_off, sd_e, sd_f, border=.06):
        self.name, self.n, self.at, self.e, self.f, self.half, self.sd, self.border = name, *(np.asarray(x, float) for x in (n, at, e, f)), half, (sd_off, sd_e, sd_f), border

    def inside(self, v, gate):
        q = v - self.at
        return (np.abs(q @ self.n) < gate) & (np.abs(q @ self.e) < self.half[0] - self.border) & (np.abs(q @ self.f) < self.half[1] - self.border)


def references(c):
    """Floor and the upright boards of a condition. A board: its two lower ends on the floor marks, upright by spirit level."""
    tr = c['truth']
    P = [Plane('floor', (0, 0, 1), (0, 0, 0), (1, 0, 0), (0, 1, 0), (3.5, 3.5), tr.get('floor_sd_mm', 1.) / 1000, .03 * D, .03 * D)]
    for b in tr['planes']:
        A, B = (np.array([*q, 0.]) for q in b['ends_m'])
        l = np.linalg.norm(B - A)
        if l < .2:
            raise ValueError(f'board {b["name"]}: ends closer than 0.2 m')
        e, z = (B - A) / l, np.array([0, 0, 1.])
        n, s = np.cross(e, z), b['sd_mm'] / 1000
        at = (A + B) / 2 + z * (b['low_m'] + b['high_m']) / 2
        P.append(Plane(b['name'], n, at, e, z, (l / 2, (b['high_m'] - b['low_m']) / 2), math.hypot(s / math.sqrt(2), b['sd_upright_deg'] * D * at[2]), s * math.sqrt(2) / l, b['sd_upright_deg'] * D))
    return P


def patch(rec, T, P, gate, blocks=8):
    """One reference as seen: the plane through its points (in S), middle of the points, and the spread over `blocks` pieces of the recording."""
    v = GE.apply(T, rec.p)
    m = P.inside(v, gate)
    R, t = T
    n0 = R.T @ P.n
    d0 = float(P.n @ P.at - P.n @ t)
    if d0 < 0:
        n0, d0 = -n0, -d0
    p = rec.p[m]
    f = GE.fit_plane(p, (n0, d0), gate=gate, least=100)
    q, parts, tm = f['n'] / f['d'], [], rec.t[m]
    for i in range(blocks):
        k = (tm >= rec.seconds * i / blocks) & (tm < rec.seconds * (i + 1) / blocks)
        try:
            g = GE.fit_plane(p[k], (f['n'], f['d']), gate=gate, least=30)
            parts.append(g['n'] / g['d'])
        except NotEnough:
            pass
    cov = f['cov']
    if len(parts) >= 4:
        C = np.cov(np.array(parts).T) / len(parts)
        cov = cov * max(1., float(np.trace(np.linalg.solve(f['cov'], C))) / 3)  # larger when neighbouring points err together
    return dict(q=q, cov=cov, middle=p[f['keep']].mean(0), points=f['points'], blocks=len(parts), P=P, rec=rec)


def seen(o, T):
    """What a patch says under T: distance of its middle from the reference [m], tilt along e and f [rad]; derivative by (turn about the sensor, shift); covariance from the points."""
    R, t = T
    P = o['P']

    def h(q, w=np.zeros(3), s=np.zeros(3)):
        n = R @ (q / np.linalg.norm(q))
        n = n + np.cross(w, n)
        n = n * np.sign(n @ P.n)
        u = o['middle'] / np.linalg.norm(o['middle'])
        m = R @ (u / (q @ u))
        m = m + np.cross(w, m) + t + s
        return np.array([P.n @ (m - P.at), -(n @ P.e) / (n @ P.n), -(n @ P.f) / (n @ P.n)])
    y, J, K = h(o['q']), np.zeros((3, 6)), np.zeros((3, 3))
    for i in range(3):
        d = np.eye(3)[i] * 1e-6
        J[:, i], J[:, i + 3] = (h(o['q'], w=d) - h(o['q'], w=-d)) / 2e-6, (h(o['q'], s=d) - h(o['q'], s=-d)) / 2e-6
        K[:, i] = (h(o['q'] + d) - h(o['q'] - d)) / 2e-6
    return y, J, K @ o['cov'] @ K.T


def solve(recs, T):
    """Pose from all references of some recordings. Directions that nothing fixes are found from the information, not guessed: a parameter that takes part in one is None."""
    for gate in (.20, .08, .05, .05):
        L, none = [], []
        for r in recs:
            for P in references(r.condition):
                try:
                    L.append(patch(r, T, P, gate))
                except NotEnough as x:
                    none.append(f'{r.name}, {P.name}: {x}')
        if not L:
            raise NotEnough('no reference seen: ' + '; '.join(none))
        y, J, C = zip(*(seen(o, T) for o in L))
        y, J, n = np.concatenate(y), np.concatenate(J), 3 * len(L)
        Cr, Ct = np.zeros((n, n)), np.zeros((n, n))
        who = [('floor',) if o['P'].name == 'floor' else (o['rec'].condition['setup'], o['P'].name) for o in L]
        for i, o in enumerate(L):
            Cr[3 * i:3 * i + 3, 3 * i:3 * i + 3] = C[i]
            for j, q in enumerate(L):
                if who[i] == who[j]:                                         # the same board not moved in between: the same error of the reference
                    Ct[3 * i:3 * i + 3, 3 * j:3 * j + 3] = np.diag(np.square(o['P'].sd))
        W = np.linalg.inv(Cr + Ct + 1e-14 * np.eye(n))
        Js = J * SCALE
        val, vec = np.linalg.eigh(Js.T @ W @ Js)
        loose = val < 1 / 5. ** 2                                            # not known to 5 deg or 50 mm
        Hinv = (vec[:, ~loose] / val[~loose]) @ vec[:, ~loose].T
        A = -SCALE[:, None] * (Hinv @ Js.T @ W)
        x = A @ y
        free = np.abs(vec[:, loose]).max(1) > .02 if loose.any() else np.zeros(6, bool)
        T = GE.turn(x[:3]) @ T[0], T[1] + x[3:]
    return dict(T=T, free=free, loose=vec[:, loose], random=A @ Cr @ A.T, reference=A @ Ct @ A.T, patches=L, not_used=none)


def frame_error(recs):
    """sd of the marked frame V itself (yaw, x, y), which no number of boards can take away."""
    F = [r.condition['truth']['frame'] for r in recs]
    return np.array([0, 0, max(f['sd_yaw_deg'] for f in F) * D, max(f['sd_x_mm'] for f in F) / 1000, max(f['sd_y_mm'] for f in F) / 1000, 0])


def difference(T, N):
    """T against N: turn about the axes of V (roll, pitch, yaw) and shift [deg, mm]."""
    Q = T[0] @ N[0].T
    return np.array([*GE.to_rpy(Q), *(T[1] - N[1])]) * OUT


def residuals(L, T):
    """Distance [mm] and tilt [deg] of every reference under T."""
    return [dict(recording=o['rec'].name, reference=o['P'].name, distance_mm=1000 * y[0], tilt_deg=[y[1] / D, y[2] / D], points=o['points']) for o in L for y in [seen(o, T)[0]]]


def worst(R):
    return dict(distance_rms_mm=math.sqrt(np.mean([r['distance_mm'] ** 2 for r in R])), distance_max_mm=max(abs(r['distance_mm']) for r in R), tilt_rms_deg=math.sqrt(np.mean(np.square([r['tilt_deg'] for r in R]))), tilt_max_deg=float(np.abs([r['tilt_deg'] for r in R]).max()))


def mounting(recs, _pose=None):
    same(recs)
    notes = [x for r in recs for x in driver(r)]
    cal, val = ([r for r in recs if r.condition['role'] == k] for k in ('calibration', 'validation'))
    if not cal:
        raise ValueError("no recording with role 'calibration'")
    T0, _, spin, rest = view(cal[0])
    for r in recs[1:]:
        if view(r)[2] != spin:
            raise ValueError('the housing was turned between the recordings')
    N, s = GE.nominal(spin), solve(cal, T0)
    frame, free, T = frame_error(cal), s['free'], s['T']
    d = difference(T, N)
    a, b = (np.sqrt(np.diag(s[k])) * OUT for k in ('random', 'reference'))
    b = np.hypot(b, frame * OUT)
    sd = np.hypot(a, b)
    P = {k: dict(unit='deg' if i < 3 else 'mm', determined=not free[i], value=None if free[i] else float(d[i]), sd_random=None if free[i] else float(a[i]), sd_reference=None if free[i] else float(b[i]), u95=None if free[i] else float(1.96 * sd[i])) for i, k in enumerate(NAMES)}
    out = dict(frame='V: floor below the middle of the wheel axle, x ahead, y left', nominal=dict(rpy_deg=(GE.to_rpy(N[0]) / D).tolist(), xyz_m=N[1].tolist(), spin_deg=spin, rest_of_the_spin_deg=rest), parameters=P,
               note='difference from the URDF. roll and pitch contain the tilt of the body on its wheels; x, y, z that of the slides', not_determined=[{k: round(float(v), 2) for k, v in zip(NAMES, q) if abs(v) > .02} for q in s['loose'].T], references_not_used=s['not_used'],
               pose=None if free.any() else dict(R=T[0].tolist(), t=T[1].tolist(), rpy_deg=(GE.to_rpy(T[0]) / D).tolist()))
    tilt = cal[0].condition['truth'].get('body_tilt_deg') or {}
    for k in ('roll', 'pitch'):
        known = tilt.get(k) is not None and tilt.get('sd') is not None and not free[NAMES.index('mount_' + k)]
        out[f'{k}_without_body_tilt'] = dict(value=P['mount_' + k]['value'] - tilt[k], u95=math.hypot(P['mount_' + k]['u95'], 1.96 * tilt['sd'])) if known else None
    own = GE.level(view(cal[0])[1], N)
    out['residuals'] = dict(calibration_before=residuals(s['patches'], N), calibration_after=residuals(s['patches'], T))
    if val:
        try:
            v = solve(val, T)
            out['residuals'] |= dict(validation_before=residuals(v['patches'], N), validation_after=residuals(v['patches'], T))
            e, sv = difference(v['T'], T), np.sqrt(np.diag(v['random'] + v['reference'])) * OUT
            out['validation'] = {k: dict(determined=bool(not (v['free'][i] or free[i])), difference=None if v['free'][i] or free[i] else float(e[i]), u95_of_it=None if v['free'][i] or free[i] else float(1.96 * sv[i])) for i, k in enumerate(NAMES)}
            out['validation_not_used'] = v['not_used']
        except NotEnough as x:
            out['validation'] = None
            notes.append(f'validation: {x}')
    else:
        out['validation'] = None
        notes.append('no validation recording: the quality of the calibration is not checked')
    out['summary'] = {k: worst(v) for k, v in out['residuals'].items() if v}
    out['notes'] = notes
    rows = [dict(data=k, **{a: b for a, b in r.items() if a != 'tilt_deg'}, tilt_e_deg=r['tilt_deg'][0], tilt_f_deg=r['tilt_deg'][1]) for k, v in out['residuals'].items() for r in v]
    return out, rows


# ------------------------------------------------------------------ board above the floor
def upper_end(h, lo, sd0, room=.05):
    """Upper end of an evenly covered strip: h > lo, lo inside the strip. Density: 1 below the end with a soft edge (sd), share `stray` even up to `room` above. The lower end and the thickness are not used. -> end, sd of the edge, stray"""
    def nll(x):
        end, sd, c = x[0], math.exp(x[1]), special.expit(x[2])
        L = end - lo
        if L < .002 or sd > .03:
            return 1e12
        a = special.ndtr((end - h) / sd)
        return -np.log((1 - c) * a / L + c / (L + room) + 1e-300).sum() + .5 * ((x[1] - math.log(sd0)) / .7) ** 2
    first = float(np.quantile(h, .97))
    best = min((optimize.minimize(nll, (first + d, math.log(sd0), -4.), method='Nelder-Mead', options=dict(xatol=1e-6, fatol=1e-4, maxiter=800)) for d in (-.004, .002)), key=lambda r: r.fun)
    return float(best.x[0]), math.exp(best.x[1]), float(special.expit(best.x[2]))


def edge_range(az, rho, grid, width=3 * D):
    """Level range of the side of the board over the azimuth, any outline: in every cell a line through the neighbours, robust. nan where there are too few."""
    out = np.full(len(grid), np.nan)
    for i, g in enumerate(grid):
        m = np.abs(az - g) < width
        if m.sum() < 15 or az[m].min() > g or az[m].max() < g:
            continue
        x, y = az[m] - g, rho[m]
        w = np.ones(len(x))
        for _ in range(6):
            A = np.stack((np.ones_like(x), x), 1)
            c = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)[0]
            e = y - A @ c
            s = max(1.4826 * np.median(np.abs(e)), .003)
            w = np.sqrt(np.clip(1 - (e / (4 * s)) ** 2, 0, None))
        out[i] = c[0]
    return out


def board_once(p, T, region, thickness=None, floor=None, least=60):
    """Height of the upper face above the floor seen in the same points. The upper face itself is hidden while the sensor is lower. The LiDAR knows the angle of a ray (2.6 mm at 1 m) better than its range (20 mm), so each ray is followed to the side of the board, whose place is an average of many: height = height of the sensor + level range of the side x tan(angle up)."""
    floor = floor or GE.find_floor(p)[0]
    T = GE.level(floor, T)
    v = GE.apply(T, p)
    z0, q = T[1][2], v - T[1]
    k = cut(v, region)
    if k.sum() < least:
        raise NotEnough(f'{int(k.sum())} points in the region, {least} needed')
    q = q[k]
    rho, mid = np.hypot(q[:, 0], q[:, 1]), math.atan2(q[:, 1].mean(), q[:, 0].mean())
    az, tan, h = (np.arctan2(q[:, 1], q[:, 0]) - mid + math.pi) % (2 * math.pi) - math.pi, q[:, 2] / rho, z0 + q[:, 2]
    if z0 > np.quantile(h, .9):
        raise NotEnough('the sensor is above the board: this method is for the side seen from below')
    grid = np.arange(az.min(), az.max() + 1.5 * D, 1.5 * D)
    cell = np.clip(np.round((az - grid[0]) / (1.5 * D)).astype(int), 0, len(grid) - 1)
    top = np.full(len(grid), np.nan)
    for i in range(len(grid)):                                               # highest rays of a cell: they meet the side, lower ones the underside further away
        m = np.abs(cell - i) <= 1
        if m.sum() >= 12:
            top[i] = np.quantile(tan[m], .97)
    first = np.abs(tan / top[cell] - 1) * np.abs(top[cell]) * rho < .018
    for step in range(6):
        if first.sum() < least:
            raise NotEnough(f'{int(first.sum())} points on the side of the board, {least} needed')
        R = edge_range(az[first], rho[first], grid)
        r = np.interp(az, grid[np.isfinite(R)], R[np.isfinite(R)], left=np.nan, right=np.nan) if np.isfinite(R).sum() > 1 else np.full(len(az), np.nan)
        up = z0 + r * tan                                                    # height at which the ray meets the side
        near = np.isfinite(r) & (np.abs(rho - r) < .06)
        if near.sum() < least:
            raise NotEnough(f'{int(near.sum())} points on the side of the board, {least} needed')
        est = np.quantile(up[near], .95)
        first = near & (np.abs(up - est + .008) < .014)
    dist = float(np.median(r[near]))
    sd0 = math.hypot(dist * GE.S_ANGLE * (1 + np.median(tan[near]) ** 2), .0008)
    below = near & (up < est - .010)
    deep = (rho - r > .08) & (up < est - .008) & np.isfinite(r)              # underside: behind the side and level
    under = None
    if deep.sum() >= least:
        u = float(np.median(h[deep]))
        s = 1.4826 * np.median(np.abs(h[deep] - u))
        level_ = deep & (np.abs(h - u) < 4 * max(s, .002))
        x = np.stack((np.ones(level_.sum()), rho[level_] - rho[level_].mean()), 1)
        slope = np.linalg.lstsq(x, h[level_], rcond=None)[0][1]
        under = dict(height=float(h[level_].mean()), points=int(level_.sum()), slope=float(slope))
    lowest = est - max(.35 * (est - under['height']), .006) if under else est - .010
    use = near & (up > lowest) & (up < est + .05)
    if use.sum() < least:
        raise NotEnough(f'{int(use.sum())} points at the upper end, {least} needed')
    end, edge_sd, stray = upper_end(up[use], lowest, sd0)
    o = dict(height=end, sensor=float(z0), level_range=dist, edge_sd=edge_sd, stray=stray, points=dict(floor=floor['points'], region=int(k.sum()), side=int((near & (up > lowest) & (up < end)).sum()), upper_end=int((use & (np.abs(up - end) < 2 * edge_sd)).sum()), underside=under['points'] if under else 0), underside=under and under['height'], thickness_seen=under and end - under['height'], from_underside=None, sides_seen_deg=float(np.isfinite(R).sum() * 1.5))
    if thickness is not None and under:
        o['from_underside'] = under['height'] + thickness
    o['show'] = (up[use] - 0., lowest)
    return o


def height(recs, pose=None, length=2.):
    """Two answers, never mixed: `unknown` uses the upper end alone; `known` underside + given thickness, only where a thickness was given and the underside is seen."""
    rows, out, notes = [], dict(recordings={}, conditions={}), [x for r in recs for x in driver(r)]
    G = {}
    for r in recs:
        c = r.condition
        tr = c['truth']
        th = None if tr['thickness_mm'] is None else tr['thickness_mm'] / 1000
        E, fail = dict(unknown=[], known=[]), {}
        try:
            T, floor, _, _ = view(r, pose)
            whole = board_once(r.p, T, c['region'], th, floor)
        except NotEnough as x:
            out['recordings'][r.name] = dict(failed=str(x))
            G.setdefault((c['setup'], c['role']), []).append((r, E, len(windows(r.t, r.seconds, length)), None))
            continue
        W, lost = windows(r.t, r.seconds, length), 0
        for a, b in W:
            m = (r.t >= a) & (r.t < b)
            try:
                f = GE.fit_plane(r.p[m], (floor['n'], floor['d']), least=200)
                o = board_once(r.p[m], T, c['region'], th, f)
                E['unknown'].append(1000 * o['height'])
                if o['from_underside'] is not None:
                    E['known'].append(1000 * o['from_underside'])
            except NotEnough as x:
                lost += 1
                fail[str(x)] = fail.get(str(x), 0) + 1
        whole.pop('show')
        sd = {k: float(np.std(v, ddof=1) / math.sqrt(len(v))) if len(v) > 1 else None for k, v in E.items()}
        out['recordings'][r.name] = {k: 1000 * v if k in ('height', 'sensor', 'edge_sd', 'underside', 'thickness_seen', 'from_underside') and v is not None else v for k, v in whole.items()} | dict(unit='mm (level_range: m)', sd_of_the_mean=sd, thickness_given_mm=tr['thickness_mm'], failed_windows=fail)
        G.setdefault((c['setup'], c['role']), []).append((r, E, lost, whole))
    for (setup, role), L in G.items():
        t = L[0][0].condition['truth']
        for k in ('unknown', 'known'):
            if k == 'known' and t['thickness_mm'] is None:
                continue
            g = [[x - q[0].condition['truth']['top_mm'] for x in q[1][k]] for q in L] if t['top_mm'] is not None else []
            failed = sum(q[2] for q in L) + (0 if k == 'unknown' else sum(len(q[1]['unknown']) - len(q[1]['known']) for q in L))
            s = summary(g, failed, t['sd_mm'])
            out['conditions'][f'{setup}, {role}, thickness {k}'] = s
            rows.append(dict(setup=setup, role=role, thickness=k, window_s=length, unit='mm') | {a: b for a, b in s.items() if a not in ('missing', 'of_recordings')})
    out['notes'] = notes + ['the edge of the beam is wider than a point: a shift of the upper end that does not depend on the thickness shows only against the reference']
    return out, rows


# ------------------------------------------------------------------ distance
def plane_truth(t):
    """Level distance of the optical origin from the upright board."""
    if t.get('distance_m') is not None:
        return float(t['distance_m'])
    a, b = (np.array(q, float) for q in t['ends_m'])                         # marks from the point below the optical origin
    return abs(float(np.cross(np.array([*(b - a), 0]), np.array([*a, 0]))[2])) / float(np.linalg.norm(b - a))


def board_errors(r, pose):
    """Error of the range of every point of the board [mm], along its own ray: measured - where the ray meets the board at its true distance. Direction of the board from the points themselves."""
    c = r.condition
    T, *_ = view(r, pose)
    k = cut(GE.apply(T, r.p), c['region'])
    f = GE.fit_plane(r.p[k], least=50)
    if abs((T[0] @ f['n'])[2]) > .1:
        raise NotEnough('the plane in the region is not upright: floor or table in it?')
    d, u = plane_truth(c['truth']), r.p[k] / np.linalg.norm(r.p[k], axis=1, keepdims=True)
    cosi = u @ f['n']
    e = 1000 * (np.linalg.norm(r.p[k], axis=1) - d / cosi)
    keep = f['keep']
    return dict(e=e[keep], t=r.t[k][keep], shine=r.intensity[k][keep], incidence=np.arccos(np.clip(cosi[keep], -1, 1)) / D, range=d / cosi[keep], d=d, dropped=float(1 - keep.mean()), all_t=r.t[k])


SHINE = ((0, 10), (10, 30), (30, 80), (80, 150), (150, 256))
ANGLE = ((0, 15), (15, 30), (30, 45), (45, 60), (60, 75))


def distance(recs, pose=None, least=8):
    same(recs)
    out, rows, notes = dict(conditions={}, by_reflectivity={}, by_incidence={}, recordings={}), [], [x for r in recs for x in driver(r)]
    G, B = {}, {}
    for r in recs:
        c = r.condition
        d = plane_truth(c['truth'])
        try:
            B[r.name] = b = board_errors(r, pose)
            inc = 15 * round(float(np.median(b['incidence'])) / 15)
            out['recordings'][r.name] = dict(distance_m=d, points=len(b['e']), mean_mm=float(b['e'].mean()), point_sd_mm=float(b['e'].std()), incidence_deg=float(np.median(b['incidence'])), reflectivity=float(np.median(b['shine'])), outliers=b['dropped'])
        except NotEnough as x:
            out['recordings'][r.name] = dict(distance_m=d, failed=str(x))
            inc = c.get('incidence_deg')
        G.setdefault((c['role'], c['material'], round(d, 2), inc), []).append(r)
    for (role, material, d, inc), L in G.items():
        for w in WINDOWS:
            g, lost, n = [], 0, []
            for r in L:
                W, b = windows(r.t, r.seconds, w), B.get(r.name)
                if b is None:
                    lost += len(W)
                    continue
                i = np.floor(b['t'] / w).astype(int)
                i, e = i[i < len(W)], b['e'][i < len(W)]
                N = np.bincount(i, minlength=len(W))
                ok = N >= least
                lost += int((~ok).sum())
                n += N.tolist()
                g.append((np.bincount(i, e, minlength=len(W))[ok] / N[ok]))
            s = summary(g, lost, max(r.condition['truth']['sd_mm'] for r in L))
            per = [out['recordings'][r.name]['point_sd_mm'] for r in L if r.name in B]
            if s['random_sd'] and per:                                       # 1: as if the points were independent; above: they err together
                s['random_sd_against_independent_points'] = s['random_sd'] / (float(np.mean(per)) / math.sqrt(max(np.mean(n), 1)))
            s['points_per_window'] = float(np.mean(n)) if n else 0.
            out['conditions'][f'{role}, {material}, {d} m, {inc} deg, {w} s'] = s
            rows.append(dict(role=role, material=material, distance_m=d, incidence_deg=inc, window_s=w, unit='mm') | {a: b for a, b in s.items() if a not in ('missing', 'of_recordings')})
    for name, key, bins in (('by_reflectivity', 'shine', SHINE), ('by_incidence', 'incidence', ANGLE)):      # one mean per recording and bin
        for lo, hi in bins:
            g = [[float(b['e'][m].mean())] for b in B.values() for m in [(b[key] >= lo) & (b[key] < hi)] if m.sum() >= 50]
            if g:
                out[name][f'{lo} to {hi}'] = summary(g)
    R = {k: [(out['recordings'][r.name]['distance_m'], out['recordings'][r.name]['mean_mm'], r.condition['truth']['sd_mm']) for r in recs if r.condition['role'] == k and r.name in B] for k in ('calibration', 'validation')}
    out['correction'] = correct(R)
    out['notes'] = notes + ['the distance counts from the assumed optical origin (21 mm along the axis from the link of the URDF): an error of that place is in the constant part and cannot be told from a range offset here', 'random error: windows; systematic: recordings set up again']
    return out, rows


def correct(R):
    """Constant to take off the range, from the calibration recordings; what is left on the others."""
    c, v = (np.array(R[k]).reshape(-1, 3) for k in ('calibration', 'validation'))
    if not len(c):
        return dict(offset_mm=None, why='no calibration recording')
    o = dict(offset_mm=float(c[:, 1].mean()), recordings=len(c), offset_u95_mm=float(stats.t.ppf(.975, len(c) - 1) * c[:, 1].std(ddof=1) / math.sqrt(len(c))) if len(c) > 1 else None)
    if len(np.unique(c[:, 0].round(1))) >= 3:
        k = stats.linregress(c[:, 0], c[:, 1])
        o |= dict(slope_mm_per_m=float(k.slope), slope_sd=float(k.stderr), slope_note='only said, not used for the correction')
    f = lambda x: dict(mean_mm=float(x.mean()), rms_mm=float(math.sqrt((x ** 2).mean())), max_mm=float(np.abs(x).max()), sd_mm=float(x.std(ddof=1)) if len(x) > 1 else None, recordings=len(x))
    o['validation_before'], o['validation_after'] = (f(v[:, 1]), f(v[:, 1] - o['offset_mm'])) if len(v) else (None, None)
    o['reference_sd_mm'] = float(max([*c[:, 2], *v[:, 2]]))
    return o


# ------------------------------------------------------------------ upright cylinder
def cylinder_once(p, T, region, diameter=None, least=25):
    """Centre of an upright cylinder in V from its near side. Two things are used: the measured range against where the ray meets the surface, and that the rays that hit spread evenly over its width. The mean of the points is NOT the centre (up to 0.8 radius in front). diameter None: searched for too (20 to 80 mm)."""
    v = GE.apply(T, p)
    k = cut(v, region)
    if k.sum() < least:
        raise NotEnough(f'{int(k.sum())} points in the region, {least} needed')
    q = v[k][:, :2] - T[1][:2]
    rho = np.hypot(*q.T)
    m = np.abs(rho - np.median(rho)) < .09
    q, rho = q[m], rho[m]
    if m.sum() < least:
        raise NotEnough(f'{int(m.sum())} points at one distance, {least} needed')
    az = np.arctan2(q[:, 1], q[:, 0])
    mid, far = float(np.median(az)), float(np.median(rho))
    a = (az - mid + np.pi) % (2 * np.pi) - np.pi
    sb = math.hypot(far * GE.S_ANGLE, .0005)

    def nll(x):
        R = diameter / 2 if diameter else math.exp(x[2])
        if not .005 < R < .1:
            return 1e9
        b = x[1] * np.cos(a) - x[0] * np.sin(a)                              # ray past the centre
        c = x[0] * np.cos(a) + x[1] * np.sin(a)
        r = c - np.sqrt(np.maximum(R ** 2 - b ** 2, 0))
        on = (special.ndtr((R - b) / sb) - special.ndtr((-R - b) / sb)) / (2 * R) * stats.norm.pdf(rho, r, GE.S_RANGE)
        return -np.log(.98 * on + .02 * (1 / .18) * (1 / .3)).sum()
    best = None
    for s in ((far + .015, 0.), (far + .015, .008), (far + .015, -.008)):
        for R in ((None,) if diameter else (.012, .02, .03)):
            f = optimize.minimize(nll, s if R is None else (*s, math.log(R)), method='Nelder-Mead', options=dict(xatol=1e-6, fatol=1e-5, maxiter=3000, initial_simplex=None))
            best = f if best is None or f.fun < best.fun else best
    x = best.x
    n, H, h = len(x), np.zeros((len(x),) * 2), np.array([3e-4, 3e-4, .01])[:len(x)]
    for i in range(n):
        for j in range(n):
            g = lambda s, t: nll(x + s * h[i] * np.eye(n)[i] + t * h[j] * np.eye(n)[j])
            H[i, j] = (g(1, 1) - g(1, -1) - g(-1, 1) + g(-1, -1)) / (4 * h[i] * h[j])
    if not np.isfinite(H).all() or np.linalg.eigvalsh(H)[0] <= 0:
        raise NotEnough('the points do not fix the centre')
    sd = np.sqrt(np.diag(np.linalg.inv(H)))
    c, s = math.cos(mid), math.sin(mid)
    R = diameter / 2 if diameter else math.exp(x[2])
    lat = far * np.sin(a)
    width = float(np.quantile(lat, .98) - np.quantile(lat, .02)) / .96
    return dict(centre=(T[1][:2] + np.array([c * x[0] - s * x[1], s * x[0] + c * x[1]])), sight=np.array([c, s]), sd_along=float(sd[0]), sd_across=float(sd[1]), diameter=2 * R, diameter_from='given' if diameter else 'points', sd_diameter=None if diameter else float(2 * R * sd[2]), points=int(m.sum()), width_seen=width, partly_hidden=bool(width < .75 * 2 * R) if diameter else None, mean_of_the_points=v[k][m][:, :2].mean(0))


def cylinder(recs, pose=None, length=1.):
    out, rows, notes, G = dict(recordings={}, conditions={}), [], [x for r in recs for x in driver(r)], {}
    for r in recs:
        c = r.condition
        t = c['truth']
        T, *_ = view(r, pose)
        for way, dia in (('diameter given', t['diameter_mm'] and t['diameter_mm'] / 1000), ('diameter from points', None)):
            if way == 'diameter given' and not dia:
                continue
            E, lost = [], 0
            try:
                o = cylinder_once(r.p, T, c['region'], dia)
                out['recordings'][f'{r.name}, {way}'] = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in o.items()}
            except NotEnough as x:
                out['recordings'][f'{r.name}, {way}'] = dict(failed=str(x))
            for a, b in windows(r.t, r.seconds, length):
                m = (r.t >= a) & (r.t < b)
                try:
                    o = cylinder_once(r.p[m], T, c['region'], dia)
                    d = 1000 * (o['centre'] - np.array(t['centre_m']))
                    E.append((float(d @ o['sight']), float(d @ [-o['sight'][1], o['sight'][0]])))
                except NotEnough:
                    lost += 1
            G.setdefault((c['setup'], c['role'], way), []).append((E, lost, t['sd_mm']))
    for (setup, role, way), L in G.items():
        for i, k in enumerate(('along the sight', 'across')):
            s = summary([[e[i] for e in E] for E, _, _ in L], sum(q[1] for q in L), L[0][2])
            out['conditions'][f'{setup}, {role}, {way}, {k}'] = s
            rows.append(dict(setup=setup, role=role, way=way, direction=k, window_s=length, unit='mm') | {a: b for a, b in s.items() if a not in ('missing', 'of_recordings')})
    out['notes'] = notes
    return out, rows


# ------------------------------------------------------------------
def write(kind, out, rows, recs, folder, pose=None):
    f = pathlib.Path(folder)
    f.mkdir(parents=True, exist_ok=True)
    src = sorted({r.meta['source'] for r in recs})
    out = dict(kind=kind, schema=1, source=src, WARNING='ARTIFICIAL POINTS: says nothing about the sensor' if 'synthetic' in src else None, pose_used=pose and pose.get('file'), inputs=[dict(name=r.name, sha256=r.meta['sha256'], role=r.condition['role'], setup=r.condition['setup'], unused_points=r.share) for r in recs]) | out
    json.dump(out, open(f / f'{kind}.json', 'w'), indent=1, ensure_ascii=False, default=lambda x: x.item() if hasattr(x, 'item') else str(x))
    if rows:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(f / f'{kind}.csv', 'w', newline='') as h:
            w = csv.DictWriter(h, keys)
            w.writeheader(), w.writerows(rows)
    from . import figure
    figure.draw(kind, out, rows, f / f'{kind}.png', 'synthetic' in src)
    return out


def load_pose(file):
    z = json.load(open(file))
    if z.get('pose') is None:
        raise ValueError(f'{file}: the pose is not complete, not determined: {z["not_determined"]}')
    return np.array(z['pose']['R']), np.array(z['pose']['t'])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('kind', choices=DA.KINDS), p.add_argument('recordings', nargs='+'), p.add_argument('--out', required=True), p.add_argument('--pose')
    a = p.parse_args(argv)
    recs = [DA.Recording(f) for f in a.recordings]
    bad = [r.name for r in recs if r.condition['kind'] != a.kind]
    if bad:
        raise SystemExit(f'not recordings for {a.kind}: {bad}')
    pose = load_pose(a.pose) if a.pose else None
    out, rows = dict(mounting=mounting, height=height, distance=distance, cylinder=cylinder)[a.kind](recs, pose)
    out = write(a.kind, out, rows, recs, a.out, dict(file=a.pose) if a.pose else None)
    show = dict(mounting=('parameters', 'not_determined', 'summary', 'validation'), height=('conditions',), distance=('correction',), cylinder=('conditions',))[a.kind]
    print(json.dumps({k: out[k] for k in ('WARNING', *show, 'notes')}, indent=1, ensure_ascii=False, default=float))
    return 0


if __name__ == '__main__':
    sys.exit(main())
