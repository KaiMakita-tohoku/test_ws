"""Frames, field of view, planes. numpy only.

  S   sensor: the frame of the Livox points. z = axis of the dome; which way x points depends on how the housing is turned in its mount (`spin`, a multiple of 90 deg, read from the floor)
  V   vehicle on the floor: origin on the floor below the middle of the wheel axle, x ahead, y left, z up, normal of the floor. This frame can be marked on the floor with plumb bobs
  T = (R, t): p_V = R p_S + t
Nominal T from the URDF with the slides in the level position, as src/ee_field_rl/lidar.py and drive.py."""
import math
import pathlib
import xml.etree.ElementTree as ET

import numpy as np

D = math.pi / 180
URDF = pathlib.Path('/home/makita/test_ws/src/urdf_zentai/urdf/urdf_zentai.urdf')
NOMINAL_T = np.array([.050459305, 0., .510977491])                           # m; optical origin in V (21 mm along the axis from the link: assumed, not in the data sheet). tests compare it with the URDF
AXIS = np.array([1., 0., 1.]) / math.sqrt(2)                                 # of the dome, in V
LOW, HIGH = -7 * D, 52 * D                                                   # field above the plane across the axis
S_RANGE, S_ANGLE = .02, .15 * D                                              # 1 sd, as sold


def turn(w):
    """Rotation matrix of a rotation vector [3]."""
    a = float(np.linalg.norm(w))
    K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    return np.eye(3) + K if a < 1e-9 else np.eye(3) + math.sin(a) / a * K + (1 - math.cos(a)) / a ** 2 * K @ K


def rpy(r, p, y):
    return turn(np.array([0, 0, y])) @ turn(np.array([0, p, 0])) @ turn(np.array([r, 0, 0]))


def to_rpy(R):
    """-> roll, pitch, yaw [rad], R = Rz Ry Rx (as URDF)."""
    return np.array([math.atan2(R[2, 1], R[2, 2]), math.asin(max(-1., min(1., -R[2, 0]))), math.atan2(R[1, 0], R[0, 0])])


def nominal(spin=0.):
    """-> R, t. spin [deg] of the housing about the dome axis; 0: x of S looks ahead and down."""
    x = np.array([1., 0., -1.]) / math.sqrt(2)
    return np.stack((x, np.cross(AXIS, x), AXIS), 1) @ turn(np.array([0, 0, spin * D])), NOMINAL_T.copy()


def urdf_pose(link, file=URDF):
    """4 x 4 of a link in base_link, joints at 0."""
    J, T = {j.find('child').get('link'): j for j in ET.parse(file).getroot().findall('joint')}, np.eye(4)
    while link in J:
        o, A = J[link].find('origin'), np.eye(4)
        A[:3, :3] = rpy(*(float(v) for v in o.get('rpy').split()))
        A[:3, 3] = [float(v) for v in o.get('xyz').split()]
        T, link = A @ T, J[link].find('parent').get('link')
    return T


def apply(T, p):
    return p @ T[0].T + T[1]


def elevation(u):
    """Angle [rad] of directions in S above the plane across the dome axis."""
    return np.arcsin(np.clip(u[..., 2] / np.linalg.norm(u, axis=-1), -1, 1))


def visible(p, T=None):
    """Are points in V inside the field? Nothing is said about things in between."""
    R, t = T or nominal()
    e = elevation((np.atleast_2d(p) - t) @ R)
    return (e >= LOW) & (e <= HIGH)


class NotEnough(ValueError):
    """Too few points, or points that do not decide the question. Never replaced by a number."""


def fit_plane(p, n0=None, gate=.05, least=30, rounds=12):
    """Plane n . p = d (d > 0: n points away from the sensor) from points in S or any frame with the sensor in the origin. Regression of the measured RANGE along each ray (1 / r is linear in n / d), not of the distance to the plane: the noise of the LiDAR lies along the ray. Outliers: gate, then 4 robust sd of the distance to the plane.
    n0 = (n, d): where to begin; None: taken from the points (random triples).
    -> dict n, d, keep, sd (of the distance to the plane), cov of q = n / d as if the points were independent (they are not: see blocks())"""
    p = np.asarray(p, float)
    if len(p) < least:
        raise NotEnough(f'{len(p)} points, {least} needed')
    r = np.linalg.norm(p, axis=1)
    u = p / r[:, None]
    n, d = n0 if n0 is not None else triples(p, gate)
    for k in range(rounds):
        e = p @ n - d
        m = np.abs(e) < gate
        if m.sum() < least:
            raise NotEnough(f'{int(m.sum())} points near the plane, {least} needed')
        c = np.median(e[m])
        s = 1.4826 * np.median(np.abs(e[m] - c))
        keep = np.abs(e - c) < max(4 * s, .002)
        if keep.sum() < least:
            raise NotEnough(f'{int(keep.sum())} points on the plane, {least} needed')
        U, R, q = u[keep], r[keep], n / d
        cosi = np.clip(np.abs(U @ n), .02, 1)
        w = 1 / (S_RANGE ** 2 + (R * np.sqrt(1 - cosi ** 2) / cosi * S_ANGLE) ** 2)
        J = -(1 / (U @ q) ** 2)[:, None] * U
        A = (J * w[:, None]).T @ J
        if np.linalg.cond(A) > 1e10:
            raise NotEnough('the points lie on a line')
        res = R - 1 / (U @ q)
        q = q + np.linalg.solve(A, (J * w[:, None]).T @ res)
        new = q / np.linalg.norm(q), 1 / np.linalg.norm(q)
        done = np.abs(new[0] - n).max() < 1e-9 and abs(new[1] - d) < 1e-9
        n, d = new
        if done and k > 2:
            break
    return dict(n=n, d=d, keep=keep, sd=float(np.std(p[keep] @ n - d)), cov=np.linalg.inv(A) * float(np.average(res ** 2, weights=w) * w.mean()), points=int(keep.sum()))


def triples(p, gate, tries=400, seed=0, accept=lambda n, d: True):
    """Plane through three drawn points with the most points near it."""
    g = np.random.default_rng(seed)
    q = p[g.choice(len(p), min(len(p), 4000), replace=False)]
    best, out = 0, None
    for _ in range(tries):
        a, b, c = q[g.choice(len(q), 3, replace=False)]
        n = np.cross(b - a, c - a)
        l = np.linalg.norm(n)
        if l < 1e-6:
            continue
        n = n / l
        d = float(a @ n)
        if d < 0:
            n, d = -n, -d
        if d < .02 or not accept(n, d):
            continue
        k = int((np.abs(q @ n - d) < gate / 2).sum())
        if k > best:
            best, out = k, (n, d)
    if out is None:
        raise NotEnough('no plane found')
    return out


def find_floor(p, height=None, off=.12, tilt=12.):
    """Floor in S without knowing how the housing is turned: the plane about 0.51 m away whose normal is about 45 deg from the dome axis. -> fit, spin [deg] (multiple of 90), turn that is left beside it [deg]"""
    h = NOMINAL_T[2] if height is None else height
    c = -math.cos(45 * D)
    near = p[np.linalg.norm(p, axis=1) < 4.]
    if len(near) < 200:
        raise NotEnough(f'{len(near)} points within 4 m, 200 needed for the floor')
    ok = lambda n, d: abs(d - h) < off and abs(math.acos(max(-1., min(1., n[2]))) - math.acos(c)) < tilt * D
    f = fit_plane(near, triples(near, .04, tries=1500, accept=ok), least=200)
    if not ok(f['n'], f['d']):
        raise NotEnough('the plane found is not the floor')
    up = -f['n']
    s = (math.pi - math.atan2(up[1], up[0])) / D
    spin = 90. * round(s / 90)
    return f, spin % 360, (s - spin)


def level(floor, T):
    """T corrected with a floor as seen in S: roll, pitch and height are then those of the floor; yaw, x and y stay."""
    R, t = T
    up = -(R @ floor['n'])
    v = np.cross(up, [0, 0, 1.])
    s = np.linalg.norm(v)
    Q = turn(v / max(s, 1e-12) * math.atan2(s, up[2]))
    return Q @ R, np.array([t[0], t[1], floor['d']])


def start(p, spin=None):
    """First T of a recording: nominal place and yaw, turned upright with its own floor. -> T, floor, spin, rest"""
    f, s, rest = find_floor(p)
    s = s if spin is None else spin
    return level(f, nominal(s)), f, s, rest
