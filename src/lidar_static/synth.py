"""Artificial recordings with known sizes, for the tests and to try the programs. They say whether the calculation is right, NOT how good the sensor is. Every one is marked source = 'synthetic'."""
import numpy as np

from . import data as DA
from . import geometry as GE


class Rect:
    """a [3] corner, e, f [3] sides."""

    def __init__(self, a, e, f, shine=100.):
        self.a, self.e, self.f, self.shine = *(np.asarray(x, float) for x in (a, e, f)), shine
        self.n = np.cross(self.e, self.f)

    def hit(self, o, u):
        with np.errstate(divide='ignore', invalid='ignore'):
            r = (self.a - o) @ self.n / (u @ self.n)
            q = o + r[:, None] * u - self.a
            x, y = q @ self.e / (self.e @ self.e), q @ self.f / (self.f @ self.f)
        return np.where((r > .1) & (x >= 0) & (x <= 1) & (y >= 0) & (y <= 1), r, np.inf)


class Flat:
    """Level polygon at height z (not convex too)."""

    def __init__(self, poly, z, shine=100.):
        self.poly, self.z, self.shine = np.asarray(poly, float), z, shine

    def hit(self, o, u):
        with np.errstate(divide='ignore', invalid='ignore'):
            r = (self.z - o[2]) / u[:, 2]
            q = o[:2] + r[:, None] * u[:, :2]
        inside = np.zeros(len(u), bool)
        for a, b in zip(self.poly, np.roll(self.poly, -1, 0)):
            c = (a[1] > q[:, 1]) != (b[1] > q[:, 1])
            with np.errstate(divide='ignore', invalid='ignore'):
                inside ^= c & (q[:, 0] < (b[0] - a[0]) * (q[:, 1] - a[1]) / (b[1] - a[1]) + a[0])
        return np.where((r > .1) & inside, r, np.inf)


class Post:
    """Upright cylinder."""

    def __init__(self, x, y, radius, low, high, shine=100.):
        self.c, self.r, self.low, self.high, self.shine = np.array([x, y]), radius, low, high, shine

    def hit(self, o, u):
        w, h = o[:2] - self.c, u[:, :2]
        a, b, c = (h ** 2).sum(1), h @ w, w @ w - self.r ** 2
        s = b ** 2 - a * c
        with np.errstate(divide='ignore', invalid='ignore'):
            r = (-b - np.sqrt(np.maximum(s, 0))) / a
        z = o[2] + r * u[:, 2]
        return np.where((s > 0) & (r > .1) & (z >= self.low) & (z <= self.high), r, np.inf)


FLOOR = lambda: Flat([(-6, -6), (8, -6), (8, 6), (-6, 6)], 0., 60.)
stand = lambda a, b, low, high, shine=100.: Rect((*a, low), (b[0] - a[0], b[1] - a[1], 0), (0, 0, high - low), shine)
table = lambda poly, top, thick, shine=100.: [Flat(poly, top, shine), Flat(poly, top - thick, shine)] + [stand(a, b, top - thick, top, shine) for a, b in zip(poly, [*poly[1:], poly[0]])]


def scan(scene, T, seconds=2., rate=2e5, seed=0, noise=(GE.S_RANGE, GE.S_ANGLE), bias=0., stray=0., tick=0.):
    """Rays spread evenly over the field (the real pattern is not even) from the pose T. bias [m] in the range; stray: share of points at a random range; tick [m]: sd of an error that all points of 0.1 s have in common. -> arrays of data.KEYS"""
    g = np.random.default_rng(seed)
    N = int(seconds * rate)
    a, z = g.uniform(0, 2 * np.pi, N), g.uniform(np.sin(GE.LOW), np.sin(GE.HIGH), N)
    c = np.sqrt(1 - z ** 2)
    s = np.stack((c * np.cos(a), c * np.sin(a), z), 1)
    R, t = T
    u = s @ R.T
    H = np.stack([x.hit(t, u) for x in scene])
    k, r = H.argmin(0), H.min(0)
    got = np.isfinite(r)
    frame = np.arange(N) * int(round(seconds * 10)) // N
    r = np.where(got, r, 0) + got * (bias + noise[0] * g.standard_normal(N) + tick * g.standard_normal(frame.max() + 1)[frame])
    wild = got & (g.random(N) < stray)
    r = np.where(wild, g.uniform(.3, 5., N), r)
    e = g.standard_normal((N, 3)) * noise[1]
    s = s + e - (e * s).sum(1, keepdims=True) * s
    s /= np.linalg.norm(s, axis=1, keepdims=True)
    stamp = (np.arange(N) * (seconds / N) * 1e9).astype(np.int64) + 10 ** 12
    head = stamp[np.searchsorted(frame, np.arange(frame.max() + 1))]
    return dict(xyz=(r[:, None] * s).astype(np.float32), intensity=np.array([x.shine for x in scene], np.float32)[k] * got, tag=np.zeros(N, np.uint8), line=(np.arange(N) % 4).astype(np.uint8), stamp=stamp, frame=frame.astype(np.uint32), head=head, came=head + 5 * 10 ** 6, imu=np.zeros((0, 7)), imu_came=np.zeros(0, np.int64))


def store(name, arrays, condition):
    zero = dict(lidar_configs=[dict(extrinsic_parameter=dict(roll=0., pitch=0., yaw=0., x=0, y=0, z=0))])
    return DA.Recording(DA.save(name, arrays, dict(source='synthetic', frame_id='livox_frame', settings=zero, condition=DA.check_condition(condition | dict(synthetic=True)))))
