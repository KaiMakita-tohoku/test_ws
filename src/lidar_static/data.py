"""One recording = NAME.npz (everything as it came) + NAME.json (who, when, what stood where, settings). Reading needs numpy only.

  npz   xyz [N, 3] float32 m, frame S, raw (with the zeros of rays without an echo) | intensity [N] 0 .. 255 | tag, line [N] uint8 | stamp [N] int64 ns, clock of the sensor | frame [N] uint32 number of the message
        head [M] int64 ns stamp of the message | came [M] int64 ns when the computer had it (its own clock, time.time_ns) | imu [K, 7]: stamp s, turn rad/s, acceleration as sent | imu_came [K]
  json  schema, source ('sensor', 'bag', 'synthetic'), frame_id, started, condition (templates/), settings of the driver, counts"""
import hashlib
import json
import pathlib
import time

import numpy as np

SCHEMA = 1
KEYS = ('xyz', 'intensity', 'tag', 'line', 'stamp', 'frame', 'head', 'came', 'imu', 'imu_came')
KINDS = ('mounting', 'height', 'distance', 'cylinder')
TYPES = {1: 'i1', 2: 'u1', 3: '<i2', 4: '<u2', 5: '<i4', 6: '<u4', 7: '<f4', 8: '<f8'}      # sensor_msgs/PointField


def decode(fields, step, data, big=False):
    """Bytes of a PointCloud2 -> dict. fields: [(name, offset, datatype)]. Field names of livox_ros_driver2 with xfer_format 0: x y z intensity tag line timestamp."""
    if big:
        raise ValueError('big endian clouds are not read')
    names = [f[0] for f in fields]
    lack = [k for k in ('x', 'y', 'z', 'intensity', 'tag', 'line', 'timestamp') if k not in names]
    if lack:
        raise ValueError(f'the cloud has no {lack}: start the driver with xfer_format 0 (PointXYZRTLT)')
    a = np.frombuffer(bytes(data), np.dtype(dict(names=names, offsets=[f[1] for f in fields], formats=[TYPES[f[2]] for f in fields], itemsize=step)))
    return dict(xyz=np.stack((a['x'], a['y'], a['z']), 1).astype(np.float32), intensity=a['intensity'].astype(np.float32), tag=a['tag'].astype(np.uint8), line=a['line'].astype(np.uint8), stamp=np.rint(a['timestamp']).astype(np.int64))


def check_condition(c):
    """The part written by hand. Wrong or missing things are refused before anything is recorded."""
    bad = []
    if c.get('kind') not in KINDS:
        bad.append(f'kind must be one of {KINDS}')
    if c.get('role') not in ('calibration', 'validation'):
        bad.append("role must be 'calibration' or 'validation'")
    for k in ('setup', 'operator_note'):
        if k not in c:
            bad.append(f'{k} is missing')
    t = c.get('truth') or {}
    if c.get('kind') == 'mounting':
        for p in t.get('planes', [{}]):
            bad += [f'plane {p.get("name")}: {k} is missing' for k in ('name', 'ends_m', 'low_m', 'high_m', 'sd_mm', 'sd_upright_deg') if p.get(k) is None]
        f = t.get('frame') or {}
        bad += [f'frame: {k} is missing' for k in ('sd_yaw_deg', 'sd_x_mm', 'sd_y_mm') if f.get(k) is None]
    if c.get('kind') == 'height':
        bad += [f'truth: {k} is missing (null thickness_mm = not known)' for k in ('top_mm', 'sd_mm', 'thickness_mm') if k not in t]
    if c.get('kind') == 'distance':
        if (t.get('distance_m') is None) == (t.get('ends_m') is None):
            bad.append('truth: either distance_m or ends_m')
        bad += ['truth: sd_mm is missing'] * (t.get('sd_mm') is None) + ['material is missing'] * (not c.get('material'))
    if c.get('kind') == 'cylinder':
        bad += [f'truth: {k} is missing' for k in ('centre_m', 'sd_mm', 'diameter_mm') if k not in t]
    if c.get('kind') in ('height', 'distance', 'cylinder') and set(c.get('region') or {}) != {'x_m', 'y_m', 'z_m'}:
        bad.append('region needs x_m, y_m, z_m: [from, to] in V')
    if bad:
        raise ValueError('condition: ' + '; '.join(bad))
    return c


def save(name, arrays, meta):
    """Never over an old recording; whole or not at all."""
    f = pathlib.Path(name)
    f.parent.mkdir(parents=True, exist_ok=True)
    z, j = f.with_name(f.name + '.npz'), f.with_name(f.name + '.json')
    if z.exists() or j.exists():
        raise FileExistsError(f'{z} or {j} exists already')
    a = {k: np.asarray(arrays[k]) for k in KEYS}
    meta = dict(schema=SCHEMA, saved=time.strftime('%Y-%m-%dT%H:%M:%S%z')) | meta | dict(points=len(a['xyz']), messages=len(a['head']), imu_messages=len(a['imu']), sha256=digest(a))
    with open(z.with_suffix('.part'), 'wb') as h:
        np.savez(h, **a)
    z.with_suffix('.part').rename(z)
    json.dump(meta, open(j, 'w'), indent=1, ensure_ascii=False)
    return z


def digest(a):
    h = hashlib.sha256()
    for k in ('xyz', 'stamp'):
        h.update(np.ascontiguousarray(a[k]).tobytes())
    return h.hexdigest()


class Recording:
    """Raw data and, in `p`, the points that can be used: an echo, and a tag not above `worst` in any of its three marks (0 sure, 1 medium, 2 low; protocol of the Mid-360)."""

    def __init__(self, name, worst=0):
        f = pathlib.Path(name)
        f = f.with_suffix('') if f.suffix in ('.npz', '.json') else f
        self.name, self.meta = f.name, json.load(open(f.with_name(f.name + '.json')))
        if self.meta.get('schema') != SCHEMA:
            raise ValueError(f'{f}: schema {self.meta.get("schema")}, this program reads {SCHEMA}')
        z = np.load(f.with_name(f.name + '.npz'))
        self.raw = {k: z[k] for k in KEYS}
        if digest(self.raw) != self.meta['sha256']:
            raise ValueError(f'{f}: the points are not those that were recorded')
        self.condition = self.meta['condition']
        self.use(worst)

    def use(self, worst=0):
        r = self.raw
        echo = np.isfinite(r['xyz']).all(1) & (np.abs(r['xyz']).sum(1) > 1e-6)
        marks = np.stack([(r['tag'] >> s) & 3 for s in (0, 2, 4)], 1).max(1) if len(r['tag']) else np.zeros(0)
        k = echo & (marks <= worst)
        self.share = dict(no_echo=float(1 - echo.mean()) if len(echo) else 1., doubtful=float((echo & (marks > worst)).mean()) if len(echo) else 0.)
        self.p, self.intensity = r['xyz'][k].astype(float), r['intensity'][k]
        self.t = (r['stamp'][k] - r['stamp'].min()) * 1e-9 if len(k) else np.zeros(0)
        self.seconds = float(r['stamp'].max() - r['stamp'].min()) * 1e-9 if len(k) else 0.

    def extrinsics(self):
        """A mounting entered in the driver is applied to the points before they come here; then S is not the sensor. -> the values that are not 0; None: no settings stored"""
        s = self.meta.get('settings')
        if not s:
            return None
        return {k: v for c in s.get('lidar_configs', []) for k, v in c.get('extrinsic_parameter', {}).items() if v}


def condition_key(rec, *more):
    """Recordings of the same condition are repetitions of each other."""
    c = rec.condition
    return (c['kind'], c['role'], *(c.get(k) for k in more))
