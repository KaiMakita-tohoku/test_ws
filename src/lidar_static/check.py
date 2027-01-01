"""Is a recording usable? Right after recording, before anything is moved away.

  python3 -m lidar_static.check REC [REC ..]        sizes, rate, lost messages, clock, floor, points in the region
  python3 -m lidar_static.check sees X Y Z           is a place (V, m) in the field of view at all?"""
import sys

import numpy as np

from . import data as DA
from . import geometry as GE

RATE = 2e5


def look(rec):
    """-> [(ok, text)]; ok None: only said."""
    r, c, out = rec.raw, rec.condition, []
    say = lambda ok, text: out.append((ok, text))
    say(rec.seconds > 5, f'{rec.seconds:.1f} s, {len(r["head"])} messages, {len(r["xyz"])} points')
    if rec.seconds <= 0 or not len(rec.p):
        say(False, 'no usable points')
        return out
    rate = len(r['xyz']) / rec.seconds
    say(.9 < rate / RATE < 1.1, f'{rate:.0f} points/s (200,000 expected); without echo {100 * rec.share["no_echo"]:.1f} %, doubtful tag {100 * rec.share["doubtful"]:.1f} %')
    if len(r['head']) > 2:
        gap = np.diff(r['head']) * 1e-9
        lost = int((gap > 1.5 * np.median(gap)).sum())
        say(lost == 0, f'messages every {1000 * np.median(gap):.0f} ms, {lost} gaps')
        say(bool((np.diff(r['stamp'].astype(float)) > -2e8).all()), 'time stamps of the points run forwards')
        late = (r['came'] - r['head']) * 1e-9
        say(None, f'clock: computer - sensor {np.median(late):.3f} s' + (' (not synchronised: no matter while nothing moves)' if abs(np.median(late)) > 1 else ''))
    e = rec.extrinsics()
    say(None if e is None else not e, 'settings of the driver not stored' if e is None else f'mounting entered in the driver: {e or "all 0, as needed"}')
    say(None, f'IMU: {len(r["imu"])} messages' + (f', |acceleration| {np.linalg.norm(r["imu"][:, 4:], axis=1).mean():.2f} as sent (1 = g, 9.8 = m/s^2), turning at most {np.abs(r["imu"][:, 1:4]).max():.3f} rad/s' if len(r['imu']) else ''))
    try:
        T, f, spin, rest = GE.start(rec.p)
        say(abs(rest) < 5, f'floor: {f["points"]} points, sensor {1000 * f["d"]:.1f} mm above it, housing turned by {spin:.0f} deg (rest {rest:.1f})')
        if c.get('region'):
            k = int(cut(GE.apply(T, rec.p), c['region']).sum())
            say(k / rec.seconds > 50, f'{k / rec.seconds:.0f} points/s in the region')
    except GE.NotEnough as x:
        say(False, f'floor not found: {x}')
    return out


def cut(v, region):
    """Points in V inside the box."""
    return np.all([(v[:, i] >= region[k][0]) & (v[:, i] <= region[k][1]) for i, k in enumerate(('x_m', 'y_m', 'z_m'))], 0)


def show(rec):
    L = look(rec)
    print(rec.name, rec.meta['source'], rec.condition['kind'], rec.condition['role'])
    for ok, text in L:
        print('  ', {True: 'ok  ', False: 'BAD ', None: '-   '}[ok], text)
    return all(ok is not False for ok, _ in L)


def main(a):
    if a and a[0] == 'sees':
        p = np.array([float(x) for x in a[1:4]])
        R, t = GE.nominal()
        print('in the field' if GE.visible(p)[0] else 'NOT in the field', f'({GE.elevation((p - t) @ R) / GE.D:.1f} deg, field -7 to 52)')
        return 0
    if not a:
        print(__doc__)
        return 1
    return 0 if all([show(DA.Recording(f)) for f in a]) else 2


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
