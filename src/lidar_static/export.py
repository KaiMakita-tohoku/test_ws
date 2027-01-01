"""Measured numbers -> the JSON that src/ee_field_rl/height.py measured() reads. The results of analyse.py stay as they are.

  python3 -m lidar_static.export --out measured.json [--mounting DIR/mounting.json] [--distance DIR/distance.json] [--height DIR/height.json]

  measured.json          only what was measured AND checked on other recordings. What is missing there keeps the assumed value of drive.GRADES['usual']; the note says which
  measured_errors.json   the full account: systematic, random, left after calibration, reference, 95 %, and the reason for everything that is missing
levels() takes 95 % / 1.96 as sd of an error with mean 0. So each number is 1.96 x the root mean square of what is left after the calibration; a known error that is corrected does not count."""
import argparse
import json
import math
import pathlib
import sys

NAMES = ('mount_x', 'mount_y', 'mount_z', 'mount_roll', 'mount_pitch', 'mount_yaw', 'body_roll', 'body_pitch', 'body_height', 'clock', 'range', 'odometry_scale', 'odometry_turn')      # drive.NAMES
NEVER = dict(body_roll='needs a moving base', body_pitch='needs a moving base', body_height='needs a moving base', clock='needs a moving base', odometry_scale='needs a moving base', odometry_turn='needs a moving base')


def account(mounting=None, distance=None, height=None):
    """-> {name: dict(unit, systematic, random, after_calibration, reference, value95, why_missing)}"""
    A = {}
    for k in NAMES:
        unit = 'deg' if k.endswith(('roll', 'pitch', 'yaw')) else dict(clock='ms', odometry_scale='%', odometry_turn='deg/m').get(k, 'mm')
        A[k] = a = dict(unit=unit, systematic=None, random=None, after_calibration=None, reference=None, value95=None, why_missing=NEVER.get(k, 'not measured'))
        if k.startswith('mount_') and mounting:
            p, v = mounting['parameters'][k], (mounting.get('validation') or {}).get(k)
            a |= dict(systematic=p['value'], random=p['sd_random'], reference=p['sd_reference'])
            if not p['determined']:
                a['why_missing'] = 'the references do not determine it'
            elif not v or not v['determined']:
                a['why_missing'] = 'not checked on validation recordings'
            else:
                a |= dict(after_calibration=v['difference'], value95=max(p['u95'], abs(v['difference'])), why_missing=None)
        if k == 'range' and distance:
            c = distance['correction']
            one = [s for n, s in distance['conditions'].items() if n.endswith(', 1.0 s') and s['random_sd'] is not None]
            a |= dict(systematic=c.get('offset_mm'), random=math.sqrt(sum(s['random_sd'] ** 2 for s in one) / len(one)) if one else None, reference=c.get('reference_sd_mm'), random_note='window of 1 s; not in value95: the noise of the points is lidar.S_RANGE')
            v = c.get('validation_after')
            if not v or v['recordings'] < 2:
                a['why_missing'] = 'not checked on at least two validation recordings'
            else:
                a |= dict(after_calibration=v['mean_mm'], value95=1.96 * math.hypot(v['rms_mm'], c['reference_sd_mm']), why_missing=None)
    return A


def compatible(A, synthetic=False):
    have = {k: a['value95'] for k, a in A.items() if a['value95'] is not None}
    note = dict(measured=sorted(have), ASSUMED_as_before={k: a['why_missing'] for k, a in A.items() if a['value95'] is None}, also_assumed='camera, set, compute, lidar.S_RANGE, lidar.S_ANGLE, height.FLOOR', meaning='95 % of what is left after the calibration was applied')
    if synthetic:
        note['WARNING'] = 'ARTIFICIAL POINTS: not a measurement of the sensor'
    return dict(lidar=have, note=note)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', required=True), p.add_argument('--allow-synthetic', action='store_true')
    for k in ('mounting', 'distance', 'height'):
        p.add_argument('--' + k)
    a = p.parse_args(argv)
    Z = {k: json.load(open(getattr(a, k))) for k in ('mounting', 'distance', 'height') if getattr(a, k)}
    if not Z:
        p.error('give at least one result')
    fake = any('synthetic' in z['source'] for z in Z.values())
    if fake and not a.allow_synthetic:
        raise SystemExit('the results come from artificial points; they are no measurement')
    A, f = account(**Z), pathlib.Path(a.out)
    C = compatible(A, fake)
    json.dump(C, open(f, 'w'), indent=1, ensure_ascii=False)
    json.dump(dict(errors=A, height=Z.get('height', {}).get('conditions'), height_note='the height of the board has no entry in measured(): it follows there from range, angle and floor. Compare it with results/height_see.json by hand', point_sd_mm={n: r.get('point_sd_mm') for n, r in Z.get('distance', {}).get('recordings', {}).items()}, inputs={k: z['inputs'] for k, z in Z.items()}, WARNING=C['note'].get('WARNING')), open(f.with_name(f.stem + '_errors.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(C, indent=1, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
