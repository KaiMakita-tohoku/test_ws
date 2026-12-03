"""Read-only footprint clearance and sampled terminal rotation diagnosis.

Uses exported policy poses, without loading/changing the policy or its rewards.
Clearance is unsigned: overlapping/touching polygons return zero.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from ..manipulator_environment import Scene, polygons_overlap, rotation
from ..mobile_manipulator_2d import DifferentialDrive2D, MobileManipulator2D
from ..trajectory_tools import Trajectory


def polygon_distance(a, b):
    if polygons_overlap(a, b):
        return 0.
    best = np.inf
    for points, polygon in ((a, b), (b, a)):
        starts = polygon
        edges = np.roll(polygon, -1, axis=0) - starts
        for point in points:
            t = np.clip(np.sum((point - starts) * edges, axis=1)
                        / np.sum(edges * edges, axis=1), 0., 1.)
            best = min(best, np.linalg.norm(point - starts - t[:, None] * edges, axis=1).min())
    return float(best)


class GeometryProbe:
    def __init__(self, trajectory):
        self.scene = Scene.from_dict(trajectory.metadata['scene'])
        self.robot = MobileManipulator2D()
        self.drive = DifferentialDrive2D(self.robot)
        self.joints = trajectory.metadata['fixed_joint_values']
        self.robot.set_state((0., 0., 0.), self.joints)
        self.local = {k: p.copy() for k, p in self.robot.collision_footprints().items()}
        self.table = self.scene.table.polygon()

    def polygons(self, pose):
        return {k: p @ rotation(pose[2]).T + pose[:2] for k, p in self.local.items()}

    def measure(self, pose):
        polygons = self.polygons(pose)
        gaps = {k: polygon_distance(p, self.table) for k, p in polygons.items()}
        hits = [k for k, p in polygons.items() if polygons_overlap(p, self.table)]
        closest = min(gaps, key=gaps.get)
        return {'x': float(pose[0]), 'y': float(pose[1]), 'yaw_rad': float(pose[2]),
                'collision': bool(hits), 'collision_parts': '|'.join(hits),
                'clearance_m': gaps[closest], 'closest_part': closest, **gaps}

    def sweep(self, pose, goal_yaw, direction, pivot, step_deg=.5):
        if step_deg <= 0 or not np.isfinite(step_deg):
            raise ValueError('positive finite angular resolution required')
        delta = ((goal_yaw - pose[2]) % (2*np.pi) if direction == 'ccw'
                 else -((pose[2] - goal_yaw) % (2*np.pi)))
        angles = np.linspace(0., delta, max(1, int(np.ceil(abs(delta)/np.deg2rad(step_deg))))+1)
        self.drive.reset(pose)
        rows = []
        for angle in angles:
            p = np.array(pose, dtype=float)
            p[2] += angle
            if pivot == 'axle' and angle != 0:
                p = self.drive.predict(0., float(angle), 1.)[0]
            rows.append({'rotation_rad': float(angle), **self.measure(p)})
        return rows


def write_csv(path, rows):
    with Path(path).open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def collision_ranges(rows):
    ranges, start = [], None
    for i, row in enumerate(rows):
        if row['collision'] and start is None:
            start = row['yaw_rad']
        if start is not None and (not row['collision'] or i == len(rows)-1):
            end = rows[i-1]['yaw_rad'] if not row['collision'] else row['yaw_rad']
            ranges.append([float(np.rad2deg(start)), float(np.rad2deg(end))])
            start = None
    return ranges


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trajectory', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--step-deg', type=float, default=.5)
    args = parser.parse_args(argv)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=False)  # Never overwrite an existing diagnosis.
    trajectory = Trajectory.load(args.trajectory)
    probe = GeometryProbe(trajectory)
    final = trajectory.samples[-1, 1:4]
    goal = np.array(probe.scene.goal.pose)
    summary = {'source': args.trajectory, 'final': probe.measure(final),
               'goal': probe.measure(goal), 'axle_offset_m': probe.drive.axle_offset.tolist(),
               'caster_in_collision_model': False,
               'limitations': 'Chassis bounding footprint and two tyres only; caster/rear accessories have no independent collision footprint. Sampled checks are not continuous collision detection.',
               'angular_resolution_deg': args.step_deg, 'sweeps': {}}
    all_sweeps = {}
    for pivot in ('base_link_fixed', 'axle'):
        for direction in ('cw', 'ccw'):
            key = pivot+'_'+direction
            rows = probe.sweep(final, goal[2], direction, pivot, args.step_deg)
            write_csv(out/(key+'.csv'), rows)
            summary['sweeps'][key] = {'collision_free': not any(r['collision'] for r in rows),
                'minimum_clearance_m': min(r['clearance_m'] for r in rows),
                'collision_yaw_ranges_deg_unwrapped': collision_ranges(rows)}
            all_sweeps[key] = rows
    away = goal[:2] - np.array(probe.scene.table.pose[:2])
    away /= np.linalg.norm(away)
    offsets = []
    for distance in np.arange(0., 1.01, .1):
        pose = np.r_[goal[:2]+distance*away, final[2]]
        for direction in ('cw', 'ccw'):
            rows = probe.sweep(pose, goal[2], direction, 'axle', args.step_deg)
            offsets.append({'offset_m': float(distance), 'direction': direction,
                            'collision_free': not any(r['collision'] for r in rows),
                            'minimum_clearance_m': min(r['clearance_m'] for r in rows)})
    write_csv(out/'offsets.csv', offsets)
    summary['first_free_offset_m'] = {d: next((r['offset_m'] for r in offsets
        if r['direction'] == d and r['collision_free']), None) for d in ('cw', 'ccw')}
    trace = [{'t': float(row[0]), **probe.measure(row[1:4])} for row in trajectory.samples]
    write_csv(out/'clearance_trace.csv', trace)
    # Spatial/Yaw map: each cell is a base_link pose, not a point-robot test.
    map_rows = []
    for offset in np.arange(-.3, .501, .05):
        for yaw in np.deg2rad(np.arange(-180., 181., 5.)):
            pose = np.r_[goal[:2]+offset*away, yaw]
            map_rows.append({'offset_m': float(offset), **probe.measure(pose)})
    write_csv(out/'position_yaw_map.csv', map_rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    for ax, pivot in zip(axes[0], ('base_link_fixed', 'axle')):
        ax.add_patch(Polygon(probe.table, color='gray', alpha=.6))
        for direction, color in (('cw', 'tab:blue'), ('ccw', 'tab:orange')):
            for row in all_sweeps[pivot+'_'+direction][::8]:
                for polygon in probe.polygons(np.array([row['x'], row['y'], row['yaw_rad']])).values():
                    ax.add_patch(Polygon(polygon, color=color, alpha=.025))
        for label, pose, color in (('final', final, 'red'), ('goal', goal, 'green')):
            for polygon in probe.polygons(pose).values():
                ax.add_patch(Polygon(polygon, fill=False, edgecolor=color, linewidth=2))
            ax.plot(*pose[:2], 'o', color=color, label=label)
        axle = final[:2]+rotation(final[2])@probe.drive.axle_offset
        ax.plot(*axle, 'kx', label='axle pivot')
        ax.autoscale_view(); ax.set_aspect('equal'); ax.legend(); ax.set_title(pivot+' sampled swept footprints')
    axes[1, 0].scatter([r['offset_m'] for r in map_rows],
        [np.rad2deg(r['yaw_rad']) for r in map_rows], c=[r['collision'] for r in map_rows],
        cmap='coolwarm', vmin=0, vmax=1, s=10)
    axes[1, 0].set(xlabel='offset from goal away from table [m]', ylabel='Yaw [deg]', title='blue: free / red: collision')
    axes[1, 1].plot([r['t'] for r in trace], [r['clearance_m'] for r in trace], label='minimum footprint clearance')
    axes[1, 1].set(xlabel='time [s]', ylabel='clearance [m]'); axes[1, 1].legend()
    fig.tight_layout(); fig.savefig(out/'geometry.png', dpi=160); plt.close(fig)
    (out/'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
