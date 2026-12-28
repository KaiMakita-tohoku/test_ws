"""python clearance.py    how far the upper arm, elbow and wrist block stay from the table at grasps that fit, for C0, C1, C2 (the gripper and the forearm are 1.5 cm above the board in any case) -> results/clearance.json;
also: does the workspace grow with four times the samples?"""
import json
import math

import torch

import tables
from collision import PARTS
from library import poses
from model import HERE, Robot, tilt
from workspace import DEV, NY, SHAPE, H, cell


def main():
    R, out = tables.Reach(), dict(rows=[])
    tops, depths, yaws = (.65, .75, .85), (.10, .15, .20), (0., 45., 75., 90.)
    C, A = tables.edge_grid(tops, depths, yaws)
    ix = [list(PARTS).index(p) for p in ('shoulder', 'upper_arm', 'elbow', 'wrist')]
    for cond in ('C0', 'C1', 'C2'):
        best = torch.full((len(A),), -1., device=DEV)
        share = torch.zeros(len(A), device=DEV)
        for i, h in enumerate(tops):
            q, s, W, T, own = R.library(cond, h + tables.ABOVE, 4000)
            for k in (A[:, 0] - h).abs().lt(1e-3).nonzero()[:, 0].tolist():
                d, _, _ = R.against(q, s, W, T, C, torch.full((len(q),), k, device=DEV))
                ok = d.amin(1) > R.S.margin
                share[k] = ok.float().mean()
                if ok.any():
                    best[k] = d[ok][:, ix].amin(1).max()
        out['rows'] += [dict(condition=cond, table_top=round(float(a[0]), 2), depth=round(float(a[1]), 2), yaw=float(a[2]), poses_that_fit=round(float(x), 3), largest_clearance_of_shoulder_upper_arm_elbow_wrist_cm=round(100 * float(b), 1) if b > 0 else None) for a, b, x in zip(A, best, share)]
    for y in yaws:
        for h in tops:
            print('CLEAR', h, y, {d: [next(r['largest_clearance_of_shoulder_upper_arm_elbow_wrist_cm'] for r in out['rows'] if (r['condition'], r['table_top'], r['depth'], r['yaw']) == (c, h, d, y)) for c in ('C0', 'C1', 'C2')] for d in depths}, flush=True)
    r = Robot(DEV)
    out['workspace_W2_cells_by_samples'] = {}
    for cond in ('C0', 'C1', 'C2'):
        w, n = torch.zeros(math.prod(SHAPE) * NY, dtype=torch.bool, device=DEV), {}
        for k in range(32):
            q, s, W, T = poses(r, 2_000_000, cond, 5., seed=9000 + k)
            c = cell(T[:, :3, 3], tilt(T[:, :3, :3])[1])
            w[c[c >= 0]] = True
            if k + 1 in (4, 8, 16, 32):
                n[f'{2 * (k + 1)} M'] = [int(w.sum()), round(float(w.view(-1, NY).any(1).sum()) * H ** 3, 3)]
        out['workspace_W2_cells_by_samples'][cond] = n
        print('CONVERGE', cond, n, flush=True)
    json.dump(out, open(HERE / 'results/clearance.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
