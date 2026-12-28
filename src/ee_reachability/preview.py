"""python preview.py    small calculations before the large ones: speed of every part, tolerance of the level gripper, first look at the table -> results/preview.json"""
import json
import math
import subprocess
import threading
import time

import torch

import ik
from collision import FACES, PARTS, Shapes, table
from level import Level
from model import HERE, Robot, rz, tilt

DEV = 'cuda:0'


class Load:
    def __enter__(self):
        self.on, self.g = True, []

        def look():
            while self.on:
                self.g.append([float(x) for x in subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout.split(',')])
        self.t = threading.Thread(target=look)
        self.t.start()
        self.t0 = time.time()
        return self

    def __exit__(self, *a):
        torch.cuda.synchronize()
        self.dt = time.time() - self.t0
        self.on = False
        self.t.join()
        self.gpu, self.mb = round(sum(x[0] for x in self.g) / len(self.g)), max(x[1] for x in self.g)


def level_poses(r, z, n=36):
    """Arm poses with the exactly level gripper and the TCP at height z above base_link: family A (n x n x 2) and B (n x 2 x 2 x heights). -> q"""
    L, out = Level(r), []
    ps = torch.arange(n, device=DEV, dtype=r.dtype) * 2 * math.pi / n - math.pi
    c = (z - L.height_A()[0]) / L.l1
    if 0 <= c <= 1:
        a = math.acos(c)
        P, F = torch.meshgrid(ps, ps, indexing='ij')
        for s in (a, -a):
            out.append(torch.stack((P.flatten(), 0 * P.flatten() + s, 0 * P.flatten() + s, F.flatten(), 0 * P.flatten()), 1))
    a = torch.linspace(-1.57, 1.57, 61, device=DEV)                         # B: height fixes the forearm angle b for every a
    c = (z - float(L.shoulder[2]) - L.l1 * torch.cos(a)) / L.e
    a, c = a[c.abs() <= 1], c[c.abs() <= 1]
    for sb in (1, -1):
        b = sb * torch.acos(c)
        e = a - b                                                           # Elbow_Bend (axis -y): forearm angle = a - bend
        for f in (1, -1):
            A, P = torch.meshgrid(torch.arange(len(a), device=DEV, dtype=r.dtype), ps[::3], indexing="ij")
            A, P = A.flatten().long(), P.flatten()
            out.append(torch.stack((P, a[A], e[A], 0 * P + f * math.pi / 2, 0 * P), 1))
    q = torch.cat(out)
    # wrist: roll of the level gripper to zero (camera above)
    T = r.arm(q)
    roll = torch.atan2(torch.linalg.vecdot(torch.linalg.cross(T[:, :3, 0], torch.tensor([0., 0., 1.], device=DEV).expand(len(q), 3)), T[:, :3, 2]), -T[:, 2, 2])
    best = None
    for s in (1, -1):
        k = q.clone()
        k[:, 4] = torch.atan2(torch.sin(s * roll), torch.cos(s * roll))
        t = tilt(r.arm(k)[:, :3, :3])[0]
        best = (k, t) if best is None else (torch.where((t < best[1])[:, None], k, best[0]), torch.minimum(t, best[1]))
    q, t = best
    ok = (t < 2e-3) & r.valid(q) & ((r.arm(q)[:, 2, 3] - z).abs() < 1e-3)
    return q[ok]


def tilted():
    """The same table (top 0.75 m) without the level gripper: 60 M random arm poses, those with the TCP at the wanted height kept, sorted by tilt; for every yaw and depth the body is put where the pose needs it.
    What is found exists; what is not found is unconfirmed (random poses, level body)."""
    r = Robot(DEV)
    S, out, t0 = Shapes(r), [], time.time()
    bins, top = ((0, 2), (2, 5), (5, 10), (10, 15), (15, 20), (20, 30)), .75
    for above in (.052, .08):
        got = {b: [] for b in bins}
        for k in range(60):
            q = ik.seeds(r, 1_000_000, 100 + k)
            T = r.arm(q)
            t = tilt(T[:, :3, :3])[0] * 180 / math.pi
            near = ((T[:, 2, 3] - top - above).abs() < .01) & r.valid(q)
            for b in bins:
                got[b].append(q[near & (t >= b[0]) & (t < b[1])])
        for b in bins:
            q = torch.cat(got[b])[:3000]
            q = q[S.self_distance(q, torch.full((len(q), 2), .1442, device=DEV)) > S.margin]
            N = len(q)
            s = torch.full((N, 2), .1442, device=DEV)
            T, stand = r.arm(q), r.stand(torch.zeros(N, 3, device=DEV), s)
            yb = tilt(T[:, :3, :3])[1]
            down = torch.asin((-T[:, 2, 0]).clamp(-1, 1)) * 180 / math.pi   # nose down > 0
            box = table(torch.tensor([[.6, 0.]], device=DEV).expand(N, 2), torch.zeros(N, device=DEV), torch.tensor([[1.2, 3.]], device=DEV).expand(N, 2), torch.full((N,), top, device=DEV))
            for alpha in range(0, 181, 15):
                row = dict(tcp_above_table=above, tilt_deg=b, poses=N, gripper_yaw_to_inward_normal=alpha, found={}, nose_down_deg={}, hit={})
                for depth in (.05, .1, .15, .2, .25, .3, .4):
                    th = math.radians(alpha) - yb
                    R = rz(th)
                    pos = torch.tensor([depth, 0.], device=DEV) - (R[:, :2, :2] @ (stand[:, :3, :3] @ T[:, :3, 3, None] + stand[:, :3, 3:])[:, :2])[..., 0]
                    e, _ = S.box_distance(r.stand(torch.cat((pos, th[:, None]), -1), s), q, s, box, each=True)
                    ok, ok5 = (e > .01).all(1), (e > .005).all(1)
                    row['found'][depth] = [int(ok.sum()), int(ok5.sum())]
                    if ok5.any():
                        row['nose_down_deg'][depth] = round(float(down[ok5].median()), 1)
                    row['hit'][depth] = {x: round(float((e[:, i] <= .005).float().mean()), 2) for i, x in enumerate(PARTS) if (e[:, i] <= .005).any()}
                out.append(row)
            print('TILT', above, b, N, {a['gripper_yaw_to_inward_normal']: {d: v[1] for d, v in a['found'].items()} for a in out[-13:]}, flush=True)
    json.dump(dict(note=tilted.__doc__, clearance='found: [1 cm, 5 mm]; hit: 5 mm', rows=out, seconds=round(time.time() - t0)), open(HERE / 'results/preview_tilt.json', 'w'), indent=1)
    print('TILT seconds', round(time.time() - t0))


def main():
    r = Robot(DEV)
    S, L, out = Shapes(r), Level(r), dict(speed={})
    torch.manual_seed(0)
    q = ik.seeds(r, 200_000, 1)
    s = torch.full((len(q), 2), .1442, device=DEV)
    W = r.stand(torch.zeros(len(q), 3, device=DEV), s)

    def rate(name, n, f):
        f()
        with Load() as l:
            f()
        out['speed'][name] = dict(per_s=round(n / l.dt), gpu_percent=l.gpu, gpu_mb=l.mb)
        print(name, out['speed'][name], flush=True)
    rate('forward kinematics + Jacobian', 200_000 * 20, lambda: [r.arm(q, True) for _ in range(20)])
    rate('IK solutions (60 steps)', 400_000, lambda: ik.solve(r, r.arm(q[:12500])[:, :3, 3], q[:12500, 0], .1, starts=32))
    rate('self collision (19 pairs)', 40_000, lambda: S.self_distance(q[:40_000], s[:40_000]))
    box = table(torch.zeros(20_000, 2, device=DEV), torch.zeros(20_000, device=DEV), torch.ones(20_000, 2, device=DEV), torch.full((20_000,), .75, device=DEV))
    rate('robot against a table with legs', 20_000, lambda: S.box_distance(W[:20_000], q[:20_000], s[:20_000], box))

    # tolerance of the level gripper: body fixed and level, random TCP positions around the shoulder and random yaw
    n = 3000
    g = torch.Generator(device=DEV).manual_seed(0)
    u = lambda lo, hi: lo + (hi - lo) * torch.rand(n, generator=g, device=DEV)
    p, y = torch.stack((L.shoulder[0] + u(-.95, .95), u(-.95, .95), u(.55, 1.15)), -1), u(-math.pi, math.pi)
    out['fixed_body'] = dict(targets=n, region='|x|, |y| <= 0.95 m around the shoulder, TCP height 0.55 - 1.15 m, any yaw', proven_outside=round(float(L.outside(p).float().mean()), 3), found={})
    t0 = time.time()
    any_q = ik.solve(r, p, y, math.pi, starts=48, use_yaw=False)['ok'].any(1)
    out['fixed_body']['found']['any orientation (W0)'] = round(float(any_q.float().mean()), 3)
    for deg in (.5, 2, 5, 10, 20, 30):
        a = ik.solve(r, p, y, math.radians(deg), starts=48)
        b = ik.solve(r, p, y, math.radians(deg), starts=48, use_yaw=False)['ok'].any(1)
        k = a['ok']
        d = S.self_distance(a['q'][k], None)
        free = torch.zeros_like(k)
        free[k] = d > S.margin
        out['fixed_body']['found'][f'tilt <= {deg} deg'] = dict(any_yaw_W1=round(float(b.float().mean()), 3), given_yaw_W2=round(float(k.any(1).float().mean()), 3), and_free_of_itself_W3=round(float(free.any(1).float().mean()), 3))
        print(deg, out['fixed_body']['found'][f'tilt <= {deg} deg'], flush=True)
    out['fixed_body']['seconds'] = round(time.time() - t0, 1)

    # table: straight edge along y, inside is x > 0; level gripper, body level; largest depth of the TCP for which some standing place is found
    t0, rows, m = time.time(), [], S.margin
    for top in (.65, .75, .85):
        z = top + .052                                                      # TCP height of the grasps of ee_trajectory_isaac
        q = level_poses(r, z)
        q = q[S.self_distance(q, torch.full((len(q), 2), .1442, device=DEV)) > m]
        T = r.arm(q)
        yb = tilt(T[:, :3, :3])[1]
        s = torch.full((len(q), 2), .1442, device=DEV)
        axle = r.stand(torch.zeros(len(q), 3, device=DEV), s)
        for alpha in range(0, 181, 15):                                   # yaw of the gripper against the inward normal
            best, places, block, wall = None, {}, {}, {}
            for depth in [x / 100 for x in range(5, 46, 5)]:
                th = math.radians(alpha) - yb                               # heading of the body
                R = rz(th)
                pos = torch.tensor([depth, 0.], device=DEV) - (R[:, :2, :2] @ (axle[:, :3, :3] @ T[:, :3, 3, None] + axle[:, :3, 3:])[:, :2])[..., 0]
                Wd = r.stand(torch.cat((pos, th[:, None]), -1), s)
                N = len(q)
                box = table(torch.tensor([[.6, 0.]], device=DEV).expand(N, 2), torch.zeros(N, device=DEV), torch.tensor([[1.2, 3.]], device=DEV).expand(N, 2), torch.full((N,), top, device=DEV))
                e, f = S.box_distance(Wd, q, s, box, each=True)
                hit = e <= m
                ok = ~hit.any(1)
                k = e[:, [i for i, p in enumerate(PARTS) if p in ('gripper', 'camera')]].amin(1) > m      # what stops a pose whose gripper itself is free
                one = hit & (hit.sum(1, keepdim=True) == 1)
                block[depth] = {p: [round(float(hit[k, i].float().mean()), 2), round(float(one[k, i].float().mean()), 2)] for i, p in enumerate(PARTS) if hit[k, i].any()}
                w = f[k][hit[k]]
                wall[depth] = {x: round(float((w == i).float().mean()), 2) for i, x in enumerate(FACES)} if len(w) else {}
                places[depth] = int(ok.sum())
                if ok.any():
                    best = depth
            rows.append(dict(table_top=top, tcp_height=round(z, 3), gripper_yaw_to_inward_normal=alpha, arm_poses_tried=len(q), largest_depth_found=best, poses_found=places, parts_hit_and_alone=block, faces_hit=wall))
            print({k: rows[-1][k] for k in ('table_top', 'gripper_yaw_to_inward_normal', 'arm_poses_tried', 'largest_depth_found')}, places, 'at 20 cm:', block[.2], wall[.2], flush=True)
    out['table'] = dict(note='exactly level gripper, level body, clearance 1 cm to a table 1.2 x 3 m with legs, 1 depth every 5 cm; parts_hit_and_alone: share of the poses with a free gripper in which the part hits, and in which nothing else does; heading and place of the body free, no object, no motion', rows=rows, seconds=round(time.time() - t0, 1))
    json.dump(out, open(HERE / 'results/preview.json', 'w'), indent=1)


if __name__ == '__main__':
    import sys
    tilted() if 'tilt' in sys.argv else main()
