"""Distances of the real shapes (CAD meshes, not their convex hulls), batched on the GPU.

Every rigid body = all links that move together. Its surface is sampled by points; its inside / outside is a grid of signed distances (voxel). Distance of two bodies = smallest value of the grid of one at the
points of the other, both ways: accurate to about the point spacing and the voxel (measured in tests/test_model.py), negative inside. The five open STLs named in the README of urdf_zentai are filled by their convex hull, small gaps
of other meshes do not matter (sign by winding number).
Two steps: first few points per body (every point of the body is within `cover` of one of them); only where these leave a distance below NEAR possible all points are used. So values below NEAR are as accurate as said above,
larger ones are upper bounds, too large by at most `cover`.
Environment: boxes (table top, legs) with exact distances at the points of all bodies."""
import hashlib
import json

import numpy as np
import torch

from model import HERE, Robot

BODIES = dict(chassis='base_link', slide_l='Left_Slide_Unit_Link', slide_r='Right_Slide_Unit_Link', shoulder='Shoulder_Revolve_Link', upper='Shoulder_Bend_Link', elbow='Elbow_Bend_Link', twist='Elbow_Twist_Link', gripper='Wrist_Twist_Link')
OPEN = ('Gripper_Motor_Link', 'Wrist_Twist_Motor_Link', 'Elbow_Motor_1_Before_Belt_Link', 'Elbow_Motor_2_Before_Belt_Link', 'Livox_Mid360_Link')
MOVING = {'Left_Slide_Unit', 'Right_Slide_Unit', 'Shoulder_Revolve', 'Shoulder_Bend', 'Elbow_Bend', 'Elbow_Twist', 'Wrist_Twist'}      # wheels turn about their axis, caster, crank and motor rotors: taken at zero
# neighbours in the chain share a joint: their shapes touch there by construction. The free range of a joint itself is its limit, not a matter of this check.
# upper - twist: the bearing of the elbow twist sits inside the fork of the upper arm, 1 - 5 mm away in every pose (the MJCF leaves the pair out as well)
# for distances to the surroundings the bodies are divided further: part -> (body, links; None: all others of the body)
PARTS = dict(base=('chassis', None), lidar=('chassis', ('Livox_Mid360_Link',)), slides=('slides', None), shoulder=('shoulder', None), upper_arm=('upper', None), elbow=('elbow', None), wrist=('twist', None),
             forearm=('gripper', ('Wrist_Twist_Link', 'Lower_Arm_Frame_Link', 'Wrist_Twist_Bearing_Link')), gripper=('gripper', None), camera=('gripper', ('Camera_Link',)))
# 'wrist' is the joint block at the elbow end of the forearm (elbow twist + motor of the wrist twist); the forearm is the 0.35 m tube that turns with the gripper
FACES = ('top', 'side', 'underside', 'leg')
PAIRS = [(a, b) for i, a in enumerate(BODIES) for b in list(BODIES)[i + 1:] if (a, b) not in {('chassis', 'slide_l'), ('chassis', 'slide_r'), ('chassis', 'shoulder'), ('shoulder', 'upper'), ('upper', 'elbow'), ('elbow', 'twist'), ('twist', 'gripper'), ('slide_l', 'slide_r'), ('upper', 'twist')}]


NEAR = .05


class Shapes:
    def __init__(self, robot: Robot, rebuild=False):
        self.r, c = robot, robot.set['collision']
        self.voxel, self.margin = c['voxel'], c['margin']
        key = hashlib.sha256(((robot.dir / 'urdf/urdf_zentai.urdf').read_bytes() + json.dumps([c['voxel'], c['points_per_m2'], robot.set['finger_open'], 5]).encode())).hexdigest()[:12]
        f = HERE / 'cache' / f'shapes_{key}.pt'
        if rebuild or not f.exists():
            torch.save(self._build(c), f)
        d = torch.load(f, map_location=robot.device, weights_only=False)
        self.info = d['info']
        self.points, self.label = {k: v.to(robot.dtype) for k, v in d['points'].items()}, d['label']
        self.grid, self.low = {k: v.to(torch.float32) for k, v in d['grid'].items()}, {k: v.to(robot.dtype) for k, v in d['low'].items()}
        self.few, self.cover, self.part = {}, {}, {}
        for p, (body, links) in PARTS.items():
            for b in (('slide_l', 'slide_r') if body == 'slides' else (body,)):
                lab = d['label'][b]
                mine = lambda ls: torch.isin(lab, torch.tensor([robot.links.index(l) for l in ls], device=lab.device))
                others = [l for q, (c2, ls) in PARTS.items() if c2 == body and ls for l in ls]
                self.points[f'{p}@{b}'] = self.points[b][mine(links) if links else ~mine(others)]
                self.part.setdefault(p, []).append((b, f'{p}@{b}'))
        for k, x in self.points.items():
            u, i = torch.unique((x / .04).floor().long(), dim=0, return_inverse=True)
            c = torch.zeros(len(u), 3, device=x.device, dtype=x.dtype).index_add_(0, i, x) / torch.bincount(i)[:, None]
            j = torch.cdist(c, x).argmin(1)                                 # points of the body, one per cube of 4 cm
            self.few[k], self.cover[k] = x[j], float(torch.cdist(x, x[j]).amin(1).max())

    def _build(self, c):
        import trimesh
        import warp as wp
        wp.init()
        r = self.r
        rd = Robot('cpu', torch.float64)
        P = rd.link_poses(torch.zeros(1, 5, dtype=torch.float64))
        root = {}
        for l in rd.links:
            k = l
            while k != 'base_link' and rd.up[k] not in MOVING:
                k = rd.joints[rd.up[k]]['parent']
            root[l] = k
        out = dict(points={}, label={}, grid={}, low={}, info={})

        @wp.kernel
        def query(mesh: wp.uint64, x: wp.array(dtype=wp.vec3), d: wp.array(dtype=wp.float32)):
            i = wp.tid()
            q = wp.mesh_query_point_sign_winding_number(mesh, x[i], 2.)
            y = wp.mesh_eval_position(mesh, q.face, q.u, q.v)
            d[i] = q.sign * wp.length(x[i] - y)
        for name, base in BODIES.items():
            parts, hulled, owner = [], [], []
            for l in [l for l in rd.links if root[l] == base]:
                T = (torch.linalg.inv(P[base][0]) @ P[l][0]).numpy()
                for file, o in rd.meshes[l]:
                    m = trimesh.load(rd.dir / 'meshes' / file)
                    if not m.is_watertight:
                        m.merge_vertices(digits_vertex=5)
                    if l in OPEN:
                        m, _ = m.convex_hull, hulled.append(l)
                    parts.append(m.apply_transform(T @ o.numpy())), owner.append(l)
            pts, lab = [], []
            for m, l in zip(parts, owner):
                x = np.concatenate((trimesh.sample.sample_surface(m, max(60, int(m.area * c['points_per_m2'])), seed=0)[0], m.vertices[[np.argmax(m.vertices @ d) for d in np.vstack((np.eye(3), -np.eye(3)))]]))
                pts.append(x), lab.append(np.full(len(x), rd.links.index(l)))
            pts, lab = np.concatenate(pts), np.concatenate(lab)
            lo, hi = np.min([m.bounds[0] for m in parts], 0) - .12, np.max([m.bounds[1] for m in parts], 0) + .12
            n = np.ceil((hi - lo) / c['voxel']).astype(int) + 1
            g = np.stack(np.meshgrid(*[lo[i] + c['voxel'] * np.arange(n[i]) for i in range(3)], indexing='ij'), -1).reshape(-1, 3).astype(np.float32)
            best = None
            for m in parts:                                                 # union of the parts
                w = wp.Mesh(wp.array(m.vertices.astype(np.float32), dtype=wp.vec3, device='cuda:0'), wp.array(m.faces.astype(np.int32).flatten(), dtype=wp.int32, device='cuda:0'), support_winding_number=True)
                x, d = wp.array(g, dtype=wp.vec3, device='cuda:0'), wp.zeros(len(g), dtype=wp.float32, device='cuda:0')
                wp.launch(query, len(g), inputs=[w.id, x, d], device='cuda:0')
                t = wp.to_torch(d).clone()
                best = t if best is None else torch.minimum(best, t)
            # points inside another part of the same body are no surface
            out['points'][name], out['low'][name], out['grid'][name] = torch.tensor(pts), torch.tensor(lo), best.view(*n.tolist()).half().cpu()
            keep = self._look(out['grid'][name].float().cuda(), torch.tensor(lo).cuda(), torch.tensor(pts).cuda()[None], c['voxel'])[0] > -c['voxel']
            out['points'][name], out['label'][name] = out['points'][name][keep.cpu()], torch.tensor(lab)[keep.cpu()]
            out['info'][name] = dict(parts=len(parts), filled_by_hull=hulled, points=int(keep.sum()), grid=n.tolist(), box=[(lo + .12).round(4).tolist(), (hi - .12).round(4).tolist()])
        return out

    @staticmethod
    def _look(grid, low, x, voxel):
        """Trilinear value at x [N, P, 3]; outside the grid at least the value at its border + the way to it (a lower bound is not needed: it is > .12)."""
        n = torch.tensor(grid.shape, device=x.device)
        u = (x - low.to(x.dtype)) / voxel
        c = u.clamp(torch.zeros(3, device=x.device, dtype=x.dtype), (n - 1).to(x.dtype))
        g = (2 * c / (n - 1) - 1).flip(-1)[None, None].to(torch.float32)
        v = torch.nn.functional.grid_sample(grid[None, None], g.view(1, 1, -1, 1, 3) if g.dim() != 5 else g, align_corners=True)[0, 0].reshape(x.shape[:-1])
        return v + voxel * (u - c).norm(dim=-1)

    def poses(self, q, s=None):
        s = torch.zeros(len(q), 2, device=q.device, dtype=q.dtype) if s is None else s
        return dict(zip(BODIES, self.r.bodies(q, s)))

    def _points_in(self, P, i, j, pts, k=None):
        A, B = (P[j], P[i]) if k is None else (P[j][k], P[i][k])
        T = _inv(A) @ B                                                     # points of i in the frame of j
        return self._look(self.grid[j], self.low[j], pts[i] @ T[:, :3, :3].transpose(1, 2) + T[:, None, :3, 3], self.voxel).amin(-1)

    def pair(self, P, a, b, fine=2_000_000):
        """Distance of two bodies [N]."""
        out = None
        for i, j in ((a, b), (b, a)):
            d = self._points_in(P, i, j, self.few)
            k = (d < NEAR + self.cover[i]).nonzero()[:, 0]
            step = max(1, fine // len(self.points[i]))
            for m in range(0, len(k), step):
                h = k[m:m + step]
                d[h] = torch.minimum(d[h], self._points_in(P, i, j, self.points, h))
            out = d if out is None else torch.minimum(out, d)
        return out

    def self_distance(self, q, s=None, chunk=16384, pairs=PAIRS, each=False):
        out = []
        for k in range(0, len(q), chunk):
            P = self.poses(q[k:k + chunk], None if s is None else s[k:k + chunk])
            out.append(torch.stack([self.pair(P, a, b) for a, b in pairs], 1))
        out = torch.cat(out)
        return out if each else out.amin(1)

    def box_distance(self, W, q, s, boxes, chunk=8192, each=False, fine=1_500_000):
        """Distance to the nearest box: [N], or with each=True per part [N, len(PARTS)] and the face of the table it is nearest to [N, len(PARTS)] (index in FACES; box 0 is the board, the others are legs).
        W [N, 4, 4] pose of base_link; boxes (T [N, B, 4, 4] centre pose in the world, half [N, B, 3])."""
        T, half = boxes
        out, face = [], []

        def dist(M, h, pts):
            x = pts @ M[:, :3, :3].transpose(-1, -2) + M[:, None, :3, 3]
            e = x.abs() - h[:, None]
            d, i = (e.clamp_min(0).norm(dim=-1) + e.amax(-1).clamp_max(0)).min(-1)
            a = torch.arange(len(i), device=i.device)
            up = e[a, i].argmax(-1) == 2
            return d, torch.where(up, torch.where(x[a, i, 2] > 0, 0, 2), 1)
        for k in range(0, len(q), chunk):
            i = slice(k, k + chunk)
            P, row, col = self.poses(q[i], s[i]), [], []
            I, h, B = _inv(T[i].flatten(0, 1)), half[i].flatten(0, 1), T.shape[1]
            leg = torch.arange(len(I), device=I.device) % B > 0
            for part in self.part.values():
                D, Fc = None, None
                for body, name in part:
                    M = I @ (W[i] @ P[body]).repeat_interleave(B, 0)
                    d, f = dist(M, h, self.few[name])
                    n = (d < NEAR + self.cover[name]).nonzero()[:, 0]
                    step = max(1, fine // len(self.points[name]))
                    for m in range(0, len(n), step):
                        x = n[m:m + step]
                        d2, f2 = dist(M[x], h[x], self.points[name])
                        better = d2 < d[x]
                        d[x], f[x] = torch.where(better, d2, d[x]), torch.where(better, f2, f[x])
                    f = torch.where(leg, 3, f)
                    D, Fc = (d, f) if D is None else (torch.minimum(D, d), torch.where(d < D, f, Fc))
                d, b = D.view(-1, B).min(1)
                row.append(d), col.append(Fc.view(-1, B).gather(1, b[:, None])[:, 0])
            out.append(torch.stack(row, 1)), face.append(torch.stack(col, 1))
        out, face = torch.cat(out), torch.cat(face)
        return (out, face) if each else out.amin(1)


def _inv(T):
    """Inverse of rigid transforms."""
    R = T[:, :3, :3].transpose(1, 2)
    I = torch.zeros_like(T)
    I[:, :3, :3], I[:, :3, 3], I[:, 3, 3] = R, -(R @ T[:, :3, 3:])[..., 0], 1.
    return I


def table(centre, yaw, size, top, thick=.03, leg=.04, inset=.03, legs=True):
    """legs: True | False | 'solid': nothing fits under the table (closed down to the floor).
    Boxes of tables: top board and four legs. centre [N, 2], yaw [N], size [N, 2], top [N] height of the upper face. Leg size and place: provisional."""
    from model import rz
    N, dev, dt = len(top), top.device, top.dtype
    R = rz(yaw)
    off, half = [torch.zeros(N, 2, device=dev, dtype=dt)], [torch.cat((size / 2, torch.full((N, 1), thick / 2, device=dev, dtype=dt)), -1)]
    z = [top - thick / 2]
    if legs == 'solid':
        off.append(off[0]), half.append(torch.cat((size / 2, (top - thick)[:, None] / 2), -1)), z.append((top - thick) / 2)
    elif legs:
        for a, b in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            off.append((size / 2 - inset - leg / 2) * torch.tensor([a, b], device=dev, dtype=dt))
            half.append(torch.stack((torch.full_like(top, leg / 2), torch.full_like(top, leg / 2), (top - thick) / 2), -1))
            z.append((top - thick) / 2)
    T = torch.zeros(N, len(off), 4, 4, device=dev, dtype=dt)
    for i, (o, h) in enumerate(zip(off, z)):
        T[:, i, :3, :3], T[:, i, 3, 3] = R, 1.
        T[:, i, :3, 3] = torch.cat(((R[:, :2, :2] @ o[..., None])[..., 0] + centre, h[:, None]), -1)
    return T, torch.stack(half, 1)
