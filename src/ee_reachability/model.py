"""Kinematics of the whole robot, read from src/urdf_zentai/urdf/urdf_zentai.urdf (nothing is typed in by hand). Batched torch, any device.

  T_W_TCP = T_WB(b, s) T_B_TCP(q)
  b = (x, y, yaw)   point on the ground under the middle of the driven axle and heading: the point about which a differential drive turns
  s = (left, right) travel of the wheel slides: the body stands on two driven wheels and the caster, so s sets its height, pitch and roll (stand())
  q = Shoulder_Revolve, Shoulder_Bend, Elbow_Bend, Elbow_Twist, Wrist_Twist

TCP frame G as in the URDF: x forward, z DOWN in the level grasp (the camera is above). level(yaw) is that orientation. The TCP frame of ee_trajectory_* is the same turned by 180 deg about x."""
import json
import math
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ARM = ('Shoulder_Revolve', 'Shoulder_Bend', 'Elbow_Bend', 'Elbow_Twist', 'Wrist_Twist')
SLIDES = ('Left_Slide_Unit', 'Right_Slide_Unit')


def robot_dir():
    """The model is a submodule; a worktree may hold an empty folder instead."""
    for p in (os.environ.get('ZENTAI'), HERE.parent / 'urdf_zentai', Path.home() / 'test_ws/src/urdf_zentai'):
        if p and (Path(p) / 'urdf/urdf_zentai.urdf').exists():
            return Path(p)
    raise FileNotFoundError('urdf_zentai: set ZENTAI')


def rpy_matrix(r):
    (cr, sr), (cp, sp), (cy, sy) = ((math.cos(x), math.sin(x)) for x in r)
    return torch.tensor([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]], dtype=torch.float64)


def frame(xyz, rpy=(0., 0., 0.)):
    T = torch.eye(4, dtype=torch.float64)
    T[:3, :3], T[:3, 3] = rpy_matrix(rpy), torch.tensor(xyz, dtype=torch.float64)
    return T


def turn(axis, a):
    """Rotations about a unit axis [3] by the angles a [N] -> [N, 3, 3]."""
    x, y, z = axis
    K = torch.tensor([[0., -z, y], [z, 0., -x], [-y, x, 0.]], dtype=a.dtype, device=a.device)
    s, c = torch.sin(a)[:, None, None], torch.cos(a)[:, None, None]
    return torch.eye(3, dtype=a.dtype, device=a.device) + s * K + (1 - c) * (K @ K)


def rz(a):
    return turn((0., 0., 1.), a)


def log3(R):
    """Rotation vector [N, 3] of [N, 3, 3]."""
    v = torch.stack((R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]), -1) / 2
    s, c = v.norm(dim=-1), (R.diagonal(dim1=1, dim2=2).sum(-1) - 1) / 2
    a = torch.atan2(s, c)
    k = torch.where(s > 1e-7, a / s.clamp_min(1e-12), torch.ones_like(s))
    return v * k[:, None]


def level(yaw):
    """Orientation of G in the level grasp with this yaw."""
    return rz(yaw) @ torch.diag(torch.tensor([1., -1., -1.], dtype=yaw.dtype, device=yaw.device))


def tilt(R):
    """Angle between the z axis of G and straight down; yaw of its x axis."""
    return torch.atan2(R[:, :2, 2].norm(dim=-1), -R[:, 2, 2]), torch.atan2(R[:, 1, 0], R[:, 0, 0])


class Robot:
    def __init__(self, device='cuda:0', dtype=torch.float32, settings=None):
        self.device, self.dtype = device, dtype
        self.set = json.load(open(settings or HERE / 'settings.json'))
        self.dir = robot_dir()
        root = ET.parse(self.dir / 'urdf/urdf_zentai.urdf').getroot()
        num = lambda t: tuple(float(x) for x in t.split())
        self.joints, self.links = {}, [l.get('name') for l in root.findall('link')]
        for j in root.findall('joint'):
            o, a, l = j.find('origin'), j.find('axis'), j.find('limit')
            self.joints[j.get('name')] = dict(type=j.get('type'), parent=j.find('parent').get('link'), child=j.find('child').get('link'), T=frame(num(o.get('xyz')), num(o.get('rpy'))), axis=num(a.get('xyz')) if a is not None else (0., 0., 0.), limit=dict(l.attrib) if l is not None else {})
        self.up = {j['child']: n for n, j in self.joints.items()}
        self.order = []                                                     # joints from the root outwards
        have, left = {'base_link'}, dict(self.joints)
        while left:
            for n, j in list(left.items()):
                if j['parent'] in have:
                    have.add(j['child']), self.order.append(n), left.pop(n)
        self.meshes = {l.get('name'): [(c.find('geometry/mesh').get('filename').split('/')[-1], frame(num(c.find('origin').get('xyz')), num(c.find('origin').get('rpy')))) for c in l.findall('collision')] for l in root.findall('link')}
        L = self.set['joint_limits']
        self.lo, self.hi = (self.t([L[n][k] for n in ARM]) for k in ('lower', 'upper'))
        m = self.set['elbow_motor_limits']
        self.motor = (m['lower'], m['upper'])
        self.tcp = frame(self.set['tcp']['xyz'])
        # chain base_link -> TCP: constant transforms between the moving joints
        chain, link = [], self.set['tcp']['parent']
        while link != 'base_link':
            chain.append(self.up[link])
            link = self.joints[self.up[link]]['parent']
        T, self.C, axes = torch.eye(4, dtype=torch.float64), [], []
        names = []
        for n in chain[::-1]:
            T = T @ self.joints[n]['T']
            if self.joints[n]['type'] != 'fixed':
                self.C.append(T), axes.append(self.joints[n]['axis']), names.append(n)
                T = torch.eye(4, dtype=torch.float64)
        assert tuple(names) == ARM
        self.C, self.end, self.axes = [c.to(device, dtype) for c in self.C], (T @ self.tcp).to(device, dtype), axes
        self._stand_geometry()
        self.v_joint = self.t([self.set['speed_limits'][n] for n in ('Shoulder_Revolve', 'Shoulder_Bend')])

    def t(self, x):
        return torch.as_tensor(x, device=self.device, dtype=self.dtype)

    # ------------------------------------------------------------------ arm
    def arm(self, q, jac=False):
        """T_B_TCP [N, 4, 4]; geometric Jacobian [N, 6, 5] (linear, angular; base frame, at the TCP)."""
        N = len(q)
        R, p, o, w = torch.eye(3, device=q.device, dtype=q.dtype).expand(N, 3, 3), torch.zeros(N, 3, device=q.device, dtype=q.dtype), [], []
        for i, c in enumerate(self.C):
            p, R = p + (R @ c[:3, 3]), R @ c[:3, :3]
            if jac:
                o.append(p), w.append(R @ self.t(self.axes[i]))
            R = R @ turn(self.axes[i], q[:, i])
        p, R = p + R @ self.end[:3, 3], R @ self.end[:3, :3]
        T = torch.zeros(N, 4, 4, device=q.device, dtype=q.dtype)
        T[:, :3, :3], T[:, :3, 3], T[:, 3, 3] = R, p, 1.
        if not jac:
            return T
        return T, torch.stack([torch.cat((torch.linalg.cross(a, p - b), a), -1) for a, b in zip(w, o)], -1)

    def link_poses(self, q, s=None, finger=None, elbow_motors=True):
        """{link: [N, 4, 4]} in base_link, all links; wheels and caster at 0."""
        N = len(q)
        s = torch.zeros(N, 2, device=q.device, dtype=q.dtype) if s is None else s
        v = {n: q[:, i] for i, n in enumerate(ARM)} | {n: s[:, i] for i, n in enumerate(SLIDES)}
        if elbow_motors:
            v.update(Elbow_Motor_1=q[:, 2] + q[:, 3], Elbow_Motor_2=q[:, 2] - q[:, 3])
        f = self.set['finger_open'] if finger is None else finger
        v.update({n: torch.full((N,), f, device=q.device, dtype=q.dtype) for n in ('Finger_1', 'Finger_2')})
        P = {'base_link': torch.eye(4, device=q.device, dtype=q.dtype).expand(N, 4, 4)}
        for n in self.order:
            j = self.joints[n]
            T = P[j['parent']] @ j['T'].to(q.device, q.dtype)
            if n in v:
                M = torch.eye(4, device=q.device, dtype=q.dtype).repeat(N, 1, 1)
                if j['type'] == 'prismatic':
                    M[:, :3, 3] = v[n][:, None] * self.t(j['axis'])
                else:
                    M[:, :3, :3] = turn(j['axis'], v[n])
                T = T @ M
            P[j['child']] = T
        return P

    def bodies(self, q, s):
        """Poses of the eight moving bodies only (collision.BODIES), the same as link_poses with far fewer operations."""
        N = len(q)
        if not hasattr(self, '_slide'):
            j = [self.joints[n] for n in SLIDES]
            self._slide = [(x['T'].to(q.device, q.dtype), self.t(x['axis'])) for x in j]
            self._base = self.link_poses(q[:1] * 0)['Chasis_Link'][0]
        out = [torch.eye(4, device=q.device, dtype=q.dtype).expand(N, 4, 4)]
        for i, (T, a) in enumerate(self._slide):
            M = (self._base @ T).repeat(N, 1, 1)
            M[:, :3, 3] = M[:, :3, 3] + s[:, i:i + 1] * (M[0, :3, :3] @ a)
            out.append(M)
        R, p = torch.eye(3, device=q.device, dtype=q.dtype).expand(N, 3, 3), torch.zeros(N, 3, device=q.device, dtype=q.dtype)
        for i, c in enumerate(self.C):
            p, R = p + (R @ c[:3, 3]), (R @ c[:3, :3]) @ turn(self.axes[i], q[:, i])
            M = torch.zeros(N, 4, 4, device=q.device, dtype=q.dtype)
            M[:, :3, :3], M[:, :3, 3], M[:, 3, 3] = R, p, 1.
            out.append(M)
        return out

    def valid(self, q, margin=0.):
        """Joint limits, the two motors of the elbow differential included."""
        m1, m2 = q[:, 2] + q[:, 3], q[:, 2] - q[:, 3]
        lo, hi = self.motor
        return ((q >= self.lo + margin) & (q <= self.hi - margin)).all(-1) & (torch.maximum(m1, m2) <= hi - margin) & (torch.minimum(m1, m2) >= lo + margin)

    def limit_margin(self, q):
        """Smallest distance to a limit [rad], elbow motors included."""
        m = torch.stack((q[:, 2] + q[:, 3], q[:, 2] - q[:, 3]), -1)
        return torch.cat((q - self.lo, self.hi - q, m - self.motor[0], self.motor[1] - m), -1).amin(-1)

    # ------------------------------------------------------------------ body on the ground
    def _stand_geometry(self):
        """Axle centres as functions of the slides, caster pivot, wheel radii (from the meshes), all in base_link."""
        import trimesh
        P = self.link_poses(torch.zeros(2, 5, device=self.device, dtype=self.dtype), self.t([[0., 0.], [1., 1.]]))
        self.axle0 = torch.stack([P[n][0, :3, 3] for n in ('Left_Wheel_Link', 'Right_Wheel_Link')])
        self.axle1 = torch.stack([P[n][1, :3, 3] for n in ('Left_Wheel_Link', 'Right_Wheel_Link')]) - self.axle0
        self.caster = P['Caster_Roll_Link'][0, :3, 3]
        r = {}
        for n, k in (('Left_Wheel_Tire_Link', 'wheel'), ('Caster_Left_Link', 'caster')):
            f, T = self.meshes[n][0]
            v = torch.tensor(trimesh.load(self.dir / 'meshes' / f).vertices, dtype=torch.float64) @ T[:3, :3].T + T[:3, 3]
            ax = torch.tensor(self.joints[self.up[n if k == 'caster' else 'Left_Wheel_Link']]['axis'], dtype=torch.float64)
            r[k] = float((v - (v @ ax)[:, None] * ax).norm(dim=-1).amax())
        self.wheel_r, self.caster_r = r['wheel'], r['caster']
        self.track = float((self.axle0[0] - self.axle0[1])[1].abs())

    def stand(self, b, s):
        """T_WB [N, 4, 4] of base_link for a body that stands on both wheels and the caster (flat ground z = 0; the passive caster roll follows, limit +-22 deg not checked)."""
        A = self.axle0[None] + s[:, :, None] * self.axle1[None]             # [N, 2, 3]
        d, mid = A[:, 0] - A[:, 1], A.mean(1)
        c = self.caster[None].expand(len(s), 3)
        # ground normal n in base_link: n.d = 0, n.(mid - c) = r_wheel cos(roll) - r_caster, |n| = 1
        n = torch.tensor([0., 0., 1.], device=s.device, dtype=s.dtype).expand(len(s), 3)
        for _ in range(6):
            rw = self.wheel_r * (1 - n[:, 1] ** 2).clamp_min(0).sqrt()      # a disc whose axis is tilted against the ground
            u = torch.nn.functional.normalize(torch.linalg.cross(torch.nn.functional.normalize(d, dim=-1), mid - c), dim=-1)      # perpendicular to both
            u = u * torch.sign(u[:, 2:])
            e = mid - c
            k = (rw - self.caster_r) / (e * e).sum(-1).sqrt()               # e has no part along d worth mentioning: n = cos u + sin e/|e|
            e1 = torch.nn.functional.normalize(e - (e * torch.nn.functional.normalize(d, dim=-1)).sum(-1, True) * torch.nn.functional.normalize(d, dim=-1), dim=-1)
            k = (rw - self.caster_r) / (e * e1).sum(-1)
            n = (1 - k ** 2).clamp_min(0).sqrt()[:, None] * u + k[:, None] * e1
        x = torch.nn.functional.normalize(torch.stack((n[:, 2], torch.zeros_like(n[:, 0]), -n[:, 0]), -1), dim=-1)      # heading: base_link x projected on the ground
        y = torch.linalg.cross(n, x)
        R = rz(b[:, 2]) @ torch.stack((x, y, n), 1)
        T = torch.zeros(len(s), 4, 4, device=s.device, dtype=s.dtype)
        p = -(R @ mid[..., None])[..., 0]                                   # axle middle at (b_x, b_y, r_wheel)
        T[:, :3, :3], T[:, 3, 3] = R, 1.
        T[:, 0, 3], T[:, 1, 3], T[:, 2, 3] = p[:, 0] + b[:, 0], p[:, 1] + b[:, 1], p[:, 2] + rw
        return T

    def attitude(self, s):
        """Height of base_link [m], pitch (nose down > 0), roll [rad] for slides s."""
        T = self.stand(torch.zeros(len(s), 3, device=s.device, dtype=s.dtype), s)
        return T[:, 2, 3], torch.atan2(-T[:, 2, 0], T[:, 0, 0]), torch.atan2(T[:, 2, 1], T[:, 2, 2])

    def centre_of_mass(self, q, s):
        """[N, 3] of the whole robot in base_link, fingers open; masses and centres from the URDF."""
        if not hasattr(self, 'inertial'):
            root = ET.parse(self.dir / 'urdf/urdf_zentai.urdf').getroot()
            self.inertial = {}
            for l in root.findall('link'):
                i = l.find('inertial')
                self.inertial[l.get('name')] = (float(i.find('mass').get('value')), self.t([float(x) for x in i.find('origin').get('xyz').split()]))
            self.mass = sum(m for m, _ in self.inertial.values())
        P = self.link_poses(q, s)
        return sum(m * (P[l][:, :3, :3] @ c + P[l][:, :3, 3]) for l, (m, c) in self.inertial.items()) / self.mass

    def stability(self, s, q, payload=0.):
        """Static: smallest distance [m] on the ground from the point under the centre of mass to the edges of the triangle left wheel - right wheel - caster (< 0: tips over). The rocker of the caster turns freely and
        therefore supports at its pivot, not at its two wheels. payload [kg] at the TCP."""
        W = self.stand(torch.zeros(len(s), 3, device=s.device, dtype=s.dtype), s)
        c = self.centre_of_mass(q, s)
        if payload:
            c = (c * self.mass + payload * self.arm(q)[:, :3, 3]) / (self.mass + payload)
        A = self.axle0[None] + s[:, :, None] * self.axle1[None]
        X = torch.stack((A[:, 0], self.caster.expand(len(s), 3), A[:, 1], c), 1)      # counter-clockwise seen from above
        g = (X @ W[:, :3, :3].transpose(1, 2) + W[:, None, :3, 3])[..., :2]
        out = []
        for i, j in ((0, 1), (1, 2), (2, 0)):
            e, d = g[:, j] - g[:, i], g[:, 3] - g[:, i]
            out.append((e[:, 0] * d[:, 1] - e[:, 1] * d[:, 0]) / e.norm(dim=-1))
        return torch.stack(out, 1).amin(1)

    def fk(self, b, s, q):
        return self.stand(b, s) @ self.arm(q)

    def jacobian(self, b, s, q):
        """d(TCP twist in the world, at the TCP) / d(v, omega | q | s): [N, 6, 2], [N, 6, 5], [N, 6, 2]. Rolling without slip: the driven axle has no sideways speed. J_s by central differences of stand()."""
        W = self.stand(b, s)
        T, J = self.arm(q, True)
        R = W[:, :3, :3]
        p = (W @ T)[:, :3, 3]
        Ja = torch.cat((R @ J[:, :3], R @ J[:, 3:]), 1)
        c, sn, z = torch.cos(b[:, 2]), torch.sin(b[:, 2]), torch.zeros(len(b), device=b.device, dtype=b.dtype)
        Jb = torch.stack((torch.stack((c, sn, z, z, z, z), -1), torch.stack((-(p[:, 1] - b[:, 1]), p[:, 0] - b[:, 0], z, z, z, z + 1), -1)), -1)
        h, cols = 1e-3 if s.dtype == torch.float32 else 1e-5, []
        for i in range(2):
            d = torch.zeros_like(s)
            d[:, i] = h
            A, B = (self.stand(b, s + d) @ T), (self.stand(b, s - d) @ T)
            cols.append(torch.cat(((A - B)[:, :3, 3], log3(A[:, :3, :3] @ B[:, :3, :3].transpose(1, 2))), -1) / (2 * h))
        return Jb, Ja, torch.stack(cols, -1)
