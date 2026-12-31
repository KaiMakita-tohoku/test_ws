"""Forces between the ground and the robot for a motion of the whole body: rigid bodies of the URDF, both driven wheels and a caster that slides freely.

  x = (axle x, y, heading | slides l, r | five joints) at three moments dt apart -> loads of left wheel, right wheel, caster, and what the two wheels must push forwards (each) and sideways (together)
Newton-Euler of eight bodies (masses, centres, inertias of all links lumped); not in it: spin of wheels and rotors, drag of the caster. How well this agrees with the simulator: results/wheels.json.
Sideways force shared by the wheels in proportion to their loads (the most favourable sharing is close to that; the simulator decides by itself)."""
import xml.etree.ElementTree as ET

import torch

G = 9.81


class Ground:
    def __init__(self, robot):
        from collision import BODIES, MOVING
        r = self.r = robot
        dev, dt = r.device, r.dtype
        root = ET.parse(r.dir / 'urdf/urdf_zentai.urdf').getroot()
        z = torch.zeros(1, 5, device=dev, dtype=dt)
        P = r.link_poses(z, torch.zeros(1, 2, device=dev, dtype=dt))
        B0 = [T[0] for T in r.bodies(z, z[:, :2])]
        at = {l: i for i, l in enumerate(BODIES.values())}
        n = len(at)
        m, mr, mrr = torch.zeros(n, device=dev, dtype=dt), torch.zeros(n, 3, device=dev, dtype=dt), torch.zeros(n, 3, 3, device=dev, dtype=dt)
        for l in root.findall('link'):
            i, name = l.find('inertial'), l.get('name')
            if i is None:
                continue
            b = name
            while b not in at:
                b = r.joints[r.up[b]]['parent']
            k = at[b]
            T = torch.linalg.inv(B0[k]) @ P[name][0]
            o, w, I = i.find('origin'), float(i.find('mass').get('value')), i.find('inertia').attrib
            I = r.t([[float(I['ixx']), float(I['ixy']), float(I['ixz'])], [float(I['ixy']), float(I['iyy']), float(I['iyz'])], [float(I['ixz']), float(I['iyz']), float(I['izz'])]])
            from model import rpy_matrix
            Q = T[:3, :3] @ rpy_matrix([float(v) for v in (o.get('rpy') or '0 0 0').split()]).to(dev, dt)
            c = T[:3, :3] @ r.t([float(v) for v in o.get('xyz').split()]) + T[:3, 3]
            J = Q @ (I.diagonal().sum() / 2 * torch.eye(3, device=dev, dtype=dt) - I) @ Q.T
            m[k] += w
            mr[k] += w * c
            mrr[k] += w * c[:, None] * c[None] + J
        self.m, self.c = m, mr / m[:, None]
        self.C = mrr - m[:, None, None] * self.c[:, :, None] * self.c[:, None]
        self.mass, self.half = float(m.sum()), float(r.axle0[0, 1])

    def bodies(self, x):
        """-> centres [N, 8, 3], rotations [N, 8, 3, 3] in the world, base_link pose."""
        s = x[:, 3:5].clamp(0, .252)
        W = self.r.stand(x[:, :3], s)
        T = W[:, None] @ torch.stack(self.r.bodies(x[:, 5:], s), 1)
        return (T[..., :3, :3] @ self.c[..., None])[..., 0] + T[..., :3, 3], T[..., :3, :3], W

    def forces(self, xa, xb, xc, dt):
        """-> dict of [N]: loads nl, nr, nc; f_l, f_r forwards, side (both wheels, to the left); x_c."""
        return self.balance(self.bodies(xa), self.bodies(xb), self.bodies(xc), xb, dt)

    def balance(self, A, B, C, xb, dt):
        e = dt[:, None, None] if torch.is_tensor(dt) else dt
        a = (A[0] - 2 * B[0] + C[0]) / e ** 2
        e = dt[:, None, None, None] if torch.is_tensor(dt) else dt
        R2 = (A[1] - 2 * B[1] + C[1]) / e ** 2
        F = self.m[:, None] * a
        F = torch.cat((F[..., :2], F[..., 2:] + self.m[:, None] * G), -1)
        p = B[0] - torch.cat((xb[:, :2], 0 * xb[:, :1]), 1)[:, None]
        S = B[1] @ self.C @ R2.transpose(-1, -2)
        t = torch.stack((S[..., 1, 2] - S[..., 2, 1], S[..., 2, 0] - S[..., 0, 2], S[..., 0, 1] - S[..., 1, 0]), -1)
        M, F = (torch.linalg.cross(p, F) + t).sum(1), F.sum(1)
        c, s = torch.cos(xb[:, 2]), torch.sin(xb[:, 2])
        fx, fy = c * F[:, 0] + s * F[:, 1], -s * F[:, 0] + c * F[:, 1]
        mx, my = c * M[:, 0] + s * M[:, 1], -s * M[:, 0] + c * M[:, 1]
        k = (B[2][:, :3, :3] @ self.r.caster.to(xb)[:, None])[..., 0] + B[2][:, :3, 3]
        k = k[:, :2] - xb[:, :2]
        kx, ky = c * k[:, 0] + s * k[:, 1], -s * k[:, 0] + c * k[:, 1]
        nc = my / -kx
        both, diff = F[:, 2] - nc, (mx - ky * nc) / self.half
        turn = M[:, 2] / self.half
        return dict(nl=(both + diff) / 2, nr=(both - diff) / 2, nc=nc, fl=(fx - turn) / 2, fr=(fx + turn) / 2, side=fy)

    @staticmethod
    def shares(f):
        n = f['nl'].clamp_min(1.) + f['nr'].clamp_min(1.)
        return f['nl'].clamp_min(1.) / n, f['nr'].clamp_min(1.) / n

    def excess(self, f, mu):
        """Push of each wheel beyond mu * load [N, 2]; > 0: slides."""
        a, b = self.shares(f)
        h = lambda u, v: (u * u + v * v + 1e-4).sqrt()
        return torch.stack((h(f['fl'], a * f['side']) - mu * f['nl'], h(f['fr'], b * f['side']) - mu * f['nr']), 1)

    def along(self, x, last, t, e=.04, smooth=5):
        """The motion x [N, K, 10] at the times t [N, S] (even steps), forces averaged over `smooth` steps -> dict [N, S] with `need`: friction coefficient, `least`: smallest load."""
        from .plans import at
        N, S = t.shape
        p = [at(x, last, (t + d).clamp_min(0))[0].reshape(-1, 10) for d in (-e, 0., e)]
        f = {k: v.view(N, S) for k, v in self.forces(*p, e).items()}
        if smooth > 1:
            f = {k: torch.nn.functional.avg_pool1d(torch.nn.functional.pad(v[:, None], (smooth // 2,) * 2, mode='replicate'), smooth, 1)[:, 0] for k, v in f.items()}
        a, b = self.shares(f)
        f['need'] = torch.maximum((f['fl'] ** 2 + (a * f['side']) ** 2).sqrt() / f['nl'].clamp_min(3.), (f['fr'] ** 2 + (b * f['side']) ** 2).sqrt() / f['nr'].clamp_min(3.))
        f['least'] = torch.minimum(torch.minimum(f['nl'], f['nr']), f['nc'])
        return f
