"""Quick whole-body reachability at a table, for many TCP poses at once (used by maps.py and evaluator.py).

Shared random whole-body poses (library.py: gripper level within 5 deg, TCP at a given height, free of itself and of the ground, centre of mass inside the supports; joints, slides and tilt drawn evenly, then projected) are turned
and shifted so that the TCP is where it is asked; that fixes the base. Surface points thinned to one per 2.5 cm cube, table as exact boxes (board, four legs) in its own frame.
SHARE of poses that fit = share of THIS set of samples (even in joint space, not in the space of base places); it compares places with each other and is not a volume."""
import math

import torch

import tables
from collision import PARTS
from model import tilt

DEV, DZ, BINS = 'cuda:0', .02, (33, 58)                                      # heights 0.66 - 1.16 m have the full number of poses; TCPs above (0.1 % of the moments, far above the table) use the last one
P_NAMES = list(PARTS)


class Fast:
    def __init__(self, cond='C2', n=1024, cube=.025, margin=.01, reach=None):
        self.R = reach or tables.Reach()
        self.cond, self.n, self.margin, self.lib = cond, n, margin, {}
        self.pts = []
        for i, (p, l) in enumerate(self.R.S.part.items()):
            for body, name in l:
                x = self.R.S.points[name]
                u, k = torch.unique((x / cube).floor().long(), dim=0, return_inverse=True)
                c = torch.zeros(len(u), 3, device=DEV).index_add_(0, k, x) / torch.bincount(k)[:, None]
                far = torch.zeros(len(u), device=DEV)
                # the real point nearest to the middle of the cube
                d = (x - c[k]).norm(dim=-1)
                o = torch.argsort(d, descending=True)
                j = torch.zeros(len(u), dtype=torch.long, device=DEV)
                j[k[o]] = o
                self.pts.append((i, body, x[j]))
        self.part = torch.cat([torch.full((len(x),), i, device=DEV) for i, _, x in self.pts])
        self.count = len(self.part)

    def poses(self, b):
        """Library at the height b * DZ -> points relative to the TCP with the gripper heading +x [n, P, 3] (z: world), base (x, y, heading) in the same frame, joints, slides, margin of the joints."""
        if b not in self.lib:
            q, s, W, T, own = self.R.library(self.cond, b * DZ, self.n)
            A = self.R.S.poses(q, s)
            X = torch.cat([x @ (W @ A[body])[:, :3, :3].transpose(1, 2) + (W @ A[body])[:, None, :3, 3] for _, body, x in self.pts], 1)
            y = -tilt(T[:, :3, :3])[1]
            c, sn = torch.cos(y)[:, None], torch.sin(y)[:, None]
            d = X[..., :2] - T[:, None, :2, 3]
            X = torch.stack((c * d[..., 0] - sn * d[..., 1], sn * d[..., 0] + c * d[..., 1], X[..., 2]), -1)
            o = -T[:, :2, 3]
            base = torch.stack((c[:, 0] * o[:, 0] - sn[:, 0] * o[:, 1], sn[:, 0] * o[:, 0] + c[:, 0] * o[:, 1], y), 1)
            self.lib[b] = X, base, q, s, self.R.r.limit_margin(q)
        return self.lib[b]

    def ask(self, l, yaw, z, size, top, thick=None, parts=False, chunk=24, legs=True):
        """TCP l [N, 2] and yaw [N] in the frame of the table (centre at the origin), height z above the ground, size [N, 2], top [N]. -> bin [N], distance [N, n] (with parts: [N, n, 10]; legs='both': [N, n] with the four legs and [N, n] with everything below the board occupied, stacked last)."""
        thick = torch.full_like(top, .03) if thick is None else thick
        b = (z / DZ).round().long().clamp(*BINS)
        out = torch.zeros(len(l), self.n, *((len(P_NAMES),) if parts else (2,) if legs == 'both' else ()), device=DEV)
        for bb in b.unique().tolist():
            X, *_ = self.poses(bb)
            ix = (b == bb).nonzero()[:, 0]
            for k in range(0, len(ix), chunk):
                i = ix[k:k + chunk]
                c, s = torch.cos(yaw[i])[:, None, None], torch.sin(yaw[i])[:, None, None]
                x, y = c * X[None, ..., 0] - s * X[None, ..., 1] + l[i, 0, None, None], s * X[None, ..., 0] + c * X[None, ..., 1] + l[i, 1, None, None]
                zz = X[None, ..., 2] + (z[i] - bb * DZ)[:, None, None] * (X[None, ..., 2] > .3)      # the rest of the height bin: moves the upper body, not the wheels
                h, t, w = size[i] / 2, top[i][:, None, None], thick[i][:, None, None]
                ex, ey = x.abs() - h[:, 0, None, None], y.abs() - h[:, 1, None, None]
                board = self._box(ex, ey, (zz - t + w / 2).abs() - w / 2)
                leg = self._box((ex + .05).abs() - .02, (ey + .05).abs() - .02, zz - t + w)
                d = torch.minimum(board, leg)
                if legs == 'both':
                    d = torch.stack((d.amin(-1), torch.minimum(board, self._box(ex, ey, zz - t + w)).amin(-1)), -1)
                    out[i, :d.shape[1]] = d
                    out[i, d.shape[1]:] = -1.
                    continue
                if parts:
                    d = torch.stack([d[..., self.part == j].amin(-1) for j in range(len(P_NAMES))], -1)
                    out[i, :d.shape[1]] = d
                    out[i, d.shape[1]:] = -1.
                else:
                    d = d.amin(-1)
                    out[i, :d.shape[1]] = d
                    out[i, d.shape[1]:] = -1.
        return b, out

    @staticmethod
    def _box(a, b, c):
        m = torch.maximum(torch.maximum(a, b), c)
        return torch.where(m <= 0, m, (a.clamp_min(0).square() + b.clamp_min(0).square() + c.clamp_min(0).square()).sqrt())


def into_table(p, yaw, tab, i=None):
    """World -> frame of the table. p [N, 2], tab: centre, tyaw (per row)."""
    d, c, s = p - tab['centre'], torch.cos(tab['tyaw']), torch.sin(tab['tyaw'])
    return torch.stack((c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]), 1), yaw - tab['tyaw']


def canon(l, yaw, size):
    """Turns the table by quarter turns (no mirror image: the arm is not symmetric) so that the nearest edge is crossed towards +x. -> depth behind that edge, place along it, yaw to its inward normal, length of the edge, size across."""
    h = size / 2
    e = torch.stack((h[:, 0] + l[:, 0], h[:, 1] + l[:, 1], h[:, 0] - l[:, 0], h[:, 1] - l[:, 1]), 1)      # edges -x, -y, +x, +y
    k = e.argmin(1)
    a = k * math.pi / 2
    c, s = torch.cos(a), torch.sin(a)
    along = -s * l[:, 0] + c * l[:, 1]
    odd = k % 2 == 1
    y = yaw - a
    return e.gather(1, k[:, None])[:, 0], along, torch.atan2(torch.sin(y), torch.cos(y)), torch.where(odd, size[:, 0], size[:, 1]), torch.where(odd, size[:, 1], size[:, 0])


if __name__ == '__main__':
    import time
    F = Fast()
    print('points', F.count)
    g = torch.Generator(device=DEV).manual_seed(1)
    N = 512
    u = lambda a, b: a + (b - a) * torch.rand(N, generator=g, device=DEV)
    size, top = torch.stack((u(.6, 1.5), u(.5, 1.2)), 1), u(.65, .9)
    l, yaw, z = torch.stack((u(-.8, .8), u(-.7, .7)), 1), u(-3.14, 3.14), top + u(.04, .3)
    F.ask(l[:64], yaw[:64], z[:64], size[:64], top[:64])
    torch.cuda.synchronize(); t0 = time.time()
    b, d = F.ask(l, yaw, z, size, top)
    torch.cuda.synchronize(); print('poses/s', round(N * F.n / (time.time() - t0)))
    # against all surface points, same poses, table shifted instead of the robot (heights of the bins)
    same = err = n = 0
    ds = []
    for i in range(0, 160):
        q, s, W, T, own = F.R.library('C2', int(b[i]) * DZ, F.n)
        z0 = torch.zeros(1, device=DEV)
        C = dict(p=l[i:i + 1], yaw=yaw[i:i + 1], centre=torch.zeros(1, 2, device=DEV), tyaw=z0, size=size[i:i + 1], top=top[i:i + 1] - (z[i] - b[i] * DZ))
        k = torch.arange(0, len(q), 8, device=DEV)
        e = F.R.against(q[k], s[k], W[k], T[k], C, torch.zeros(len(k), dtype=torch.long, device=DEV))[0].amin(1)
        ds.append(torch.stack((d[i, k], e), 1))
    ds = torch.cat(ds)
    a, e = ds[:, 0] > .01, ds[:, 1] > .01
    print('compared', len(ds), 'free: fast', round(float(a.float().mean()), 4), 'exact', round(float(e.float().mean()), 4), 'fast free, exact not', round(float((a & ~e).float().mean()), 4), 'fast not, exact free', round(float((~a & e).float().mean()), 4), 'median of difference near contact [mm]', round(1000 * float((ds[:, 0] - ds[:, 1])[ds[:, 1].abs() < .05].median()), 2))
