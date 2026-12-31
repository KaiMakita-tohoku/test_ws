"""Beginnings for the search of forward.py: many random drives of a base that only goes forwards (particles, thrown away and doubled by how well the hand stays inside the poses of the arm), then the chain of arm poses that changes least (dynamic programming). Only beginnings: nothing here is a condition or a given way.

  poses of the arm: ee_reachability library of level grasps, by height, place and yaw of the hand in the frame of the base"""
import math

import torch

DEV, D = 'cuda:0', math.pi / 180
DZ, CELL, LOW, NC = .05, .075, -1.35, 36                                     # height bins; places in the frame of the base: 36 x 36 cells of 7.5 cm, 16 yaws
wrap = lambda a: torch.remainder(a + math.pi, 2 * math.pi) - math.pi


class Drives:
    def __init__(self, R, many=40_000, few=6000):
        self.R, self.many, self.few, self.maps = R, many, few, {}
        r = R.r
        self.shoulder = (r.stand(torch.zeros(1, 3, device=DEV), torch.full((1, 2), .126, device=DEV)) @ r.link_poses(torch.zeros(1, 5, device=DEV), torch.full((1, 2), .126, device=DEV))['Shoulder_Link' if 'Shoulder_Link' in r.links else r.joints['Shoulder_Revolve']['child']])[0, :2, 3]

    def tilted(self, k, p):
        """As `library`, hand pitched by p * 15 deg (+-5, roll +-5)."""
        import whole as B
        q, s, W, T = B.pitched(self.R.r, 3 * self.many, 'C2', round(k * DZ, 3), (15 * p - 5) * D, (15 * p + 5) * D, seed=1000 * k + 10 * p + 7, roll=5 * D)
        if not len(q):
            raise ValueError
        o = self.R.own(q, s, W)
        i = (o > self.R.S.margin).nonzero()[:self.many, 0]
        if len(i) < 100:
            raise ValueError
        return q[i], s[i], W[i], T[i], o[i]

    def at(self, k, p=0):
        """Poses at the height k * DZ: density over the cells, and `few` of them."""
        if (k, p) not in self.maps:
            from model import tilt
            try:
                q, s, W, T, _ = self.R.library('C2', round(k * DZ, 3), self.many) if p == 0 else self.tilted(k, p)
            except ValueError:                                               # no level pose so high: the next lower height
                self.maps[k, p] = self.at(k - 1, p) if k > 13 else self.at(k, 0)
                print('NO POSE at the height', round(k * DZ, 2), 'pitch', 15 * p, flush=True)
                return self.maps[k, p]
            y = tilt(T[:, :3, :3])[1]
            n = len(q)
            c = ((T[:, :2, 3] - LOW) / CELL).long().clamp(0, NC - 1)
            w = torch.round(wrap(y) / (math.pi / 8)).long() % 16
            H = torch.bincount((c[:, 0] * NC + c[:, 1]) * 16 + w, minlength=NC * NC * 16).float()
            i = torch.arange(min(self.few, n), device=DEV)
            self.maps[k, p] = (H / H.max()).view(NC, NC, 16), torch.cat((T[i, :2, 3], y[i, None], s[i], q[i]), 1)
        return self.maps[k, p]

    def sample(self, goal, live, tab, phi=None, near=None, still=None, runs=16, P=1536, gen=None, pitch=None):
        """One motion: goal [K, 4+] of the hand, tab: centre, tyaw, half. phi: edges that count [E], near [K]: base within 13.5 deg of one of them there. -> x [runs, K, 10]"""
        K, L = len(goal), int(live.sum())
        g = goal[:L]
        zk = (g[:, 2] / DZ).round().long().tolist()
        pk = [0] * L if pitch is None else (pitch[:L] / (15 * D)).round().long().clamp(-2, 2).tolist()
        u = lambda *s: torch.rand(*s, device=DEV, generator=gen)
        z = lambda *s: torch.randn(*s, device=DEV, generator=gen)
        _, S = self.at(zk[0], pk[0])
        i = torch.randint(len(S), (runs, P), device=DEV, generator=gen)
        th = g[0, 3] - S[i, 2]
        c, s = torch.cos(th), torch.sin(th)
        b = torch.stack((g[0, 0] - c * S[i, 0] + s * S[i, 1], g[0, 1] - s * S[i, 0] - c * S[i, 1], th), -1)
        v, w = (.2 + 1.8 * u(runs, P)), .5 * z(runs, P)
        T, A, tot = [], [], torch.zeros(runs, P, device=DEV)
        ct, st = torch.cos(tab['tyaw']), torch.sin(tab['tyaw'])
        for k in range(L):
            if k:
                v = (v + .25 * z(runs, P)).clamp(.16, 2.8)
                w = (w + .5 * z(runs, P)).clamp(-2.5, 2.5)
                w = w.clamp(-1.5 / v, 1.5 / v)
                if still and k * .1 < .5:
                    v = v.clamp_max(.3 * k * .1 / .1)
                h = b[..., 2] + w * .05
                b = torch.stack((b[..., 0] + .1 * v * torch.cos(h), b[..., 1] + .1 * v * torch.sin(h), b[..., 2] + .1 * w), -1)
            c, s = torch.cos(b[..., 2]), torch.sin(b[..., 2])
            d = g[k, :2] - b[..., :2]
            p = torch.stack((c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]), -1)
            H, _ = self.at(zk[k], pk[k])
            m = ((p - LOW) / CELL).long()
            out = ((m < 0) | (m >= NC)).any(-1)
            m = m.clamp(0, NC - 1)
            f = H[m[..., 0], m[..., 1], torch.round(wrap(g[k, 3] - b[..., 2]) / (math.pi / 8)).long() % 16]
            sh = b[..., :2] + torch.stack((c * self.shoulder[0] - s * self.shoulder[1], s * self.shoulder[0] + c * self.shoulder[1]), -1) - tab['centre']
            e = torch.stack((ct * sh[..., 0] + st * sh[..., 1], -st * sh[..., 0] + ct * sh[..., 1]), -1).abs() - tab['half']
            e = e.clamp_min(0).norm(dim=-1) + e.amax(-1).clamp_max(0)
            r = p.norm(dim=-1)
            cost = torch.where((f <= 0) | out, 3. + 4. * (r - .6).clamp_min(0), .25 * -torch.log(f.clamp_min(1e-3))) + (3. + 10. * (.12 - e)) * (e < .12) + .03 * w * w + .02 * v * v
            if phi is not None and bool(near[k]):
                a = wrap(2 * (b[..., 2, None] - phi)).abs().amin(-1) / 2 / D
                cost = cost + (a > 12.) * 2. + .1 * (a - 12.).clamp_min(0)
            tot = tot + cost
            pr = torch.softmax(-cost, 1)
            a = (torch.searchsorted(pr.cumsum(1).contiguous(), ((torch.arange(P, device=DEV)[None] + u(runs, 1)) / P)).clamp_max(P - 1))
            T.append(b), A.append(a)
            b, v, w, tot = b.gather(1, a[..., None].expand(-1, -1, 3)), v.gather(1, a), w.gather(1, a), tot.gather(1, a)
        j = tot.argmin(1)
        way = [None] * L
        for k in reversed(range(L)):                                         # ancestors
            j = A[k].gather(1, j[:, None])[:, 0]
            way[k] = T[k][torch.arange(runs, device=DEV), j]
        way = torch.stack(way, 1)                                            # [runs, L, 3]
        x = torch.cat((way, self.arms(way, g, zk, pk, tab)), -1)
        return torch.cat((x, x[:, -1:].expand(-1, K - L, -1)), 1), tot.amin(1)

    def arms(self, way, g, zk, pk, tab, M=32):
        """Chain of M nearest poses per knot with the least change."""
        runs, L = way.shape[:2]
        c, s = torch.cos(way[..., 2]), torch.sin(way[..., 2])
        d = g[None, :, :2] - way[..., :2]
        p = torch.stack((c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]), -1)
        y = wrap(g[None, :, 3] - way[..., 2])
        Q, C = [], []
        for k in range(L):
            S = self.at(zk[k], pk[k])[1]
            e = (p[:, k, None] - S[None, :, :2]).square().sum(-1) / .1 ** 2 + (wrap(y[:, k, None] - S[None, :, 2]) / .25).square()
            v, i = e.topk(M, 1, largest=False)
            Q.append(S[i, 3:]), C.append(v)
        w = torch.tensor([3., 3., .6, .6, .6, .6, .3], device=DEV)
        f, back = C[0], []
        for k in range(1, L):
            t = ((Q[k][:, :, None] - Q[k - 1][:, None]) * w).square().sum(-1) * 2.
            v, i = (t + f[:, None]).min(2)
            f = C[k] + v
            back.append(i)
        j = f.argmin(1)
        out, a = [None] * L, torch.arange(runs, device=DEV)
        for k in reversed(range(L)):
            out[k] = Q[k][a, j]
            if k:
                j = back[k - 1][a, j]
        return torch.stack(out, 1)
