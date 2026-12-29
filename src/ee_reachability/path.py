"""Steps 8 and 9: is there ONE continuous whole-body motion behind a motion of the TCP? Diagnosis only, no teacher and no controller.

Unknown, every 0.1 s: x = (base x, y, heading | slides l, r | five joints). Asked: TCP on the given path (1 cm, 3 deg yaw, tilt <= 5 deg), base rolls without sideways slip, limits of speed and acceleration of base, slides, joints
and elbow motors, joint limits, no contact with the table, the robot itself, the ground, centre of mass inside the supports. Several beginnings (whole-body grasps found at the table, carried along the path), Gauss-Newton with
damping over the whole motion at once (band matrix), then an independent check between the knots (0.02 s, all surface points). Beginning of the base: free place and heading, free speed inside its limits (the most
favourable case; the episodes of the EE begin at up to 3 m/s). Not found is 'not found', not 'impossible'."""
import json
import math
import time

import torch

import tables
from collision import PARTS, _inv, table
from library import LEVEL, ground_clearance
from model import HERE, rz, tilt

DEV, DT, NX = 'cuda:0', .1, 10
TOLERANCE = dict(position=.01, yaw=math.radians(3), tilt=math.radians(1), slip=.05, speed=1.02, acceleration=1.10, clearance=0., balance=0.)      # of the check; tilt: above the allowed one
SELF = (('gripper', 'chassis'), ('gripper', 'slide_l'), ('gripper', 'slide_r'), ('gripper', 'shoulder'), ('upper', 'slide_l'), ('upper', 'slide_r'), ('twist', 'chassis'), ('gripper', 'upper'), ('elbow', 'chassis'))


class Path:
    def __init__(self, reach, tol=5.):
        self.R, self.r, self.S, self.tol = reach, reach.r, reach.S, math.radians(tol)
        s = self.r.set
        v, a, b = s['speed_limits'], s['acceleration_limits'], s['base']
        self.vq = self.r.t([v['Shoulder_Revolve'], v['Shoulder_Bend'], v['Elbow_Motor'], v['Elbow_Motor'], v['Wrist_Twist']])
        self.vs, self.vb, self.wb = v['Slide'], b['v_max'], b['omega_max']
        self.aq, self.as_, self.ab, self.aw = a['arm'], a['slide'], a['base_linear'], a['base_angular']
        self.few = {p: [(b, self.S.few[n]) for b, n in l] for p, l in self.S.part.items()}
        # thinner for the optimiser; the check uses all points
        self.M = 1e-3

    # ------------------------------------------------------------------ one knot
    def split(self, x):
        return x[:, :3], x[:, 3:5], x[:, 5:]

    def nearest(self, x, box):
        """Active points: per part the point (body frame) and box nearest to the table, per pair of bodies the point nearest to the other body."""
        b, s, q = self.split(x)
        W, P = self.r.stand(b, s), self.S.poses(q, s)
        T, half = box
        I = _inv(T.flatten(0, 1)).view(*T.shape)
        n, B = len(x), T.shape[1]
        a = torch.arange(n, device=DEV)
        pts, idx, bod = [], [], []
        for p, l in self.few.items():
            best = None
            for body, y in l:
                M = (I @ (W @ P[body])[:, None]).flatten(0, 1)
                e = (y @ M[:, :3, :3].transpose(1, 2) + M[:, None, :3, 3]).abs() - half.flatten(0, 1)[:, None]
                d = (e.clamp_min(0).norm(dim=-1) + e.amax(-1).clamp_max(0)).view(n, -1)
                v, i = d.min(1)
                c = v, y[i % len(y)], i // len(y), torch.full((n,), list(P).index(body), device=DEV)
                best = c if best is None else tuple(torch.where((v < best[0]).view(-1, *([1] * (u.dim() - 1))), u, w) for u, w in zip(c, best))
            pts.append(best[1]), idx.append(best[2]), bod.append(best[3])
        own = []
        for i, j in SELF:
            H = _inv(P[j]) @ P[i]
            y = self.S.few[i]
            d = self.S._look(self.S.grid[j], self.S.low[j], y @ H[:, :3, :3].transpose(1, 2) + H[:, None, :3, 3], self.S.voxel)
            own.append(y[d.argmin(1)])
        return torch.stack(pts, 1), torch.stack(idx, 1), torch.stack(bod, 1), torch.stack(own, 1)

    def knot(self, x, goal, box, act, w):
        """Residuals of one knot [n, m]. goal: p (3), yaw; w: weights (tracking, collision)."""
        b, s, q = self.split(x)
        W = self.r.stand(b, s)
        T = W @ self.r.arm(q)
        r = [(T[:, :3, 3] - goal[:, :3]) / .002]
        y = torch.atan2(T[:, 1, 0], T[:, 0, 0])
        r.append(torch.sin(y - goal[:, 3])[:, None] / .01 + (torch.cos(y - goal[:, 3]) < 0)[:, None] * 50.)
        z = T[:, :3, 2]
        t = torch.atan2(z[:, :2].norm(dim=-1), -z[:, 2])
        r.append((z[:, :2] * ((t - self.tol).clamp_min(0) / z[:, :2].norm(dim=-1).clamp_min(1e-6))[:, None]) / .01)
        r = [torch.cat(r, 1) * w[0]]
        lim = lambda v, lo, hi: (v - hi).clamp_min(0) - (lo - v).clamp_min(0)
        m = torch.stack((q[:, 2] + q[:, 3], q[:, 2] - q[:, 3]), 1)
        r.append(torch.cat((lim(q, self.r.lo + .02, self.r.hi - .02), lim(m, self.r.motor[0] + .02, self.r.motor[1] - .02)), 1) / .01)
        r.append(lim(s, 0., .252) / .001)
        pts, idx, bod, own = act
        P = self.S.poses(q, s)
        A = torch.stack(list(P.values()), 1)                                # [n, bodies, 4, 4]
        n, k = pts.shape[:2]
        a = torch.arange(n, device=DEV)[:, None]
        X = W[:, None] @ A[a, bod]
        p = (X[..., :3, :3] @ pts[..., None])[..., 0] + X[..., :3, 3]
        Tb, half = box
        F = Tb[a, idx]
        e = (F[..., :3, :3].transpose(-1, -2) @ (p - F[..., :3, 3])[..., None])[..., 0].abs() - half[a, idx]
        d = e.clamp_min(0).norm(dim=-1) + e.amax(-1).clamp_max(0)
        r.append(w[1] * (.02 - d).clamp_min(0) / .004)
        o = []
        for c, (i, j) in enumerate(SELF):
            H = _inv(P[j]) @ P[i]
            u = (H[:, :3, :3] @ own[:, c, :, None])[..., 0] + H[:, :3, 3]
            o.append(self.S._look(self.S.grid[j], self.S.low[j], u[:, None], self.S.voxel)[:, 0])
        r.append(w[1] * (.02 - torch.stack(o, 1)).clamp_min(0) / .004)
        return torch.cat(r, 1)

    # ------------------------------------------------------------------ three neighbouring knots
    def link(self, a, b, c, dt, on2, w):
        """Speed, slip, acceleration. a, b, c [n, 10]; on2: the third one exists; w: weight of the slip."""
        D = dt[:, None]

        def rate(u, v):
            d, h = v - u, (u[:, 2] + v[:, 2]) / 2
            f, l = torch.cos(h) * d[:, 0] + torch.sin(h) * d[:, 1], -torch.sin(h) * d[:, 0] + torch.cos(h) * d[:, 1]
            j = d[:, 5:]
            m = torch.stack((j[:, 0], j[:, 1], j[:, 2] + j[:, 3], j[:, 2] - j[:, 3], j[:, 4]), 1)
            return f / dt, l / dt, d[:, 2] / dt, d[:, 3:5] / D, m / D
        f, l, o, s, m = rate(a, b)
        g, _, p, t, n = rate(b, c)
        over = lambda v, h: (v.abs() - h).clamp_min(0) * v.sign()
        v = torch.cat(((w * l / .01)[:, None], over(f, .98 * self.vb)[:, None] / .05, over(o, .98 * self.wb)[:, None] / .05, over(s, .98 * self.vs) / .05, over(m, .95 * self.vq) / .5), 1)
        k = on2[:, None]
        acc = torch.cat((over((g - f) / dt, .95 * self.ab)[:, None] / .2, over((p - o) / dt, .95 * self.aw)[:, None] / .4, over((t - s) / D, .95 * self.as_) / .4, over((n - m) / D, .95 * self.aq) / 3.,
                         (g - f)[:, None] / D / 30., (p - o)[:, None] / D / 60., (t - s) / D / 30., (n - m) / D / 600.), 1)      # the last ones: weak preference for even motions
        return torch.cat((v, acc * k), 1)

    # ------------------------------------------------------------------ whole motion
    def optimise(self, x, goal, live, box, dt, cond, iters=45, chunk=30_000, first=0):
        """x [N, K, 10], goal [N, K, 4], live [N, K] knots in use (from the first on), box per motion."""
        N, K = live.shape
        fixed = torch.zeros(NX, device=DEV)
        lam = torch.full((N,), 1e-2, device=DEV)
        eps = torch.tensor([1e-3, 1e-3, 1e-3, 1e-3, 1e-3, 2e-3, 2e-3, 2e-3, 2e-3, 2e-3], device=DEV)
        on = live.flatten().nonzero()[:, 0]
        i_mot = on // K
        bk = lambda i: (box[0][i], box[1][i])
        pair = live[:, 1:]
        n1 = torch.cat((live[:, 2:], torch.zeros(N, 1, dtype=torch.bool, device=DEV)), 1)
        link_on = pair.flatten().nonzero()[:, 0]

        def cost_terms(x, w, act, jac):
            X = x.reshape(-1, NX)[on]
            g = goal.reshape(-1, goal.shape[-1])[on]
            R, J = [], []
            for k in range(0, len(on), chunk):
                i = slice(k, k + chunk)
                a = tuple(y[i] for y in act)
                f = lambda z: self.knot(z, g[i], bk(i_mot[i]), a, w)
                R.append(f(X[i]))
                if jac:
                    n = len(X[i])
                    D = torch.diag(eps)
                    Z = (X[i][None] + torch.cat((D, -D))[:, None]).reshape(-1, NX)      # all 20 changes in one batch
                    m2 = i_mot[i].repeat(2 * NX)
                    V = self.knot(Z, g[i].repeat(2 * NX, 1), bk(m2), tuple(y.repeat(2 * NX, *([1] * (y.dim() - 1))) for y in a), w).view(2, NX, n, -1)
                    J.append(((V[0] - V[1]) / (2 * eps[:, None, None])).permute(1, 2, 0))
            R = torch.cat(R)
            a, b = x[:, :-1].reshape(-1, NX)[link_on], x[:, 1:].reshape(-1, NX)[link_on]
            c = torch.cat((x[:, 2:], x[:, -1:]), 1).reshape(-1, NX)[link_on]
            o2, dtl = n1.flatten()[link_on].float(), dt[link_on // (K - 1)]
            f = lambda a, b, c: self.link(a, b, c, dtl, o2, w[2])
            Q = f(a, b, c)
            if not jac:
                c_ = torch.zeros(N, device=DEV).index_add_(0, i_mot, R.square().sum(1)).index_add_(0, link_on // (K - 1), Q.square().sum(1))
                return c_
            E, h = torch.eye(NX, device=DEV), 1e-3
            L = [torch.stack([(f(*(z + h * e if n == m else z for n, z in enumerate((a, b, c)))) - f(*(z - h * e if n == m else z for n, z in enumerate((a, b, c))))) / (2 * h) for e in E], -1) for m in range(3)]
            return R, torch.cat(J), Q, L

        weights = lambda it: (min(1., .1 * 1.3 ** it), min(1., .05 * 1.35 ** it), min(1., .02 * 1.35 ** it))
        act = None
        for it in range(first, iters):
            w = weights(it)
            if act is None or it % 3 == 0 or it > iters - 6:
                X = x.reshape(-1, NX)[on]
                act = [torch.cat(z) for z in zip(*[self.nearest(X[k:k + 20_000], bk(i_mot[k:k + 20_000])) for k in range(0, len(on), 20_000)])]
            R, J, Q, L = cost_terms(x, w, act, True)
            D, E1, E2, gr = torch.zeros(N * K, NX, NX, device=DEV), torch.zeros(N * K, NX, NX, device=DEV), torch.zeros(N * K, NX, NX, device=DEV), torch.zeros(N * K, NX, device=DEV)
            D.index_add_(0, on, J.transpose(1, 2) @ J), gr.index_add_(0, on, (J.transpose(1, 2) @ R[..., None])[..., 0])
            m = link_on // (K - 1) * K + link_on % (K - 1)
            for a in range(3):
                j = (m + a).clamp_max(N * K - 1)
                keep = (torch.arange(len(m), device=DEV) >= 0) if a < 2 else n1.flatten()[link_on]
                D.index_add_(0, j[keep], (L[a].transpose(1, 2) @ L[a])[keep]), gr.index_add_(0, j[keep], (L[a].transpose(1, 2) @ Q[..., None])[..., 0][keep])
            E1.index_add_(0, m, L[0].transpose(1, 2) @ L[1])
            k2 = n1.flatten()[link_on]
            E1.index_add_(0, (m + 1)[k2], (L[1].transpose(1, 2) @ L[2])[k2])
            E2.index_add_(0, m[k2], (L[0].transpose(1, 2) @ L[2])[k2])
            D, E1, E2, gr = D.view(N, K, NX, NX), E1.view(N, K, NX, NX), E2.view(N, K, NX, NX), gr.view(N, K, NX)
            dg = D.diagonal(dim1=2, dim2=3)
            add = lam[:, None, None] * (dg + 1e-2) + 1e-4 + (~live)[..., None] * 1.
            if cond == 'C0':
                add = add + torch.tensor([0, 0, 0, 1e8, 1e8, 0, 0, 0, 0, 0.], device=DEV)
            step = -self._band(D + torch.diag_embed(add), E1, E2, gr)
            step = step * (.3 / step.abs().amax((1, 2)).clamp_min(.3))[:, None, None]
            new = x + step * live[..., None]
            if cond == 'C1':
                new[..., 3:5] = new[..., 3:5].mean(-1, keepdim=True)
            c0, c1 = cost_terms(x, w, act, False), cost_terms(new, w, act, False)
            good = c1 < c0
            x = torch.where(good[:, None, None], new, x)
            lam = torch.where(good, lam * .3, lam * 5).clamp(1e-7, 1e5)
        return x, c0

    @staticmethod
    def _band(D, E1, E2, g):
        """Solves the symmetric block band system (blocks D on, E1 and E2 beside the diagonal) for all motions."""
        N, K = g.shape[:2]
        U1, U2, C, y = [None] * K, [None] * K, [None] * K, [None] * K
        zero = torch.zeros_like(D[:, 0])
        for k in range(K):
            A, b, e1 = D[:, k].clone(), g[:, k].clone(), E1[:, k].clone()
            if k > 0:
                A -= U1[k - 1].transpose(1, 2) @ U1[k - 1]
                b -= (U1[k - 1].transpose(1, 2) @ y[k - 1][..., None])[..., 0]
                e1 -= U1[k - 1].transpose(1, 2) @ U2[k - 1]
            if k > 1:
                A -= U2[k - 2].transpose(1, 2) @ U2[k - 2]
                b -= (U2[k - 2].transpose(1, 2) @ y[k - 2][..., None])[..., 0]
            C[k], bad = torch.linalg.cholesky_ex(A + 1e-5 * torch.eye(NX, device=DEV))
            rhs = torch.cat((e1, E2[:, k], b[..., None]), -1)
            s = torch.linalg.solve_triangular(C[k], rhs, upper=False)
            U1[k], U2[k], y[k] = s[..., :NX], s[..., NX:2 * NX], s[..., -1]
        out = [None] * K
        for k in reversed(range(K)):
            b = y[k]
            if k < K - 1:
                b = b - (U1[k] @ out[k + 1][..., None])[..., 0]
            if k < K - 2:
                b = b - (U2[k] @ out[k + 2][..., None])[..., 0]
            out[k] = torch.linalg.solve_triangular(C[k].transpose(1, 2), b[..., None], upper=True)[..., 0]
        return torch.nan_to_num(torch.stack(out, 1))

    # ------------------------------------------------------------------ check between the knots
    def check(self, x, live, fine, box, dt, sub=5):
        """x [N, K, 10]; fine [N, (K - 1) sub + 1, 4] the path itself at the finer times. All points of the robot. -> per motion the worst values, and per time."""
        N, K = live.shape
        F = (K - 1) * sub + 1
        t = torch.arange(F, device=DEV)
        k, u = (t // sub).clamp_max(K - 2), None
        u = ((t - k * sub).float() / sub)[None, :, None]
        g = lambda i: x[:, i.clamp(0, K - 1)]
        a, b, c, d = g(k - 1), g(k), g(k + 1), g(k + 2)                     # Catmull-Rom through the knots
        last = live.sum(1) - 1
        c2 = torch.where((k[None] + 2 <= last[:, None])[..., None], d, 2 * c - b)
        a2 = torch.where((k[None] >= 1)[..., None], a, 2 * b - c)
        m0, m1 = (c - a2) / 2, (c2 - b) / 2
        y = (2 * u ** 3 - 3 * u ** 2 + 1) * b + (u ** 3 - 2 * u ** 2 + u) * m0 + (-2 * u ** 3 + 3 * u ** 2) * c + (u ** 3 - u ** 2) * m1
        on = t[None] <= last[:, None] * sub
        i = on.flatten().nonzero()[:, 0]
        X = y.reshape(-1, NX)[i]
        bb, s, q = self.split(X)
        s = s.clamp(0, .252)
        W = self.r.stand(bb, s)
        T = W @ self.r.arm(q)
        goal = fine.reshape(-1, 4)[i]
        tl, yw = tilt(T[:, :3, :3])
        bx = box[0][i // F], box[1][i // F]
        dist, face = self.S.box_distance(W, q, s, bx, each=True)
        own = torch.minimum(self.S.self_distance(q, s), ground_clearance(self.S, W))
        bal = self.r.stability(s, q)
        full = lambda v, fill: torch.full((N * F, *v.shape[1:]), fill, device=DEV, dtype=v.dtype).index_copy_(0, i, v).view(N, F, *v.shape[1:])
        h = dt[:, None] / sub
        dy = (y[:, 1:] - y[:, :-1]) / h[..., None]
        ok1 = on[:, 1:]
        th = (y[:, 1:, 2] + y[:, :-1, 2]) / 2
        v, l = torch.cos(th) * dy[..., 0] + torch.sin(th) * dy[..., 1], -torch.sin(th) * dy[..., 0] + torch.cos(th) * dy[..., 1]
        m = torch.stack((dy[..., 5], dy[..., 6], dy[..., 7] + dy[..., 8], dy[..., 7] - dy[..., 8], dy[..., 9]), -1)
        K1 = x[:, 1:] - x[:, :-1]                                           # accelerations from the knots (0.1 s)
        hk = dt[:, None]
        tk = (x[:, 1:, 2] + x[:, :-1, 2]) / 2
        vk = (torch.cos(tk) * K1[..., 0] + torch.sin(tk) * K1[..., 1]) / hk
        ok2 = live[:, 2:]
        mk = torch.stack((K1[..., 5], K1[..., 6], K1[..., 7] + K1[..., 8], K1[..., 7] - K1[..., 8], K1[..., 9]), -1) / hk[..., None]
        ac = torch.stack((((vk[:, 1:] - vk[:, :-1]) / hk).abs() / self.ab, ((K1[:, 1:, 2] - K1[:, :-1, 2]) / hk ** 2).abs() / self.aw, ((K1[:, 1:, 3:5] - K1[:, :-1, 3:5]) / hk[..., None] ** 2).abs().amax(-1) / self.as_, ((mk[:, 1:] - mk[:, :-1]) / hk[..., None]).abs().amax(-1) / self.aq), -1)
        sp = torch.stack((v.abs() / self.vb, dy[..., 2].abs() / self.wb, dy[..., 3:5].abs().amax(-1) / self.vs, (m.abs() / self.vq).amax(-1)), -1)
        big = lambda z, o: torch.where(o.view(*o.shape, *([1] * (z.dim() - 2))), z, torch.zeros_like(z)).amax(1)
        out = dict(position=big(full((T[:, :3, 3] - goal[:, :3]).norm(dim=-1), 0.), on), yaw=big(full(torch.atan2(torch.sin(yw - goal[:, 3]), torch.cos(yw - goal[:, 3])).abs(), 0.), on), tilt=big(full(tl, 0.), on), slip=big(l.abs(), ok1), speed=big(sp, ok1), acceleration=big(ac, ok2),
                   table=full(dist, 9.).amin(1), itself=full(own, 9.).amin(1), balance=full(bal, 9.).amin(1), limit=full(self.r.limit_margin(q), 9.).amin(1), distance=(v.abs() * ok1 * h).sum(1), turning=(dy[..., 2].abs() * ok1 * h).sum(1), base_speed=big(v.abs(), ok1))
        Z = TOLERANCE
        out['kinds'] = torch.stack((out['position'] <= Z['position'], out['yaw'] <= Z['yaw'], out['tilt'] <= self.tol + Z['tilt'], out['slip'] <= Z['slip'], (out['speed'] <= Z['speed']).all(1), (out['acceleration'] <= Z['acceleration']).all(1), out['table'].amin(1) > Z['clearance'], out['itself'] > Z['clearance'], out['balance'] > Z['balance'], out['limit'] >= -1e-3), 1)
        out['ok'] = out['kinds'].all(1)
        return out, y, dict(dist=full(dist, 9.), face=full(face, 0))


KINDS = ('position', 'yaw', 'tilt', 'slip', 'speed', 'acceleration', 'table', 'itself', 'balance', 'limits')


# ------------------------------------------------------------------ motions of the EE
class Motions:
    """Recorded reference motions (record.py) at knots of 0.1 s and at 0.02 s."""

    def __init__(self, name, lanes, sub=5):
        d = torch.load(HERE / f'cache/motion_{name}.pt', map_location='cpu', weights_only=False)
        i = torch.as_tensor(lanes)
        m, n = d['motion'], d['ticks'][i]
        self.name, self.lanes, self.stats, self.scene = name, i, {k: v[i] for k, v in d['stats'].items()}, {k: v[i].to(DEV) for k, v in d['scene'].items()}
        L = int(n.max())
        K = (L - 1) // 10 + 1
        F = (K - 1) * sub + 1
        at = lambda t: m['pref'][i][:, t.clamp_max(m['pref'].shape[1] - 1)]
        p = m['pref'][i]
        last = ((n - 1) // 10)                                              # last knot inside the episode
        hold = lambda t, step: torch.minimum(t[None], last[:, None] * step)
        g = torch.arange(len(i))[:, None]
        self.goal = p[g, hold(torch.arange(K), 1) * 10].to(DEV)
        self.fine = p[g, hold(torch.arange(F), sub) * (10 // sub)].to(DEV)
        self.live = (torch.arange(K)[None] <= last[:, None]).to(DEV)
        st = m['state'][i]
        self.held = torch.where((st == 2).any(1), (st == 2).float().argmax(1), n - 1)      # tick of the hold
        self.beam = torch.where(m['ir'][i].any(1), m['ir'][i].float().argmax(1), n - 1)
        self.kh = (self.held // 10).clamp_max(last).to(DEV)
        s = self.scene
        self.tab = dict(centre=s['centre'], tyaw=s['tyaw'], size=2 * s['half'], top=s['top'], thick=s['thick'])

    def boxes(self, legs=True):
        t = self.tab
        T, h = table(t['centre'], t['tyaw'], t['size'], t['top'], legs=legs)
        T[:, 0, 2, 3], h[:, 0, 2] = t['top'] - t['thick'] / 2, t['thick'] / 2      # board of this table
        return T, h


def begin(P, M, cond, starts, box, lib=2500, look=10):
    """Whole-body grasps for the moment of the hold, from the shared poses at that height, carried along the path like a rigid body: those with the least contact over `look` moments, different from one another. -> x0 [N, starts, K, 10]"""
    N, K = M.live.shape
    g = M.goal[torch.arange(N, device=DEV), M.kh]
    X = torch.zeros(N, starts, K, NX, device=DEV)
    z = ((g[:, 2] / .02).round() * .02)
    last = M.live.sum(1) - 1
    for zz in z.unique().tolist():
        i = (z == zz).nonzero()[:, 0]
        q, s, W, T, own = P.R.library(cond, zz, lib)
        n = len(q)
        yb = tilt(T[:, :3, :3])[1]
        for m in i.tolist():
            t = torch.cat((M.kh[m:m + 1], torch.linspace(0, 1, look - 1, device=DEV).mul(last[m]).round().long()))
            G = M.goal[m, t]                                                # [look, 4]
            cost = torch.zeros(n, device=DEV)
            for j in range(look):
                Mw, _ = P.R.place(W, T, G[j:j + 1, :2].expand(n, 2), G[j:j + 1, 3].expand(n))
                Mw[:, 2, 3] += G[j, 2] - zz if j else 0.                    # carried: height as if the arm followed
                e = P.S.box_distance(Mw, q, s, (box[0][m:m + 1].expand(n, -1, -1, -1), box[1][m:m + 1].expand(n, -1, -1)), fine=1) if False else _coarse(P, Mw, q, s, box[0][m], box[1][m])
                cost += (.03 - e).clamp(0, .2) * (6. if j == 0 else 1.)
            f = torch.stack((torch.cos(G[0, 3] - yb), torch.sin(G[0, 3] - yb), torch.cos(q[:, 0]) * .7, torch.sin(q[:, 0]) * .7, q[:, 1] * .7), 1)
            pick = []
            for _ in range(starts):
                j = int(cost.argmin())
                pick.append(j)
                cost = cost + .15 * torch.exp(-((f - f[j]).square().sum(1)) / .3)
            j = torch.tensor(pick, device=DEV)
            for c, k in enumerate(pick):
                _, b = P.R.place(W[k:k + 1].expand(K, 4, 4), T[k:k + 1].expand(K, 4, 4), M.goal[m, :, :2], M.goal[m, :, 3])
                X[m, c, :, :3] = b
                X[m, c, :, 3:5], X[m, c, :, 5:] = s[k], q[k]
    h = X[..., 2]
    d = torch.atan2(torch.sin(h[..., 1:] - h[..., :-1]), torch.cos(h[..., 1:] - h[..., :-1]))
    X[..., 2] = torch.cat((h[..., :1], h[..., :1] + d.cumsum(-1)), -1)
    return X


def _coarse(P, W, q, s, T, half):
    """Distance to one table from the few points only [n]."""
    A = P.S.poses(q, s)
    I = _inv(T)
    out = None
    for p, l in P.few.items():
        for body, y in l:
            x = (y @ (W @ A[body])[:, :3, :3].transpose(1, 2) + (W @ A[body])[:, None, :3, 3])
            for b in range(len(T)):
                e = (x @ I[b, :3, :3].T + I[b, :3, 3]).abs() - half[b]
                d = (e.clamp_min(0).norm(dim=-1) + e.amax(-1).clamp_max(0)).amin(1)
                out = d if out is None else torch.minimum(out, d)
    return out


def solve(P, M, cond='C2', slower=1., starts=32, keep=10, iters=(22, 48), batch=2048, legs=True, log=True):
    """-> per motion the best of the starts: result of the check, the motion x, fine motion y. After iters[0] steps only the `keep` cheapest starts of every motion go on."""
    t0 = time.time()
    N, K = M.live.shape
    box = M.boxes(legs)
    X = begin(P, M, cond, starts, box)
    t1 = time.time()

    def go(x, idx, a, b):
        ys, cs = [], []
        for k in range(0, len(x), batch):
            i = idx[k:k + batch]
            y, c = P.optimise(x[k:k + batch], M.goal[i], M.live[i], (box[0][i], box[1][i]), torch.full((len(i),), DT * slower, device=DEV), cond, b, first=a)
            ys.append(y), cs.append(c)
        return torch.cat(ys), torch.cat(cs)
    idx = torch.arange(N, device=DEV).repeat_interleave(starts)
    x = X.view(N * starts, K, NX)
    if keep < starts:
        x, c = go(x, idx, 0, iters[0])
        j = (c.view(N, starts).topk(keep, 1, largest=False).indices + torch.arange(N, device=DEV)[:, None] * starts).flatten()
        x, idx, starts = x[j], idx[j], keep
        x, c = go(x, idx, iters[0], iters[1])
    else:
        x, c = go(x, idx, 0, iters[1])
    res = []
    for k in range(0, len(x), 512):
        i, y = idx[k:k + 512], x[k:k + 512]
        q, f, e = P.check(y, M.live[i], M.fine[i], (box[0][i], box[1][i]), torch.full((len(i),), DT * slower, device=DEV))
        res.append((y, f, q, c[k:k + 512], e['dist'], e['face']))
    t2 = time.time()
    y, f, cost, dist, face = (torch.cat([r[j] for r in res]) for j in (0, 1, 3, 4, 5))
    c = {k: torch.cat([r[2][k] for r in res]) for k in res[0][2]}
    v = (c['kinds'].sum(1) * 1e6 - cost.clamp_max(1e5)).view(N, starts)
    j = v.argmax(1) + torch.arange(N, device=DEV) * starts
    out = {k: z[j] for k, z in c.items()} | dict(x=y[j], fine=f[j], dist=dist[j], face=face[j], cost=cost[j], any_ok=c['ok'].view(N, starts).any(1), share_of_starts=c['ok'].view(N, starts).float().mean(1))
    if log:
        print('PATH', M.name, cond, 'slower', slower, 'found', int(out['ok'].sum()), 'of', N, 'kept conditions', {k: round(float(z), 2) for k, z in zip(KINDS, out['kinds'].float().mean(0))}, 'starts', round(t1 - t0), 's, solving', round(t2 - t1), 's', flush=True)
    return out
