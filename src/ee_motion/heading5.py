"""Yaw that belongs to the direction of travel: the gripper may move forwards, to the left, to the right, up, down and turn, never backwards (rules: knowledge/tasks/ee_learning_design.md, 32). No network, no learning, no simulator.

  relative angle  beta(t) = yaw(t) - direction of travel chi(t), |beta| <= 90 deg  <=>  v_f = |v| cos(beta) >= 0
  yaw(t)          one quintic B-spline over the whole motion (C4, so place, speed and acceleration stay continuous): the one with the least integral of its squared jerk among all that
                    begin with yaw, rate and acceleration of the start; have the heading of the grasp, standing still, at the grasp; end with rate and acceleration 0
                    keep |beta| <= 90 deg - MARGIN and the limits of rate, acceleration and jerk of motion.py
                  so it turns as gently as the path allows, never faster than before only to satisfy the rule; where no such yaw exists the motion counts as not possible (ok = False)
Nothing says where to come from or which side to take. Whole turns are those of the path itself: yaw follows the direction of travel, unwrapped along the path."""
import math

import torch

import motion as M

D = math.pi / 180
KNOTS, DEG, DT, MARGIN = 48, 5, .05, 2.                                      # coefficients, degree, s, deg
SLOW = .02                                                                   # m/s: below it the direction of travel says nothing; the check on v_f looks at these places too


def basis(u, order=0, K=KNOTS):
    """Clamped uniform B-spline of degree DEG on 0 .. 1. u [...] -> [..., K], `order`-th derivative with respect to u."""
    def b(u, deg, K):
        n = K - deg                                                          # pieces
        t = torch.cat((torch.zeros(deg, device=u.device, dtype=u.dtype), torch.linspace(0, 1, n + 1, device=u.device, dtype=u.dtype), torch.ones(deg, device=u.device, dtype=u.dtype)))
        i = (u * n).floor().long().clamp(0, n - 1)
        N = torch.nn.functional.one_hot(i + deg, len(t) - 1).to(u.dtype)
        for k in range(1, deg + 1):
            w = lambda a: 1 / torch.where(a > 1e-12, a, torch.inf)
            m = len(t) - 1 - k
            N = (u[..., None] - t[:m]) * w(t[k:k + m] - t[:m]) * N[..., :m] + (t[k + 1:k + 1 + m] - u[..., None]) * w(t[k + 1:k + 1 + m] - t[1:1 + m]) * N[..., 1:1 + m]
        return N, t
    if order == 0:
        return b(u, DEG, K)[0]
    N, t = b(u, DEG - order, K - order)
    n, p = K - DEG, DEG
    full = torch.cat((torch.zeros(p, device=u.device, dtype=u.dtype), torch.linspace(0, 1, n + 1, device=u.device, dtype=u.dtype), torch.ones(p, device=u.device, dtype=u.dtype)))
    X, size = torch.eye(K, device=u.device, dtype=u.dtype), K
    for r in range(order):                                                   # coefficients of the derivative from those of the spline
        q = p - r
        tt = full[r:len(full) - r]
        X = q * (X[1:] - X[:-1]) / (tt[q + 1:q + size] - tt[1:size])[:, None]
        size -= 1
    return N @ X


def travel(v):
    """v [N, S, 2] -> direction of travel, unwrapped along the path [N, S]; places slower than SLOW keep the direction before them."""
    a, ok = torch.atan2(v[..., 1], v[..., 0]), v.norm(dim=-1) > SLOW
    i = torch.where(ok, torch.arange(v.shape[1], device=v.device)[None], 0).cummax(1).values
    a = a.gather(1, i)
    d = torch.diff(a, dim=1)
    d = torch.remainder(d + math.pi, 2 * math.pi) - math.pi
    return torch.cat((a[:, :1], a[:, :1] + d.cumsum(1)), 1), ok


def least_jerk(T, t, on, lo, hi, eq, iters=1500, rho=.1, relax=1.6, want=None, cap=.97):
    """Quadratic programme for every motion: least integral of the squared third derivative of a spline over 0 .. T with lo <= yaw <= hi at the times t [N, S], limits of its derivatives, and eq: list of (time [N], order, value [N]). -> coefficients [N, K]. want: (times [N, W], yaw [N, W], weight): asked for as far as the limits allow. Operator splitting; whether the
    result keeps everything is checked by the caller on a finer grid."""
    N, dt = len(T), torch.float64
    T, t, lo, hi = (x.to(dt) for x in (T, t, lo, hi))
    u = (t / T[:, None]).clamp(0, 1)
    lim = [M.V_LIM[2], M.A_LIM[2], M.J_LIM[2]]
    B = [basis(u, k) for k in range(4)]
    rows, l, h = [B[0]], [lo], [hi]
    for k in (1, 2, 3):
        rows.append(B[k] / (lim[k - 1] * T[:, None, None] ** k))
        l.append(torch.full_like(lo, -cap)), h.append(torch.full_like(hi, cap))
    off = ~on
    l = [torch.where(off, -1e9, x) for x in l]
    h = [torch.where(off, 1e9, x) for x in h]
    E = torch.stack([basis((a.to(dt) / T).clamp(0, 1), o) / (T[:, None] ** o * ([1., *lim][o])) for a, o, _ in eq], 1)
    e = torch.stack([v.to(dt) / [1., *lim][o] for _, o, v in eq], 1)
    A = torch.cat((*rows, E), 1)
    L, H = torch.cat((*l, e), 1), torch.cat((*h, e), 1)
    r = torch.cat((torch.full((A.shape[1] - E.shape[1],), rho, device=T.device, dtype=dt), torch.full((E.shape[1],), 1e3 * rho, device=T.device, dtype=dt)))
    g = torch.linspace(0, 1, 201, device=T.device, dtype=dt)
    J = basis(g, 3)
    P = (J.T @ J / 201)[None] / (T[:, None, None] ** 6 * lim[2] ** 2) * T[:, None, None] * 5. + 1e-9 * torch.eye(A.shape[2], device=T.device, dtype=dt)
    f = torch.zeros(N, A.shape[2], device=T.device, dtype=dt)
    if want is not None:
        b = basis((want[0].to(dt) / T[:, None]).clamp(0, 1))
        P, f = P + want[2] * b.transpose(1, 2) @ b, want[2] * (b * want[1].to(dt)[..., None]).sum(1)
    F = torch.linalg.cholesky(P + A.transpose(1, 2) @ (r[:, None] * A))
    z, y = torch.zeros_like(L), torch.zeros_like(L)
    for _ in range(iters):
        x = torch.cholesky_solve((A.transpose(1, 2) @ (r * z - y)[..., None]) + f[..., None], F)[..., 0]
        q = relax * (A @ x[..., None])[..., 0] + (1 - relax) * z
        z_ = torch.minimum(torch.maximum(q + y / r, L), H)
        y = y + r * (q - z_)
        z = z_
    return x


class Follows:
    """A Motion whose yaw is replaced; everything else (place, height, times, knots) stays as it is. until: motions and times behind it are not asked to go forwards (inf: whole motion)."""

    def __init__(self, m, te, kind, only_before=None, iters=1500, beta=None, weight=1., cap=.97, rho=.1):
        self.m, self.t, self.T, self.te = m, m.t, m.T, te
        N, S = len(te), int(math.ceil(float(te.max()) / DT)) + 1
        t = (DT * torch.arange(S, device=te.device)[None].expand(N, S)).minimum(te[:, None])
        on = t < te[:, None] - 1e-6
        p, v, a, _ = m.sample(t)
        chi, sure = travel(v[..., :2])
        g = m.t[:, kind + 2]
        ig = (g / DT).round().long().clamp(0, S - 1)
        k = torch.arange(N, device=te.device)
        need = m.P[:, kind + 2, 3]
        yg = need + 2 * math.pi * ((chi[k, ig] - need) / (2 * math.pi)).round()
        s0 = p[:, 0, 3]
        chi = chi + (2 * math.pi * ((s0 - chi[:, 0]) / (2 * math.pi)).round())[:, None]
        yg = yg + 2 * math.pi * ((chi[k, ig] - yg) / (2 * math.pi)).round()
        w = (90 - MARGIN) * D
        # the tightest bound within +-DT / 2 .. DT of each time (direction every 0.01 s): it may turn fast where the path is slow
        n5, F_ = round(DT * 100), S * round(DT * 100)
        tf = (.01 * torch.arange(F_, device=te.device)[None].expand(N, F_)).minimum(te[:, None])
        cf, of = travel(m.sample(tf)[1][..., :2])
        cf = cf + (chi[:, :1] - cf[:, :1])
        of = of & (tf < te[:, None] - 1e-6) & (tf > 0)
        if only_before is not None:
            of &= tf <= (g + only_before)[:, None]
        big = torch.nn.functional.max_pool1d
        win = lambda x: big(torch.nn.functional.pad(x[:, None], (n5 - 1, n5 - 1), value=-1e9), 2 * n5 - 1, n5)[:, 0]      # around every S-th time
        lo, hi = win(torch.where(of, cf - w, -1e9)), -win(torch.where(of, -cf - w, -1e9))
        bad = lo > hi                                                        # turns by more than the corridor is wide between two times
        mid = (lo + hi) / 2
        lo, hi = torch.where(bad, mid, lo), torch.where(bad, mid, hi)
        z = torch.zeros_like(te)
        eq = [(z, 0, s0), (z, 1, v[:, 0, 3]), (z, 2, a[:, 0, 3]), (g, 0, yg), (g, 1, z), (te, 1, z), (te, 2, z)]
        if only_before is not None:                                          # behind the grasp the yaw of the action counts as before
            last = m.P[:, -1, 3]
            eq.append((te, 0, last + 2 * math.pi * ((yg - last) / (2 * math.pi)).round()))
        want = None
        if beta is not None:                                                 # relative angles asked for at the via states, the one of the leaving and the exit
            i = [*range(2, kind + 2), kind + 3, kind + 4]
            tk = m.t[:, i].minimum(te[:, None])
            j = (tk / DT).round().long().clamp(0, S - 1)
            want = tk, chi.gather(1, j) + w * beta, weight
            self.chi_k = chi.gather(1, j)
        self.x = least_jerk(te, t, on, lo, hi, eq, iters, want=want, cap=cap, rho=rho)
        self.P, self.V = m.P.clone(), m.V.clone()
        self.P[..., 3] = self.yaw(m.t.minimum(te[:, None]))[0]
        self.L = m.L
        # the check, every 0.01 s
        f = (.01 * torch.arange(int(math.ceil(float(te.max()) * 100)) + 1, device=te.device)[None].expand(N, -1)).minimum(te[:, None])
        q, vq, aq, jq = self.sample(f)
        fw = vq[..., 0] * torch.cos(q[..., 3]) + vq[..., 1] * torch.sin(q[..., 3])
        asked = torch.ones_like(fw, dtype=torch.bool) if only_before is None else f <= (g + only_before)[:, None]
        self.back = torch.where(asked, -fw, 0.).clamp_min(0).amax(1)
        self.rates = torch.stack([x[..., 3].abs().amax(1) / l for x, l in ((vq, M.V_LIM[2]), (aq, M.A_LIM[2]), (jq, M.J_LIM[2]))], 1)
        at = lambda T_, i: self.yaw(T_[:, None])[i][:, 0]
        self.miss = torch.stack(((at(z, 0) - s0).abs(), (at(z, 1) - v[:, 0, 3]).abs(), (at(z, 2) - a[:, 0, 3]).abs(), (at(g, 0) - yg).abs(), at(g, 1).abs()), 1)
        self.fits = (self.back <= 1e-3) & (self.rates.amax(1) <= 1.001) & (self.miss.amax(1) <= 2e-3)
        self.ok = m.ok & self.fits
        self.r = m.r

    def yaw(self, t):
        T = self.te.double()[:, None]
        u = (t.double() / T).clamp(0, 1)
        return [(basis(u, k) @ self.x[..., None])[..., 0].float() / T.float() ** k for k in range(4)]

    def sample(self, t):
        p, v, a, j = (x.clone() for x in self.m.sample(t))
        past = t > self.te[:, None] + 1e-6
        for i, (x, y) in enumerate(zip((p, v, a, j), self.yaw(t))):
            x[..., 3] = torch.where(past, 0., y) if i else y
        return p, v, a, j

    def pick(self, i):
        o = object.__new__(Follows)
        o.__dict__ = {k: (v.pick(i) if k == 'm' else v[i]) for k, v in self.__dict__.items()}
        return o

    def jerk2(self):
        a, _, c = self.m.jerk2()
        t = self.te[:, None] * torch.linspace(0, 1, 401, device=self.te.device)[None]
        return a, self.yaw(t)[3].square().mean(1) * self.te, c


def relative(kind, x):
    """Representation P2: the numbers of the action that gave the yaw of the states (motion.decode) now give the angle between gripper and direction of travel there, -1 .. 1 = -88 .. 88 deg (left .. right of straight ahead)."""
    return torch.stack([x[:, i * M.VIA + 5] for i in [*range(kind), 2]] + [x[:, 3 * M.VIA + M.GRASP + 2]], 1).clamp(-1, 1)


def together(m, kind, x, ends, rounds=3, iters=1500, weight=.1):
    """P2: place, times and yaw made together. The yaw goes through the relative angles as far as the limits allow; where no yaw without going backwards exists, the segments get 12 % more time (the same knots, another curve) and the yaw is made anew. ends(m) -> end of the motion."""
    c = object.__new__(M.Motion)                                             # its own copy: rows are replaced below
    c.__dict__ = {k: v.clone() for k, v in m.__dict__.items()}
    y = Follows(c, ends(m), kind, iters=iters, beta=relative(kind, x), weight=weight)
    for r in range(rounds):
        i = (~y.fits & m.ok).nonzero()[:, 0]
        if not len(i):
            break
        T = m.T[i] * 1.12 ** (r + 1)
        P, V, A0 = m.P[i], m.V[i], m.A[i, 0]
        q = M.Motion(P, V, M.accelerations(P, V, A0, 0 * A0, T), T, m.L[i])
        z = Follows(q, ends(q, i), kind, iters=iters, beta=relative(kind, x[i]), weight=weight)
        good = z.fits & q.ok
        if bool(good.any()):
            j = i[good]
            for k, v in y.__dict__.items():
                if k == 'm':
                    for k_, v_ in v.__dict__.items():
                        v_ = v_.clone()
                        v_[j] = z.m.__dict__[k_][good]
                        v.__dict__[k_] = v_
                else:
                    v = v.clone()
                    v[j] = z.__dict__[k][good]
                    y.__dict__[k] = v
    return y
