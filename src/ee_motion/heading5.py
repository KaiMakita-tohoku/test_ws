"""Yaw that belongs to the direction of travel: the gripper may move forwards, to the left, to the right, up, down and turn, never backwards (rules: knowledge/tasks/ee_learning_design.md, 32). No network, no learning, no simulator.

  relative angle  beta(t) = yaw(t) - direction of travel chi(t), |beta| <= 90 deg  <=>  v_f = |v| cos(beta) >= 0
  yaw(t)          one quintic B-spline over the whole motion (C4, so place, speed and acceleration stay continuous): the one with the least integral of its squared jerk among all that
                    begin with yaw, rate and acceleration of the start; have the heading of the grasp, standing still, at the grasp; end with rate and acceleration 0
                    keep |beta| <= 90 deg - MARGIN and the limits of rate, acceleration and jerk of motion.py
                  so it turns as gently as the path allows, never faster than before only to satisfy the rule; where no such yaw exists the motion counts as not possible (ok = False)
Nothing says where to come from or which side to take. Whole turns are those of the path itself: yaw follows the direction of travel, unwrapped along the path.

  python heading5.py make [NAME ..]    -> cache/cand_{H1a,H1,H2,H1g}.pt on the starts of T_N1 (then candidates.py phys / solve)
  python heading5.py report            -> results/actor/heading/report.json"""
import math

import torch

import motion as M

D = math.pi / 180
EVERY, TOL = 25, 2e-5                                                        # the iteration ends when nothing moves any more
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
    K_ = torch.cholesky_solve(A.transpose(1, 2), F)                         # x = K (r z - y) + x0
    x0 = torch.cholesky_solve(f[..., None], F)[..., 0]
    z, y, out, left = torch.zeros_like(L), torch.zeros_like(L), torch.zeros_like(x0), torch.arange(N, device=T.device)
    old = torch.full_like(x0, 1e9)
    for i in range(1, iters + 1):
        x = (K_ @ (r * z - y)[..., None])[..., 0] + x0
        w = (A @ x[..., None])[..., 0]
        q = relax * w + (1 - relax) * z
        z_ = torch.minimum(torch.maximum(q + y / r, L), H)
        y = y + r * (q - z_)
        z = z_
        if i % EVERY == 0 or i == iters:                                     # those that stand still are done
            done = ((w - z).abs().amax(1) < TOL) & ((x - old).abs().amax(1) < 10 * TOL)
            out[left], old = x, x
            if bool(done.all()):
                break
            if 4 * int(done.sum()) > len(done):
                k = ~done
                K_, x0, A, L, H, z, y, old, left = (v[k] for v in (K_, x0, A, L, H, z, y, old, left))
    return out


class Follows:
    """A Motion whose yaw is replaced; everything else (place, height, times, knots) stays as it is. only_before: seconds behind the grasp up to which going backwards is forbidden (None: whole motion); nothing else differs then."""

    def __init__(self, m, te, kind, only_before=None, iters=1500, beta=None, weight=1., cap=.97, rho=.1):
        self.m, self.t, self.T, self.te = m, m.t, m.T, te
        N, S = len(te), int(math.ceil(float(te.max()) / DT)) + 1
        t = (DT * torch.arange(S, device=te.device)[None].expand(N, S)).minimum(te[:, None])
        on = t < te[:, None] - 1e-6
        p, v, a, _ = m.sample(t)
        chi, sure = travel(v[..., :2])
        g = m.t[:, kind + 2]
        self.g, self.before = g, only_before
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
        self.miss = torch.stack(((at(z, 0) - s0).abs(), (at(z, 1) - v[:, 0, 3]).abs(), (at(z, 2) - a[:, 0, 3]).abs(), (at(g, 0) - yg).abs(), at(g, 1).abs(), at(te, 1).abs(), at(te, 2).abs()), 1)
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

    def finer(self, step=.001, part=64):
        """[N, 11]: between the times of the check: speed backwards; yaw: rate, acceleration, jerk over their limits, jump of place / speed / acceleration at the end; level and vertical (speed, acceleration, jerk) over their limits: P2 has another curve."""
        out = []
        for i in torch.arange(len(self.te), device=self.te.device).split(part):
            y = self.pick(i)
            t = (step * torch.arange(int(math.ceil(float(y.te.max()) / step)) + 1, device=i.device)[None].expand(len(i), -1)).minimum(y.te[:, None])
            p, v, a, j = y.sample(t)
            f = -(v[..., 0] * torch.cos(p[..., 3]) + v[..., 1] * torch.sin(p[..., 3]))
            f = f if self.before is None else torch.where(t <= (y.g + self.before)[:, None], f, 0.)
            b, c = y.sample(y.te[:, None] - 1e-5), y.sample(y.te[:, None] + 1e-4)
            out.append(torch.stack((f.clamp_min(0).amax(1), v[..., 3].abs().amax(1) / M.V_LIM[2], a[..., 3].abs().amax(1) / M.A_LIM[2], j[..., 3].abs().amax(1) / M.J_LIM[2], torch.stack([(x - q)[..., 3].abs().amax(1) for x, q in zip(b[:3], c[:3])]).amax(0), *[M.groups(x)[..., k].amax(1) / y.L[:, o, k] for k in (0, 1) for o, x in enumerate((v, a, j))]), 1))
        return torch.cat(out)

    def pick(self, i):
        o = object.__new__(Follows)
        o.__dict__ = {k: (v.pick(i) if k == 'm' else v[i] if torch.is_tensor(v) else v) for k, v in self.__dict__.items()}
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
                elif torch.is_tensor(v):
                    v = v.clone()
                    v[j] = z.__dict__[k][good]
                    y.__dict__[k] = v
    return y


# ------------------------------------------------------------------ the comparison
SETS, BATCH = ('H1a', 'H1', 'H2', 'H1g'), 1024


def rows(name, kind, x, z, iters=1500):
    """Motions of one kind for the actions x at the starts z in representation `name`. -> object with sample, te, ok."""
    import candidates as C
    m = C.plan(z, kind, x, False)
    ends = lambda q, j=None: ((C.over(q, C.tile(z, j) if j is not None else z, q.t[:, kind + 2]) * 100).round() / 100).clamp_max(16.9)
    if name == 'H2':
        return together(m, kind, x, ends, iters=iters)
    return Follows(m, ends(m), kind, only_before=.3 if name == 'H1g' else None, iters=iters)


def write(name, lanes, kinds, X, s, **extra):
    """As candidates.keep: motions [candidate * start] every 0.01 s; valid: a motion without going backwards exists (else it stands for a failure, whatever the simulator says)."""
    import candidates as C
    from pose import HERE
    f, n, got = HERE / f'cache/cand_{name}.pt', len(s['top']), {}
    assert not f.exists(), f
    for kind in (0, 1, 2):
        for i in (kinds == kind).nonzero()[:, 0].split(BATCH // 2):
            z = C.tile(s, (lanes[i] % n).to(C.DEV))
            y = rows(name, kind, X[i].to(C.DEV), z)
            T = int(round(float(y.te.max()) * 100))
            t = .01 * torch.arange(1, T + 1, device=C.DEV)[None].expand(len(i), T)
            fine, m0 = y.finer(), C.plan(z, kind, X[i].to(C.DEV), False)
            good = y.ok & (fine[:, 0] <= 2e-3) & (fine[:, 1:4].amax(1) <= 1.002) & (fine[:, 4] <= 2e-3)
            strict = good & (fine[:, 0] <= 1e-3) & (fine[:, 1:4].amax(1) <= 1.001) & (fine[:, 5:].amax(1) <= 1.001)      # the tolerances of the rule
            base = torch.stack((C.over(m0, z, m0.t[:, kind + 2]), m0.t[:, kind + 2]), 1).cpu()
            for a, k in enumerate(i.tolist()):
                got.setdefault('rows', []).append(k)
            got.setdefault('part', []).append(([q.cpu() for q in y.sample(t)], (y.te * 100).round().long().cpu(), y.t[:, kind + 2].cpu(), good.cpu(), y.back.cpu(), y.rates.cpu(), torch.stack(y.jerk2()[:2], 1).cpu(), fine.cpu(), y.ok.cpu(), base, strict.cpu()))
    L, at = max(p[0][0].shape[1] for p in got['part']), torch.tensor(got['rows'])
    F = {q: torch.zeros(len(X), L, 5) for q in ('pref', 'vref', 'aref', 'jref')}
    a, small = 0, {q: [] for q in ('ticks', 't_grasp', 'valid', 'back', 'rates', 'jerks', 'finer', 'valid_every_001_s', 'time_of_P0', 'strict')}
    for P, *rest in got['part']:
        i = at[a:a + len(P[0])]
        a += len(i)
        for q, v in zip(F, P):
            F[q][i, :v.shape[1]] = v
            F[q][i, v.shape[1]:] = v[:, -1:] if q == 'pref' else 0.
        for q, v in zip(small, rest):
            small[q].append(v)
    back = at.argsort()
    small = {q: torch.cat(v)[back] for q, v in small.items()}
    torch.save(dict(name=name, motion=F, scene={k: v[(lanes % n).to(v.device)].cpu() for k, v in s.items() if torch.is_tensor(v) and v.dim() and len(v) == n}, kind=kinds, action=X, starts=n, some=small['valid'], **small, **extra), f)
    print('MADE', name, 'possible', round(float(small['valid'].float().mean()), 4), 'out by the finer check', int((small['valid_every_001_s'] & ~small['valid']).sum()), 'largest of the valid ones every 0.001 s: backwards, rate, acceleration, jerk, jump, level x 3, vertical x 3', [round(float(v), 5) for v in small['finer'][small['valid']].amax(0)], {k: v for k, v in extra.items() if k == 'summary'}, flush=True)


def make(names, limit=None):
    """limit: only so many of the 4,096 actions per start (a trial; nothing is written)."""
    import json
    import time

    import candidates as C
    import stage1 as S1
    from pose import HERE
    from reach5 import F1Pitch
    s, c = C.starts('starts_T'), torch.load(HERE / 'cache/cand_T_N1.pt', map_location='cpu', weights_only=False)
    n, f1 = len(s['top']), F1Pitch()
    for name in names:
        if name in ('H1a', 'H1g'):
            write(name, torch.arange(len(c['ticks'])), c['quick']['kind'], c['action'], s)
            continue
        g, R, X, t0 = torch.Generator(device=C.DEV).manual_seed(S1.ACTIONS), [], [], time.time()                     # the actions of T_N1 (candidates.raw)
        for kind, share in ((0, .2), (1, .4), (2, .4)):
            i = torch.arange(n, device=C.DEV).repeat(int(C.RAW * share))
            x = 2 * torch.rand(len(i), M.SIZE, generator=g, device=C.DEV) - 1
            for b in torch.arange(len(i) if limit is None else n * limit, device=C.DEV).split(BATCH):
                z = C.tile(s, i[b])
                m = C.plan(z, kind, x[b], False)
                may = (m.ok & (C.over(m, z, m.t[:, kind + 2]) < 16)).nonzero()[:, 0]                               # the others are out in every representation
                r = dict(ok=torch.zeros(len(b), dtype=torch.bool), possible=torch.zeros(len(b), dtype=torch.bool), may=torch.zeros(len(b), dtype=torch.bool), score=torch.full((len(b),), 99.), heading=torch.zeros(len(b)), start=i[b].cpu(), kind=torch.full((len(b),), kind))
                if len(may):
                    z = C.tile(z, may)
                    y = rows(name, kind, x[b][may], z)
                    q, j = C.look(y, z, kind, f1), may.cpu()
                    r['may'][j], r['possible'][j], r['ok'][j], r['score'][j], r['heading'][j] = True, y.ok.cpu(), q['ok'].cpu(), q['score'].cpu().float(), q['heading'].cpu()
                R.append(r), X.append(x[b].cpu())
        R, X = {k: torch.cat([r[k] for r in R]) for k in R[0]}, torch.cat(X)
        out = dict(raw=len(X), within_the_limits=round(float(R['may'].float().mean()), 4), of_these_without_going_backwards=round(float(R['possible'][R['may']].float().mean()), 4), by_kind=[round(float(R['possible'][R['may'] & (R['kind'] == k)].float().mean()), 4) for k in range(3)], all_checks=round(float(R['ok'].float().mean()), 4), seconds=round(time.time() - t0, 1))
        print(name, json.dumps(out), flush=True)
        if limit is not None:
            continue
        pick, some = torch.zeros(n, 8, dtype=torch.long), torch.zeros(n, dtype=torch.bool)
        for k in range(n):
            j = (R['ok'] & (R['start'] == k)).nonzero()[:, 0]
            got = j[C.differ(R['score'][j], R['heading'][j], R['kind'][j], 8)].tolist()
            some[k] = len(got) > 0
            if not got:
                got = [int((R['start'] == k).nonzero()[0, 0])]
            pick[k] = torch.tensor((got + [got[0]] * 8)[:8])
        lanes = pick.T.reshape(-1)
        write(name, torch.arange(8 * n), R['kind'][lanes], X[lanes], s, summary=dict(out, starts_without_one=(~some).nonzero()[:, 0].tolist()), chosen=some)


def outcomes(name, strict=False):
    """[8, 128] of every measure; a motion that is not possible in the representation counts as a failure. strict: 0.001 m/s and 0.1 % every 0.001 s, the tolerance of the rule; else 0.002 m/s and 0.2 %."""
    import evaluate5 as E
    from pose import HERE
    F, c, _ = E.figures(name)
    j = torch.load(HERE / f'cache/phys_{name}.pt', weights_only=False)['judged']
    valid = c['strict' if strict else 'valid'].view(8, 128) if 'valid' in c else torch.ones(8, 128, dtype=torch.bool)
    valid = valid & (c['chosen'] if 'chosen' in c else c['some'] if name == 'T_N1' else torch.ones(128, dtype=torch.bool))[None]
    by = lambda x: x.view(8, 128)
    flow, held, whole = by((j['slowest'] >= .2) & (j['turn'] <= 90)), by(j['held_after'] > 0), F['whole'] > 0
    o = dict(strict_grasp=held, no_stop_of_the_gripper=held & flow, whole=whole, whole_and_base_does_not_stop=whole & (F['base_slowest'] >= .1), good=held & flow & whole, good_and_base_does_not_stop=held & flow & whole & (F['base_slowest'] >= .1))
    o = {k: (v & valid).float() for k, v in o.items()}
    v, p, on = c['motion']['vref'], c['motion']['pref'], torch.arange(c['motion']['vref'].shape[1])[None] < c['ticks'][:, None]
    fw = torch.where(on, v[..., 0] * torch.cos(p[..., 3]) + v[..., 1] * torch.sin(p[..., 3]), 0.)
    top = lambda x: by(torch.where(on, x.abs(), 0.).amax(1))
    n = dict(jerk=by(j['jerk']), jerk_yaw=by(j['jerk_yaw']), largest_yaw_rate_deg=top(v[..., 3]) / D, seconds_near_the_rate_limit=by(((v[..., 3].abs() > 85 * D) & on).sum(1) * .01), largest_yaw_acceleration_deg=top(c['motion']['aref'][..., 3]) / D, turned_in_all_deg=by((v[..., 3].abs() * on).sum(1) * .01) / D, back_speed=by((-fw).clamp_min(0).amax(1)), back_metres=by((-fw).clamp_min(0).sum(1) * .01), v_hold=by(j['v_hold']), seconds=by(c['ticks'] * .01))
    return o, n, valid, c


def report():
    import json

    import evaluator5 as V
    import main5 as M5
    from pose import HERE
    names = ['T_N1', *[q for q in SETS if (HERE / f'cache/whole_{q}.pt').exists() and (HERE / f'cache/phys_{q}.pt').exists()]]
    R = {q: outcomes(q) for q in names}
    sd = M5.side_of({k: v[:128] for k, v in R['T_N1'][3]['scene'].items() if k in ('p0', 'obj', 'edge_n')})
    masks = dict(all=sd >= 0, **{q: sd == i for i, q in enumerate(M5.SIDES)})
    ci = lambda v: [round(100 * x, 2) for x in V.ci(v)]
    out = dict(note='128 development starts x 8 motions, no training; share with 95 % over the starts. oracle: at least one of the 8. whole: found by the search, "not found" is not "impossible". A motion the representation cannot make is a failure', sets={}, minus_P0={}, H1a_pairs={}, rules={})
    for q, (o, n, valid, c) in R.items():
        grasped = o['strict_grasp'] > 0
        out['sets'][q] = dict(possible=round(float(valid.float().mean()), 4), mean={a: {k: ci(v.mean(0)[m]) for k, v in o.items()} for a, m in masks.items()}, oracle={a: {k: ci(v.amax(0)[m]) for k, v in o.items()} for a, m in masks.items()}, median_90={k: [round(float(v[valid].quantile(x)), 3) for x in (.5, .9)] for k, v in n.items()},
                              share_near_the_rate_limit=round(float((n['largest_yaw_rate_deg'][valid] > 85).float().mean()), 4), longer_than_P0=(lambda x: dict(share_of_motions=round(float((x > .02).float().mean()), 4), median_s_of_these=round(float(x[x > .02].median()), 2) if (x > .02).any() else 0., largest_s=round(float(x.max()), 2)))((c['ticks'] * .01 - c['time_of_P0'][:, 0])[valid.reshape(-1)]) if 'time_of_P0' in c else None, finer_check=[round(float(x), 5) for x in c['finer'][valid.reshape(-1)].amax(0)] if 'finer' in c else None, out_by_the_finer_check=int((c['valid_every_001_s'] & ~c['valid']).sum()) if 'finer' in c else None, median_of_the_grasps={k: round(float(v[grasped].median()), 3) for k, v in n.items()}, summary=c.get('summary'))
        if q != 'T_N1':
            b = R['T_N1'][0]
            out['minus_P0'][q] = {a: dict(mean={k: ci((o[k] - b[k]).mean(0)[m]) for k in o}, oracle={k: ci((o[k].amax(0) - b[k].amax(0))[m]) for k in o}) for a, m in masks.items()}
        if q in ('H1', 'H2'):
            x = out['minus_P0'][q]
            near = lambda d: d[0] >= -5 and d[0] - d[1] >= -10
            y0, y1 = R['T_N1'][1]['jerk_yaw'][R['T_N1'][2]].median(), n['jerk_yaw'][valid].median()
            r = dict(never_backwards_and_limits=float(n['back_speed'][valid].max()) <= 1.05e-3 and float(n['largest_yaw_rate_deg'][valid].max()) <= 90.1, oracle=near(x['all']['oracle']['good']), mean=near(x['all']['mean']['whole']) and near(x['all']['mean']['good']), behind=x['behind']['oracle']['good'][0] >= -10, yaw=float(y1) <= float(y0))
            out['rules'][q] = r | dict(holds=all(r.values()))
    # how many DIFFERENT motions there are; shares of all 8 places against shares of the different motions that exist; the tolerance of the rule
    out['fair'] = {}
    for q, (o, n, valid, c) in R.items():
        k = (c['kind'] if 'kind' in c else c['quick']['kind']).view(8, 128)
        x, new = c['action'].view(8, 128, -1), torch.ones(8, 128, dtype=torch.bool)
        for a in range(1, 8):
            new[a] = ~((x[:a] - x[a][None]).abs().amax(-1) < 1e-6).logical_and(k[:a] == k[a][None]).any(0)
        real = new & valid
        z, zv = outcomes(q, True)[::2]
        out['fair'][q] = dict(different_motions_that_exist_per_start=dict(mean=round(float(real.sum(0).float().mean()), 2), least=int(real.sum(0).min()), starts_with_all_8=int((real.sum(0) == 8).sum()), starts_with_none=int((real.sum(0) == 0).sum())), copies=int((~new).sum()), not_possible=int((new & ~valid).sum()),
                              of_all_8_places={h: round(100 * float(v.mean()), 2) for h, v in o.items()}, of_the_different_ones_that_exist={h: round(100 * float(v[real].mean()), 2) for h, v in o.items()}, of_these_behind={h: round(100 * float(v[real & masks['behind'][None]].mean()), 2) for h, v in o.items()},
                              tolerance_of_the_rule=dict(left=int(zv.sum()), of=int(valid.sum()), mean={h: round(100 * float(v.mean()), 2) for h, v in z.items()}, oracle={h: round(100 * float(v.amax(0).mean()), 2) for h, v in z.items()}))
    # the same places, only another yaw: motion by motion
    for q in ('H1a', 'H1g'):
        if q in R:
            v = R[q][2] & R['T_N1'][2]
            out['H1a_pairs'][q] = {a: {k: dict(motions=int((v & m).sum()), P0=round(100 * float(R['T_N1'][0][k][v & m].mean()), 2), new=round(100 * float(R[q][0][k][v & m].mean()), 2), gained=int(((R[q][0][k] > R['T_N1'][0][k]) & v & m).sum()), lost=int(((R[q][0][k] < R['T_N1'][0][k]) & v & m).sum())) for k in ('strict_grasp', 'whole', 'good', 'no_stop_of_the_gripper')} for a, m in masks.items()}
    (HERE / 'results/actor/heading').mkdir(parents=True, exist_ok=True)
    json.dump(out, open(HERE / 'results/actor/heading/report.json', 'w'), indent=1)
    for q, s in out['sets'].items():
        print('==', q, 'possible', s['possible'], s['summary'])
        for a in masks:
            print('  ', a, 'mean', {k: v[0] for k, v in s['mean'][a].items()}, 'oracle', {k: v[0] for k, v in s['oracle'][a].items()})
        print('   ', s['median_90'])
    for q, s in out['minus_P0'].items():
        for a in ('all', 'behind'):
            print(q, '- P0', a, s[a])
    for q, s in out['fair'].items():
        print('FAIR', q, s)
    print(json.dumps(out['H1a_pairs'])), print(out['rules'])


def search(name, upto=1024):
    """evaluate5.solve in parts of 128 (each part has its own fixed seed), goes on where it stopped: the first part serves as the small trial and is not computed twice."""
    import time

    import evaluate5 as E
    from pose import HERE
    B, P_, f, g = E.B, E.P_, HERE / f'cache/whole_{name}.pt', HERE / f'cache/part_{name}.pt'
    if f.exists():
        return
    c, pref, held, beam = E.load(name)
    z = torch.load(g, weights_only=False) if g.exists() else dict(parts=[], done=0, seconds=0.)
    P, out, t0 = P_.Path(B.tables.Reach()), z['parts'], time.time() - z['seconds']
    for a in range(z['done'], min(upto, len(pref)), E.PART):
        i = slice(a, a + E.PART)
        torch.manual_seed(0)
        q = B.Given(name, pref[i], c['ticks'][i], held[i], beam[i], {k: v[i] for k, v in c['scene'].items()}, tol=(5 * D, 5 * D))
        q.goal, q.fine = q.goal[..., :4], q.fine[..., :4]
        A = P_.solve(P, q, 'C2')
        out.append(dict(measures=B.measures(P.r, q, A), kinds=A['kinds'].cpu(), x=A['x'].cpu(), live=q.live.cpu()))
        torch.save(dict(parts=out, done=a + len(q.live), of=len(pref), held=held, beam=beam, seconds=time.time() - t0), g)
        torch.cuda.empty_cache()
    if sum(len(o['live']) for o in out) == len(pref):
        m = {k: torch.cat([o['measures'][k] for o in out]) for k in out[0]['measures']}
        torch.save(dict(measures=m, kinds=torch.cat([o['kinds'] for o in out]), parts=[(o['x'], o['live']) for o in out], held=held, beam=beam, seconds=time.time() - t0), f)
        print('WHOLE', name, 'found', round(float(m['ok'].mean()), 4), 'of', len(m['ok']), round(time.time() - t0), 's', flush=True)


def trial():
    """The first candidate of every start only: is something broken? Exit code 3: grasp or whole body more than 20 points below P0 in H1a, H1 or H2 (rules 32)."""
    import json
    import sys

    from pose import HERE
    def first(name):
        c, j, W = (torch.load(HERE / f'cache/{k}_{name}.pt', map_location='cpu', weights_only=False) for k in ('cand', 'phys', 'whole' if name == 'T_N1' else 'part'))
        ok = (W['measures'] if 'measures' in W else W['parts'][0]['measures'])['ok'][:128] > 0
        v, j = c['valid'][:128] if 'valid' in c else torch.ones(128, dtype=torch.bool), {k: x[:128] for k, x in j['judged'].items()}
        flow = (j['slowest'] >= .2) & (j['turn'] <= 90)
        o = dict(possible=v, strict_grasp=v & (j['held_after'] > 0), no_stop_of_the_gripper=v & (j['held_after'] > 0) & flow, whole=v & ok, good=v & ok & (j['held_after'] > 0) & flow)
        return {k: round(100 * float(x.float().mean()), 1) for k, x in o.items()}
    done = [q for q in SETS if (HERE / f'cache/part_{q}.pt').exists()]
    out = {q: first(q) for q in ('T_N1', *done)}
    bad = [q for q in ('H1a', 'H1', 'H2') if q in done and any(out[q][k] < out['T_N1'][k] - 20 for k in ('strict_grasp', 'whole'))]
    (HERE / 'results/actor/heading').mkdir(parents=True, exist_ok=True)
    json.dump(dict(note='first candidate of each of the 128 starts', sets=out, broken=bad), open(HERE / 'results/actor/heading/trial.json', 'w'), indent=1)
    print('TRIAL', out, 'BROKEN', bad, flush=True)
    sys.exit(3 if bad else 0)


def possible(m, te, kind, i, K=KNOTS, step=DT, margin=MARGIN, rate=True, bend=True, start=True, grasp=True):
    """Linear programme for ONE motion: is there a spline of K coefficients that keeps everything at the times `step`? No iteration to converge: True / False (None: the solver gave up). Parts can be left out: limit of the rate, of acceleration and jerk (bend), what is asked at the start / at the grasp."""
    import numpy as np
    from scipy.optimize import linprog
    T, g = float(te[i]), float(m.t[i, kind + 2])
    q = m.pick(torch.tensor([i], device=te.device))
    t = torch.arange(0, T + 1e-9, step, device=te.device)[None].clamp_max(T)
    lo, hi, s, yg = tube(q, te[i:i + 1], kind, t, margin)
    u, dt = (t[0].double() / T).cpu(), torch.float64
    B, rows, up = [basis(u, k, K).numpy() / T ** k for k in range(4)], [], []
    lo, hi = lo[0].double().cpu().numpy(), hi[0].double().cpu().numpy()
    w = lo > -1e8
    if (lo > hi)[w].any():
        return False
    rows += [B[0][w], -B[0][w]]
    up += [hi[w], -lo[w]]
    for k, l, use in ((1, M.V_LIM[2], rate), (2, M.A_LIM[2], bend), (3, M.J_LIM[2], bend)):
        if use:
            rows += [B[k], -B[k]]
            up += [np.full(len(u), l)] * 2
    at = lambda x, k: basis(torch.tensor([x / T], dtype=dt).clamp(0, 1), k, K).numpy()[0] / T ** k
    eq = ([(at(0., k), float(v)) for k, v in enumerate(s)] if start else []) + ([(at(g, 0), float(yg)), (at(g, 1), 0.)] if grasp else []) + [(at(T, 1), 0.), (at(T, 2), 0.)]
    r = linprog(np.zeros(K), A_ub=np.concatenate(rows), b_ub=np.concatenate(up), A_eq=np.stack([a for a, _ in eq]), b_eq=np.array([b for _, b in eq]), bounds=(None, None), method='highs')
    return {0: True, 2: False}.get(r.status)


def tube(m, te, kind, t, margin):
    """Bounds of the yaw at the times t: direction of travel +- (90 deg - margin), and what is asked at the start and at the grasp."""
    p, v, a, _ = m.sample(t)
    f = (.01 * torch.arange(int(math.ceil(float(te.max()) * 100)) + 1, device=te.device)[None].expand(len(te), -1)).minimum(te[:, None])
    chi, sure = travel(m.sample(f)[1][..., :2])
    p0, v0, a0, _ = m.sample(torch.zeros_like(te)[:, None])
    chi = chi + (2 * math.pi * ((p0[:, 0, 3] - chi[:, 0]) / (2 * math.pi)).round())[:, None]
    j = (t * 100).round().long().clamp(0, chi.shape[1] - 1)
    c, ok = chi.gather(1, j), sure.gather(1, j) & (t > 0) & (t < te[:, None] - 1e-6)
    ig = (m.t[:, kind + 2] * 100).round().long().clamp(0, chi.shape[1] - 1)
    at, need = chi.gather(1, ig[:, None])[:, 0], m.P[:, kind + 2, 3]
    w = (90 - margin) * D
    return torch.where(ok, c - w, -1e9), torch.where(ok, c + w, 1e9), (p0[0, 0, 3], v0[0, 0, 3], a0[0, 0, 3]), need + 2 * math.pi * ((at - need) / (2 * math.pi)).round()


def proven(m, te, kind, i):
    """Proof that NO yaw exists, whatever its form: with 90 deg/s at most, a yaw that starts and grasps as asked cannot stay within 90 deg of the direction of travel (checked every 0.01 s; margin 0). False: not proven. A path that comes below SLOW on the way counts as not proven: there the direction may have turned either way round."""
    q = m.pick(torch.tensor([i], device=te.device))
    t = torch.arange(0, float(te[i]) + 1e-9, .01, device=te.device)[None]
    if bool((q.sample(t[:, 1:])[1][..., :2].norm(dim=-1) <= SLOW).any()):
        return False
    lo, hi, s, yg = tube(q, te[i:i + 1], kind, t, 0.)
    lo, hi, k = lo[0].tolist(), hi[0].tolist(), round(float(m.t[i, kind + 2]) * 100)
    a = b = float(s[0])
    for n in range(1, len(lo)):
        a, b = max(a - M.V_LIM[2] * .01, lo[n]), min(b + M.V_LIM[2] * .01, hi[n])
        if n == k:
            a, b = max(a, float(yg) - .02), min(b, float(yg) + .02)          # the grasp lies between two times
        if a > b + 1e-6:
            return True
    return False


def why(kinds=(0, 1, 2), per_kind=80):
    """Why does P1 find no yaw? Random actions (as T_N1) and motions of T_N1, those within the limits of motion.py. CPU."""
    import json
    from collections import Counter

    import candidates as C
    import stage1 as S1
    from pose import HERE
    if not torch.cuda.is_available():
        C.DEV, load = 'cpu', torch.load
        torch.load = lambda *a, **k: load(*a, **{**k, 'map_location': 'cpu'})
    s, c = C.starts('starts_T'), torch.load(HERE / 'cache/cand_T_N1.pt', map_location='cpu', weights_only=False)
    out = dict(note=why.__doc__)
    for where in ('random', 'T_N1'):
        for kind in kinds:
            g = torch.Generator(device='cpu').manual_seed(S1.ACTIONS + 1 + kind)
            if where == 'random':
                i = torch.randint(128, (per_kind,), generator=g)
                x = 2 * torch.rand(per_kind, M.SIZE, generator=g) - 1
            else:
                k = (c['quick']['kind'] == kind).nonzero()[:, 0]
                k = k[torch.randperm(len(k), generator=g)][:3 * per_kind]
                i, x = k % 128, c['action'][k]
            z = C.tile(s, i.to(C.DEV))
            m = C.plan(z, kind, x.to(C.DEV), False)
            te = (C.over(m, z, m.t[:, kind + 2]) * 100).round() / 100
            y = Follows(m, te, kind)
            use = m.ok & (te < 16)
            n, bad = int(use.sum()), (use & ~y.fits).nonzero()[:, 0].tolist()
            R, ends = [], []
            for j in bad:
                f = lambda **k_: possible(m, te, kind, j, **k_)
                if f():                                                      # the very problem of the class has a solution
                    slack = float(y.rates[j].amax()) <= 1.001 and float(y.miss[j].amax()) <= 2e-3
                    r = 'a spline exists: only between two times it was violated' if slack else 'a spline exists: the iteration did not get there'
                elif f(K=4 * KNOTS, step=.02, margin=.05):
                    r = 'a finer spline exists (4 x the coefficients, no margin)'
                else:
                    q = dict(K=4 * KNOTS, step=.02, margin=.05)
                    a, b, u, v = f(**q, rate=False), f(**q, bend=False), f(**q, start=False), f(**q, grasp=False)
                    proof = ' (proven for every yaw)' if proven(m, te, kind, j) else ''
                    r = ('rate of the yaw' if a and not b else 'acceleration or jerk of the yaw' if b and not a else 'either rate or acceleration / jerk' if a and b else 'rate together with acceleration and jerk' if f(**q, rate=False, bend=False) else 'asked angles themselves') + proof
                    ends.append(('would exist without what is asked at the start' if u else '') + (' | ' if u and v else '') + ('would exist without what is asked at the grasp' if v else '') or 'neither start nor grasp alone')
                R.append(r)
            out[f'{where}, {kind} via'] = dict(within_the_limits=n, no_yaw_found=len(bad), why=dict(Counter(R)), ends=dict(Counter(ends)))
            print(where, kind, out[f'{where}, {kind} via'], flush=True)
    (HERE / 'results/actor/heading').mkdir(parents=True, exist_ok=True)
    json.dump(out, open(HERE / f'results/actor/heading/why_{"".join(map(str, kinds))}.json', 'w'), indent=1)


def latency(device, rounds=40):
    """One start: real time to make 1 or 8 (3 / 3 / 2 of the kinds) motions, sampled every 0.05 s, with all checks of the class. P0: the curve alone. GPU only if nothing else runs on it."""
    import json
    import time

    import candidates as C
    from pose import HERE
    if device == 'cpu':
        C.DEV, load = 'cpu', torch.load
        torch.load = lambda *a, **k: load(*a, **{**k, 'map_location': 'cpu'})
    s, g = C.starts('starts_T'), torch.Generator(device=C.DEV).manual_seed(5)
    sync, out = (torch.cuda.synchronize if device == 'cuda' else lambda: None), {}
    t_ = lambda y, te: y.sample((.05 * torch.arange(1, 341, device=C.DEV)[None].expand(len(te), 340)))
    for n, kinds in ((1, (0,)), (1, (1,)), (1, (2,)), (8, (0, 0, 0, 1, 1, 1, 2, 2))):
        for name in ('P0', 'H1', 'H2'):
            T, ok = [], []
            for r in range(rounds + 5):
                z, k = C.tile(s, torch.full((n,), r % 128, device=C.DEV)), torch.tensor(kinds)
                x = 2 * torch.rand(n, M.SIZE, generator=g, device=C.DEV) - 1
                sync()
                t0 = time.perf_counter()
                for h in sorted(set(kinds)):
                    i = (k == h).nonzero()[:, 0].to(C.DEV)
                    if name == 'P0':
                        y = C.plan(C.tile(z, i) if n > 1 else z, h, x[i], False)
                        t_(y, y.t)
                    else:
                        y = rows(name, h, x[i], C.tile(z, i) if n > 1 else z)
                        t_(y, y.te)
                    ok.append(y.ok.float().mean())
                sync()
                T.append(1000 * (time.perf_counter() - t0))
            T = torch.tensor(T[5:])
            out[f'{name}, {n} motion(s), via states {sorted(set(kinds))}'] = dict(median_ms=round(float(T.quantile(.5)), 1), ms_90=round(float(T.quantile(.9)), 1), possible=round(float(torch.stack(ok).mean()), 2))
            print(device, name, n, kinds, out[f'{name}, {n} motion(s), via states {sorted(set(kinds))}'], flush=True)
    f = HERE / 'results/actor/heading/latency.json'
    f.parent.mkdir(parents=True, exist_ok=True)
    old = json.load(open(f)) if f.exists() else {}
    json.dump(old | {device: out, 'note': latency.__doc__, f'{device}_threads': torch.get_num_threads()}, open(f, 'w'), indent=1)

if __name__ == '__main__':
    import sys
    if sys.argv[1] == 'make':
        make(sys.argv[2:] or SETS)
    elif sys.argv[1] == 'search':
        search(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 1024)
    elif sys.argv[1] in ('trial', 'latency', 'why'):
        dict(trial=trial, why=lambda: why(tuple(int(k) for k in sys.argv[2]) if len(sys.argv) > 2 else (0, 1, 2)), latency=lambda: latency('cuda' if torch.cuda.is_available() else 'cpu'))[sys.argv[1]]()
    elif sys.argv[1] == 'report':
        report()
    elif sys.argv[1] == 'try':
        make(('H1', 'H2'), limit=int(sys.argv[2]))
