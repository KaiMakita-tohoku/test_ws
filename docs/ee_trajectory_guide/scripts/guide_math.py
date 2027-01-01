"""本書の式をそのまま書いた参照実装（numpy、倍精度、1本ずつ）。研究コードとは独立に書き、checks.py で一致を確かめる。

学習や評価には使わない。対象は V8 の設定だけ。式の番号は本文の番号。"""
import numpy as np

D = np.pi / 180
VMAX_TCP, ALPHA, AIM, ACROSS, FAST, PITCH, CLEAR = 1.5, 50 * D, .042, .010, (.2, 1.5), (0., 30 * D), (.003, .020)
A_LIM, J_LIM = np.array([3., 1.5, 180 * D, 180 * D]), np.array([20., 10., 720 * D, 720 * D])
FAC = np.array((.5, .6, .7, .8, .9, 1., 1.1, 1.2, 1.35, 1.5, 1.7, 2., 2.4, 3., 4., 6.))
IR_X, NV, NG = .12 - .1076, 8, 7
unit = lambda a: np.array([np.cos(a), np.sin(a)])
angle = lambda d: np.arctan2(d[1], d[0])
wrap = lambda a: np.remainder(a + np.pi, 2 * np.pi) - np.pi
lin = lambda y, r: r[0] + (r[1] - r[0]) * (y + 1) / 2
log = lambda y, r: r[0] * (r[1] / r[0]) ** ((y + 1) / 2)
pad = lambda q: np.append(np.asarray(q, float), 0.)


def observe(s):
    """第5章：52個の観測。s は1つの開始条件（numpy）。"""
    o, p, v, a = s['obj'][:2], s['p0'], s['v0'], s['a0']
    d = p[:2] - o
    b, r = angle(d), np.hypot(*d)
    turn = lambda q: np.array([np.cos(b) * q[0] + np.sin(b) * q[1], -np.sin(b) * q[0] + np.cos(b) * q[1]])
    y, e = p[3] - b, turn(s['region'] - o)
    rays = np.array([ray(s, b + 2 * np.pi * i / 16) for i in range(16)])
    x = np.concatenate(([np.log(r / 2), r / 3, np.cos(y), np.sin(y)], turn(v), [2 * v[2], v[3]], turn(a) / 2, [a[2], a[3] / 3, (p[2] - s['top']) / .3], e / 2, [np.log(np.hypot(*e) / 1.5), s['v_max'] / 2, (s['top'] - .775) / .1, (s['d'] - .04) / .01, (s['h'] - .08) / .02], np.log(rays + .05), rays))
    return np.clip(x, -6, 6), dict(bearing=b, r=r, rays=rays)


def ray(s, w):
    """対象物の中心から向き w に進んで矩形の縁に着くまでの距離（0〜2 m）。"""
    w = w - s['tyaw']
    c, n, q = np.cos(s['tyaw']), np.sin(s['tyaw']), s['obj'][:2] - s['centre']
    l, u = np.array([c * q[0] + n * q[1], -n * q[0] + c * q[1]]), unit(w)
    return float(np.clip(min((s['half'][i] * (1 if u[i] >= 0 else -1) - l[i]) / (1e-6 if abs(u[i]) < 1e-6 else u[i]) for i in (0, 1)), 0, 2))


def to_plan(x):
    """第6章：角度4個（1, 9, 17, 33番）は折り返し、ほかは -1〜1 に切る。"""
    y = np.array(x, float)
    i = [1, 9, 17, 33]
    y[i] = np.remainder(y[i] + 1, 2) - 1
    return np.clip(y, -1, 1)


def quintic(p0, v0, a0, p1, v1, a1, T):
    """式 (9.12)〜(9.14)：両端の位置・速度・加速度から係数 c0〜c5。[.., 6]"""
    d = p1 - p0
    return np.stack((p0, v0, a0 / 2, (20 * d - (8 * v1 + 12 * v0) * T - (3 * a0 - a1) * T ** 2) / (2 * T ** 3), (-30 * d + (14 * v1 + 16 * v0) * T + (3 * a0 - 2 * a1) * T ** 2) / (2 * T ** 4), (12 * d - 6 * (v1 + v0) * T + (a1 - a0) * T ** 2) / (2 * T ** 5)), -1)


def poly(c, t):
    """係数 [5, 6]、時刻 [S] -> 位置、速度、加速度、ジャーク [S, 5]"""
    t, c = np.asarray(t, float)[:, None], c[None]
    P = lambda *k: sum(f * c[..., i] * t ** e for i, e, f in k)
    return (P(*((i, i, 1) for i in range(6))), P(*((i, i - 1, i) for i in range(1, 6))), P(*((i, i - 2, i * (i - 1)) for i in range(2, 6))), P(*((i, i - 3, i * (i - 1) * (i - 2)) for i in range(3, 6))))


def groups(x):
    return np.stack((np.hypot(x[..., 0], x[..., 1]), abs(x[..., 2]), abs(x[..., 3]), abs(x[..., 4])), -1)


def limits(v_max):
    return np.stack((np.array([v_max, .5, 90 * D, 60 * D]), A_LIM, J_LIM))


def share(c, T, L):
    """式 (9.22)：1区間の、限界に対する最大の割合（24点で調べる）。"""
    d = poly(c, T * np.linspace(0, 1, 24))[1:]
    return max((groups(x) / L[i]).max() for i, x in enumerate(d))


def first_time(d, v0, v1, v_max):
    """式 (9.23)：時間の最初の見積もり。"""
    mean = (np.hypot(*v0[:2]) + np.hypot(*v1[:2])) / 2
    return max(np.hypot(*d[:2]) / max(mean, .25 * v_max), 1.5 * abs(d[2]) / .5, 1.5 * abs(d[3]) / (90 * D), 1.5 * abs(d[4]) / (60 * D), .12)


def shortest(x0, x1, L, T0):
    """式 (9.24)：16通りの倍率のうち、限界の 98 % に収まる最短。"""
    r = [share(quintic(*x0, *x1, T0 * f), T0 * f, L) for f in FAC]
    ok = [i for i, q in enumerate(r) if q <= .98]
    i = ok[0] if ok else int(np.argmin(r))
    return T0 * FAC[i], dict(factor=float(FAC[i]), shares=r)


def inner_accelerations(P, V, a0, a1, T):
    """式 (9.18)：ジャークが連続になる内側の節点の加速度（三重対角の連立方程式）。"""
    K = len(P)
    if K == 2:
        return np.stack((a0, a1))
    d, T_ = P[1:] - P[:-1], T[:, None]
    end, beg = (60 * d - (36 * V[1:] + 24 * V[:-1]) * T_) / T_ ** 3, (60 * d - (24 * V[1:] + 36 * V[:-1]) * T_) / T_ ** 3
    n = K - 2
    M, b = np.zeros((n, n)), beg[1:] - end[:-1]
    for i in range(n):
        M[i, i] = 9 * (1 / T[i] + 1 / T[i + 1])
        if i:
            M[i, i - 1] = M[i - 1, i] = -3 / T[i]
    b[0] += 3 * a0 / T[0]
    b[-1] += 3 * a1 / T[-1]
    return np.concatenate((a0[None], np.linalg.solve(M, b), a1[None]))


def jerk2(c, T):
    """式 (9.9)：ジャークの2乗の積分（5成分それぞれ）。c [5, 6]"""
    a, b, d = 6 * c[:, 3], 24 * c[:, 4], 60 * c[:, 5]
    return a * a * T + a * b * T ** 2 + (b * b + 2 * a * d) * T ** 3 / 3 + b * d * T ** 4 / 2 + d * d * T ** 5 / 5


class Curve:
    """節点 P, V, A [K, 5] と時間 T [K-1] で決まる曲線。"""

    def __init__(self, P, V, A, T, L):
        self.P, self.V, self.A, self.T, self.L = P, V, A, T, L
        self.c = [quintic(P[k], V[k], A[k], P[k + 1], V[k + 1], A[k + 1], T[k]) for k in range(len(T))]
        self.r = np.array([share(c, t, L) for c, t in zip(self.c, T)])
        self.t = np.concatenate(([0.], np.cumsum(T)))
        self.ok = self.r.max() <= 1.001
        self.J = sum(jerk2(c, t)[:3].sum() for c, t in zip(self.c, T))

    def sample(self, t):
        out = np.zeros((4, len(t), 5))
        k = np.minimum(np.searchsorted(self.t[1:], t, side='right'), len(self.T) - 1)
        for i in range(len(self.T)):
            m = k == i
            out[:, m] = np.stack(poly(self.c[i], np.minimum(t[m] - self.t[i], self.T[i])))
        last = t > self.t[-1]
        out[0][last] += (t[last] - self.t[-1])[:, None] * self.V[-1]
        out[2:, last] = 0
        return out


def build(P, V, a0, L, slow):
    """9.6節：時間を決め、滑らかな加速度を試し、限界を超えた区間だけ 6 % ずつ延ばす（最大6回）。"""
    A = np.zeros_like(P)
    A[0] = a0
    T, notes = np.zeros(len(P) - 1), []
    for k in range(len(T)):
        T0 = first_time(P[k + 1] - P[k], V[k], V[k + 1], L[0, 0])
        t, n = shortest((P[k], V[k], A[k]), (P[k + 1], V[k + 1], 0 * a0), L, T0)
        T[k] = t * slow[k]
        notes.append(dict(T0=T0, **n, slow=float(slow[k]), T=float(T[k])))
    best, used = Curve(P, V, A, T, L), 'zero'
    for k in range(6):
        x = Curve(P, V, inner_accelerations(P, V, a0, 0 * a0, T), T, L)
        if x.ok and (not best.ok or (k == 0 and x.J < best.J)):
            best, used = x, 'smooth'
        if best.ok:
            break
        T = T * np.where(x.r > .98, 1.06, 1.)
    return best, dict(pieces=notes, accelerations=used, rounds=k + 1)


def turn_time(T):
    """式 (9.28)：時間 T で静止から静止まで回せる Pitch。"""
    return .98 * min(T * 60 * D / 1.875, T ** 2 * 180 * D / (10 / np.sqrt(3)), T ** 3 * 720 * D / 60)


class Pitch:
    """9.9節：節点で静止し、把持の前後は一定。V8では把持以外の節点の Pitch は 0。"""

    def __init__(self, m, g, want):
        v = np.hypot(*m.V[g, :2])
        self.before, self.behind = .05 + .040 / v, .25 + .030 / v
        self.t0, self.t1 = m.t[:-1].copy(), m.t[1:].copy()
        self.t1[g - 1] -= self.before
        if g < len(m.T):
            self.t0[g] += self.behind
        self.T = np.maximum(self.t1 - self.t0, 0)
        d = [turn_time(t) for t in self.T]
        left = [sum(d[k:g]) for k in range(g + 1)]
        q = [0.]
        self.grasp = float(np.clip(want, -left[0], left[0]))
        for k in range(1, len(m.P)):
            w = np.clip(0., q[-1] - d[k - 1], q[-1] + d[k - 1])
            q.append(self.grasp if k == g else np.clip(w, self.grasp - left[k], self.grasp + left[k]) if k < g else w)
        self.q, self.m = np.array(q), m

    def sample(self, t):
        k = np.minimum(np.searchsorted(self.m.t[1:], t, side='right'), len(self.T) - 1)
        T = np.maximum(self.T[k], .02)
        u = (t - self.t0[k]) / T
        on, u = (u > 0) & (u < 1), np.clip(u, 0, 1)
        a, d = self.q[k], self.q[k + 1] - self.q[k]
        return np.stack((a + d * u ** 3 * (10 - 15 * u + 6 * u * u), on * d / T * 30 * u * u * (1 - u) ** 2, on * d / T ** 2 * 60 * u * (1 - u) * (1 - 2 * u), on * d / T ** 3 * (60 - 360 * u + 360 * u * u)))


def knots(kind, x, p, v, s, pg, low):
    """第8章：行動の数値から節点（位置・速度）と、区間ごとの「ゆっくりさ」。notes に途中の値。"""
    o, ex, notes = s['obj'][:2], s['region'], {}
    vias, g, e = [x[i * NV:(i + 1) * NV] for i in range(2)], x[24:31], x[31:]
    cap = min(VMAX_TCP, .9 * s['v_max'])
    at, th = [], angle(p[:2] - o)
    for i in range(kind):
        th = th + np.pi * vias[i][1]
        at.append(o + log(vias[i][0], (.3, 2.)) * unit(th))
    toward = angle(o - (at[-1] if at else p[:2]))
    yaw_g = toward + np.pi / 2 * g[3]
    al = ALPHA * e[3]
    head = yaw_g + al
    along, across = .015 * g[0], AIM * np.sin(al) + ACROSS * g[1]
    place_g = o + along * unit(head) + across * unit(head + np.pi / 2)
    a = low(pg) - .011
    lo = a + CLEAR[0]
    hi = min(a + CLEAR[1], max(s['h'] - .012 + IR_X * np.sin(pg), lo))
    z_g, v_g = s['top'] + lo + (hi - lo) * (g[2] + 1) / 2, min(lin(g[5], FAST), cap)
    notes.update(cap=cap, toward=toward, yaw_g=yaw_g, alpha=al, head=head, along=along, across=across, aim=AIM * np.sin(al), correction=ACROSS * g[1], body_low=a, lo=lo, hi=hi, z_g=z_g, v_g=v_g, place_g=place_g)
    place = [p[:2], *at, place_g, ex]
    P, V, S, prev = [p], [v], [], p[3]
    norm = lambda d: d / max(np.hypot(*d), 1e-6)
    for k in range(1, len(place)):
        last, grasp = k == len(place) - 1, k == kind + 1
        if grasp:
            hd, yaw, sp, z, slow = head, yaw_g, v_g, z_g, lin(g[6], (1., 1.3))
        elif last:
            hd = angle(norm(place[k] - place[k - 1])) + np.pi / 2 * e[1]
            yaw, sp, z, slow = yaw_g + np.pi * e[2], lin(e[0], (.15, 1.)) * cap, s['top'] + lin(e[4], (.12, .45)), 1.
            notes.update(exit_way=hd - np.pi / 2 * e[1], exit_head=hd, exit_speed=sp, exit_z=z, exit_yaw=yaw)
        else:
            y = vias[k - 1]
            hd = angle(norm(norm(place[k] - place[k - 1]) + norm(place[k + 1] - place[k]))) + np.pi / 2 * y[4]
            yaw, sp, z, slow = hd + np.pi / 2 * y[5], lin(y[3], (.15, 1.)) * cap, s['top'] + lin(y[2], (.06, .45)), lin(y[7], (1., 1.3))
        prev = prev + wrap(yaw - prev)
        P.append(np.array([*place[k], z, prev, 0.]))
        V.append(np.array([*(sp * unit(hd)), 0., 0., 0.]))
        S.append(slow)
    return np.array(P), np.array(V), np.array(S), notes


def plan(s, kind, x, low):
    """行動（引いたままの37個）から軌道まで。low(pitch): グリッパの最下点から TCP までの高さ + 11 mm（形状データから）。"""
    y, L = to_plan(x), limits(s['v_max'])
    p0, v0, a0 = pad(s['p0']), pad(s['v0']), pad(s['a0'])
    asked = lin(y[28], PITCH)
    pg = asked
    for _ in range(4):
        q, w, first = p0, v0, None
        if np.hypot(*v0[:2]) < .05:                                          # 静止に近い開始：まず 0.25 m/s まで真っすぐ
            h, sp, best = unit(p0[3]), np.hypot(*v0[:2]), None
            for t in (.3, .45, .6):
                q_, w_ = p0.copy(), np.zeros(5)
                q_[:2] += (sp + .25) / 2 * t * h
                q_[2:] += v0[2:] * t / 2
                w_[:2] = .25 * h
                r = share(quintic(p0, v0, a0, q_, w_, 0 * w_, t), t, L)
                if best is None or (best[2] > .95 and r < best[2]):
                    best = (q_, w_, r)
            q, w, first = best[0], best[1], True
        P, V, S, notes = knots(kind, y, q, w, s, pg, low)
        if first:
            P, V, S = np.concatenate((p0[None], P)), np.concatenate((v0[None], V)), np.concatenate(([1.], S))
        g = len(P) - 2
        u, n1 = build(P[:g + 1], V[:g + 1], a0, L, S[:g])
        z, n2 = build(P[g:], V[g:], 0 * a0, L, S[g:])
        m = Curve(P, V, np.concatenate((u.A, z.A[1:])), np.concatenate((u.T, z.T)), L)
        th = Pitch(m, g, asked)
        if abs(th.grasp - pg) <= 1e-4:
            break
        pg = th.grasp
    t = m.t[-1] - 1.5 + .01 * np.arange(151)
    c = m.sample(np.maximum(t, 0))[0][:, :2]
    into = (np.hypot(*(c - s['region']).T) <= .13) & (t > m.t[g])
    end = (t[into.argmax()] if into.any() else m.t[-1]) + .5
    ticks = int(np.round(end * 100))
    tt = .01 * np.arange(1, ticks + 1)
    R = m.sample(tt)
    R[:, :, 4] = th.sample(tt)
    return dict(R=R, t=tt, ticks=ticks, tg=m.t[g], fine=bool(m.ok and end < 16), curve=m, pitch=th, g=g, y=y, notes=notes, pitch_asked=asked, approach=n1, leaving=n2, end=end)
