"""Variables of the search, how points are drawn, and the way of the gripper that belongs to a point."""
import json
import math

import torch

from .. import crank as C
from .. import sim as S
import gripper as G

D = math.pi / 180
SPREAD = .8                                                                  # s of the vertical motion after the pass (see `height`)


class Space:
    def __init__(self, cfg):
        self.cfg, self.v = cfg, cfg['variables']
        self.names = list(self.v)
        self.i = {n: k for k, n in enumerate(self.names)}

    def scale(self, u, names=None):
        """0 .. 1 -> values."""
        out = []
        for k, n in enumerate(names or self.names):
            a, b = self.v[n]['range']
            x = a * (b / a) ** u[..., k] if self.v[n].get('log') else a + (b - a) * u[..., k]
            out.append(self.step(n, x))
        return torch.stack(out, -1)

    @staticmethod
    def step(n, x):
        """Delays come in ticks of 10 ms; frictions in steps of 0.02 (PhysX holds 64,000 materials: one value for every lane and batch fills them up)."""
        return torch.round(x * 100) / 100 if n == 'delay' else torch.round(x * 50) / 50 if n in ('mu_f', 'mu_t') else x

    def unit(self, X):
        """Values -> 0 .. 1."""
        out = []
        for k, n in enumerate(self.names):
            a, b = self.v[n]['range']
            out.append(torch.log(X[..., k] / a) / math.log(b / a) if self.v[n].get('log') else (X[..., k] - a) / (b - a))
        return torch.stack(out, -1)

    def wrap(self, X):
        """Circles wrapped, the rest kept inside of its range."""
        X = X.clone()
        for k, n in enumerate(self.names):
            a, b = self.v[n]['range']
            X[..., k] = torch.remainder(X[..., k] - a, b - a) + a if self.v[n].get('circle') else self.step(n, X[..., k].clamp(a, b))
        return X

    def sobol(self, n, seed, skip=0):
        s = torch.quasirandom.SobolEngine(len(self.names), scramble=True, seed=seed)
        s.fast_forward(skip) if skip else None
        return self.scale(s.draw(n))

    def grid(self, seed):
        """All combinations of the grid, `repeat` times; what the grid does not name is nominal or drawn."""
        g, q = self.cfg['grid'], torch.Generator().manual_seed(seed)
        ax = [n for n in self.names if n in g]
        m = torch.stack([x.flatten() for x in torch.meshgrid(*[torch.tensor(g[n], dtype=torch.float32) for n in ax], indexing='ij')], 1).repeat(g['repeat'], 1)
        X = self.scale(torch.rand(len(m), len(self.names), generator=q))
        for k, n in enumerate(ax):
            X[:, self.i[n]] = m[:, k]
        for n, v in g['nominal'].items():
            X[:, self.i[n]] = v
        a = X[:, self.i['al']]
        X[:, self.i['clear']] = .011 + .015 * torch.rand(len(X), generator=q)
        X[:, self.i['side']] = torch.where(a.abs() < 90, .045 * torch.sin(a * D), 0.) + .004 * (2 * torch.rand(len(X), generator=q) - 1)
        return X


def lowest(th, _={}):
    """Lowest corner of the open gripper below the TCP [m] at the pitch th (rad)."""
    if not _:
        p = torch.zeros(1441, 5, device=S.DEV)
        p[:, 4] = torch.linspace(-90, 90, 1441, device=S.DEV) * D
        import pose as P
        _['t'] = -P.gripper_points(G.GripperPoints(S.DEV), p, torch.full((1441, 2), G.TRAVEL, device=S.DEV))[..., 2].amin(1)
    t = _['t'].to(th.device)
    u = ((th / D + 90) * 8).clamp(0, 1439.999)
    i = u.floor().long()
    return t[i] + (u - i) * (t[i + 1] - t[i])


def height(t, vz):
    """Height against that at the pass (t = 0), speed, acceleration. Before: speed vz during the last 0.15 s, begun softly within 0.25 s; after: one quintic to 10 cm higher in SPREAD s."""
    T0, T1 = .15, .25
    k = ((t + T0 + T1) / T1).clamp(0, 1)                                     # smooth start of the speed
    s, ds, S_ = k ** 3 * (10 - 15 * k + 6 * k * k), 30 * k * k * (1 - k) ** 2 / T1, k ** 4 * (2.5 - 3 * k + k * k)
    zb = vz * (-T0 - T1 * (.5 - S_) + (t + T0).clamp(0, T0))                 # integral of the speed, 0 at t = 0
    u = (t / SPREAD).clamp(0, 1)
    h, w = .10, vz * SPREAD
    a = [torch.zeros_like(vz), w, torch.zeros_like(vz), 10 * h - 6 * w, -15 * h + 8 * w, 6 * h - 3 * w]
    za = sum(c * u ** n for n, c in enumerate(a))
    va = sum(n * c * u ** (n - 1) for n, c in enumerate(a) if n) / SPREAD * (t < SPREAD)
    aa = sum(n * (n - 1) * c * u ** max(n - 2, 0) for n, c in enumerate(a) if n > 1) / SPREAD ** 2 * (t < SPREAD)
    b = t < 0
    return torch.where(b, zb, za), torch.where(b, vz * s, va), torch.where(b, vz * ds, aa)


def dip(vz):
    """How far below the height at the pass the way goes [m] (>= 0)."""
    t = torch.linspace(-.6, SPREAD, 561, device=vz.device, dtype=vz.dtype)[None]
    return (-height(t.expand(len(vz), -1), vz[:, None])[0].amin(1)).clamp_min(0)


def start_of(v):
    """Horizontal distance at the beginning [m]: the gripper is clear of the object."""
    return (.45 * v).clamp_min(.22)


# ------------------------------------------------------------------ what decides a grasp, in lengths and times (all closed formulas)
FEATURES = ('tip', 'at_beam', 'after', 'deep', 'beam_up', 'low', 'grab', 'forward', 'across', 'pitch', 'v', 'vz', 'd', 'h', 'm', 'mu_f', 'mu_t', 'side_', 'clear', 'close', 'delay', 'torque', 'depth', 'slim')


def closing_time(d, close, torque):
    """From the command until both fingers would meet an object in the middle [s]: motor turns up, then the speed asked for (or what the motor can give)."""
    way = (C.TRAVEL - (d / 2 - G.PAD_Y0)).clamp_min(1e-4)
    J, I = .034, C.ROTOR + C.CRANK + 2 * C.FINGER * .034 ** 2
    a = J * (torque - C.FRICTION) / I
    top = torch.minimum(close, torch.full_like(close, J * C.W_FREE * .9))
    up = top.square() / (2 * a)
    return torch.where(way < up, (2 * way / a).sqrt(), top / a + (way - up) / top)


def features(X, sp):
    """X [n, variables] -> [n, features]. Frame of the gripper: x forwards, y left."""
    f = {n: X[:, k] for n, k in sp.i.items()}
    th, al = f['pitch'] * D, f['al'] * D
    c, s, cp = torch.cos(al), torch.sin(al), torch.cos(th).clamp_min(.05)
    c_ = torch.where(c.abs() < .05, torch.where(c < 0, -.05, .05), c)
    room = C.TRAVEL + G.PAD_Y0 - f['d'] / 2
    y = lambda x0: -f['side'] * c - (f['side'] * s - x0 * cp) / c_ * s       # place across the opening when the object is x0 before the TCP (along the fingers)
    ahead = c > .05
    tip, beam = room - y(.0375).abs(), room - y(G.IR_X).abs()
    t = .015 + f['delay'] + closing_time(f['d'], f['close'], f['torque'])
    zg = lowest(th) + f['clear'] + dip(f['vz'])                              # height of the TCP at the pass
    zb = zg - G.IR_X * torch.sin(th)
    out = dict(tip=torch.where(ahead, tip, -.06), at_beam=torch.where(ahead, beam, -.06), after=room - (y(G.IR_X) - f['v'] * s * t).abs(), deep=G.IR_X - f['v'] * c * t / cp, beam_up=f['h'] - zb, low=zb / f['h'], grab=(zg + f['vz'] * t) / f['h'], forward=c, across=s.abs(),
               pitch=f['pitch'], v=f['v'], vz=f['vz'], d=f['d'], h=f['h'], m=torch.log(f['m']), mu_f=f['mu_f'], mu_t=f['mu_t'], side_=f['side'] * torch.where(s < 0, -1., 1.), clear=f['clear'], close=torch.log(f['close']), delay=f['delay'], torque=torch.log(f['torque']), depth=f['depth'], slim=f['h'] / f['d'])
    lim = dict(tip=(-.06, .04), at_beam=(-.06, .04), after=(-.2, .04), deep=(-.25, .06), beam_up=(-.08, .08), low=(0., 2.), grab=(0., 2.), slim=(.6, 8.))
    return torch.stack([out[n].clamp(*lim[n]) if n in lim else out[n] for n in FEATURES], 1)


def load(path):
    return json.load(open(path))
