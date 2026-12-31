"""64 motions of the kinematic search followed by the whole robot in PhysX (rules: knowledge/tasks/ee_whole_body.md, 2).

  python -m ee_whole_body.track run      -> cache/track.pt: A (wheels get the speeds of the search) and B (with the usual correction of place and heading), side by side
  python -m ee_whole_body.track soft     -> cache/track_soft.pt: C, a diagnosis added after the result: is it the motions or the way the wheels are driven?
  python -m ee_whole_body.track report   -> results/track.json, results/figures/track.png
  python -m ee_whole_body.track film N ..-> results/videos/track_<N>_{oblique,top}.mp4 (B)"""
import json
import math
import os
import sys

import torch

from . import HERE
from . import plans as P
from . import robot as R

DEV, ZETA, GAIN = R.DEV, .8, 10.
wrap = lambda a: torch.remainder(a + math.pi, 2 * math.pi) - math.pi


def steer(ref, dref, b, on):
    """Speeds of the base for the place ref [N, 3] with rates dref, being at b (Samson / Canudas de Wit); on: with correction."""
    v, w = dref[:, 0] * torch.cos(ref[:, 2]) + dref[:, 1] * torch.sin(ref[:, 2]), dref[:, 2]
    d, c, s = ref - b, torch.cos(b[:, 2]), torch.sin(b[:, 2])
    ex, ey, et = c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], wrap(d[:, 2])
    k = 2 * ZETA * (w * w + GAIN * v * v + 1.).sqrt()
    si = torch.where(et.abs() < 1e-3, 1., torch.sin(et) / torch.where(et.abs() < 1e-3, 1., et))
    return torch.where(on, v * torch.cos(et) + k * ex, v), torch.where(on, w + k * et + GAIN * v * si * ey, w)


def beam(W, st, scene, q):
    import gripper as G
    y = G.IR_Y0 + q
    x = torch.full_like(y, .12)
    a = [(st['H'][:, :3, :3] @ torch.stack((x, z * y, 0 * x), 1)[..., None])[..., 0] + st['H'][:, :3, 3] for z in (-1., 1.)]
    o = W.object.data
    px, qx, qy, qz, qw = (o.root_link_pos_w.torch - W.org), *o.root_link_quat_w.torch.unbind(-1)
    axis = torch.stack((2 * (qx * qz + qw * qy), 2 * (qy * qz - qw * qx), 1 - 2 * (qx * qx + qy * qy)), -1)
    from map_provider import OracleMap
    m = OracleMap(scene['centre'], scene['tyaw'], scene['half'], scene['top'], scene['thick'])
    return G.segment_cylinder(a[0], a[1], px, axis, scene['d'] / 2, scene['h']) | G.segment_board(a[0], a[1], m), px


def forces(r, x, last, t):
    """Wheel torques [N, 2] that the motion of the search needs, robot as one body on a plane: M (dv - x w^2) forwards, Iz dw + M x (v w + x dw) about the axle; x: centre of mass before the axle (it lies behind: x < 0, so a turn wants to tighten itself)."""
    h = .05
    a, b = P.at(x, last, (t - h).clamp_min(0)), P.at(x, last, (t + h).minimum(last.float() * P.H))
    y, _, _ = P.at(x, last, t)
    fw = lambda z: z[1][:, 0] * torch.cos(z[0][:, 2]) + z[1][:, 1] * torch.sin(z[0][:, 2])
    dv, dw, v, w = (fw(b) - fw(a)) / (2 * h), (b[1][:, 2] - a[1][:, 2]) / (2 * h), (fw(a) + fw(b)) / 2, (a[1][:, 2] + b[1][:, 2]) / 2
    s = y[:, 3:5].clamp(0, .252)
    W = r.stand(0 * y[:, :3], s)
    L = r.link_poses(y[:, 5:], s)
    m = torch.tensor([q[0] for q in r.inertial.values()], device=y.device)
    c = torch.stack([(W[:, :3, :3] @ (L[l][:, :3, :3] @ q[1] + L[l][:, :3, 3])[..., None])[..., 0] + W[:, :3, 3] for l, q in r.inertial.items()], 1)
    M, com = float(m.sum()), (c * m[None, :, None]).sum(1) / m.sum()
    Iz = (m[None] * (c[..., :2] - com[:, None, :2]).square().sum(-1)).sum(1)
    F, N_ = M * (dv - com[:, 0] * w * w), Iz * dw + M * com[:, 0] * (v * w + com[:, 0] * dw)
    k = float(r.axle0[0, 1])
    return torch.stack((F / 2 - N_ / (2 * k), F / 2 + N_ / (2 * k)), 1) * float(r.wheel_r)


class Hand:
    """Diagnosis added after the results of resolve.py: the arm gives way to what base, slides and body do. The joints asked for are moved from the plan so that the hand, on the body as it stands NOW, is where the plan wants it: place and yaw, tilt less strictly (damped Newton, 100 Hz)."""

    def __init__(self, r, N):
        self.r, self.d = r, torch.zeros(N, 5, device=DEV)
        self.w = torch.tensor([1., 1, 1, .1, .1, .3], device=DEV)             # m, rad about x, y, z

    def step(self, B, y, most=.08):
        from model import log3
        r, old = self.r, self.d
        T = r.stand(y[:, :3], y[:, 3:5].clamp(0, .252)) @ r.arm(y[:, 5:])
        d = old.clone()
        for _ in range(2):
            q = (y[:, 5:] + d).clamp(r.lo, r.hi)
            A, J = r.arm(q, True)
            H = B @ A
            e = torch.cat((T[:, :3, 3] - H[:, :3, 3], log3(T[:, :3, :3] @ H[:, :3, :3].transpose(1, 2))), 1) * self.w
            J = torch.cat((B[:, :3, :3] @ J[:, :3], B[:, :3, :3] @ J[:, 3:]), 1) * self.w[None, :, None]
            d = d + torch.linalg.solve(J.transpose(1, 2) @ J + 1e-3 * torch.eye(5, device=DEV), (J.transpose(1, 2) @ e[..., None])[..., 0] - 1e-3 * d)
        self.d = (old + (d - old).clamp(-most, most)).clamp(-.8, .8)          # at most 8 rad/s, 0.8 rad away from the plan
        return old, (self.d - old) / .01


def run(items=None, camera=None, soft=False, data=None, out=None, hand=False):
    """items: numbers of the 64 (film: with correction only). soft: C, added after the result of A and B: the correction of B, wheel drive with gain 3 instead of 20 and the torque the motion needs known beforehand (`forces`)."""
    d = torch.load(HERE / 'cache/chosen.pt', map_location=DEV, weights_only=False) if data is None else {k: v.to(DEV) if torch.is_tensor(v) else {h: z.to(DEV) for h, z in v.items()} if isinstance(v, dict) else v for k, v in data.items()}
    film_ = items is not None
    i = torch.tensor(items, device=DEV) if film_ else torch.arange(len(d['last']), device=DEV).repeat(1 if soft or data else 2)
    N = len(i)
    mode = torch.ones(N, dtype=torch.bool, device=DEV) if film_ or soft or data else torch.arange(N, device=DEV) >= N // 2       # True: B
    x, last, scene = d['x'][i], d['last'][i], {k: v[i] for k, v in d['scene'].items()}
    W = R.World(N, scenes=scene, camera=camera)
    import gripper as G
    from far_config import LEVELS, make
    cfg = make(**{**LEVELS['L4'], 'num_envs': N, 'seed': 1})
    grip = G.GripperControl(cfg, N, DEV)
    f = lambda t: P.at(x, last, torch.full((N,), t, device=DEV))
    y, dy, _ = f(0.)
    if soft:
        W.soft_wheels(3.)
        W.model.centre_of_mass(y[:, 5:], y[:, 3:5])
    W.begin(y, dy)
    Tmax, L = float(last.max()) * P.H + .5, []
    end = last.float() * P.H
    finger = torch.full((N,), G.TRAVEL, device=DEV)
    ir = torch.zeros(N, dtype=torch.bool, device=DEV)
    shots, give = [], Hand(W.model, N) if hand else None
    for n in range(int(Tmax * 100)):
        t0 = n * .01
        st = W.state()
        fq = st['q'][:, W.jf].mean(1)
        ir, op = beam(W, st, scene, fq)
        cmd = grip.tick(ir, fq)
        big = torch.zeros(N, 9, device=DEV)
        tw = forces(W.model, x, last, torch.minimum(torch.full((N,), t0 + .005, device=DEV), end)) * (t0 < end)[:, None] if soft else None
        if hand:
            y, _, _ = P.at(x, last, torch.minimum(torch.full((N,), t0, device=DEV), end))
            d0, d1 = give.step(st['B'], torch.where((t0 >= end)[:, None], torch.cat((st['base'], y[:, 3:]), 1), y))
        for k in range(R.SUB):
            t = torch.minimum(torch.full((N,), t0 + (k + 1) * R.DT, device=DEV), end)
            y, dy, _ = P.at(x, last, t)
            stop = t >= end                                                   # behind the end: straight on, as fast as at the end, joints rest
            dy = torch.where(stop[:, None], dy * torch.tensor([1., 1.] + [0.] * 8, device=DEV), dy)
            y = y.clone()
            y[:, :2] += torch.where(stop[:, None], dy[:, :2] * (t0 + (k + 1) * R.DT - end)[:, None], 0.)
            now = W.state()['base'] if k else st['base']
            v, w = steer(y[:, :3], dy[:, :3], now, mode)
            q, dq = y[:, 5:], dy[:, 5:]
            if hand:
                q, dq = (q + d0 + d1 * .01 * (k + 1) / R.SUB).clamp(W.model.lo, W.model.hi), dq + d1
            ask, got = W.drive(v, w, y[:, 3:5].clamp(0, .252), dy[:, 3:5], q, dq, cmd, tw)
            big = torch.maximum(big, ask.abs())
        s2 = W.state()
        roll = (s2['qd'][:, W.jw] * W.sign * W.radius)
        L.append(dict(base=s2['base'], v=s2['v'], side=s2['side'], w=s2['w'], tcp=s2['tcp'], tcp_yaw=s2['tcp_yaw'], tcp_v=s2['tcp_v'], up=s2['up'], axis=s2['H'][:, :3, 2], arm=s2['arm'], slides=s2['slides'], ref=y, dref=dy, ask=big, got=got, wheels=roll, obj=op, ir=ir, state=grip.state.clone(), finger=fq, tilt=torch.rad2deg(torch.acos((-s2['H'][:, 2, 2]).clamp(-1, 1)))))
        if camera and n % 4 == 0:
            shots.append(camera(W, s2, L[-1], n, end))
        if n % 300 == 0:
            print('t', t0, 'upright', int((s2['up'] > .8).sum()), 'of', N, flush=True)
    O = {k: torch.stack([l[k] for l in L], 1).cpu() for k in L[0]}
    if film_:
        return O, shots
    torch.save(dict(O, item=i.cpu(), B=mode.cpu()), HERE / (f'cache/{out}.pt' if out else 'cache/track_soft.pt' if soft else 'cache/track.pt'))
    print('DONE', flush=True)


def finish():
    sys.stdout.flush()
    os._exit(0)


if __name__ == '__main__':
    if sys.argv[1] == 'run':
        run(), finish()
    elif sys.argv[1] == 'soft':
        run(soft=True), finish()
    elif sys.argv[1] == 'report':
        from .report import report
        report()
    elif sys.argv[1] == 'film':
        from .report import film
        film([int(a) for a in sys.argv[2:]]), finish()
