"""Before anything is followed: is it the right robot, and do its wheels move it?   python -m ee_whole_body.check   -> results/check.json

1 stands still 2 s in ten slide positions (height, pitch, roll against model.py)     2 drives by its wheels: 1, 2, 3 m/s straight, backwards, an arc (asked speed against true speed, slip)
3 elbow: bend and twist by the two motors, their torques inside the limit of each     4 the beginning: state of a motion in, first state out"""
import json
import math
import sys

import torch

from . import HERE
from . import robot as R

DEV = R.DEV


def main():
    n, out = 16, dict(spec=R.SPEC, physics_dt=R.DT)
    W = R.World(n, spacing=40.)
    r = W.model
    out['joints'], out['mass_kg'] = W.names, round(float(W.rob.data.body_mass.torch[0].sum()), 4) if hasattr(W.rob.data, 'body_mass') else None
    out['found'] = {k: v / n for k, v in W.found.items()}
    lim = W.rob.data.joint_effort_limits.torch[0]
    arm_ = W.rob.data.joint_armature.torch[0]
    out['as_in_the_simulator'] = {k: dict(effort_limit=round(float(lim[i]), 3), armature=round(float(arm_[i]), 5)) for k, i in W.j.items()}
    S = torch.tensor([[.1442, .1442], [.09, .09], [.21, .21], [.10, .17], [.17, .10], [.05, .05], [.24, .24], [.15, .15], [.19, .24], [.12, .12]] + [[.1442, .1442]] * 6, device=DEV)
    arm = torch.tensor([0., .3, -1.2, 0., 0.], device=DEV).repeat(n, 1)
    y = torch.cat((torch.zeros(n, 3, device=DEV), S, arm), 1)
    zero, f = torch.zeros(n, device=DEV), torch.full((n,), .034, device=DEV)
    W.begin(y, 0 * y)
    a = W.state()
    out['first_moment'] = dict(base_m=float((a['base'] - y[:, :3]).abs().max()), arm_rad=float((a['arm'] - arm).abs().max()))
    for _ in range(1000):
        ask, got = W.drive(zero, zero, S, 0 * S, arm, 0 * arm, f)
    b = W.state()
    h, p, ro = r.attitude(b['slides'])
    pitch, roll = torch.atan2(-b['B'][:, 2, 0], b['B'][:, :2, 0].norm(dim=1)), torch.atan2(b['B'][:, 2, 1], b['B'][:, 2, 2])
    out['stands'] = dict(all=bool((b['up'] > .8).all()), height_mm=round(1000 * float((b['B'][:, 2, 3] - h).abs().max()), 2), pitch_deg=round(math.degrees(float((pitch - p).abs().max())), 3), roll_deg=round(math.degrees(float((roll - ro).abs().max())), 3), moved_mm=round(1000 * float((b['base'][:, :2]).norm(dim=1).max()), 2), arm_error_rad=round(float((b['arm'] - arm).abs().max()), 4), slide_error_mm=round(1000 * float((b['slides'] - S).abs().max()), 2),
                         largest_torque={k: round(float(got[:, i].abs().max()), 2) for i, k in enumerate((*R.WHEELS, *R.SLIDES, *R.ARM))}, speed=round(float(b['v'].abs().max()), 4))
    print(json.dumps({k: out[k] for k in ('found', 'mass_kg', 'first_moment', 'stands')}, indent=1), flush=True)
    # drive: speeds reached with 2 m/s2
    S = torch.full((n, 2), .1442, device=DEV)
    y = torch.cat((torch.zeros(n, 3, device=DEV), S, arm), 1)
    W.begin(y, 0 * y)
    want_v = torch.tensor([1., 2., 3., -1., -2., 1., 1.5, 2., 0., 0., 1., 2., 3., -1., 1., 2.], device=DEV)
    want_w = torch.tensor([0., 0., 0., 0., 0., 1., 1.5, -1., 1.5, 3., 0., 0., 0., 0., -1., 1.], device=DEV)
    rows, slip = [], []
    for k in range(2000):
        t = k * R.DT
        v = want_v.sign() * torch.minimum(want_v.abs(), torch.full_like(want_v, 2. * t))
        w = want_w.sign() * torch.minimum(want_w.abs(), torch.full_like(want_w, 3. * t))
        ask, got = W.drive(v, w, S, 0 * S, arm, 0 * arm, f)
        if k >= 1500 and k % 20 == 0:
            c = W.state()
            roll_ = c['qd'][:, W.jw] * W.sign * W.radius
            rows.append(torch.stack((c['v'], c['w'], c['side'], (roll_.mean(1) - c['v'])), 1))
    X = torch.stack(rows).mean(0)
    out['drives'] = [dict(asked=[round(float(want_v[i]), 2), round(float(want_w[i]), 2)], true=[round(float(X[i, 0]), 3), round(float(X[i, 1]), 3)], sideways=round(float(X[i, 2]), 4), wheels_faster_than_ground=round(float(X[i, 3]), 4)) for i in range(n)]
    c = W.state()
    out['drives_upright'] = bool((c['up'] > .8).all())
    out['straight_3_m_s'] = dict(sideways_m=round(float(c['base'][2, 1]), 4), heading_deg=round(math.degrees(float(c['base'][2, 2])), 3), forwards_m=round(float(c['base'][2, 0]), 3))
    [print('DRIVE', d) for d in out['drives']]
    # elbow through its motors: quick turns
    W.begin(y, 0 * y)
    over, sums, err = 0, [], []
    for k in range(1000):
        t = k * R.DT
        q, dq = arm.clone(), 0 * arm
        A, B, w0 = .5, .8, 2 * math.pi * .8
        q[:, 2], dq[:, 2] = q[:, 2] + A * (1 - math.cos(w0 * t)) / 2, A * w0 * math.sin(w0 * t) / 2
        q[:, 3], dq[:, 3] = B * (1 - math.cos(w0 * t)) / 2, B * w0 * math.sin(w0 * t) / 2
        ask, got = W.drive(zero, zero, S, 0 * S, q, dq, f)
        m = torch.stack((got[:, 6] + got[:, 7], got[:, 6] - got[:, 7]), 1) / 2
        sums.append(m.abs().max()), err.append((W.state()['arm'][:, 2:4] - q[:, 2:4]).abs().max())
    c = W.state()
    out['elbow'] = dict(largest_motor_torque=round(float(torch.stack(sums).max()), 3), limit=R.SPEC['elbow_motor']['limit'], largest_error_rad=round(float(torch.stack(err).max()), 4), rotors_follow_rad=round(float((c['q'][:, W.jm] - torch.stack((c['arm'][:, 2] + c['arm'][:, 3], c['arm'][:, 2] - c['arm'][:, 3]), 1)).abs().max()), 4))
    print('ELBOW', out['elbow'], flush=True)
    # a moving beginning
    dy = torch.zeros(n, 10, device=DEV)
    th = torch.linspace(0, 3, n, device=DEV)
    y = torch.cat((torch.stack((th, -th, th - 1.5), 1), torch.tensor([.12, .16], device=DEV).repeat(n, 1), arm + .2 * torch.sin(th)[:, None]), 1)
    v0 = torch.linspace(-2, 3, n, device=DEV)
    dy[:, 0], dy[:, 1], dy[:, 2], dy[:, 3], dy[:, 5:] = v0 * torch.cos(y[:, 2]), v0 * torch.sin(y[:, 2]), .5, .1, .3
    W.begin(y, dy)
    c = W.state()
    want = r.stand(y[:, :3], y[:, 3:5]) @ r.arm(y[:, 5:])
    out['moving_beginning'] = dict(base_m=round(float((c['base'][:, :2] - y[:, :2]).abs().max()), 5), heading_rad=round(float((c['base'][:, 2] - y[:, 2]).abs().max()), 5), speed_m_s=round(float((c['v'] - v0).abs().max()), 4), turning=round(float((c['w'] - .5).abs().max()), 4), arm=round(float((c['arm'] - y[:, 5:]).abs().max()), 5), tcp_mm=round(1000 * float((c['tcp'] - want[:, :3, 3]).norm(dim=1).max()), 3), wheels_against_ground=round(float((c['qd'][:, W.jw] * W.sign * W.radius).mean(1).sub(v0).abs().max()), 4))
    for _ in range(50):
        W.drive(v0, 0 * v0 + .5, y[:, 3:5], 0 * S, y[:, 5:], 0 * arm, f)
    c2 = W.state()
    out['after_01_s'] = dict(speed_m_s=round(float((c2['v'] - v0).abs().max()), 4), upright=round(float(c2['up'].min()), 3))
    print('BEGIN', out['moving_beginning'], out['after_01_s'], flush=True)
    json.dump(out, open(HERE / 'results/check.json', 'w'), indent=1)
    sys.stdout.flush()
    import os
    os._exit(0)


if __name__ == '__main__':
    main()
