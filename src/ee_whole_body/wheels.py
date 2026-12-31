"""Step 1 of knowledge/tasks/ee_parallel.md: what do the wheels really carry and push, and does it depend on their shape?

  python -m ee_whole_body.wheels ball|cylinder [mu]     -> cache/wheels_<shape>_<mu>.pt       then: report -> results/wheels.json
Steady turns, speed x sideways acceleration, two postures of the arm; straight with +-1, 2, 3 m/s2. Speeds of the wheels only, no correction."""
import json
import os
import sys

import torch

from . import HERE
from . import robot as R

DEV = R.DEV
ARMS = dict(folded=(0., .3, -1.2, 0., 0.), sideways=(1.5708, 1.0, .3, 0., 0.))


def cases():
    out = []
    for arm in ARMS:
        for v in (.5, 1., 1.5, 2., 3.):
            for a in (0., .5, 1., 1.5, 2., 2.5, 3., 3.5):
                if a / v <= 3.:
                    out.append((arm, v, a, 0.))
        for a in (1., 2., 3., -1., -2., -3.):
            out.append((arm, 0. if a > 0 else 3., 0., a))
    return out


def run(shape, mu):
    R.SHAPE, R.CONTACTS = shape, True
    R.SPEC['ground']['friction'] = mu
    L = cases()
    N = len(L)
    W = R.World(N, spacing=30.)
    v0, al, ac = (torch.tensor([c[i] for c in L], device=DEV) for i in (1, 2, 3))
    S, arm = torch.full((N, 2), .1442, device=DEV), torch.tensor([ARMS[c[0]] for c in L], device=DEV)
    y = torch.cat((torch.zeros(N, 3, device=DEV), S, arm), 1)
    dy = 0 * y
    dy[:, 0] = v0
    W.begin(y, dy)
    w1 = torch.where(v0 > 0, al / v0.clamp_min(.1), 0.)
    f = torch.full((N,), .034, device=DEV)
    rows = []
    for k in range(1500):                                                   # 0.5 s straight, then the turn (3 rad/s2) or the push
        t = k * R.DT
        w = torch.minimum(w1, torch.full_like(w1, 3. * max(0., t - .5)))
        v = v0 + ac * min(max(0., t - .5), .9)
        ask, got = W.drive(v, w, S, 0 * S, arm, 0 * arm, f)
        if k % 5 == 4:
            c = W.state()
            h = c['base'][:, 2]
            q = []
            for n in ('touch_l', 'touch_r'):
                d = W.scene[n].data
                fr, no = d.friction_forces_w.torch.view(N, 3), d.force_matrix_w.torch.view(N, 3)
                q += [no[:, 2], torch.cos(h) * fr[:, 0] + torch.sin(h) * fr[:, 1], -torch.sin(h) * fr[:, 0] + torch.cos(h) * fr[:, 1]]
            rows.append(torch.cat((torch.stack((c['v'], c['w'], c['side'], c['up'], h, *q), 1), c['qd'][:, W.jw] * W.sign * W.radius, got[:, :2] * W.sign, c['base'][:, :2], c['slides'], c['arm']), 1))
    X = torch.stack(rows, 1).cpu()
    torch.save(dict(cases=L, X=X, names=['v', 'w', 'side', 'up', 'heading', 'nl', 'fl', 'sl', 'nr', 'fr', 'sr', 'wheel_l', 'wheel_r', 'torque_l', 'torque_r', 'x', 'y', 's_l', 's_r', *R.ARM], asked_w=w1.cpu()), HERE / f'cache/wheels_{shape}_{mu}.pt')
    print('SAVED', shape, mu, 'upright', int((X[:, -1, 3] > .8).sum()), 'of', N, 'weight on wheels', X[0, 20:45, [5, 8]].mean(0).tolist(), flush=True)
    sys.stdout.flush()
    os._exit(0)


def report():
    from model import Robot

    from .dynamics import Ground
    g = Ground(Robot(DEV, torch.float64))
    out = dict(note=__doc__, mass=round(g.mass, 4), runs={})
    for f in sorted((HERE / 'cache').glob('wheels_*.pt')):
        d = torch.load(f, weights_only=False)
        i = {n: k for k, n in enumerate(d['names'])}
        X, rows = d['X'].double(), []
        for n, (arm, v, al, ac) in enumerate(d['cases']):
            on = slice(60, 130) if ac else slice(200, 300)                  # pushing 0.6 .. 1.3 s | steady turn
            m = {k: float(X[n, on, j].mean()) for k, j in i.items()}
            ok = float(X[n, :, i['up']].min()) > .8
            want = al / v if v and not ac else 0.
            # what the calculation says for the motion asked for
            y = lambda t: torch.tensor([[(v * t + ac * t * t / 2) if not want else v / want * __import__('math').sin(want * t), 0. if not want else v / want * (1 - __import__('math').cos(want * t)), want * t, .1442, .1442, *ARMS[arm]]], device=DEV, dtype=torch.float64)
            F = g.forces(y(-.02), y(0.), y(.02), .02)
            e = {k: float(z) for k, z in F.items()}
            a, b = g.shares(F)
            need = float(torch.maximum((F['fl'] ** 2 + (a * F['side']) ** 2).sqrt() / F['nl'].clamp_min(3), (F['fr'] ** 2 + (b * F['side']) ** 2).sqrt() / F['nr'].clamp_min(3)))
            keeps = ok and (abs(m['w'] - want) < .05 * max(want, .3) + .02) and abs(m['side']) < .1
            rows.append(dict(arm=arm, v=v, sideways=al, push=ac, upright=ok, keeps_the_turn=keeps, turning=[round(want, 3), round(m['w'], 3)], sideslip=round(m['side'], 3), wheel_slip=[round(m['wheel_l'] - (m['v'] - m['w'] * g.half), 3), round(m['wheel_r'] - (m['v'] + m['w'] * g.half), 3)], load_N=[round(m['nl'], 1), round(m['nr'], 1)], load_calculated=[round(e['nl'], 1), round(e['nr'], 1)], caster_calculated=round(e['nc'], 1),
                             forwards_N=[round(m['fl'], 1), round(m['fr'], 1)], forwards_calculated=[round(e['fl'], 1), round(e['fr'], 1)], sideways_N=[round(m['sl'], 1), round(m['sr'], 1)], sideways_calculated=round(e['side'], 1), torque=[round(m['torque_l'], 2), round(m['torque_r'], 2)], needed_friction_calculated=round(need, 2)))
        out['runs'][f.stem[7:]] = rows
    # rolls: neither wheel slips by more than 0.1 m/s; how far do the calculated numbers agree there, and at what calculated need does the grip end?
    out['summary'] = {}
    for k, rows in out['runs'].items():
        roll = [r for r in rows if r['upright'] and max(map(abs, r['wheel_slip'])) < .1 and abs(r['sideslip']) < .05]
        lost = [r for r in rows if r not in roll]
        d = lambda a, b: sorted(abs(x - y) for r in roll for x, y in zip(r[a], r[b]))
        q = lambda v: dict(median=round(v[len(v) // 2], 1), largest=round(v[-1], 1))
        out['summary'][k] = dict(runs=len(rows), roll=len(roll), fell=sum(not r['upright'] for r in rows), load_error_N=q(d('load_N', 'load_calculated')), forwards_error_N=q(d('forwards_N', 'forwards_calculated')), sideways_sum_error_N=q(sorted(abs(sum(r['sideways_N']) - r['sideways_calculated']) for r in roll)), wheels_push_against_each_other_N=q(sorted((abs(r['sideways_N'][0]) + abs(r['sideways_N'][1]) - abs(sum(r['sideways_N']))) / 2 for r in roll)),
                                 largest_need_that_still_rolls=max(r['needed_friction_calculated'] for r in roll), smallest_need_that_slips=min(r['needed_friction_calculated'] for r in lost) if lost else None, largest_sideways_that_rolls={arm: {str(v): max(r['sideways'] for r in roll if r['arm'] == arm and r['v'] == v and not r['push']) for v in (.5, 1., 1.5, 2., 3.)} for arm in ARMS}, largest_torque=round(max(max(map(abs, r['torque'])) for r in rows), 1))
    json.dump(out, open(HERE / 'results/wheels.json', 'w'), indent=1)
    for k, v in out['summary'].items():
        print(k, json.dumps(v))


if __name__ == '__main__':
    report() if sys.argv[1] == 'report' else run(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else .8)
