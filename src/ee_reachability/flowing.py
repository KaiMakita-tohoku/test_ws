"""python flowing.py [solve]    main measure: whole body possible AND the object is taken along without stopping or turning back -> results/flowing.json

EE (simulated motion, definitions of far_eval / far_d5.FLUENT): true success, direction 0.3 s before the beam and 0.3 s after the hold within 90 deg, TCP never slower than 0.05 m/s from 0.5 s before the beam to 0.5 s after the hold.
Base: the solved motion; same window; `stops`: |v| of the axle < 0.05 m/s at some moment or v changes its sign. The solver does not ask the base to keep rolling, so `solve` looks for a second solution near the first one that rolls in the window
at 0.1 m/s or more (forwards or backwards), all other conditions unchanged -> cache/rolling.pt. What is not found is not proved impossible."""
import json
import math
import sys
import time

import torch

import path as P_
import tables
from chain import NAMES, load
from compare import Some
from model import HERE

DEV = 'cuda:0'


def base_speed(x, dt=.1):
    d, h = x[:, 1:] - x[:, :-1], (x[:, 1:, 2] + x[:, :-1, 2]) / 2
    return (torch.cos(h) * d[..., 0] + torch.sin(h) * d[..., 1]) / dt


def window(name, D):
    d = torch.load(HERE / f'cache/motion_{name}.pt', weights_only=False, map_location='cpu')
    i = torch.as_tensor(D['lanes'])
    ir, n = d['motion']['ir'][i] & d['motion']['live'][i], d['ticks'][i]
    beam = torch.minimum(torch.where(ir.any(1), ir.float().argmax(1), n - 1) // 10, D['hold'])
    K = D['live'].shape[1] - 1
    k = torch.arange(K)[None]
    return (k >= beam[:, None] - 5) & (k <= D['hold'][:, None] + 5) & D['live'][:, 1:]


class Rolling(P_.Path):
    push = None

    def link(self, a, b, c, dt, on2, w):
        r = super().link(a, b, c, dt, on2, w)
        if self.push is None:
            return r
        d, h = b - a, (a[:, 2] + b[:, 2]) / 2
        f = (torch.cos(h) * d[:, 0] + torch.sin(h) * d[:, 1]) / dt
        return torch.cat((r, ((self.push.abs() - f * self.push.sign()).clamp_min(0) / .02)[:, None]), 1)


def solve(names):
    P = Rolling(tables.Reach())
    f = HERE / 'cache/rolling.pt'
    out = torch.load(f, weights_only=False) if f.exists() else {}
    for name in names:
        t0, D = time.time(), load(name)
        w, x = window(name, D), D['C2']['x']
        v = base_speed(x)
        stops = (torch.where(w, v, 9.).amin(1) < .05) & (torch.where(w, v, -9.).amax(1) > -.05)
        i = (D['C2']['ok'] & stops & fluent(D['stats'])).nonzero()[:, 0]
        found, X = torch.zeros(len(D['lanes']), dtype=torch.bool), {}
        if len(i):
            M = Some(name, [int(D['lanes'][j]) for j in i])
            K = M.live.shape[1]
            box = M.boxes()
            for sign in (1., -1.):
                W = w[i][:, :K - 1].to(DEV)
                P.push = (W * sign * .12)[M.live[:, 1:]]
                y, _ = P.optimise(x[i][:, :K].to(DEV).clone(), M.goal, M.live, box, torch.full((len(i),), .1, device=DEV), 'C2', 60, first=8)
                q, _, _ = P.check(y, M.live, M.fine, box, torch.full((len(i),), .1, device=DEV))
                u = base_speed(y)
                good = q['ok'] & (torch.where(W, u * sign, 9.).amin(1) >= .05)
                for a in good.nonzero()[:, 0].tolist():
                    found[i[a]], X[int(D['lanes'][i[a]])] = True, y[a].cpu()
        out[name] = dict(asked=i, found=found, x=X)
        torch.save(out, f)
        print('ROLLING', name, 'fluent and whole body, base stops in the first solution:', len(i), 'second solution rolls:', int(found.sum()), round(time.time() - t0), 's', flush=True)


def fluent(s, v=.05):
    return (s['true_success'] > 0) & ~(s['turn_grasp'] > 90) & (s['v_min_grasp'] >= v)


def report():
    roll, ch = torch.load(HERE / 'cache/rolling.pt', weights_only=False), torch.load(HERE / 'cache/chain.pt', weights_only=False)
    out = dict(first_96_starts={}, all_solved_starts={})
    for name in NAMES:
        D = load(name)
        w, s = window(name, D), D['stats']
        v = base_speed(D['C2']['x'])
        live = D['live'][:, 1:]
        lo = torch.where(w, v.abs(), 9.).amin(1)
        stops = (torch.where(w, v, 9.).amin(1) < .05) & (torch.where(w, v, -9.).amax(1) > -.05)
        ok, fl = D['C2']['ok'], fluent(s)
        r2 = roll[name]['found']
        a = torch.as_tensor(D['lanes'])
        c = ch[name]
        some = torch.where(c['on'], c['share'], 1.).amin(1) > 0
        dist = D['C2']['table'].amin(1)
        for key, m in (('first_96_starts', a < 96), ('all_solved_starts', a < 256)):
            f = lambda z: round(float(z[m].float().mean()), 3)
            g = m & ok
            med = lambda z, h=g: round(float(z[h].float().nanmedian()), 3)
            n = int(m.sum())
            p = f(ok & fl & (~stops | r2))
            out[key][name] = dict(n=n, ee_success=f(s['true_success'] > 0), ee_flowing=f(fl), whole_body=f(ok), every_moment_static=f(some), whole_body_and_ee_flowing=f(ok & fl), MAIN_and_base_rolls=p, main_standard_error=round(math.sqrt(max(p * (1 - p), 1e-4) / n), 3), first_solution_rolls=f(ok & fl & ~stops),
                                  thresholds={str(q): f(ok & fluent(s, q)) for q in (.1, .2, .3)}, whole_body_among_flowing=round(float((ok & fl & m).sum() / (fl & m).sum().clamp_min(1)), 3),
                                  smallest_distance_mm=round(1000 * med(dist)), v_hold=med(s['v_at_hold'], m), turn_over_grasp_deg=med(s['turn_grasp'], m), base_slowest_in_window=med(lo), base_stops=round(float((stops & ok & m).sum() / g.sum().clamp_min(1)), 3), base_slowest_whole_motion=med(torch.where(live, v.abs(), 9.).amin(1)),
                                  jerk_int=round(med(s['jerk_int'], m), 1), jerk_yaw_int=round(med(s['jerk_yaw_int'], m), 1), time=round(med(s['time'], m), 2), depth_cm=round(100 * float(s['depth_max'][m].mean()), 1))
    json.dump(out, open(HERE / 'results/flowing.json', 'w'), indent=1)
    for key in out:
        print(key)
        for name, r in out[key].items():
            print(' ', name, {k: v for k, v in r.items()})


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'solve':
        solve([a for a in sys.argv[2:]] or list(NAMES))
    else:
        report()
