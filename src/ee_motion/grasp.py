"""Phase A: automatic closing and friction grasp in PhysX with a pitched gripper. Scripted straight passes at constant speed, no policy, no learning.

  python grasp.py run; python grasp.py more         -> cache/grasp.pt, cache/grasp_all.pt, results/grasp.json        python grasp.py report

Every lane: object upright on the table (sizes, masses, table heights as in the training), gripper passes it along its own heading at the speed v with the pitch th (and, in the second set, the pitch rate w at the moment of the pass), closes by
itself when the beam reacts, goes on at the same speed and rises by 10 cm. Lateral error: up to half of the free room beside the object. Height of the TCP: half the object, but at least 11 mm more than the lowest point of the gripper at this
pitch needs above the table (at 0 deg this is the rule used until now, 5.2 cm). Too high for the object: the beam passes above it: counted as failure, and as `too_high`.
Success: both fingers press the object, it moves with the gripper (sim5.held) 1.2 s after the pass and has left the table; table contact at most 2 N."""
import json
import math
import sys
import time

import torch

import pose as P
from pose import HERE

DEV, D = 'cuda:0', math.pi / 180
PITCH, SPEED = (-30, -20, -15, -10, -5, 0, 5, 10, 15, 20, 30), (.2, .35, .5, .75, 1.)
RATES = [(th, v, w) for th in (-10, 0, 10, 20) for v in (.35, .75) for w in (-90, -45, 45, 90)]
N, ROUNDS, AWAY, AFTER = 4096, 6, .30, 1.2
MORE = [(a, v, 0) for a in (0, 5, 10, 15) for v in (.5, .75)]             # second run: only near the limit


def lowest(X, th):
    """Lowest point of the open gripper below the TCP at the pitch th [n]."""
    import gripper as G
    p = torch.zeros(len(th), 5, device=DEV)
    p[:, 4] = th
    return -P.gripper_points(X, p, torch.full((len(th), 2), G.TRAVEL, device=DEV))[..., 2].amin(1)


def passes(back, cfg, th, v, w, gen):
    """th, w in rad (/s), v [N]. -> figures per lane."""
    import gripper as G
    n = len(th)
    u = lambda a, b, *s: a + (b - a) * torch.rand(n, *s, generator=gen, device=DEV)
    d = back.dims
    s = dict(d, top=u(*cfg.table_h), centre=u(-.2, .2, 2), tyaw=u(-math.pi, math.pi))
    s['obj'] = torch.cat((s['centre'] + u(-.1, .1, 2), (s['top'] + d['h'] / 2)[:, None]), 1)
    X, yaw = G.GripperPoints(DEV), u(-math.pi, math.pi)
    room = (G.opening(G.TRAVEL) / 2 - d['d'] / 2).clamp_min(0)
    side, need = .5 * room * u(-1, 1), lowest(X, th) + .011
    z0 = torch.maximum(d['h'] / 2, need)
    if bool((w != 0).any()):                                                # the pitch changes: room for the lowest point 0.4 s before and after
        z0 = torch.maximum(z0, torch.maximum(lowest(X, th + .3 * w), lowest(X, th - .3 * w)) + .011)
    beam = z0 - G.IR_X * torch.sin(th)
    f, l = torch.stack((torch.cos(yaw), torch.sin(yaw)), 1), torch.stack((-torch.sin(yaw), torch.cos(yaw)), 1)
    tp = AWAY / v                                                           # moment at which the TCP is at the axis of the object

    def ref(t):
        k = ((t - tp - .30) / .6).clamp(0, 1)                               # rising begins 0.3 s after the pass
        up, vu = .10 * (10 * k ** 3 - 15 * k ** 4 + 6 * k ** 5), .10 * (30 * k ** 2 - 60 * k ** 3 + 30 * k ** 4) / .6
        au = .10 * (60 * k - 180 * k ** 2 + 120 * k ** 3) / .36
        dt = (t - tp).clamp(-.3, .3)                                        # the pitch turns during 0.6 s
        turn = ((t - tp).abs() < .3).float()
        p = torch.cat((s['obj'][:, :2] + (v * (t - tp))[:, None] * f + side[:, None] * l, (s['top'] + z0 + up)[:, None], yaw[:, None], (th + w * dt)[:, None]), 1)
        o = torch.zeros(n, device=DEV)
        return p, torch.cat((v[:, None] * f, vu[:, None], o[:, None], (w * turn)[:, None]), 1), torch.stack((o, o, au, o, o), 1)
    zero = torch.zeros(n, device=DEV)
    p, vel, _ = ref(zero)
    grip = G.GripperControl(cfg, n, DEV)
    back.reset(torch.ones(n, dtype=torch.bool, device=DEV), p, vel, s)
    ir, t_ir, moved, base, contact, hold_t, prev = zero.bool(), zero - 1, zero, zero, zero, zero, (back.p.clone(), back.q.clone())
    first_hold, stop, out = zero - 1, zero.bool(), {}
    T = int(math.ceil((AWAY / min(SPEED) + AFTER) * 100)) + 1
    for k in range(1, T):
        t = torch.minimum(zero + .01 * k, tp + AFTER)
        run = .01 * k <= tp + AFTER + 1e-6
        p, vel, a = ref(t)
        vel, a = vel * run[:, None], a * run[:, None]
        back.advance(p, vel, a, grip.tick(ir, back.q.mean(-1)))
        ir = zero.bool()
        for pp, qq in ((back.p, back.q), ((back.p + prev[0]) / 2, (back.q + prev[1]) / 2)):
            e = P.ir_segment(pp, qq)
            ir = ir | G.segment_cylinder(*e, back.obj_p, back.obj_axis, d['d'] / 2, d['h'])
        prev = back.p.clone(), back.q.clone()
        t_ir = torch.where(ir & (t_ir < 0) & run, t, t_ir)
        m = (back.obj_p[:, :2] - s['obj'][:, :2]).norm(dim=-1)
        moved = torch.where(run & (t_ir < 0), torch.maximum(moved, m), moved)
        contact = torch.where(run, torch.maximum(contact, back.contact_max), contact)
        h = back.held()
        hold_t = torch.where(run, torch.where(h, hold_t + .01, 0.), hold_t)
        first_hold = torch.where((first_hold < 0) & (hold_t > .1), t, first_hold)
        end = run & (.01 * (k + 1) > tp + AFTER + 1e-6)
        if bool(end.any()):
            R = P.matrix(back.p[:, 3], back.p[:, 4])
            rel = (R.transpose(1, 2) @ (back.obj_p - back.p[:, :3])[..., None])[..., 0]
            up = back.obj_p[:, 2] - s['obj'][:, 2]
            new = dict(held=h & (hold_t > .1), lifted=up > .05, tilt=torch.rad2deg(torch.acos(back.obj_axis[:, 2].clamp(-1, 1))), tilt_in_gripper=torch.rad2deg(torch.acos((back.obj_axis * R[:, :, 2]).sum(-1).clamp(-1, 1))), forward=rel[:, 0], track=(back.p[:, :3] - p[:, :3]).norm(dim=-1), track_pitch=torch.rad2deg((back.p[:, 4] - p[:, 4]).abs()))
            for q, x in new.items():
                out[q] = torch.where(end, x.float(), out.get(q, zero))
    out.update(pitch=torch.round(th / D), speed=v, rate=torch.round(w / D), h=d['h'], d=d['d'], m=d['m'], too_high=(beam > d['h'] - .004).float(), t_ir=t_ir - tp, t_hold=first_hold - tp, beam=(t_ir >= 0).float(), pushed=(moved > .02).float(), table=(contact > 2.).float(), z0=z0)
    out['success'] = out['held'] * out['lifted'] * (1 - out['table'])
    return {q: x.cpu() for q, x in out.items()}


def run(more=False):
    sys.path.append(str(HERE.parent / 'ee_trajectory_far'))
    import os
    os.environ['EE_SIM_EVENTS'] = str(HERE / 'results/sim_events.jsonl')
    from far_config import LEVELS, make
    import sim5
    cfg = make(**{**LEVELS['L4'], 'num_envs': N, 'seed': 31})
    back = sim5.PhysicsBackend5(cfg, DEV)
    gen, out, t0 = torch.Generator(DEV).manual_seed(6 if more else 5), [], time.time()
    grid = [(a, v, 0) for a in PITCH for v in SPEED]
    steps = 0
    with torch.inference_mode():
        for r in range(2 if more else ROUNDS + 2):
            cells = torch.tensor(MORE if more else grid if r < ROUNDS else RATES, device=DEV, dtype=torch.float32)
            i = torch.randperm(N, generator=gen, device=DEV) % len(cells)
            out.append(passes(back, cfg, cells[i, 0] * D, cells[i, 1], cells[i, 2] * D, gen))
            steps += N * int((AWAY / min(SPEED) + AFTER) * 10)
            print('ROUND', r, 'success', round(float(out[-1]['success'].mean()), 3), round(time.time() - t0), 's', flush=True)
    X = {k: torch.cat([o[k] for o in out]) for k in out[0]}
    if more:
        old = torch.load(HERE / 'cache/grasp.pt', weights_only=False)
        X, steps, t0 = {k: torch.cat((old['X'][k], X[k])) for k in X}, steps + old['transitions'], t0 - old['seconds']
    torch.save(dict(X=X, transitions=steps, seconds=time.time() - t0), HERE / f'cache/grasp{"_all" if more else ""}.pt')
    report()
    sys.stdout.flush()
    os._exit(0)


def wilson(k, n, z=1.96):
    p, c = k / max(n, 1), 1 + z * z / max(n, 1)
    h = z * math.sqrt(p * (1 - p) / max(n, 1) + z * z / (4 * max(n, 1) ** 2)) / c
    m = (p + z * z / (2 * max(n, 1))) / c
    return [round(m - h, 3), round(m + h, 3)]


def report():
    f = HERE / 'cache/grasp_all.pt'
    S = torch.load(f if f.exists() else HERE / 'cache/grasp.pt', weights_only=False)
    X = S['X']
    out = dict(rule='knowledge/tasks/ee_motion_plan.md', transitions=S['transitions'], seconds=round(S['seconds']), constant={}, turning={})

    def cell(m):
        n, f = int(m.sum()), m & (X['too_high'] == 0)
        g = lambda k, w=m: round(float(X[k][w].mean()), 3) if int(w.sum()) else None
        ok = m & (X['success'] > 0)
        return dict(n=n, success=g('success'), interval=wilson(int(X['success'][m].sum()), n), success_where_the_beam_meets_the_object=g('success', f), beam_too_high=g('too_high'), beam=g('beam'), pushed_before_the_beam=g('pushed'), table_contact=g('table'), held_not_lifted=round(float(((X['held'] > 0) & (X['lifted'] == 0))[m].float().mean()), 3), tilt_of_the_object_deg=g('tilt', ok), tilt_in_the_gripper_deg=g('tilt_in_gripper', ok), hold_after_the_pass_s=g('t_hold', ok), track_mm=round(1000 * float(X['track'][m].mean()), 1), track_pitch_deg=g('track_pitch'))
    ref = {}
    for v in SPEED:
        for a in PITCH:
            m = (X['rate'] == 0) & (X['pitch'] == a) & ((X['speed'] - v).abs() < 1e-3)
            out['constant'][f'{a} deg, {v} m/s'] = cell(m)
    for a, v, w in RATES:
        m = (X['rate'] == w) & (X['pitch'] == a) & ((X['speed'] - v).abs() < 1e-3)
        out['turning'][f'{a} deg, {w} deg/s, {v} m/s'] = cell(m)
    good = []
    for a in PITCH:
        keep = True
        for v in SPEED[:4]:
            x, y = out['constant'][f'{a} deg, {v} m/s'], out['constant'][f'0 deg, {v} m/s']
            s = math.sqrt(x['success'] * (1 - x['success']) / x['n'] + y['success'] * (1 - y['success']) / y['n'])
            keep &= a == 0 or x['success'] - y['success'] - 1.96 * s >= -.05
        good.append(a) if keep else None
    out['allowed_at_the_grasp_deg'] = good
    json.dump(out, open(HERE / 'results/grasp.json', 'w'), indent=1)
    print('success [%], rows pitch, columns speed', SPEED)
    for a in PITCH:
        r = [out['constant'][f'{a} deg, {v} m/s'] for v in SPEED]
        print(f'{a:4d}', *[f"{100 * x['success']:5.1f}" for x in r], '| beam meets', *[f"{100 * (x['success_where_the_beam_meets_the_object'] or 0):5.1f}" for x in r], '| too high', r[0]['beam_too_high'], '| table', [x['table_contact'] for x in r], '| pushed', [x['pushed_before_the_beam'] for x in r], '| tilt', [x['tilt_of_the_object_deg'] for x in r], 'n', r[0]['n'])
    print('turning', {k: (v['success'], v['success_where_the_beam_meets_the_object'], v['beam_too_high']) for k, v in out['turning'].items()})
    print('ALLOWED', good, 'transitions', S['transitions'], round(S['seconds']), 's', flush=True)


if __name__ == '__main__':
    run(sys.argv[1] == 'more') if sys.argv[1] in ('run', 'more') else report()
