"""Automatic closing and friction grasp with pitch 0 .. 30 deg, 32 common situations for every pitch and speed (rules: knowledge/tasks/ee_forward.md, 1.2). Scripted straight passes of the gripper alone, no learning.

  python -m ee_whole_body.pitch_grasp run|report     -> cache/pitch_grasp.pt, results/pitch_grasp.json
Differs from ee_motion/grasp.py: the SAME 32 objects, tables, headings and sideways errors in all cells, 1 m/s up to 30 deg, and what happens after a hold. Height of the TCP as there: half the object, or as high as the lowest corner of the open gripper needs + 11 mm; recorded."""
import json
import math
import os
import sys

import torch

from . import HERE, OLD

DEV, D = 'cuda:0', math.pi / 180
PITCH, SPEED, SAME = (0, 5, 10, 15, 20, 25, 30), (.25, .5, .75, 1.), 32
AWAY, AFTER = .30, 1.2


def run():
    import gripper as G
    import pose as P
    os.environ['EE_SIM_EVENTS'] = str(HERE / 'cache/sim_events.jsonl')
    from far_config import LEVELS, make
    import sim5
    from grasp import lowest
    cells = [(a, v) for a in PITCH for v in SPEED]
    n, gen = len(cells) * SAME, torch.Generator().manual_seed(41)
    cfg = make(**{**LEVELS['L4'], 'num_envs': n, 'seed': 41})
    u = lambda r, *s: r[0] + (r[1] - r[0]) * torch.rand(SAME, *s, generator=gen)
    one = dict(half=torch.stack((u(cfg.table_w), u(cfg.table_d)), -1) / 2, thick=u(cfg.table_t), d=u(cfg.obj_d), h=u(cfg.obj_h), m=u(cfg.obj_m))
    more = dict(top=u(cfg.table_h), centre=u((-.2, .2), 2), tyaw=u((-math.pi, math.pi)), away=u((-.1, .1), 2), yaw=u((-math.pi, math.pi)), side=u((-1., 1.)))
    rep = lambda x: x.repeat(len(cells), *([1] * (x.dim() - 1))).to(DEV)
    back = sim5.PhysicsBackend5(cfg, DEV, given={k: rep(v) for k, v in one.items()})
    s, more = {k: rep(v) for k, v in one.items()}, {k: rep(v) for k, v in more.items()}
    s |= dict(top=more['top'], centre=more['centre'], tyaw=more['tyaw'])
    s['obj'] = torch.cat((s['centre'] + more['away'], (s['top'] + s['h'] / 2)[:, None]), 1)
    c = torch.tensor(cells, device=DEV).repeat_interleave(SAME, 0)
    th, v, yaw = c[:, 0] * D, c[:, 1], more['yaw']
    side = .5 * (G.opening(G.TRAVEL) / 2 - s['d'] / 2).clamp_min(0) * more['side']
    low = lowest(G.GripperPoints(DEV), th)
    z0 = torch.maximum(s['h'] / 2, low + .011)
    f, l = torch.stack((torch.cos(yaw), torch.sin(yaw)), 1), torch.stack((-torch.sin(yaw), torch.cos(yaw)), 1)
    tp, zero = AWAY / v, torch.zeros(n, device=DEV)

    def ref(t):
        k = ((t - tp - .30) / .6).clamp(0, 1)
        up, vu, au = .10 * (10 * k ** 3 - 15 * k ** 4 + 6 * k ** 5), .10 * (30 * k ** 2 - 60 * k ** 3 + 30 * k ** 4) / .6, .10 * (60 * k - 180 * k ** 2 + 120 * k ** 3) / .36
        p = torch.cat((s['obj'][:, :2] + (v * (t - tp))[:, None] * f + side[:, None] * l, (s['top'] + z0 + up)[:, None], yaw[:, None], th[:, None]), 1)
        return p, torch.cat((v[:, None] * f, vu[:, None], zero[:, None], zero[:, None]), 1), torch.stack((zero, zero, au, zero, zero), 1)
    with torch.inference_mode():
        p, w, _ = ref(zero)
        grip = G.GripperControl(cfg, n, DEV)
        back.reset(torch.ones(n, dtype=torch.bool, device=DEV), p, w, s)
        ir, o = zero.bool(), dict(t_ir=zero - 1, t_hold=zero - 1, contact=zero, run=zero, lost=zero, v_hold=zero - 1, held=zero, lifted=zero, pushed=zero, state=zero, contact_before=zero)
        prev = back.p.clone(), back.q.clone()
        for k in range(1, int(math.ceil((AWAY / min(SPEED) + AFTER) * 100)) + 1):
            t, on = torch.minimum(zero + .01 * k, tp + AFTER), .01 * k <= tp + AFTER + 1e-6
            p, w, a = ref(t)
            back.advance(p, w * on[:, None], a * on[:, None], grip.tick(ir, back.q.mean(-1)))
            ir = zero.bool()
            for pp, qq in ((back.p, back.q), ((back.p + prev[0]) / 2, (back.q + prev[1]) / 2)):
                e = P.ir_segment(pp, qq)
                ir = ir | G.segment_cylinder(*e, back.obj_p, back.obj_axis, s['d'] / 2, s['h'])
            prev = back.p.clone(), back.q.clone()
            h = back.held()
            o['pushed'] = torch.where(on & (o['t_ir'] < 0), torch.maximum(o['pushed'], (back.obj_p[:, :2] - s['obj'][:, :2]).norm(dim=-1)), o['pushed'])
            o['t_ir'] = torch.where(ir & (o['t_ir'] < 0) & on, t, o['t_ir'])
            o['contact'] = torch.where(on, torch.maximum(o['contact'], back.contact_max), o['contact'])
            o['contact_before'] = torch.where(on & (o['t_ir'] < 0), torch.maximum(o['contact_before'], back.contact_max), o['contact_before'])
            o['run'] = torch.where(on, torch.where(h, o['run'] + .01, 0.), o['run'])
            first = on & (o['t_hold'] < 0) & (o['run'] > .1)
            o['t_hold'], o['v_hold'] = torch.where(first, t, o['t_hold']), torch.where(first, back.v[:, :2].norm(dim=-1), o['v_hold'])
            o['held'], o['lifted'] = torch.where(on, (h & (o['run'] > .1)).float(), o['held']), torch.where(on, (back.obj_p[:, 2] - s['obj'][:, 2] > .05).float(), o['lifted'])
            o['state'] = torch.where(on, grip.state.float(), o['state'])
    o |= dict(pitch=c[:, 0], speed=v, same=torch.arange(n, device=DEV) % SAME, tp=tp, z0=z0, h=s['h'], d=s['d'], m=s['m'], top=s['top'], lowest=low)
    torch.save({k: x.cpu() for k, x in o.items()}, HERE / 'cache/pitch_grasp.pt')
    report()
    sys.stdout.flush()
    os._exit(0)


def report():
    X = torch.load(HERE / 'cache/pitch_grasp.pt', weights_only=False)
    ok = (X['held'] > 0) & (X['lifted'] > 0) & (X['contact'] <= 2.)
    base = (X['z0'].view(len(PITCH), len(SPEED), SAME) - X['z0'].view(len(PITCH), len(SPEED), SAME)[:1]).flatten()
    r = lambda z, m=None: round(float((z if m is None else z[m]).float().mean()), 3) if m is None or bool(m.any()) else None

    def cell(m):
        g = m & ok
        return dict(n=int(m.sum()), beam=r(X['t_ir'] >= 0, m), success=r(ok, m), success_n=int(ok[m].sum()), closed_on_nothing=r((X['t_hold'] < 0) & (X['t_ir'] >= 0), m), no_beam=r(X['t_ir'] < 0, m), table_contact=r(X['contact'] > 2., m), contact_before_the_beam=r(X['contact_before'] > 2., m), pushed_2cm_before_the_beam=r(X['pushed'] > .02, m),
                    lost_after_a_hold=r((X['held'] == 0)[m & (X['t_hold'] >= 0)]) if bool((m & (X['t_hold'] >= 0)).any()) else None, beam_to_hold_s=r(X['t_hold'] - X['t_ir'], g), speed_at_the_hold=r(X['v_hold'], g), higher_than_at_0_deg_mm=r(1000 * base, m))
    out = dict(note=__doc__, cells={f'{a} deg, {v} m/s': cell((X['pitch'] == a) & ((X['speed'] - v).abs() < 1e-3)) for a in PITCH for v in SPEED}, pitch={}, allowed=[])
    S = ok.view(len(PITCH), len(SPEED) * SAME).float()
    clusters = S.view(len(PITCH), len(SPEED), SAME).mean(1)                    # the 32 situations are the independent draws
    g = torch.Generator().manual_seed(0)
    b = torch.randint(SAME, (4000, SAME), generator=g)
    for i, a in enumerate(PITCH):
        d = (clusters[i] - clusters[0])[b].mean(1).quantile(torch.tensor([.025, .975]))
        out['pitch'][f'{a} deg'] = cell(X['pitch'] == a) | dict(minus_0_deg=round(float(clusters[i].mean() - clusters[0].mean()), 3), interval=[round(float(z), 3) for z in d])
        if float(d[0]) >= -.10 or a == 0:
            out['allowed'].append(a)
    json.dump(out, open(HERE / 'results/pitch_grasp.json', 'w'), indent=1)
    for k, v in (*out['pitch'].items(), *out['cells'].items()):
        print(k, json.dumps(v))
    print('ALLOWED', out['allowed'])


if __name__ == '__main__':
    globals()[sys.argv[1]]()
