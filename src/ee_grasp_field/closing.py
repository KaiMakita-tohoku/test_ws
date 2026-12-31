"""How fast does the gripper close and hold? Gripper at rest, object between the fingers (rules: knowledge/tasks/ee_grasp_field.md, 3).

  python -m ee_grasp_field.closing bench GRIP    -> cache/closing_<GRIP>.pt      no object and 30, 40, 50 mm; centred and 8 mm beside the middle
  python -m ee_grasp_field.closing pick GRIP     -> cache/pick_<GRIP>.pt         level straight passes, 0.5 / 0.75 / 1.0 m/s, 128 common situations
  python -m ee_grasp_field.closing report        -> results/closing.json, figures/closing.png"""
import json
import math
import sys

import torch

from . import HERE, crank as C
from . import sim as S
import gripper as G

DEV, D = S.DEV, math.pi / 180
CASES = [(d, off) for d in (0., .030, .040, .050) for off in (0., .008)]


def bench(grip):
    N = len(CASES)
    d, off = (torch.tensor([c[k] for c in CASES], device=DEV) for k in (0, 1))
    no = d == 0
    cfg = S.config(grip, N)
    dims = dict(half=torch.full((N, 2), .4), thick=torch.full((N,), .03), d=torch.where(no, .03, d).cpu(), h=torch.full((N,), .08), m=torch.full((N,), .12))
    b = S.backend(grip, cfg, dims, mu=torch.full((N,), .8))
    s = {k: v.to(DEV) for k, v in dims.items()} | dict(top=torch.full((N,), .8, device=DEV), centre=torch.zeros(N, 2, device=DEV), tyaw=torch.zeros(N, device=DEV))
    s['obj'] = torch.stack((torch.where(no, .3, 0.), off, s['top'] + .04), 1)
    p = torch.zeros(N, 5, device=DEV)
    p[:, 2] = s['top'] + .055
    with torch.inference_mode():
        b.reset(torch.ones(N, dtype=torch.bool, device=DEV), p, 0 * p, s)
        grip_, seen, L = G.GripperControl(cfg, N, DEV), torch.zeros(N, dtype=torch.bool, device=DEV), []
        b.trace = []
        for k in range(130):                                                 # beam from the first tick on; 0.8 s at rest, then up by 6 cm within 0.4 s
            t = max(0., k * .01 - .8)
            u = min(t / .4, 1.)
            up, vu = .06 * (3 * u * u - 2 * u ** 3), .06 * (6 * u - 6 * u * u) / .4
            q, v = p.clone(), 0 * p
            q[:, 2] += up
            v[:, 2] = vu
            b.advance(q, v, 0 * p, grip_.tick(seen, b.q.mean(-1)))
            seen[:] = True
            L.append(torch.stack((grip_.state.float(), b.held().float(), b.obj_p[:, 0] - s['obj'][:, 0], b.obj_p[:, 1] - s['obj'][:, 1], b.obj_p[:, 2] - s['obj'][:, 2]), 1).clone())
    torch.save(dict(trace=torch.stack(b.trace, 1).cpu(), ticks=torch.stack(L, 1).cpu(), dt=b.dt, cases=CASES, delay=cfg.ir_delay_ticks), HERE / f'cache/closing_{grip}.pt')
    S.leave()


def pick(grip, delay=1):
    cells, n = [(v,) for v in (.5, .75, 1.)], 128
    cfg = S.config(grip, len(cells) * n, delay=int(delay))
    s, m = S.situations(n, cfg, seed=61)
    rep = lambda x: x.repeat(len(cells), *([1] * (x.dim() - 1)))
    b = S.backend(grip, cfg, {k: rep(s[k]) for k in ('half', 'thick', 'd', 'h', 'm')}, mu=rep(m['mu']))
    s, m = {k: rep(v).to(DEV) for k, v in s.items()}, {k: rep(v).to(DEV) for k, v in m.items()}
    v = torch.tensor(cells, device=DEV)[:, 0].repeat_interleave(n)
    c = dict(v=v, th=0 * v, al=0 * v, yaw=m['yaw'], up=m['up'], side=.5 * (G.opening(G.TRAVEL) / 2 - s['d'] / 2).clamp_min(0) * m['side_'])
    with torch.inference_mode():
        o, tr = S.passes(b, cfg, s, c, series=len(v))
    torch.save(dict(o, v=v.cpu(), d=s['d'].cpu(), mu=m['mu'].cpu(), series=tr[::16]), HERE / f'cache/pick_{grip}{"" if int(delay) == 1 else "_delay" + str(delay)}.pt')
    print('PICK', grip, delay, {float(a[0]): round(float(o['success'][i * n:(i + 1) * n].mean()), 3) for i, a in enumerate(cells)}, flush=True)
    S.leave()


def figures(grip):
    """Times of one setting from the traces."""
    z = torch.load(HERE / f'cache/closing_{grip}.pt', weights_only=False)
    T, L, dt = z['trace'], z['ticks'], z['dt']
    out, t = {}, (torch.arange(T.shape[1]) + 1) * dt
    ms = lambda m, x=None: round(1000 * float((t if x is None else x)[m.float().argmax()]), 1) if bool(m.any()) else None
    tick = (torch.arange(L.shape[1]) + 1) * .01
    for i, (d, off) in enumerate(z['cases']):
        q, dq, F1, F2 = T[i, :, :2].mean(1), T[i, :, 2:4].mean(1), T[i, :, 5], T[i, :, 6]
        start, both = L[i, :, 0] > 0, (F1 > .05) & (F2 > .05)
        go = float(tick[start.float().argmax()]) - .01                       # the command is given at the beginning of this tick
        hold = L[i, :, 1] > 0
        run = torch.tensor([bool(hold[a:a + 10].all()) and a + 10 <= len(hold) for a in range(len(hold))])
        rest = slice(int(.6 / dt), int(.8 / dt))
        o = dict(beam_to_command_ms=round(1000 * go, 1), largest_finger_speed_m_s=round(float(-dq.min()), 2))
        if d == 0:
            o |= dict(command_to_closed_ms=round(ms(q < 5e-4) - 1000 * go, 1) if bool((q < 5e-4).any()) else None)
        else:
            o |= dict(command_to_first_finger_ms=round(ms((F1 > .05) | (F2 > .05)) - 1000 * go, 1), beam_to_both_fingers_ms=ms(both), beam_to_stable_hold_ms=ms(run, tick), beam_to_fingers_still_ms=ms(L[i, :, 0] == 2, tick), force_at_rest_N=round(float(((F1 + F2) / 2)[rest].mean()), 1), largest_force_N=round(float(torch.maximum(F1, F2).max()), 1), object_moved_mm=[round(1000 * float(v), 1) for v in L[i, 79, 2:4]], held_after_the_lift=bool(L[i, -10:, 1].all() and L[i, -1, 4] > .04))
        out[f'{round(1000 * d)} mm, {round(1000 * off)} mm beside' if d else f'nothing{"" if not off else " (again)"}'] = o
    return out


def report():
    have = [g for g in S.GRIPS if (HERE / f'cache/closing_{g}.pt').exists()]
    out = dict(note=__doc__, source='simulation and theory; nothing was measured on the real gripper', theory_without_an_object_ms={}, bench={g: figures(g) for g in have}, passes={})
    for n, k in dict(v010=dict(v_ask=.1), v020=dict(v_ask=.2), v040=dict(v_ask=.4), v060=dict(v_ask=.6), rated=dict(w_ask=C.W_RATED), peak=dict(w_ask=C.W_RATED, limit=C.PEAK)).items():
        t, v, _ = C.closing(**k)
        out['theory_without_an_object_ms'][n] = dict(closed=round(1000 * t, 1), largest_finger_speed=round(v, 2), to_40_mm=round(1000 * C.closing(stop=.020 - G.PAD_Y0, **k)[0], 1), crank_speed_asked=round(max((k.get('v_ask') or 0) / .0191, k.get('w_ask', 0)), 1))
    for f in sorted((HERE / 'cache').glob('pick_*.pt')):
        o = torch.load(f, weights_only=False)
        q3 = lambda x: [round(float(v), 3) for v in x[torch.isfinite(x)].quantile(torch.tensor([.1, .5, .9]))] if bool(torch.isfinite(x).any()) else None
        r = out['passes'][f.stem[5:]] = {}
        for v in (.5, .75, 1.):
            m = o['v'] == v
            g = m & (o['success'] > 0)
            r[f'{v} m/s'] = dict(success=round(float(o['success'][m].mean()), 3), n=int(m.sum()), why={S.WHY[k]: int((o['why'][m] == k).sum()) for k in range(1, 7) if int((o['why'][m] == k).sum())}, beam_to_both_fingers_s=q3((o['t_both'] - o['t_ir'])[g]), beam_to_hold_s=q3((o['t_hold'] - o['t_ir'])[g]), beam_to_state_holding_s=q3((o['t_still'] - o['t_ir'])[g]), object_before_the_tcp_at_the_end_mm=q3(1000 * o['forward'][g]))
        r['mean'] = round(sum(r[f'{v} m/s']['success'] for v in (.5, .75, 1.)) / 3, 4)
    p = {g: out['passes'][g]['mean'] for g in ('v010', 'v020', 'v040', 'v060', 'rated') if g in out['passes']}
    if len(p) == 5:
        best = max(p.values())
        out['chosen'] = next(g for g in ('v010', 'v020', 'v040', 'v060', 'rated') if p[g] >= best - .03)
    json.dump(out, open(HERE / 'results/closing.json', 'w'), indent=1)
    for g, o in out['bench'].items():
        print(g)
        [print('   ', k, v) for k, v in o.items() if 'again' not in k]
    print(json.dumps(out['theory_without_an_object_ms']))
    for g, o in out['passes'].items():
        print(g, o['mean'], {k: (v['success'], v['why'], v['beam_to_both_fingers_s'], v['beam_to_hold_s'], v['object_before_the_tcp_at_the_end_mm']) for k, v in o.items() if k != 'mean'})
    print('CHOSEN', out.get('chosen'))
    figure(have)


def figure(have):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    use = [g for g in ('old', 'v020', 'v040', 'rated') if g in have]
    col, name = dict(zip(use, ('#6b7280', '#1baf7a', '#eb6834', '#2a78d6'))), dict(old='old model (0.10 m/s, 15 N)', v020='crank, 0.20 m/s asked', v040='crank, 0.40 m/s asked', rated='crank, rated motor speed')
    fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.4))
    for g in use:
        z = torch.load(HERE / f'cache/closing_{g}.pt', weights_only=False)
        T, i, t = z['trace'], CASES.index((.040, 0.)), (torch.arange(z['trace'].shape[1]) + 1) * z['dt'] * 1000
        m = t < 400
        ax[0].plot(t[m], 1000 * T[i, m, :2].mean(1), color=col[g], lw=2, label=name[g])
        ax[1].plot(t[m], -T[i, m, 2:4].mean(1), color=col[g], lw=2)
        ax[2].plot(t[m], T[i, m, 5:7].mean(1), color=col[g], lw=1.6)
    for z, h in zip(ax, ('Travel of a finger [mm] (34.4 open)', 'Closing speed of a finger [m/s]', 'Force of a finger on the object [N]')):
        z.set_title(h), z.set_xlabel('time from the beam [ms]'), z.spines[['top', 'right']].set_visible(False), z.grid(alpha=.25)
    ax[2].set_ylim(0, 80), ax[0].legend(frameon=False)
    fig.suptitle('Object of 40 mm, gripper at rest (simulation)', y=.99)
    fig.tight_layout(), fig.savefig(HERE / 'results/figures/closing.png', dpi=120)


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
