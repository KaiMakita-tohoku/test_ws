"""Diagnosis before the second training of D2-A. Nothing here is used by the policy.

  python far_diag.py reward            # order of reference motions near the object, near_form ball / mouth (torch only)
  python far_diag.py push              # proxy failure 'pushed' against the simulator
  python far_diag.py action            # how fast D2-A actions can brake and turn (torch only)
  python far_diag.py passing           # grasp in motion: speed x yaw error, lateral offset, on or back afterwards
"""
import json
import math
import sys

import torch

import far_eval as FE
import gripper as G
from far_base import Script
from far_config import HERE, LEVELS, make, run_info
from far_env import REASONS, FarEnv, decode_d2a
from trajectory import OPEN, Planner, poly, quintic, rot2, wrap

DEV, OUT = 'cuda:0', HERE / 'results/stage2'


def save(name, x):
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(dict(run=run_info(), **x), open(OUT / f'{name}.json', 'w'), indent=1)
    print('->', OUT / f'{name}.json', flush=True)


# ------------------------------------------------------------------ 2 reward
class Reach:
    """One smooth motion to a pose given in the frame (direction to the object, its left, up), then nothing more, or closing and leaving."""

    def __init__(self, e, off=(0, 0, 0), dyaw=0., T=1.2, v=0., leave=True, stay=False):
        self.off, self.dyaw, self.T, self.v, self.leave, self.stay, self.b0 = off, dyaw * math.pi / 180, T, v, leave, stay, Script(e, 'B0')

    def __call__(self, e):
        z = torch.zeros(e.N, device=e.device)
        if bool((~e.hist_ok).any()):
            d = e.grasp_p[:, :2] - e.ref[0][:, :2]
            self.a, self.gone = torch.atan2(d[:, 1], d[:, 0]), z.bool()
            self.eta = z + self.T
        p = e.ref[0]
        yaw = p[:, 3] + wrap(self.a + self.dyaw - p[:, 3])
        goal = e.grasp_p + rot2(self.a, torch.tensor([self.off], device=e.device, dtype=torch.float32).expand(e.N, 3))
        v = torch.stack((self.v * torch.cos(self.a), self.v * torch.sin(self.a), z, z), -1)
        end = self.eta <= 1e-3
        out = goal + torch.cat((self.v * .25 * torch.stack((torch.cos(self.a), torch.sin(self.a)), -1), z[:, None]), -1)
        pl = e.plan(dict(single=end, Tm=self.eta.clamp_min(.05), pm=torch.cat((goal, yaw[:, None]), -1), vm=v, Te=z + .5, pe=torch.cat((out if self.v else goal, yaw[:, None]), -1)))
        self.eta = torch.where(end, 0., pl['T1'] - e.cfg.dt)
        if self.leave:
            q = self.b0(e)
            hold = e.grip.state == 2
            pl = {k: torch.where(hold.view(-1, *([1] * (x.dim() - 1))), q[k], x) for k, x in pl.items()}
        return pl


def reward(n=1024):
    M = {'front, brakes, grasps, leaves': {}, 'front, passes at 0.4 m/s, leaves': dict(v=.4, T=.9), 'front, grasps, stays': dict(leave=False), 'front, stops 6 cm before': dict(off=(-.10, 0, 0)), 'front, fast (0.9 m/s), 3 cm beside: knocks': dict(off=(0, .03, 0), v=.9, T=.6),
         'front, slow, 3 cm beside: knocks': dict(off=(0, .045, 0)), 'height 4 cm too high': dict(off=(0, 0, .06)), 'side: yaw 90 deg off': dict(dyaw=90), 'back: yaw 180 deg off': dict(dyaw=180, T=2.), 'side: stops 7 cm beside': dict(off=(0, .07, 0)), 'still': None}
    out = {}
    for l in ('L-2', 'L-1'):
        for form in ('ball', 'mouth'):
            e = FarEnv(make(**{**LEVELS[l], 'mode': 'geometric', 'num_envs': n, 'seed': 11, 'near_form': form}), DEV, record=True)
            for m, kw in M.items():
                e.gen.manual_seed(11)
                with torch.inference_mode():
                    k = FE.rollout(e, (lambda e_: e_.make_plan(torch.zeros(n, 9, device=DEV))) if kw is None else Reach(e, **kw))
                r = dict(discounted=float(k['discounted'].mean()), returned=float(k['return'].mean()), grasp=float((k['true_grasp'] > 0).float().mean()), success=float((k['true_success'] > 0).float().mean()), reasons={q: int((k['reason'] == i).sum()) for i, q in enumerate(REASONS) if i and (k['reason'] == i).any()},
                         parts={q[2:]: round(float(x.mean()), 3) for q, x in k.items() if q.startswith('r_')})
                out.setdefault(l, {}).setdefault(m, {})[form] = r
    for l, R in out.items():
        print(l)
        for m, r in R.items():
            print(f"  {m:46s}", ' | '.join(f"{f}: disc {x['discounted']:6.2f} approach {x['parts']['progress']:5.2f} grasp {x['grasp']:.2f} succ {x['success']:.2f}" for f, x in r.items()), r['mouth']['reasons'])
    # the near term alone on a grid of object positions in the gripper frame
    e = FarEnv(make(**{**LEVELS['L-2'], 'mode': 'geometric', 'num_envs': 8, 'seed': 1, 'obj_d': (.04, .04)}), DEV)
    print('way left [cm] with the object at (forward, left) in the gripper frame, d 4 cm')
    grid = {}
    for name, x, y in (('between the fingers', .012, 0), ('8 cm in front', .08, 0), ('beside a finger', .012, .06), ('beside, at the tips', .05, .06), ('8 cm in front, 6 cm left', .08, .06), ('8 cm behind', -.08, 0), ('2 cm off axis, 8 cm in front', .08, .02)):
        l = torch.tensor([[x, y, 0.]], device=DEV).expand(8, 3)
        grid[name] = dict(mouth=float(e.capture(l)[0]), ball=float((l * torch.tensor([1., 2., 2.], device=DEV)).norm(dim=-1)[0]))
        print(f'  {name:30s}', {q: round(100 * v, 1) for q, v in grid[name].items()})
    save('reward_near', dict(levels=out, way_left=grid))


# ------------------------------------------------------------------ 3.1 push
def push(n=1024):
    """The flag 'pushed' without ending the episode, against contact, displacement and the later outcome."""
    from far_eval import method
    c0 = make(**{**LEVELS['L0'], 'num_envs': n, 'seed': FE.SEED, 'push_end': False})
    back, out = FE.backend(c0), {}
    d2 = str(HERE / 'results/D2A_L0c/model.pt')
    for l, name, mk in (('L0', 'D2-A of stage 1', lambda e: method(e, 'D2A', d2)), ('L-1', 'D2-A of stage 1', lambda e: method(e, 'D2A', d2)), ('L-1', 'front, 1.5 cm beside', lambda e: Reach(e, off=(0, .015, 0))), ('L-1', 'front, 3 cm beside', lambda e: Reach(e, off=(0, .03, 0))),
                        ('L-1', 'yaw 30 deg off', lambda e: Reach(e, dyaw=30)), ('L-1', 'passes at 0.7 m/s', lambda e: Reach(e, v=.7, T=.8)), ('L2', 'B3', lambda e: Script(e, 'B3')), ('L-2', 'random actions, std 0.5', lambda e: (lambda e_: e_.make_plan(.5 * torch.randn(n, 9, device=DEV))))):
        torch.manual_seed(0)
        e = FarEnv(make(**{**LEVELS[l], 'num_envs': n, 'seed': FE.SEED, 'push_end': False, **({'t_pred': (.5, 2.)} if 'stage 1' in name else {})}), DEV, back, record=True)
        e.gen.manual_seed(FE.SEED)
        with torch.inference_mode():
            k = FE.rollout(e, mk(e))
        f = k['push_t'] > 0
        touched = (k['t_touch'] > 0) & (k['t_touch'] <= k['push_t'] + .101)
        moved, grasp = k['moved_before_ir'] > .005, k['true_grasp'] > 0
        q = lambda m: float(m.float().mean()) if len(m) else None
        r = dict(n=n, flagged=int(f.sum()), touched_by_then=q(touched[f]), moved_5mm_before_ir=q(moved[f]), moved_2cm_open=q((k['moved_open'] > .02)[f]), ir_later=q((k['t_ir'] > 0)[f]), true_grasp_anyway=q(grasp[f]), true_success_anyway=q((k['true_success'] > 0)[f]),
                 missed_moved_2cm_before_ir=int((~f & (k['moved_before_ir'] > .02)).sum()), true_grasp_unflagged=q(grasp[~f]), speed_at_touch=float(k['v_touch'][f & (k['t_touch'] > 0)].mean()) if (f & (k['t_touch'] > 0)).any() else None)
        out[f'{l} {name}'] = r
        print('RES', f'{l} {name:28s}', {q_: round(v, 3) if isinstance(v, float) else v for q_, v in r.items()}, flush=True)
    save('push', out)
    FE.leave()


# ------------------------------------------------------------------ 3.2 action
def action(**over):
    """Reference motion only (the drive follows within 0.3 mm). The same action is repeated at 10 Hz; best over the listed durations."""
    c = make(**{**LEVELS['L3'], 'mode': 'geometric', 'num_envs': 1, 'seed': 1, 'v_max': (3., 3.), **over})
    e, out = FarEnv(c, DEV), {}

    def run(v0, a, steps=40, w=False):
        e.reset(torch.ones(1, dtype=torch.bool, device=DEV))
        e.scene['v_max'][:] = 1.
        e.planner.L[:, 0, 0] = 1.
        z = torch.zeros(1, 4, device=DEV)
        e.ref, e.hist_ok[:], e.last_plan = [z.clone(), torch.tensor([[v0, 0., 0., 0.]], device=DEV), z.clone()], False, None
        x, v, yaw, st, fb = [0.], [v0], [0.], 0, 0
        for _ in range(steps):
            pl = e._fallback(e.make_plan(torch.tensor([a], device=DEV)))
            st, fb = st + int(pl['corrected']), fb + int((e.kept | e.braked | e.unsafe))
            s = Planner.sample(pl, torch.tensor([[.1]], device=DEV))
            e.ref, e.last_plan, e.hist_ok[:] = [y[:, 0] for y in s[:3]], pl, True
            x.append(float(e.ref[0][0, 0])); v.append(float(e.ref[1][0, 0])); yaw.append(float(e.ref[0][0, 3]))
        return x, v, yaw, st / steps, fb / steps
    for v0 in (.2, .5, .9):
        r = out[f'{v0} m/s'] = {}
        # shortest stop allowed by the limits: jerk-limited profile, and the best quartic of the planner
        A, J = c.a_lim[0], c.j_lim[0]
        pk = min(A, math.sqrt(v0 * J))
        T = v0 / pk + pk / J
        r['limit'] = dict(distance=v0 * T / 2, time=T)
        for at, name in ((-1., 'T 0.5 s'), (0., 'T 1 s'), (1., 'T 2 s')):
            for ap in (0., -1.):
                a = [ap, 0, 0, 0, -1., 0, 0, 0, at]
                x, v, _, st, fb = run(v0, a)
                i = next((k for k, y in enumerate(v) if y <= .02), None)
                r[f'{name}, position {ap:g}'] = dict(dv_first=v[1] - v[0], dv_three=v[3] - v[0], distance=x[i] if i else None, time=.1 * i if i else None, stretched=st, fallback=fb)
        best = min((q for q in r.values() if q.get('distance')), key=lambda q: q['distance'] if q is not r['limit'] else 9)
        r['best_over_limit'] = best['distance'] / r['limit']['distance']
        # yaw that can be turned within the time the distance takes
        r['yaw_deg'] = {}
        for at, name in ((-1., 'T 0.5 s'), (0., 'T 1 s'), (1., 'T 2 s')):
            _, _, yaw, _, _ = run(v0, [0, 0, 0, 1., 0, 0, 0, 1., at])
            r['yaw_deg'][name] = {f'{d} m': yaw[min(int(d / v0 / .1), 40)] * 180 / math.pi for d in (.1, .3, .5, 1.)}
        print(v0, 'm/s'); [print('   ', q, {a_: round(b, 3) if isinstance(b, float) else b for a_, b in y.items()} if isinstance(y, dict) else round(y, 2)) for q, y in r.items()]
    return out


# ------------------------------------------------------------------ 6 grasp in motion
def passing(n=2048):
    """Constant speed towards the object along the edge normal; from the beam reading on either on (keeps the speed, lifts) or back. Reference
    motions for the diagnosis of the gripper only."""
    from env import GeometricBackend  # noqa: F401
    c = make(**{**LEVELS['L0'], 'num_envs': n, 'seed': 21})
    e = FarEnv(c, DEV, FE.backend(c), record=True)
    b, ar, out = e.back, torch.arange(n, device=DEV), {}
    V, Y, L = (.1, .25, .5, .75, 1., 1.25, 1.5), (0, 5, 10, 20, 30), (0, 5, 10, 15)
    yv = [(v, y, 0) for v in V for y in Y]
    lt = [(v, 0, l) for v in V for l in L]
    dt = c.tick

    def run(cond, mode, seed):
        e.gen.manual_seed(seed)
        e.reset(torch.ones(n, dtype=torch.bool, device=DEV))
        t = torch.tensor(cond, device=DEV, dtype=torch.float32)[ar % len(cond)]
        v0, s, o = t[:, 0], e.scene, e.grasp_p
        sg = torch.where(torch.rand(n, device=DEV, generator=e.gen) < .5, -1., 1.)
        a = torch.atan2(-s['edge_n'][:, 1], -s['edge_n'][:, 0])                # direction of motion: into the table, normal to the edge
        yaw = a + sg * t[:, 1] * math.pi / 180
        d = torch.stack((torch.cos(a), torch.sin(a), 0 * a), -1)
        side = torch.stack((-torch.sin(a), torch.cos(a), 0 * a), -1) * (sg * t[:, 2] / 1000)[:, None]
        run_up = .20 + 0 * a
        p0 = torch.cat((o + side - run_up[:, None] * d, yaw[:, None]), -1)
        vel = torch.cat((v0[:, None] * d, 0 * a[:, None]), -1)
        z = torch.zeros(n, device=DEV)
        b.reset(torch.ones(n, dtype=torch.bool, device=DEV), p0, vel, s)
        e.grip.reset(torch.ones(n, dtype=torch.bool, device=DEV))
        ir, pp, tir, ttouch, thold, coef = z.bool(), p0, z - 1, z - 1, z - 1, torch.zeros(n, 4, 6, device=DEV)
        vt, vi, vh, xi, xh, held, had, drop, push_, vrel = z.clone(), z.clone(), z.clone(), p0.clone(), p0.clone(), z.clone(), z.bool(), z.bool(), z.bool(), z.clone()
        # after the beam: on = 0.8 m further and 0.12 m up at about the same mean speed; back = 0.4 m back and 0.12 m up
        Tq = (torch.where(z < 1, .8 / v0.clamp_min(.3), z) if mode == 'on' else (.9 + .9 * v0)).clamp_min(.9)
        ve = vel * (1. if mode == 'on' else -.3 / v0[:, None].clamp_min(.1))
        for k in range(1, int((.3 / .1 + 4.) / dt)):
            t_ = k * dt
            fwd = p0 + vel * t_
            r = (t_ - tir).clamp_min(0)
            q = poly(coef, torch.minimum(r, Tq)[:, None])
            w = tir >= 0
            rest = (r > Tq)[:, None]
            p = torch.where(w[:, None], q[0][:, 0] + ve * (r - Tq).clamp(0, .3)[:, None], fwd)
            v = torch.where(w[:, None], torch.where(rest, ve * ((r - Tq) < .3)[:, None], q[1][:, 0]), vel)
            acc = torch.where(w[:, None] & ~rest, q[2][:, 0], 0. * vel)
            far = ((p - p0)[:, :3] * d).sum(-1) > run_up + .15
            stop = ~w & far                                                  # passed without a reading
            p, v = torch.where(stop[:, None], p0 + torch.cat((d * (run_up + .15)[:, None], 0 * a[:, None]), -1), p), torch.where(stop[:, None], 0., v)
            b.advance(p, v, acc, e.grip.tick(ir, b.q.mean(-1)))
            f = lambda y: G.segment_cylinder(*G.ir_segment(y, b.q), b.obj_p, b.obj_axis, s['d'] / 2, s['h'])
            ir = f(b.p) | f((b.p + pp) / 2)
            pp, sp = b.p, b.v[:, :2].norm(dim=-1)
            first = ir & (tir < 0)
            if bool(first.any()):
                end = torch.cat((b.p[:, :3] + d * (.8 if mode == 'on' else -.4) + torch.tensor([0., 0., .12], device=DEV), b.p[:, 3:]), -1)
                cq = quintic(p, v, 0 * p, end, ve, 0 * p, Tq)
                coef = torch.where(first[:, None, None], cq, coef)
                tir, vi, xi = torch.where(first, t_, tir), torch.where(first, sp, vi), torch.where(first[:, None], b.p, xi)
            ft = (b.touch > .05) & (ttouch < 0)
            ttouch, vt = torch.where(ft, t_, ttouch), torch.where(ft, sp, vt)
            fh = (e.grip.state == 2) & (thold < 0)
            thold, vh, xh = torch.where(fh, t_, thold), torch.where(fh, sp, vh), torch.where(fh[:, None], b.p, xh)
            h = b.held()
            held = torch.where(h, held + dt, 0.)
            had |= held > .1
            push_ |= ((b.obj_p - s['obj'])[:, :2].norm(dim=-1) > .02) & (tir < 0)
        ok = (held > .5) & (b.obj_p[:, 2] - s['obj'][:, 2] > .08)
        R = []
        for i, q in enumerate(cond):
            m = ar % len(cond) == i
            g = lambda x, y=None: float(x[m & y].float().mean()) if (m & y).any() else None
            on = tir >= 0
            R.append(dict(speed=q[0], yaw=q[1], side_mm=q[2], n=int(m.sum()), carried=g(ok, m), grasped=g(had, m), lost=g(had & ~ok, m), pushed=g(push_, m), ir=g(on, m), v_touch=g(vt, ttouch >= 0), v_ir=g(vi, on), v_closed=g(vh, thold >= 0), close_time=g(thold - tir, (thold >= 0) & on), close_move_cm=g(100 * (xh - xi)[:, :2].norm(dim=-1), (thold >= 0) & on),
                          by_diameter={f'{lo}-{lo + 10} mm': g(ok, (s['d'] * 1000 >= lo) & (s['d'] * 1000 < lo + 10)) for lo in (30, 40)}))
        return R
    for mode in ('on', 'back'):
        for name, cond in (('yaw', yv), ('side', lt)):
            Rs = [run(cond, mode, 21 + i) for i in range(3)]
            R = []
            for rows in zip(*Rs):                                           # 3 x about 60 lanes
                w = lambda k: [r[k] for r in rows if r[k] is not None]
                R.append({**{k: rows[0][k] for k in ('speed', 'yaw', 'side_mm')}, 'n': sum(r['n'] for r in rows), **{k: sum(w(k)) / len(w(k)) if w(k) else None for k in ('carried', 'grasped', 'lost', 'pushed', 'ir', 'v_touch', 'v_ir', 'v_closed', 'close_time', 'close_move_cm')},
                          'by_diameter': {q: (lambda y: sum(y) / len(y) if y else None)([r['by_diameter'][q] for r in rows if r['by_diameter'][q] is not None]) for q in rows[0]['by_diameter']}})
            out[f'{mode}_{name}'] = R
            key = 'yaw' if name == 'yaw' else 'side_mm'
            print('RES', mode, 'carried [%], columns', key, sorted({r[key] for r in R}))
            for v in V:
                print('RES   ', v, 'm/s', *(f"{100 * r['carried']:4.0f}" for r in R if r['speed'] == v), '| pushed', *(f"{100 * r['pushed']:3.0f}" for r in R if r['speed'] == v), '| lost', *(f"{100 * r['lost']:3.0f}" for r in R if r['speed'] == v), '| at 0:', {k: round(x, 2) for k, x in next(r for r in R if r['speed'] == v).items() if k in ('v_touch', 'v_ir', 'v_closed', 'close_move_cm', 'close_time') and x is not None}, flush=True)
    save('passing', out)
    FE.leave()


if __name__ == '__main__':
    w = sys.argv[1]
    if w == 'action':
        with torch.inference_mode():
            r = action()
        save('action', dict(settings='act_share %.2f, t_pred %s' % (make().act_share, make().t_pred), **r))
    else:
        with torch.inference_mode():
            {'reward': reward, 'push': push, 'passing': passing}[w]()
