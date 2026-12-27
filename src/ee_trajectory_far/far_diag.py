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


# ------------------------------------------------------------------ stage 3: input normalisation
def norm(n=2048, steps=150):
    """Every observation against the running mean and std of a checkpoint: constants of the training, and inputs far outside of it in other levels."""
    from far_train import load_policy
    path = HERE / 'results/stage2/D2A_vfix/model.pt'
    A = torch.load(HERE / 'results/stage2/D2A_near/model.pt', map_location=DEV, weights_only=False)['alg']
    net = {w: (A[f'{w}_state_dict']['obs_normalizer._mean'][0], A[f'{w}_state_dict']['obs_normalizer._std'][0]) for w in ('actor', 'critic')}
    out, mean, std = {}, *net['actor']
    for l in ('L2', 'L3', 'L4', 'L5'):
        e = FarEnv(make(**{**json.load(open(path.parent / 'config.json')), **LEVELS[l], 'mode': 'geometric', 'num_envs': n, 'seed': 5}), DEV)
        act, zs = load_policy(path, e, e.cfg), []
        with torch.inference_mode():
            for k in range(steps):
                o = e.observe()
                lo, hi = (o.amin(0), o.amax(0)) if k == 0 else (torch.minimum(lo, o.amin(0)), torch.maximum(hi, o.amax(0)))
                zs.append(((o - mean) / (std + .01)).abs()[::8])
                e.step(act(e))
        z, i = torch.cat(zs), 0
        for name, w in e.layout:
            s = slice(i, i + w)
            out.setdefault(name, dict(dims=w, train_std_min=float(std[s].min()), train_std_max=float(std[s].max()), constant=int((std[s] < 1e-3).sum())))[l] = dict(z99=float(z[:, s].quantile(.99, 0).max()), z_max=float(z[:, s].max()), range=[float(lo[s].min()), float(hi[s].max())])
            i += w
    print(f"{'':14s} dims const  std min..max  | largest |z|: 99 % / max per level")
    for k, r in out.items():
        print(f"{k:14s} {r['dims']:3d} {r['constant']:3d}  {r['train_std_min']:.3f}..{r['train_std_max']:.3f} | " + '  '.join(f"{l} {r[l]['z99']:5.1f}/{r[l]['z_max']:5.1f}" for l in ('L2', 'L3', 'L4', 'L5')))
    save('../stage3/norm', dict(checkpoint='stage2/D2A_near/model.pt', groups=out))


# ------------------------------------------------------------------ stage 3: why no way round (torch only, geometric grasps)
def to_action(e, p1, v1, T):
    """Inverse of decode_d2a: the action whose local plan ends in p1, v1 [N, 4] after T [N]. -> action, largest component before the limits [N]."""
    c, (p0, v0, a0) = e.cfg, e.ref
    A, J, T_ = torch.tensor(c.a_lim, device=DEV)[[0, 0, 1, 2]], torch.tensor(c.j_lim, device=DEV)[[0, 0, 1, 2]], T[:, None]
    dv, dp = c.act_share * torch.minimum(A * T_ / 1.5, J * T_ ** 2 / 6), c.act_share * torch.minimum(A * T_ ** 2 / 5.77, J * T_ ** 3 / 60)
    back = lambda x: torch.cat((rot2(-p0[:, 3], x[:, :2]), x[:, 2:]), -1)
    q = torch.cat((p1[:, :3], p0[:, 3:] + wrap(p1[:, 3:] - p0[:, 3:])), -1)
    av, ap = back((v1 - v0) / dv), back((q - p0 - (v0 + v1) / 2 * T_ - a0 * T_ ** 2 / 12) / dp)
    size = lambda x: torch.maximum(x[:, :2].norm(dim=-1), x[:, 2:].abs().amax(-1))
    lo, hi = math.log(c.t_pred[0]), math.log(c.t_pred[1])
    aT = 2 * (T.log() - lo) / (hi - lo) - 1
    return torch.cat((ap, av, aT[:, None]), -1), torch.maximum(size(av), size(ap))


def detour(path='results/stage3/init/model.pt', n=2048, level='L2'):
    from far_train import load_policy
    c = make(**{**json.load(open((HERE / path).parent / 'config.json')), **LEVELS[level], 'mode': 'geometric', 'num_envs': n, 'seed': FE.SEED})
    e = FarEnv(c, DEV, record=True)
    act = load_policy(HERE / path, e, c)
    alg_v = build_critic(HERE / path, e, c)
    e.gen.manual_seed(FE.SEED)

    def run(fn, frames=False):
        e.gen.manual_seed(FE.SEED)
        hist, step = [], e.step_plan

        def spy(pl):
            r = step(pl)
            hist.append(r[0])
            return r
        e.step_plan = spy
        with torch.inference_mode():
            k = FE.rollout(e, fn, keep_frames=frames)
        del e.step_plan
        return (*(k if frames else (k,)), torch.stack(hist, 1))
    pol = lambda e_: e_.make_plan(act(e_))
    kd, rd = run(pol)
    kb, rec, rb = run(Script(e, 'B3'), True)
    sd = kd['i_side'].abs() * 180 / math.pi
    back = (sd >= 135) & (kb['true_success'] > 0)
    st = lambda k, m: dict(success=float((k['true_success'] > 0)[m].float().mean()), returned=float(k['return'][m].mean()), discounted=float(k['discounted'][m].mean()), depth=float(k['depth_max'][m].median()), time=float(k['time'][m].mean()), jerk=float(k['jerk_int'][m].mean()), parts={q[2:]: round(float(x[m].mean()), 2) for q, x in k.items() if q.startswith('d_')})
    out = dict(level=level, policy=path, n_back=int(back.sum()), methods={'D2-A': st(kd, back), 'B3': st(kb, back)})
    show = lambda m, r: print(f"RES {m:44s} succ {r['success']:.3f} return {r['returned']:6.2f} discounted {r['discounted']:6.2f} depth {100 * r['depth']:5.1f} cm time {r['time']:5.2f} jerk {r['jerk']:6.1f}", flush=True)
    show('D2-A', out['methods']['D2-A']), show('B3', out['methods']['B3'])
    # when does the way round pay? discounted reward up to t, both alive or not
    g, bk = c.gamma ** torch.arange(400, device=DEV), back.to(DEV)
    cum = lambda r, k: (r * (torch.arange(r.shape[1], device=DEV)[None] < k['steps'].to(DEV)[:, None]) * g[:r.shape[1]]).cumsum(1)[bk].mean(0)
    x, y = cum(rd, kd), cum(rb, kb)
    out['discounted_reward_until'] = {f'{t:g}': [round(float(z[min(int(t * 10), len(z)) - 1]), 2) for z in (x, y)] for t in (1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20)}
    print('RES discounted reward until t [s]: D2-A, B3', out['discounted_reward_until'])
    # 2 can the actions follow B3? its reference is the target 0.5 / 0.8 / 1.2 s ahead
    PR, VR = (torch.cat([torch.stack([f[q] for f in F], 1) for _, F, _ in rec], 1) for q in ('pref', 'vref'))
    TL = (kb['steps'].to(DEV) * 10).long()
    ar, need = torch.arange(n, device=DEV), []

    def follow(e_):
        k = (e_.t / e_.cfg.tick).round().long()
        best = None
        for T in (.5, .8, 1.2):
            i = (k + round(T / .01) - 1).minimum(TL - 1)
            a, big = to_action(e_, PR[ar, i], VR[ar, i], torch.full((n,), T, device=DEV))
            best = (a, big) if best is None else (torch.where((big < best[1])[:, None], a, best[0]), torch.minimum(big, best[1]))
        need.append(best[1])
        return e_.make_plan(best[0])
    kf, _ = run(follow)
    w = torch.cat([x_[kf['steps'].to(DEV) > j] for j, x_ in enumerate(need)])
    out['methods']['B3 written as D2-A actions'] = {**st(kf, back), 'action_size': torch.quantile(w[::4].cpu(), torch.tensor([.5, .95, .99])).tolist(), 'share_beyond_limit': float((w > 1).float().mean())}
    show('B3 written as D2-A actions', out['methods']['B3 written as D2-A actions'])
    print('    action size median, 95 %, 99 %, share > 1:', out['methods']['B3 written as D2-A actions']['action_size'], out['methods']['B3 written as D2-A actions']['share_beyond_limit'])
    # 3 B3 for the first tau seconds, then the policy; the critic at that moment
    out['switch'] = {}
    for tau in (.5, 1, 2, 3, 4, 6, 8, 10):
        b3, V = Script(e, 'B3'), {}

        def mix(e_):
            p_b, on = b3(e_), e_.t < tau - 1e-4
            if len(V) == 0 and bool((~on).any()):
                V['v'], V['on'], V['ret'] = alg_v(e_), (e_.first_ir < 0) & bk, None
            a = pol(e_)
            return {k_: torch.where(on.view(-1, *([1] * (x_.dim() - 1))), p_b[k_], x_) if k_ in p_b else x_ for k_, x_ in a.items()}
        k, r = run(mix)
        s0 = round(tau * 10)
        later = ((r * (torch.arange(r.shape[1], device=DEV)[None] < k['steps'].to(DEV)[:, None]))[:, s0:] * g[:r.shape[1] - s0]).sum(1)
        q = dict(**st(k, back), critic=float(V['v'][V['on']].mean()), realised=float(later[V['on']].mean()))
        out['switch'][f'{tau:g}'] = q
        show(f'B3 for {tau:g} s, then D2-A', q)
        print(f"    value given by the critic {q['critic']:.2f}, realised {q['realised']:.2f}")
    # 5 use of the map: groups of inputs taken from another lane
    groups = {'far rays': ('rays_far', 'rays_far_ok'), 'near rays': ('rays_near', 'rays_near_ok'), 'distance field': ('sdf_tcp', 'sdf_far', 'normal', 'depth_tcp', 'depth_max', 'object_depth'), 'whole map': ('rays_far', 'rays_far_ok', 'rays_near', 'rays_near_ok', 'sdf_tcp', 'sdf_far', 'normal', 'depth_tcp', 'depth_max', 'object_depth'), 'exit': ('exit', 'exit_dist', 'exit_dir')}
    net, perm = NET[0], torch.randperm(n, device=DEV)
    out['shuffled'] = {}
    for name, keys in groups.items():
        dev = []

        def fn(e_):
            o = e_.get_observations()
            a0, x_, i = net(o), o['policy'].clone(), 0
            for k_, w_ in e_.layout:
                if k_ in keys:
                    x_[:, i:i + w_] = x_[perm, i:i + w_]
                i += w_
            o['policy'] = x_
            a1 = net(o)
            dev.append((a1 - a0)[:, 4:6].norm(dim=-1).mean())
            return e_.make_plan(a1)
        k, _ = run(fn)
        out['shuffled'][name] = {**st(k, back), 'all_success': float((k['true_success'] > 0).float().mean()), 'action_change': float(torch.stack(dev[:30]).mean())}
        show(f'inputs of another lane: {name}', out['shuffled'][name])
    save('../stage3/detour_' + level, out)


NET = []


def build_critic(path, e, c):
    from far_train import build
    alg = build(e, c)
    alg.load(torch.load(path, map_location=DEV, weights_only=False)['alg'], None, True)
    alg.eval_mode()
    NET[:] = [alg.get_policy()]
    return lambda e_: alg.critic(e_.get_observations())[:, 0]


# ------------------------------------------------------------------ stage 3: where the jerk comes from (physics), proxy success that is not true
def jerk(path='results/stage3/D2A_cont/model.pt', name='jerk', n=2048, levels=('L2', 'L4')):
    """The same policy with other ways of replanning (evaluation only), and the change of the plan at every replanning."""
    from far_eval import method
    path = HERE / path
    base, out = json.load(open(path.parent / 'config.json')), {}
    label = 'D3G' if base['method'] == 'D3G' else 'D2A'
    back = FE.backend(make(**{**base, **LEVELS[levels[0]], 'num_envs': n, 'seed': FE.SEED}))
    for l in levels:
        for v in ('10 Hz', 'every 0.2 s', 'every 0.3 s', 'actions averaged over 0.2 s', 'actions averaged over 0.4 s', 'duration 1.2 s', 'duration 0.7 s'):
            e = FarEnv(make(**{**base, **LEVELS[l], 'num_envs': n, 'seed': FE.SEED}), DEV, back, record=True)
            e.gen.manual_seed(FE.SEED)
            act, S = method(e, label, str(path)), dict(q=torch.zeros(n, device=DEV), a=torch.zeros(n, e.num_actions, device=DEV))
            plan, step = e.make_plan, e.step_plan
            tot = {k: torch.zeros(n, device=DEV) for k in ('new', 'old', 'change')}

            def changed(a, v=v, e=e, plan=plan, S=S):
                a = a.clone()
                if 'averaged' in v:
                    w = .5 if '0.2' in v else .25
                    S['a'] = a = torch.where(e.hist_ok[:, None], (1 - w) * S['a'] + w * a.clamp(-1, 1), a.clamp(-1, 1))
                if 'duration' in v:
                    a[:, 8] = 2 * math.log(float(v.split()[1]) / e.cfg.t_pred[0]) / math.log(e.cfg.t_pred[1] / e.cfg.t_pred[0]) - 1
                return plan(a)

            def held(pl, v=v, e=e, step=step, S=S, tot=tot):
                old = Planner.rest_of(e.last_plan, e.cfg.dt) if e.last_plan is not None else None
                if old is not None:
                    left = old['T1'] + old['T2']
                    if 'every' in v:
                        k = 2 if '0.2' in v else 3
                        S['q'] = torch.where(e.hist_ok, S['q'] + 1, 0.)
                        keep = e.hist_ok & (S['q'] % k != 0) & (left > .15) & (old['ratio'] <= 1.001) & ((e.grip.state != 1) | (e.first_ir < 0))
                        pl = {q: torch.where(keep.view(-1, *([1] * (x.dim() - 1))), old[q], x) if q in old else x for q, x in pl.items()}
                    t = ((torch.arange(10, device=DEV) + .5) * .01)[None].expand(n, 10)
                    jo, jn = Planner.sample(old, t)[3][..., :3], Planner.sample(pl, t)[3][..., :3]
                    m = (e.hist_ok & ~S.get('done', torch.zeros(n, dtype=torch.bool, device=DEV))).float()
                    for q, x in dict(new=jn, old=jo, change=jn - jo).items():
                        tot[q] += x.square().sum(-1).sum(-1) * .01 * m
                r = step(pl)
                S['done'] = S.get('done', torch.zeros(n, dtype=torch.bool, device=DEV)) | r[1]
                return r
            e.make_plan, e.step_plan = changed, held
            with torch.inference_mode():
                k = FE.rollout(e, act)
            r = FE.one(k)
            ok = (k['true_success'] > 0).to(DEV)
            out.setdefault(l, {})[v] = dict(success=r['success'][0], grasp=r['true_grasp'][0], time=r['success_stats']['time'], jerk=r['success_stats']['jerk_int'], jerk_yaw=r['success_stats']['jerk_yaw_int'], sections=r['jerk_sections'], depth=r['success_stats']['depth_max'], replanning={q: float(x[ok].mean()) for q, x in tot.items()})
            print('RES', l, f'{v:28s}', f"succ {100 * r['success'][0]:.1f} grasp {100 * r['true_grasp'][0]:.1f} time {r['success_stats']['time'][0]:.2f} jerk {r['success_stats']['jerk_int'][0]:.1f} (median {r['success_stats']['jerk_int'][1]:.1f}) yaw {r['success_stats']['jerk_yaw_int'][0]:.0f} | jerk of the first 0.1 s: new plan, old plan continued, difference", {q: round(x, 1) for q, x in out[l][v]['replanning'].items()}, flush=True)
    save(f'../{path.parents[1].name}/{name}', dict(policy=str(path.relative_to(HERE)), levels=out))
    FE.leave()


def proxy(path='results/stage3/D2A_cont/model.pt', name='proxy', n=2048, level='L4'):
    """Episodes the task ends as a success although the strict hold was lost: which of its conditions."""
    from far_eval import method
    path = HERE / path
    base = json.load(open(path.parent / 'config.json'))
    e = FarEnv(make(**{**base, **LEVELS[level], 'num_envs': n, 'seed': FE.SEED}), DEV, record=True, backend=FE.backend(make(**{**base, **LEVELS[level], 'num_envs': n, 'seed': FE.SEED})))
    e.gen.manual_seed(FE.SEED)
    b, was, C = e.back, torch.zeros(n, device=DEV), {k: torch.zeros(n, device=DEV) for k in ('press', 'forward', 'side', 'height', 'slip', 'steps')}
    orig, done = b.held, torch.zeros(n, dtype=torch.bool, device=DEV)
    tr = []

    def held():
        ok = orig()
        d = b.obj_p - b.p[:, :3]
        rel, w = rot2(-b.p[:, 3], d), b.v[:, 3]
        slip = (b.obj_v - b.v[:, :3] - torch.stack((-w * d[:, 1], w * d[:, 0], torch.zeros_like(w)), -1)).norm(dim=-1)
        m = (e.hold_t > .1) & ~ok & ~done                                   # the tick at which the hold is lost
        F = b.F[:, 1:3, 0]
        for k, x in dict(press=(F <= .3).any(-1), forward=rel[:, 0].abs() >= .05, side=rel[:, 1].abs() >= .03, height=rel[:, 2].abs() >= .07, slip=slip >= .1, steps=torch.ones_like(ok)).items():
            C[k] += (m & x).float()
        tr.append(torch.stack((rel[:, 0], rel[:, 2], slip, F.amin(-1), ok.float(), e.a_est[:, :2].norm(dim=-1)), -1))
        return ok
    b.held = held
    act = method(e, 'D3G' if base['method'] == 'D3G' else 'D2A', str(path))

    def fn(e_):
        return act(e_)
    step = e.step_plan

    near, late, held_end = torch.full((n,), 9., device=DEV), torch.zeros(n, device=DEV), torch.zeros(n, dtype=torch.bool, device=DEV)

    def stepped(pl):
        r = step(pl)
        for f in r[3]['frames']:
            m = f['live'] & ~done & f['held']
            near[m] = torch.minimum(near, (f['obj'][:, :2] - e.scene['region']).norm(dim=-1))[m]
        end = r[1] & ~done
        late[end], held_end[end] = e.pass_t[end], r[3]['frames'][-1]['held'][end]
        done.logical_or_(r[1])
        return r
    e.step_plan = stepped
    with torch.inference_mode():
        k = FE.rollout(e, fn)
    bad = ((k['reason'] == 1) & ~(k['true_success'] > 0)).to(DEV)
    good = (k['true_success'] > 0).to(DEV)
    T = torch.stack(tr, 1)
    h = T[..., 4] > 0
    first = torch.where(h.any(1), h.float().argmax(1), 0)
    x0 = T[torch.arange(n, device=DEV), first]
    q = lambda x: [round(float(v), 4) for v in x.quantile(torch.tensor([.05, .5, .95], device=DEV))] if len(x) else None
    out = dict(level=level, proxy_success=int((k['reason'] == 1).sum()), not_true=int(bad.sum()), dropped=int((bad.cpu() & (k['true_drop'] > 0)).sum()), never_held=int((bad.cpu() & (k['true_grasp'] == 0)).sum()), object_with_gripper_at_the_end=None,
               why=dict(table_contact_above_2N=int((bad.cpu() & (k['contact_table'] > 2)).sum()), held_at_the_end=int((bad & held_end).sum()), held_and_passed_but_less_than_half_a_second=int((bad & held_end & (late > 0)).sum()), held_but_object_missed_the_disc=int((bad & held_end & (near > e.cfg.region_r)).sum())),
               held_but_missed_by_m=q((near - e.cfg.region_r)[bad & held_end & (near > e.cfg.region_r)]), time_after_true_pass=q(late[bad & held_end & (late > 0)]),
               lost_by={c: int((bad & (x > 0)).sum()) for c, x in C.items()}, successes_with_a_short_loss=int((good & (C['steps'] > 0)).sum()),
               forward_offset_at_hold=dict(bad=q(x0[bad, 0]), good=q(x0[good, 0])), height_offset_at_hold=dict(bad=q(x0[bad, 1]), good=q(x0[good, 1])), yaw_ir=dict(bad=q(k['yaw_ir'].to(DEV)[bad]), good=q(k['yaw_ir'].to(DEV)[good])), speed_ir=dict(bad=q(k['v_at_ir'].to(DEV)[bad]), good=q(k['v_at_ir'].to(DEV)[good])),
               time_hold_to_pass=dict(bad=q((k['t_pass'] - k['t_hold']).to(DEV)[bad]), good=q((k['t_pass'] - k['t_hold']).to(DEV)[good])), slip_hold=dict(bad=q(k['slip_hold'].to(DEV)[bad]), good=q(k['slip_hold'].to(DEV)[good])), diameter=dict(bad=None, good=None), true_pass=int((bad.cpu() & (k['true_pass'] > 0)).sum()))
    out = {a: x for a, x in out.items() if x not in (None, dict(bad=None, good=None))}
    for a, x in out.items():
        print('RES', a, x)
    save(f'../{path.parents[1].name}/{name}', out)
    FE.leave()


# ------------------------------------------------------------------ stage 3: is the grasp candidate of D3-G used (physics)
def candidate(path='results/stage3/D3G/model.pt', name='candidate', n=2048, level='L4'):
    """Closed loop with the candidate switched off, replaced or turned; change of the plan when only the candidate changes; use by distance."""
    from far_eval import method
    path = HERE / path
    base, out = json.load(open(path.parent / 'config.json')), {}
    mk = lambda: make(**{**base, **LEVELS[level], 'num_envs': n, 'seed': FE.SEED})
    back, perm = FE.backend(mk()), torch.randperm(n, device=DEV)

    def turned(col, by):
        def f(a):
            a = a.clone()
            a[:, col] = a[:, col] + by
            return a
        return f

    def fixed(a):                                                           # untrained candidate: middle of the object, along the present yaw
        a = a.clone()
        a[:, 9:16] = 0.
        return a
    V = {'as trained': lambda a: a, 'switch always off': turned(16, -99.), 'switch always on': turned(16, 99.), 'candidate of another lane': lambda a: torch.cat((a[:, :9], a[perm, 9:16], a[:, 16:]), -1), 'candidate fixed to the middle': fixed,
         'yaw +20 deg': turned(12, 20 / 180), 'exit direction +90 deg': turned(14, .5)}
    for v, change in V.items():
        e = FarEnv(mk(), DEV, back, record=True)
        e.gen.manual_seed(FE.SEED)
        act, plan, S = method(e, 'D3G', str(path)), e.make_plan, dict(d=[], on=[], ask=[], q=[], alive=[], move=[])
        done, step = torch.zeros(n, dtype=torch.bool, device=DEV), e.step_plan

        def planned(a, e=e, plan=plan, S=S, change=change, v=v):
            if v == 'as trained':                                           # the same state and local action, candidate yaw 20 deg further: how far does the plan move
                keep = {k: getattr(e, k).clone() for k in ('cand', 'cand_upd', 'commit', 'eta')}
                b = plan(turned(12, 20 / 180)(a))
                on1 = e.commit.clone()
                for k, x in keep.items():
                    setattr(e, k, x)
                pl = plan(a)
                t = torch.full((n, 1), .5, device=DEV)
                x, y = Planner.sample(pl, t)[0][:, 0], Planner.sample(b, t)[0][:, 0]
                S['move'].append(torch.stack((on1 & e.commit & (e.grip.state == OPEN) & ~done, (x - y)[:, :3].norm(dim=-1), wrap(x[:, 3] - y[:, 3]).abs()), -1))
                S['d'].append((e.back.p[:, :2] - e.scene['obj'][:, :2]).norm(dim=-1)), S['on'].append(e.commit.clone()), S['ask'].append(a[:, 16] > 0), S['q'].append(e.cand.clone()), S['alive'].append((e.grip.state == OPEN) & ~done)
                return pl
            return plan(change(a))

        def stepped(pl, step=step, done=done):
            r = step(pl)
            done.logical_or_(r[1])
            return r
        e.make_plan, e.step_plan = planned, stepped
        with torch.inference_mode():
            k = FE.rollout(e, act)
        r = FE.one(k)
        s = r['success_stats']
        out[v] = dict(success=r['success'], grasp=r['true_grasp'], time=s['time'], jerk=s['jerk_int'], depth=s['depth_max'], turn=r['motion']['turn_grasp'], v_hold=s['v_at_hold'], **{'candidate': r['candidate']})
        f = lambda x, i=0: x[i] if x else float('nan')
        print('RES', f'{v:30s}', f"succ {100 * r['success'][0]:.1f} grasp {100 * r['true_grasp'][0]:.1f} time {f(s['time']):.2f} jerk {f(s['jerk_int']):.1f} depth {100 * f(s['depth_max']):.1f} turn {f(r['motion']['turn_grasp'], 1):.0f} deg", {q: x for q, x in r['candidate'].items()}, flush=True)
        if v == 'as trained':
            d, on, ask, q, al = (torch.stack(S[x], 1) for x in ('d', 'on', 'ask', 'q', 'alive'))
            ed = [0, .1, .2, .3, .5, .75, 1, 1.5, 2, 3, 9]
            out['by_distance'] = [dict(distance=[a_, b_], steps=int(m.sum()), used=round(float(on[m].float().mean()), 4), asked=round(float(ask[m].float().mean()), 4)) for a_, b_ in zip(ed, ed[1:]) if (m := al & (d >= a_) & (d < b_)).any()]
            two = al[:, 1:] & al[:, :-1] & on[:, 1:] & on[:, :-1]
            qs = lambda x: [round(float(z), 4) for z in x.quantile(torch.tensor([.5, .95], device=DEV))] if len(x) else None
            out['update_while_used'] = dict(position=qs((q[:, 1:, :3] - q[:, :-1, :3]).norm(dim=-1)[two]), yaw_deg=qs(wrap(q[:, 1:, 3] - q[:, :-1, 3]).abs()[two] * 180 / math.pi), exit_deg=qs(wrap(q[:, 1:, 5] - q[:, :-1, 5]).abs()[two] * 180 / math.pi))
            m = torch.cat(S['move'])
            m = m[m[:, 0] > 0]
            out['plan_moves_for_20_deg'] = dict(n=len(m), position=qs(m[:, 1]), yaw_deg=qs(m[:, 2] * 180 / math.pi))
            for x in ('by_distance', 'update_while_used', 'plan_moves_for_20_deg'):
                print('RES', x, out[x], flush=True)
    save(f'../{path.parents[1].name}/{name}', dict(policy=str(path.relative_to(HERE)), level=level, **out))
    FE.leave()


# ------------------------------------------------------------------ stage 4: exploration
def explore(path='results/stage3/init/model.pt', n=4096, level='L4'):
    """What the noise tries out before any training: the initial D3-G with independent and correlated noise, starts behind the table (geometric backend)."""
    from far_policy import from_d2a
    from far_train import build
    out, base = {}, None
    for tau, gain, near in ((0., 1., (.8, 1.5)), (2., 1., (.8, 1.5)), (2., 3., (.8, 1.5)), (2., 3., (.5, 1.)), (.01, 3., (.5, 1.)), (.01, 3., (.35, .7)), (2., 1., (.35, .7)), (2., 2., (.35, .7)), (2., 3., (.35, .7)), (3., 3., (.35, .7)), (2., 5., (.35, .7))):         # .01 s: independent
        e = FarEnv(make(**{**LEVELS[level], 'mode': 'geometric', 'method': 'D3G', 'depart': 'front', 'noise_tau': tau, 'noise_gain': gain, 'noise_near': near, 'num_envs': n, 'seed': 7, 'max_time': 15.}), DEV, record=True)
        alg = build(e, e.cfg)
        from_d2a(torch.load(HERE / path, map_location=DEV, weights_only=False), alg)
        alg.actor.eval()
        torch.manual_seed(7)

        def act(e_, noisy=True):
            a = alg.actor(e_.get_observations(), stochastic_output=noisy)
            if noisy and tau > 0:
                e_.keep_noise(alg.actor.drawn)
            return e_.make_plan(a)
        for name, f in (('mean action', lambda e_: act(e_, False)), ('noise', act)):
            if name == 'mean action' and tau > 0:
                continue
            e.gen.manual_seed(7)
            with torch.inference_mode():
                k = FE.rollout(e, f)
            b = k['i_side'].abs() * 180 / math.pi > 135
            ir, g = k['t_ir'] > 0, lambda x: round(float(x.float().mean()), 4)
            d = k['depth_max'][b & ir]
            base = base or k
            m = b & ir & (base['t_ir'] > 0)
            dd, sq = (k['depth_max'] - base['depth_max'])[m], k['in_sq'][m] / base['in_sq'][m].clamp_min(1e-4)
            r = dict(n=int(b.sum()), reached=g(ir[b]), shallower_5cm=g(dd < -.05), shallower_10cm=g(dd < -.10), half_cost=g(sq < .5), in_sq=round(float(k['in_sq'][m].mean()), 4), success=g(k['true_success'][b]), depth_median=round(float(d.median()), 4), depth_5=round(float(d.quantile(.05)), 4), round_the_table=g((k['depth_max'] < .17)[b & ir]), round_of_all=g((ir & (k['depth_max'] < .17))[b]), path=g(k['path'][b & ir]), discounted=round(float(k['discounted'][b].mean()), 2), discounted_std=round(float(k['discounted'][b].std()), 2),
                     reasons={q: int((k['reason'][b] == i).sum()) for i, q in enumerate(REASONS) if i})
            out[f'{name} {tau} s x{gain:g} {near[0]}-{near[1]} m' if name == 'noise' else name] = r
            print('RES', name, tau, gain, near, r, flush=True)
    d = HERE / 'results/stage4'
    d.mkdir(parents=True, exist_ok=True)
    json.dump(dict(run=run_info(), level=level, policy=path, runs=out), open(d / 'explore.json', 'w'), indent=1)


def pays(path='results/stage4/D3G_F1_corr/model.pt', n=2048, level='L4'):
    """Does a way round pay for this policy itself? (physics, same starts) B3 for the first tau seconds, then the policy; and the shallower tries of the exploration noise."""
    from far_train import build
    path = HERE / path
    c = make(**{**json.load(open(path.parent / 'config.json')), **LEVELS[level], 'num_envs': n, 'seed': FE.SEED})
    back, out, K = FE.backend(c), {}, {}

    def run(name, tau=0., noisy=0):
        e = FarEnv(c, DEV, back, record=True)
        alg = build(e, c)
        alg.load(torch.load(path, map_location=DEV, weights_only=False)['alg'], None, True)
        alg.actor.eval()
        b3 = Script(e, 'B3') if tau else None

        def fn(e_):
            on = e_.t < tau - 1e-4
            p_b = b3(e_) if tau and bool(on.any()) else None
            a = e_.make_plan(alg.actor(e_.get_observations(), stochastic_output=noisy > 0))
            if noisy:
                e_.keep_noise(alg.actor.drawn)
            return a if p_b is None else {q: torch.where(on.view(-1, *([1] * (x.dim() - 1))), p_b[q], x) if q in p_b else x for q, x in a.items()}
        e.gen.manual_seed(FE.SEED)
        torch.manual_seed(noisy)
        with torch.inference_mode():
            k = K[name] = FE.rollout(e, fn)
        assert torch.equal(k['i_key'], K['policy']['i_key'])
        sd = k['i_side'].abs() * 180 / math.pi
        for w, m in (('behind', sd >= 135), ('other', sd < 135)):
            ok = m & (k['true_success'] > 0)
            r = out.setdefault(name, {})[w] = dict(n=int(m.sum()), success=float((k['true_success'] > 0)[m].float().mean()), discounted=round(float(k['discounted'][m].mean()), 2), better_than_policy=round(float((k['discounted'] > K['policy']['discounted'])[m].float().mean()), 3), depth=round(float(k['depth_max'][ok].median()), 3), time=round(float(k['time'][ok].mean()), 2), t_ir=round(float(k['t_ir'][ok].mean()), 2), path_in=round(float(k['path_in'][ok].mean()), 2), jerk=round(float(k['jerk_int'][ok].mean()), 1),
                                                       parts={q[2:]: round(float(x[m].mean()), 2) for q, x in k.items() if q.startswith('d_')})
            print('RES', f'{name:24s}', w, r, flush=True)
    run('policy')
    for tau in (1, 2, 3, 4, 6, 8, 60):
        run(f'B3 for {tau} s' if tau < 60 else 'B3', tau)
    D = []
    for i in (1, 2, 3):
        run(f'noise {i}', noisy=i)
        k, o = K[f'noise {i}'], K['policy']
        m = (k['i_side'].abs() * 180 / math.pi >= 135) & (k['t_ir'] > 0) & (o['t_ir'] > 0)
        D.append(torch.stack([k['depth_max'] - o['depth_max'], k['discounted'] - o['discounted'], k['d_in_depth'] + k['d_in_time'] - o['d_in_depth'] - o['d_in_time'], k['d_jerk'] - o['d_jerk'], (k['true_success'] > 0).float()], 1)[m])
    D = torch.cat(D)
    out['noise_from_behind'] = [dict(change_of_depth_cm=[lo, hi], n=int(m.sum()), share=round(float(m.float().mean()), 4), discounted=round(float(D[m, 1].mean()), 2), discounted_se=round(float(D[m, 1].std() / m.sum() ** .5), 2), intrusion_part=round(float(D[m, 2].mean()), 2), jerk_part=round(float(D[m, 3].mean()), 2), success=round(float(D[m, 4].mean()), 3))
                                for lo, hi in ((-99, -10), (-10, -5), (-5, 5), (5, 99)) if (m := (D[:, 0] * 100 >= lo) & (D[:, 0] * 100 < hi)).sum() > 2]
    print('RES', *out['noise_from_behind'], sep='\n  ', flush=True)
    save(f'../{path.parents[1].name}/pays', dict(model=str(path.relative_to(HERE)), level=level, runs=out))
    FE.leave()


# ------------------------------------------------------------------ stage 5: discount factor
GAMMAS = (.995, .998, .999, 1.)


def _parts_over_time(e, fn):
    """Rollout, and the reward of every step and part [N, T, parts] of the first episodes."""
    H, done, step = [], torch.zeros(e.N, dtype=torch.bool, device=DEV), e.step_plan

    def spy(pl):
        r = step(pl)
        H.append(torch.stack([x * ~done for x in r[3]['parts'].values()], -1))
        done.logical_or_(r[1])
        spy.names = list(r[3]['parts'])
        return r
    e.step_plan = spy
    with torch.inference_mode():
        k = FE.rollout(e, fn)
    del e.step_plan
    return k, torch.stack(H, 1), spy.names


def discount(n=1024, new='results/stage4/D3G_F1_corr/model.pt'):
    """Before the training: order of known motions under four discount factors (same starts, F1). Physics; near the object also the motions of reward()."""
    from far_eval import method
    S = lambda *a, **k: (lambda e: Script(e, *a, **k))
    M = {'straight (B0)': S('B0'), 'straight, stops first (B1)': S('B1'), 'round, smooth (B3)': S('B3'), 'grazes the edge': S('B3', margin=(.0, .06)), 'round, stops before the grasp (B2)': S('B2'), 'straight, passes the grasp 0.3 m/s': S('B0', vg=.3), 'round, passes the grasp 0.3 m/s': S('B3', vg=.3),
         'straight, 4.5 cm beside: knocks': S('B1', off=(.045, 0.)), 'straight, too low: hits the table': S('B1', off=(0., -.12)), 'still': None, 'round, slow (50 %)': S('B3', speed=.4), 'round, slow (30 %)': S('B3', speed=.24), 'round, very slow (15 %)': S('B3', speed=.12), 'straight, slow (30 %)': S('B1', speed=.24),
         'round, grasps and stays': S('B3', leave=False), 'straight, grasps and stays': S('B1', leave=False), 'policy of stage 4': new, 'policy of stage 3': 'results/stage3/D3G/model.pt'}
    back, out = FE.backend(make(**{**LEVELS['L4'], 'num_envs': n, 'seed': FE.SEED, 'depart': 'front'})), {}
    for l in ('L4', 'L2'):
        R, K = {}, {}
        for m, mk in M.items():
            pol = isinstance(mk, str)
            base = json.load(open((HERE / mk).parent / 'config.json')) if pol else {}
            e = FarEnv(make(**{**base, **LEVELS[l], 'num_envs': n, 'seed': FE.SEED, 'depart': 'front'}), DEV, back, record=True)
            e.gen.manual_seed(FE.SEED)
            fn = method(e, 'D3G', HERE / mk) if pol else mk(e) if mk else (lambda e_: e_.make_plan(torch.zeros(n, 9, device=DEV)))
            k, H, names = _parts_over_time(e, fn)
            K[m] = k
            t = torch.arange(H.shape[1], device=DEV)
            R[m] = {g: ((H * g ** t[None, :, None]).sum(1)).cpu() for g in GAMMAS}
            if (H.sum((1, 2)).cpu() - k['return']).abs().max() > 1e-2 or (R[m][.995].sum(1) - k['disc995']).abs().max() > 1e-2:
                raise SystemExit('the parts do not add up')
        sd = K['still']['i_side'].abs() * 180 / math.pi
        for m, k in K.items():
            assert torch.equal(k['i_key'], K['still']['i_key'])
            ok = k['true_success'] > 0
            out.setdefault(l, {})[m] = dict(success=round(float(ok.float().mean()), 4), grasp=round(float((k['true_grasp'] > 0).float().mean()), 4), time=round(float(k['time'].mean()), 2), depth_behind=round(float(k['depth_max'][sd >= 135].mean()), 3), reasons={q: int((k['reason'] == i).sum()) for i, q in enumerate(REASONS) if i and (k['reason'] == i).any()},
                                            returns={w: {str(g): round(float(R[m][g][x].sum(1).mean()), 2) for g in GAMMAS} for w, x in (('all', sd > -1), ('front', sd < 45), ('behind', sd >= 135))}, parts_behind={str(g): {q: round(float(R[m][g][sd >= 135][:, i].mean()), 2) for i, q in enumerate(names)} for g in GAMMAS})
            print('RES', l, f'{m:36s}', f"succ {out[l][m]['success']:.2f} time {out[l][m]['time']:5.1f} depth behind {100 * out[l][m]['depth_behind']:4.1f} |", ' | '.join(f'{w} ' + ' '.join(f'{v:7.2f}' for v in x.values()) for w, x in out[l][m]['returns'].items()), out[l][m]['reasons'], flush=True)
        # the four conditions of the instruction, for every discount factor
        P = lambda m, g, x=None: R[m][g].sum(1)[slice(None) if x is None else x]
        good = ('straight, stops first (B1)', 'round, smooth (B3)', 'grazes the edge', 'round, passes the grasp 0.3 m/s')
        bad = ('straight, 4.5 cm beside: knocks', 'straight, too low: hits the table', 'still')
        b = sd >= 135
        C = {}
        for g in GAMMAS:
            mean = lambda m, x=None: float(P(m, g, x).mean())
            C[str(g)] = {'1 grasp and leave above knocking, table, still (smallest margin)': round(min(mean(x) for x in good) - max(mean(x) for x in bad), 2),
                         '2 shallow above deep from behind: round - straight': round(mean('round, smooth (B3)', b) - mean('straight, stops first (B1)', b), 2),
                         '2 the same without the jerk parts': round(mean('round, smooth (B3)', b) - mean('straight, stops first (B1)', b) - float((R['round, smooth (B3)'][g] - R['straight, stops first (B1)'][g])[b][:, [names.index('jerk'), names.index('jerk_yaw')]].sum(1).mean()), 2),
                         '2 edge - straight': round(mean('grazes the edge', b) - mean('straight, stops first (B1)', b), 2),
                         '2 share of starts from behind with round above straight': round(float((P('round, smooth (B3)', g, b) > P('straight, stops first (B1)', g, b)).float().mean()), 3),
                         '3 normal above slow (smallest margin)': round(min(mean('round, smooth (B3)') - max(mean(x) for x in ('round, slow (50 %)', 'round, slow (30 %)', 'round, very slow (15 %)')), mean('straight, stops first (B1)') - mean('straight, slow (30 %)')), 2),
                         '4 leaves above stays (smallest margin)': round(min(mean('round, smooth (B3)') - mean('round, grasps and stays'), mean('straight, stops first (B1)') - mean('straight, grasps and stays')), 2),
                         'round - policy of stage 4, from behind': round(mean('round, smooth (B3)', b) - mean('policy of stage 4', b), 2)}
        out[l]['conditions'] = C
        for q in C['1.0']:
            print('RES', l, f'{q:75s}', [C[str(g)][q] for g in GAMMAS], flush=True)
    # near the object (geometric): grasping and staying against knocking, standing beside
    N = {'brakes, grasps, leaves': {}, 'grasps, stays': dict(leave=False), 'stops 6 cm before': dict(off=(-.10, 0, 0)), 'fast, 3 cm beside: knocks': dict(off=(0, .03, 0), v=.9, T=.6), 'slow, 4.5 cm beside: knocks': dict(off=(0, .045, 0)), 'still': None}
    for l in ('L-2', 'L-1'):
        for m, kw in N.items():
            e = FarEnv(make(**{**LEVELS[l], 'mode': 'geometric', 'num_envs': n, 'seed': 11, 'depart': 'front'}), DEV, record=True)
            e.gen.manual_seed(11)
            k, H, names = _parts_over_time(e, (lambda e_: e_.make_plan(torch.zeros(n, 9, device=DEV))) if kw is None else Reach(e, **kw))
            t = torch.arange(H.shape[1], device=DEV)
            out.setdefault(l, {})[m] = dict(success=round(float((k['true_success'] > 0).float().mean()), 3), returns={str(g): round(float((H.sum(-1) * g ** t).sum(1).mean()), 2) for g in GAMMAS})
            print('RES', l, m, out[l][m], flush=True)
    e = make(**LEVELS['L4'])
    out['notes'] = dict(progress='difference of the potential without the discount factor (far_env.step_plan): under gamma < 1 later progress counts less and the sum depends on the path; not the policy-invariant form gamma * new - old',
                        gae=dict(lam=e.lam, rollout_steps=16, weight_after_steps={str(g): {str(h): round((g * e.lam) ** h, 3) for h in (10, 16, 30, 50)} for g in GAMMAS}, mean_reach_s={str(g): round(.1 / (1 - g * e.lam), 2) for g in GAMMAS}))
    print('RES', out['notes'])
    save('../stage5/discount', dict(n=n, depart='front', levels=out))
    FE.leave()


def learnt(paths=('results/stage4/D3G_F1_corr/model.pt',), name='learnt', n=2048, level='L4', seeds=(1, 2)):
    """What PPO gets to see (physics, exploration on): error of the critic against the realised return, and the advantage (as in the training, whole episode) of the
    first 2 s for tries that end up shallower or deeper than the mean action from the same start."""
    from far_train import build
    out, back = {}, None
    for path in paths:
        c = make(**{**json.load(open((HERE / path).parent / 'config.json')), **LEVELS[level], 'num_envs': n, 'seed': FE.SEED})
        back = back or FE.backend(c)
        ref, D, E = None, [], []
        for seed in (0, *seeds):
            e = FarEnv(c, DEV, back, record=True)
            alg = build(e, c)
            alg.load(torch.load(HERE / path, map_location=DEV, weights_only=False)['alg'], None, True)
            alg.eval_mode()
            V = []

            def fn(e_):
                o = e_.get_observations()
                V.append(alg.critic(o).squeeze(-1))
                a = alg.actor(o, stochastic_output=seed > 0)
                if seed:
                    e_.keep_noise(alg.actor.drawn)
                return e_.make_plan(a)
            e.gen.manual_seed(FE.SEED)
            torch.manual_seed(seed)
            k, H, _ = _parts_over_time(e, fn)
            if seed == 0:
                ref = k
                continue
            r, v = H.sum(-1), torch.stack(V[:H.shape[1]], 1)
            T = r.shape[1]
            on = torch.arange(T, device=DEV)[None] < k['steps'].to(DEV)[:, None]
            g, G, A = torch.zeros(n, device=DEV), torch.zeros_like(r), torch.zeros_like(r)
            a = torch.zeros(n, device=DEV)
            for t in reversed(range(T)):
                nv = v[:, t + 1] * on[:, t + 1] if t + 1 < T else 0 * g
                g = r[:, t] * on[:, t] + c.gamma * g
                a = (r[:, t] + c.gamma * nv - v[:, t]) * on[:, t] + c.gamma * c.lam * a
                G[:, t], A[:, t] = g, a
            m = (k['i_side'].abs() * 180 / math.pi >= 135) & (k['t_ir'] > 0) & (ref['t_ir'] > 0)
            first, early = torch.arange(T, device=DEV)[None] < 20, (A[:, :20] * on[:, :20]).mean(1).cpu()
            D.append(torch.stack((k['depth_max'] - ref['depth_max'], early / A[on].std().cpu(), (G[:, 0]).cpu(), k['away'] - ref['away'], k['path_in'] - ref['path_in']), 1)[m])
            tir = torch.where(k['t_ir'] > 0, k['t_ir'], 99.).to(DEV)[:, None]
            tm = torch.arange(T, device=DEV)[None] * .1
            for q, x in (('all', on), ('first 2 s', on & first), ('later, before the beam', on & ~first & (tm < tir)), ('after the beam', on & (tm >= tir))):
                E.append((q, float((G - v)[x].mean()), float((G - v)[x].square().mean().sqrt()), float(1 - (G - v)[x].var() / G[x].var()), [round(float(z), 2) for z in A[x][::7].quantile(torch.tensor([.05, .5, .95], device=DEV))]))
        D = torch.cat(D)
        R = dict(gamma=c.gamma, critic={q: dict(bias=round(sum(x[1] for x in E if x[0] == q) / len(seeds), 3), rmse=round(sum(x[2] for x in E if x[0] == q) / len(seeds), 3), explained=round(sum(x[3] for x in E if x[0] == q) / len(seeds), 3), advantage_5_50_95=next(x[4] for x in E if x[0] == q)) for q in dict.fromkeys(x[0] for x in E)},
                 from_behind=[dict(change_of_depth_cm=[lo, hi], n=int(m.sum()), share=round(float(m.float().mean()), 4), early_advantage_in_std=round(float(D[m, 1].mean()), 3), se=round(float(D[m, 1].std() / m.sum() ** .5), 3), realised_discounted=round(float(D[m, 2].mean()), 2), path_change=round(float(D[m, 4].mean()), 3)) for lo, hi in ((-99, -10), (-10, -5), (-5, 5), (5, 99)) if (m := (D[:, 0] * 100 >= lo) & (D[:, 0] * 100 < hi)).sum() > 2])
        out[path] = R
        print('RES', path, json.dumps(R['critic']), *R['from_behind'], sep='\n  ', flush=True)
    save(f'../stage5/{name}', dict(level=level, runs=out))
    FE.leave()


def paired(new='D3G_g998', others=('D3G_corr', 'D3G', 'B3'), name='stage5/paired', level='L4', tag='_F1'):
    """Same starts, both successful: mean difference new - other with a 95 % bootstrap interval over the episodes (one training seed: not about the methods)."""
    g = lambda n: torch.load(FE.EP / f'{level}_{n}{tag}.pt', weights_only=False, map_location='cpu')['k']
    a, out = g(new), {}
    torch.manual_seed(0)
    for other in others:
        b = g(other)
        assert torch.allclose(a['i_dist'], b['i_dist'])
        A, B, s = a['true_success'] > 0, b['true_success'] > 0, a['i_side'].abs() * 180 / math.pi
        out[f'{other} only one succeeds'] = dict(new=int((A & ~B).sum()), other=int((B & ~A).sum()))
        for w, m in (('all', A & B), ('front<45', A & B & (s < 45)), ('side', A & B & (s >= 45) & (s < 135)), ('behind', A & B & (s >= 135))):
            r = {}
            for q, key in dict(time='time', jerk='jerk_int', depth='depth_max', hold='v_at_hold', vmin='v_min_ir', turn='turn_grasp', dint='in_int', path='path', way='path_in').items():
                d = (a[key] - b[key])[m]
                d = d[d.isfinite()]
                z = d[torch.randint(len(d), (2000, len(d)))].mean(1).sort().values
                r[q] = [round(float(x), 4) for x in (d.mean(), z[50], z[1950])]
            out[f'{other} {w}'] = dict(n=int(m.sum()), **r)
            print('RES', other, w, out[f'{other} {w}'], flush=True)
    json.dump(out, open(FE.OUT / f'{name}.json', 'w'), indent=1)


if __name__ == '__main__':
    w = sys.argv[1]
    if w == 'learnt':
        with torch.inference_mode():
            learnt(tuple(sys.argv[3:]), sys.argv[2])
    elif w == 'action':
        with torch.inference_mode():
            r = action()
        save('action', dict(settings='act_share %.2f, t_pred %s' % (make().act_share, make().t_pred), **r))
    else:
        with torch.inference_mode():
            globals()[w](*sys.argv[2:])
