"""Stage 2 diagnostics (no learning). Each command is one process and writes results/stage2/<command>*.json.

  python analyze.py table      contact detection of the proxies on the 51 contacts of stage 1 (physics)
  python analyze.py grasp      confusion matrices of the hold proxy, thresholds chosen on other episodes (physics)
  python analyze.py jerk       accuracy of the Savitzky-Golay jerk (analytic trajectories, PhysX noise)
  python analyze.py limits     duration stretching: boundary states, limits between the samples, infeasible plans
  python analyze.py vg         grasping while moving: speed at the waypoint against success (physics)
  python analyze.py tune       settings of the tuned baseline (geometric)
  python analyze.py tasks      T0..T6 for the baseline and stored policies (physics), --runs ...
  python analyze.py heat       initial speed x direction maps (physics), --runs ...
  python analyze.py yaw        does the best approach yaw depend on the initial velocity? (physics)
  python analyze.py speed      one solver setting: step time and grasp quality (physics), --set solver_pos=8
  python analyze.py starts     one start of the simulator with the drop test
  python analyze.py plots      figures from the json files
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

import torch

import evaluate as E
import gripper as G
from config import TASKS, make, parse_set, replace
from env import REASONS, GraspEnv
from trajectory import CLOSING, HOLDING, OPEN, Planner, decode, group_norms, jerk_integral, poly, savgol

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results/stage2'
STAGE1 = dict(table_proxy='actual', open_tol_hi=0.006)
DEV = 'cuda:0'


def save(name, x):
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(x, open(OUT / f'{name}.json', 'w'), indent=1)
    print('->', OUT / f'{name}.json', flush=True)


def physics(c):
    import sim
    return sim.PhysicsBackend(c)


def policy(run, env, c, task='T2'):
    """'scripted', 'scripted tuned' (settings of tune.json for the condition) or a run directory -> plan function."""
    if run == 'scripted':
        return E.scripted
    if run == 'scripted tuned':
        kw = json.load(open(OUT / 'tune.json'))[task]['best']
        return lambda e: E.scripted(e, **kw)
    from train import load_policy
    act = load_policy(Path(run) / 'model.pt', env, c)
    return lambda e: e.make_plan(act(e))


def cfg_of(run, **over):
    base = {} if run.startswith('scripted') else json.load(open(Path(run) / 'config.json'))
    return make(**{**base, **over})


def episodes(env, fn, tick):
    """First episode of every lane; tick(info, frame, alive) for every 100 Hz frame. -> reason, true, end info"""
    N = env.N
    env.reset(torch.ones(N, dtype=torch.bool, device=env.device))
    for k in ('script_yaw', 'script_exit'):
        if hasattr(env, k):
            delattr(env, k)
    done, reason, true = torch.zeros(N, dtype=torch.bool, device=DEV), torch.zeros(N, dtype=torch.long, device=DEV), torch.zeros(N, dtype=torch.bool, device=DEV)
    ep = {}
    for _ in range(env.cfg.max_steps):
        _, te, tu, info = env.step_plan(fn(env))
        for f in info['frames']:
            tick(f, f['live'] & ~done)
        new = (te | tu) & ~done
        reason, true = torch.where(new, info['reason'], reason), true | (new & info['true'])
        for k, x in info['episode'].items():
            ep[k] = torch.where(new, x.float(), ep.get(k, torch.zeros(N, device=DEV)))
        done |= new
        env.reset(te | tu)
        if done.all():
            break
    return reason, true, ep


# ------------------------------------------------------------------ 2. table interference
def table(runs):
    runs = runs or ['results/phys_D0', 'results/phys_D1', 'results/phys_D0_scratch']
    base = dict(num_envs=1024, seed=50000, stage='S5', mode='physics')
    back, res = physics(cfg_of(runs[0], **base, **STAGE1)), {}
    for r in runs:
        c = cfg_of(r, **base, **STAGE1)
        env = GraspEnv(c, DEV, back, record=True)
        fn = policy(r, env, c)
        N = c.num_envs
        z = lambda v=0.: torch.full((N,), v, device=DEV)
        flags = {k: z().bool() for k in ('actual', 'reference', *(f'reference +{m} mm' for m in (1, 2, 3, 5)))}
        force, err, low, body, tc, tr, pen = z(), z(), z(9.), z(-1), z(-1), z(-1), z()
        n = len(env.points.p)
        nb = len(json.load(open(G.POINTS))['ee_base'])

        def tick(f, a):
            nonlocal force, err, low, body, tc, tr, pen
            m, s = env.map, env.scene
            pa, pr = env.points(f['p'], f['q']), env.points(f['pref'], f['q'])
            sd = m.sdf(pr[..., :2])
            up, dn = pr[..., 2] - s['top'][:, None], (s['top'] - s['thick'])[:, None] - pr[..., 2]
            gap = torch.maximum(sd, torch.maximum(up, dn)).amin(-1)          # distance of the reference pose to the board (< 0 inside)
            flags['actual'] |= a & m.hits(pa).any(-1)
            flags['reference'] |= a & (gap < 0)
            for k in (1, 2, 3, 5):
                flags[f'reference +{k} mm'] |= a & (gap < k * 1e-3)
            hit = a & (f['contact'] > 2) & (tc < 0)
            i = torch.maximum(sd, torch.maximum(up, dn)).argmin(-1)
            body = torch.where(hit, (i >= nb).float(), body)
            low = torch.where(hit, gap, low)
            pen = torch.where(hit, (f['p'][:, 2] - s['top']), pen)
            tc = torch.where(hit, f['t'], tc)
            force = torch.maximum(force, f['contact'] * a)
            err = torch.maximum(err, (f['p'] - f['pref'])[:, :3].norm(dim=-1) * a)
        # time stamp for the frames
        old = tick
        clock = z()

        def timed(f, a):
            nonlocal clock
            clock = clock + 0.01
            old({**f, 't': clock}, a)
        with torch.inference_mode():
            env.gen.manual_seed(c.seed)
            reason, true, ep = episodes(env, fn, timed)
        strict, anyc = ep['contact_table'] > 2, force > 2
        rows = {}
        flags['predicted (any plan)'] = ep['pred_hit'] > 0
        for k, x in flags.items():
            rows[k] = dict(detected=int((x & strict).sum()), detected_any=int((x & anyc).sum()), false_alarms=int((x & ~anyc).sum()),
                           recall=float((x & strict).sum() / strict.sum().clamp_min(1)), false_rate=float((x & ~anyc).sum() / (~anyc).sum()))
        miss = strict & ~flags['reference']
        res[r] = dict(episodes=N, contact_2N=int(strict.sum()), contact_2N_every_step=int(anyc.sum()), methods=rows,
                      contact_with_fingers=int((strict & (body == 1)).sum()), contact_with_base=int((strict & (body == 0)).sum()),
                      track_err_mm=dict(contact=float(1000 * err[strict].median()), none=float(1000 * err[~anyc].median())),
                      missed_by_reference=[dict(gap_mm=round(1000 * float(low[i]), 2), max_force=round(float(force[i]), 1), time=round(float(tc[i]), 2),
                                                tcp_height_mm=round(1000 * float(pen[i]), 1), reason=REASONS[int(reason[i])]) for i in miss.nonzero()[:, 0].tolist()],
                      missed_by_actual_track_err_mm=[round(1000 * float(x), 1) for x in err[strict & ~flags['actual']]],
                      detected_by_actual_track_err_mm=[round(1000 * float(x), 1) for x in err[strict & flags['actual']]])
        print('RES', r, json.dumps(res[r])[:2500], flush=True)
    save('table', res)


# ------------------------------------------------------------------ 3. hold proxy
CLASSES = ('normal grasp', 'tilted grasp', 'empty closing', 'slipped out', 'dropped', 'knocked away', 'no closing')


WEAK = dict(normal={}, weak=dict(friction=0.02, grip_force=1.0), mid=dict(friction=0.02, grip_force=2.0))       # weak, mid: provoke slipping and dropping


def grasp_collect(kind, seed, back, N):
    """Provoked mix of outcomes. The hold window is opened to 40 mm so that the episodes do not end on the proxy under test."""
    c = make(mode='physics', stage='S5', num_envs=N, seed=seed, open_tol_hi=0.04, max_time=8.0, **WEAK[kind])
    env = GraspEnv(c, DEV, back, record=True)
    env.gen.manual_seed(seed)
    g = torch.Generator(DEV).manual_seed(seed + 1)
    u = lambda lo, hi: lo + (hi - lo) * torch.rand(N, generator=g, device=DEV)
    pick = torch.rand(N, generator=g, device=DEV)
    side, fwd, up, dy, vg = u(-0.035, 0.035) * (pick > 0.25), u(-0.03, 0.03) * (pick > 0.25), u(0., 0.045) * (pick > 0.5), u(-0.7, 0.7) * (pick > 0.6), u(0., 0.3) * (pick > 0.4)
    early = (pick > 0.92)
    fast = u(0.3, 1.7)

    def fn(e):
        e.ir = torch.where(early & (e.t > 0.8), True, e.ir)
        t = E.targets(e, vg=vg, dyaw=dy + 1e-9)
        yg = t['pm'][:, 3]
        t['pm'] = t['pm'].clone()
        wp = torch.stack((torch.cos(yg) * fwd - torch.sin(yg) * side, torch.sin(yg) * fwd + torch.cos(yg) * side, up), -1)
        t['pm'][:, :3] += wp * (e.grip.state == OPEN)[:, None]
        t['Te'] = torch.minimum(t['Te'], fast)
        return e.planner.plan(*e.ref, t)
    dop, st, held, live, lift, tilt, moved = [], [], [], [], [], [], []

    def tick(f, a):
        s = env.scene
        dop.append((G.opening(f['q'].mean(-1)) - s['d']).cpu())
        st.append(f['state'].cpu())
        live.append(a.cpu())
        held.append(f['held'].cpu())
        lift.append((f['obj'][:, 2] - s['h'] / 2 - s['top']).cpu())
        tilt.append(torch.arccos(f['axis'][:, 2].clamp(-1, 1)).cpu())
        moved.append((f['obj'][:, :2] - s['obj'][:, :2]).norm(dim=-1).cpu())
    with torch.inference_mode():
        reason, true, ep = episodes(env, fn, tick)
    X = {k: torch.stack(v, 1) for k, v in dict(dop=dop, st=st, held=held, live=live, lift=lift, tilt=tilt, moved=moved).items()}
    return X


def classify(X):
    """Outcome class from simulator truth at the end of the episode."""
    N, K = X['live'].shape
    last = (X['live'].long() * torch.arange(1, K + 1)).amax(1).clamp_min(1) - 1
    ar = torch.arange(N)
    held = X['held'] & X['live']
    w = 10
    run = torch.nn.functional.max_pool1d(-torch.nn.functional.max_pool1d(-held.float()[:, None], w, 1), 1)[:, 0]     # held for 0.1 s
    ever = run.amax(1) > 0.5
    # held at the end: a majority of the last 0.2 s, robust against single contact dropouts
    tail = torch.stack([held[ar, (last - i).clamp_min(0)] for i in range(20)], 1).float().mean(1) > 0.5
    hold_tilt = torch.where(held, X['tilt'], torch.nan).nanquantile(0.9, dim=1).nan_to_num(0.)
    lifted = (torch.where(held, X['lift'], -9.)).amax(1) > 0.02
    closed = ((X['st'] == HOLDING) & X['live']).any(1)
    moved = (X['moved'][ar, last] > 0.02) | (X['tilt'][ar, last] > 0.5)
    cls = torch.full((N,), 6)
    cls[closed & ~ever & ~moved] = 2
    cls[~ever & moved] = 5
    cls[ever & ~tail & ~lifted] = 3
    cls[ever & ~tail & lifted] = 4
    cls[ever & tail & (hold_tilt <= 0.15)] = 0
    cls[ever & tail & (hold_tilt > 0.15)] = 1
    return cls, last


def proxy_end(X, last, lo, hi):
    """Hold proxy at the end of the episode: HOLDING and the opening inside the window for the last 0.1 s."""
    fit = (X['st'] == HOLDING) & (X['dop'] > -lo) & (X['dop'] < hi)
    ar = torch.arange(len(last))
    end = torch.stack([fit[ar, (last - i).clamp_min(0)] for i in range(10)], 1).all(1)
    fit = fit & X['live']
    any_ = (-torch.nn.functional.max_pool1d(-fit.float()[:, None], 10, 1))[:, 0].amax(1) > 0.5
    return end, any_


def grasp(part):
    N = 1024
    c = make(mode='physics', stage='S5', num_envs=N, seed=61000, **WEAK[part])
    back = physics(c)
    sets = {}
    for name, seeds in (('calibration', (61000, 61001)), ('test', (62000, 62001))):
        Xs = [grasp_collect(part, s, back, N) for s in seeds]
        sets[name] = Xs
    torch.save(sets, OUT / f'grasp_{part}.pt')
    print('RES', {n: [torch.bincount(classify(X)[0], minlength=7).tolist() for X in Xs] for n, Xs in sets.items()}, flush=True)


def grasp_report():
    data = [torch.load(OUT / f'grasp_{p}.pt') for p in WEAK]
    C = {n: [(X, *classify(X)) for d in data for X in d[n]] for n in ('calibration', 'test')}

    def table_(split, lo, hi):
        m = torch.zeros(7, 3, dtype=torch.long)
        for X, cls, last in C[split]:
            end, any_ = proxy_end(X, last, lo, hi)
            for k in range(7):
                s = cls == k
                m[k] += torch.tensor([int(s.sum()), int((s & end).sum()), int((s & any_).sum())])
        return m
    good = lambda m: (m[:2, 1].sum() / m[:2, 0].sum(), m[2:, 1].sum() / m[2:, 0].sum())
    sweep = []
    for hi in (0.004, 0.006, 0.008, 0.010, 0.012, 0.014, 0.016, 0.020, 0.025, 0.03):
        for lo in (0.004, 0.006, 0.010):
            t, f = good(table_('calibration', lo, hi))
            sweep.append(dict(lo=lo, hi=hi, true_positive=float(t), false_positive=float(f)))
    best = max(sweep, key=lambda r: r['true_positive'] - r['false_positive'])
    out = dict(classes=CLASSES, sweep_calibration=sweep, best_calibration=best, test={})
    for n, (lo, hi) in {'stage 1 (6/6 mm)': (.006, .006), 'chosen': (best['lo'], best['hi']), 'config default': (make().open_tol, make().open_tol_hi)}.items():
        m = table_('test', lo, hi)
        out['test'][n] = dict(lo=lo, hi=hi, rows={CLASSES[k]: dict(n=int(m[k, 0]), held_at_end=int(m[k, 1]), held_at_any_time=int(m[k, 2])) for k in range(7)},
                              true_positive=float(good(m)[0]), false_positive=float(good(m)[1]))
    q = lambda x: [round(1000 * float(v), 1) for v in x.quantile(torch.tensor([0., .05, .5, .95, 1.]))] if len(x) else []
    ends = {CLASSES[k]: q(torch.cat([X['dop'][torch.arange(len(l)), l][(cls == k) & (X['st'][torch.arange(len(l)), l] == HOLDING)] for X, cls, l in C['calibration']])) for k in range(6)}
    out['opening_minus_diameter_mm_at_end_min_5_50_95_max'] = ends
    save('grasp', out)
    print(json.dumps(out, indent=0)[:6000])


# ------------------------------------------------------------------ 4. jerk from the measured velocity
def jerk():
    N = 512
    c = make(mode='physics', stage='S5', num_envs=N, seed=63000)
    back = physics(c)
    env = GraspEnv(c, DEV, back, record=True)
    z = torch.zeros(N, 4, device=DEV)
    res = {}
    with torch.inference_mode():
        # PhysX velocity noise: hold still away from the table
        p0 = env.ref[0].clone()
        p0[:, 2] += 0.4
        back.reset(torch.ones(N, dtype=torch.bool, device=DEV), p0, z, env.scene)
        rest = []
        for i in range(200):
            back.advance(p0, z, z, torch.full((N,), G.TRAVEL, device=DEV))
            rest.append(back.v.clone())
        rest = torch.stack(rest, 1)[:, 50:]
        res['velocity noise at rest (std x, y, z, yaw)'] = rest.std((0, 1)).tolist()
        res['largest lane offset at rest'] = rest.mean(1).abs().amax(0).tolist()
        # known motion: smooth plans without replanning, free space, reference jerk = analytic
        a = 2 * torch.rand(N, 11, device=DEV, generator=torch.Generator(DEV).manual_seed(1)) - 1
        e1 = make(method='D1', num_envs=N)
        plan = env.planner.plan(p0, z, z, decode(e1, a, p0, env.grip.state, p0[:, :3] + 0.3 * a[:, :3], p0[:, 3]))
        ok = plan['ratio'] <= 1
        K = 200
        t = (torch.arange(1, K + 1, device=DEV) * c.tick)[None].expand(N, K)
        P, V, A, J = Planner.sample(plan, t)
        live = (t <= (plan['T1'] + plan['T2'])[:, None]) & ok[:, None]
        back.reset(torch.ones(N, dtype=torch.bool, device=DEV), p0, z, env.scene)
        vm, pm = [], []
        for i in range(K):
            back.advance(P[:, i], V[:, i], A[:, i], torch.full((N,), G.TRAVEL, device=DEV))
            vm.append(back.v.clone())
            pm.append(back.p.clone())
        vm, pm = torch.stack(vm, 1), torch.stack(pm, 1)
        # keep windows away from the waypoint, where the analytic jerk itself jumps
        rows = []
        for src, x, d in (('analytic velocity', V, 2), ('PhysX velocity', vm, 2), ('PhysX position', pm, 3)):
            for w in (9, 15, 25, 35, 51):
                for o in (2, 3, 4):
                    if o < d:
                        continue
                    est, m = savgol(x, c.tick, w, o, d), w // 2
                    ref = J[:, m:K - m]
                    full = live.unfold(1, w, 1).all(-1)
                    tc = t[:, m:K - m]
                    smooth = full & ((tc - plan['T1'][:, None]).abs() > (m + 1) * c.tick)
                    e = est - ref
                    rms = lambda y, k, mask: float((y[..., k].square().sum(-1)[mask]).mean().sqrt())
                    tr, yw = slice(0, 3), slice(3, 4)
                    I = lambda y, k: (y[..., k].square().sum(-1) * full).sum(1)
                    good = full.sum(1) > 20
                    rows.append(dict(source=src, window=w, order=o, error_rms=rms(e, tr, smooth), error_yaw_rms=rms(e, yw, smooth), true_rms=rms(ref, tr, smooth), true_yaw_rms=rms(ref, yw, smooth),
                                     integral_ratio=float((I(est, tr)[good] / I(ref, tr)[good].clamp_min(1e-6)).median()), integral_ratio_yaw=float((I(est, yw)[good] / I(ref, yw)[good].clamp_min(1e-6)).median())))
        res['rows'] = rows
        # whole episodes of the baseline: free phase, estimate against the reference jerk
        k = E.rollout(env, E.scripted)
        res['scripted episodes'] = {n: float(k[n].median()) for n in ('jact_free_int', 'jact_free_rms', 'jact_free_max', 'jact_int', 'jact_max', 'jact_yaw_free_rms', 'jact_yaw_rms', 'jerk_int', 'jerk_max', 'jerk_yaw_int', 'jerk_act_int')}
    save('jerk', res)
    for r in rows:
        print('RES', r['source'], r['window'], r['order'], *(f'{r[k]:.3f}' for k in ('error_rms', 'true_rms', 'integral_ratio', 'error_yaw_rms', 'true_yaw_rms', 'integral_ratio_yaw')), flush=True)
    print('RES', {k: v for k, v in res.items() if k != 'rows'}, flush=True)


# ------------------------------------------------------------------ 5. duration stretching
def limits(n=8192):
    out = {}
    g = torch.Generator(DEV).manual_seed(3)
    with torch.inference_mode():
        for task in ('T0', 'T1', 'T2', 'T3', 'T5'):
            for method in ('D0', 'D05', 'D1'):
                c = make(**TASKS[task], method=method, num_envs=n, seed=64000)
                e = GraspEnv(c, DEV)
                for state in (OPEN, CLOSING, HOLDING):
                    e.grip.state[:] = state
                    a = (0.6 * torch.randn(n, c.act_dim, device=DEV, generator=g))
                    ref = e.ref
                    pl = e.make_plan(a)
                    T1, T2 = pl['T1'], pl['T2']
                    K = 1000
                    u = torch.linspace(0, 1, K, device=DEV)[None]
                    dense = torch.zeros(n, 3, device=DEV)
                    for co, T in ((pl['c1'], T1), (pl['c2'], T2)):
                        for i in range(0, n, 2048):
                            s = poly(co[i:i + 2048], u * T[i:i + 2048, None])
                            r = torch.stack([(group_norms(s[k + 1]) / e.planner.lim[k]).amax((1, 2)) for k in range(3)], -1)
                            dense[i:i + 2048] = torch.maximum(dense[i:i + 2048], r)
                    zero = torch.zeros(n, 1, device=DEV)
                    s0 = Planner.sample(pl, zero)
                    L, R, Z = poly(pl['c1'], T1[:, None]), poly(pl['c2'], zero), poly(pl['c2'], T2[:, None])
                    two = ~pl['single']
                    mx = lambda x: float(x.abs().max()) if x.numel() else 0.
                    feas = pl['ratio'] <= 1
                    f = lambda x: float(x.float().mean())
                    out[f'{task} {method} {("OPEN", "CLOSING", "HOLDING")[state]}'] = dict(
                        start_error=[mx(s0[k][:, 0] - ref[k]) for k in range(3)], waypoint_error=mx((L[0][:, 0] - pl['pm'])[two]),
                        c2_error=[mx((L[k] - R[k])[two]) for k in range(3)], end_error=[mx(Z[0][:, 0] - pl['pe']), mx(Z[1]), mx(Z[2])],
                        raw_violation=f(pl['raw_ratio'] > 1), infeasible=f(~feas), infeasible_ratio_median_max=[float(x) for x in pl['ratio'][~feas].quantile(torch.tensor([.5, 1.], device=DEV))] if (~feas).any() else [],
                        infeasible_by_order=[f(pl['orders'][:, k] > 1) for k in range(3)],
                        between_samples=f(feas & (dense.amax(-1) > 1)), between_samples_max=float(dense[feas].max()), between_samples_over_2pct=f(feas & (dense.amax(-1) > 1.02)),
                        corrected=f(pl['corrected']), correction_median=float(pl['correction'].median()), correction_max=float(pl['correction'].max()),
                        at_t_max=f((T1 >= c.t_max - 1e-4) | (T2 >= c.t_max - 1e-4)))
    save('limits', out)
    for k, r in out.items():
        print('RES', k, f"raw {r['raw_violation']:.3f} infeasible {r['infeasible']:.4f} {['%.2f' % x for x in r['infeasible_ratio_median_max']]} orders {['%.4f' % x for x in r['infeasible_by_order']]} between {r['between_samples']:.3f} max {r['between_samples_max']:.3f} >2% {r['between_samples_over_2pct']:.4f} "
              f"corr {r['corrected']:.2f} med {r['correction_median']:.2f} max {r['correction_max']:.1f} tmax {r['at_t_max']:.3f} C2 {['%.0e' % x for x in r['c2_error']]} wp {r['waypoint_error']:.0e} start {['%.0e' % x for x in r['start_error']]}")


# ------------------------------------------------------------------ 9. speed at the waypoint
def vg():
    v = torch.tensor([0., .05, .1, .15, .2, .25, .3, .4], device=DEV)
    N = 256 * len(v)
    c = make(mode='physics', stage='S5', num_envs=N, seed=65000)
    env = GraspEnv(c, DEV, physics(c), record=True)
    lane = v.repeat_interleave(256)
    with torch.inference_mode():
        k = E.rollout(env, lambda e: E.scripted(e, vg=lane))
    rows = []
    for i, x in enumerate(v.tolist()):
        s = E.summarize({q: y[i * 256:(i + 1) * 256] for q, y in k.items()})
        rows.append(dict(vg=x, **{q: s[q] for q in ('success_true', 'success_proxy', 'table', 'knocked', 'timeout', 'excess_rate', 'excess_max', 'v_at_ir_ok', 'v_at_hold_ok', 'close_move_ok', 'ir_to_hold_ok', 'slip_obj_ok', 'tilt_ok', 'jerk_int_ok', 'jerk_max_ok', 'time_ok', 'viol_rate')}))
        print('RES', {q: round(y, 3) for q, y in rows[-1].items()}, flush=True)
    save('vg', rows)


# ------------------------------------------------------------------ 8. T0..T6
def tune(n=512):
    """Baseline settings per condition (geometric, separate seed), chosen by the discounted reward the policies maximise."""
    res = {}
    for t in TASKS:
        env = GraspEnv(make(**TASKS[t], num_envs=n, seed=74000), DEV, record=True)
        rows = []
        for eta in (1.2, 1.8, 2.6, 3.4):
            for v in (0., 0.1):
                env.gen.manual_seed(74000)
                with torch.inference_mode():
                    s = E.summarize(E.rollout(env, lambda e: E.scripted(e, eta0=eta, t_exit=eta * 1.7 / 1.8, vg=v)))
                rows.append(dict(eta0=eta, t_exit=eta * 1.7 / 1.8, vg=v, **{q: s[q] for q in ('discounted', 'success_true', 'jerk_int_ok', 'excess_rate', 'time_ok')}))
        best = max(rows, key=lambda r: r['discounted'])
        res[t] = dict(best={k: best[k] for k in ('eta0', 't_exit', 'vg')}, rows=rows)
        print('RES', t, best, flush=True)
    save('tune', res)


def tasks(runs, n, names=None, out='tasks'):
    """Policies without the exit observation are not applicable to T4 and T5 (they cannot know the demand)."""
    first = make(mode='physics', stage='S5', num_envs=n, seed=70000)
    back, res = physics(first), {}
    for t in names or TASKS:
        for r in ['scripted', 'scripted tuned'] + runs:
            c = cfg_of(r, **TASKS[t], mode='physics', num_envs=n, seed=70000)
            c = replace(c, table_proxy='reference', open_tol_hi=make().open_tol_hi)
            if TASKS[t]['exit_mode'] == 'region' and not r.startswith('scripted') and not c.obs_exit:
                res[f'{t} {r}'] = 'not applicable: the policy does not observe the demanded exit'
                continue
            env = GraspEnv(c, DEV, back, record=True)
            env.gen.manual_seed(c.seed)
            with torch.inference_mode():
                k = E.rollout(env, policy(r, env, c, t))
            good = k['start_ok'] > 0                                        # unrecoverable starts are counted apart
            s = E.summarize({q: y[good] for q, y in k.items()})
            res[f'{t} {r}'] = s
            print('RES', t, r, ' '.join(f'{q} {s[q]:.3f}' for q in ('success_true', 'success_proxy', 'table', 'contact_table', 'knocked', 'timeout', 'excess_rate', 'excess_max', 'viol_rate', 'corrected_rate', 'time_ok', 'jerk_int_ok', 'jerk_dimless_ok', 'jact_rms_ok', 'reject', 'sim_fault')), 'bad starts', int((~good).sum()), flush=True)
    save(out, res)


# ------------------------------------------------------------------ 11. initial speed x direction
SPEEDS = ((0., 0.), (0., .1), (.1, .2), (.2, .3), (.3, .4), (.4, .5))
DIRS = ((0., 30.), (30., 60.), (60., 90.), (90., 120.), (120., 180.))


def cells(env, per):
    v = torch.tensor([s for s in SPEEDS for _ in DIRS for _ in range(per)], device=DEV)
    d = torch.tensor([x for _ in SPEEDS for x in DIRS for _ in range(per)], device=DEV)
    env.cell = dict(v=v, dir=d)


HEAT = ('success_true', 'success_proxy', 'jerk_int', 'jerk_max', 'excess_rate', 'excess_max', 'contact_any', 'time', 'corrected_rate', 'reject', 'knocked', 'timeout', 'table', 'jact_rms_ok', 'exec_viol_rate')
ISO = dict(stage='S5', v0_range=(0., 0.), v0_z=0., w0_range=(0., 0.), a0_range=(0., 0.), alpha0_range=(0., 0.), obj_corner=0., exit_mode='free')


def heat(runs, per=128, seeds=(71000, 71001), out='heat'):
    """Only the horizontal initial velocity differs between the cells (no yaw rate, vertical speed or acceleration)."""
    N = per * len(SPEEDS) * len(DIRS)
    back, res = physics(make(mode='physics', stage='S5', num_envs=N, seed=71000)), {}
    for r in ['scripted', 'scripted tuned'] + runs:
        c = replace(cfg_of(r, mode='physics', num_envs=N, seed=71000, **ISO), table_proxy='reference', open_tol_hi=make().open_tol_hi)
        env = GraspEnv(c, DEV, back, record=True)
        cells(env, per)
        ks = []
        with torch.inference_mode():
            fn = policy(r, env, c)
            for s in seeds:
                env.gen.manual_seed(s)
                ks.append(E.rollout(env, fn))
        cell = torch.arange(N, device=DEV) // per
        k = {q: torch.cat([x[q] for x in ks]) for q in ks[0]}
        cell, good = cell.repeat(len(seeds)), k['start_ok'] > 0
        m = []
        for i in range(len(SPEEDS) * len(DIRS)):
            sel = (cell == i) & good
            s = E.summarize({q: y[sel] for q, y in k.items()})
            m.append({**{q: s[q] for q in HEAT}, 'n': int(sel.sum()), 'jerk_int_ok': s['jerk_int_ok'], 'jerk_max_ok': s['jerk_max_ok'], 'time_ok': s['time_ok'], 'bad_starts': int(((cell == i) & ~good).sum())})
        res[r] = m
        g = lambda q: [[round(m[i * len(DIRS) + j][q], 3) for j in range(len(DIRS))] for i in range(len(SPEEDS))]
        for q in ('success_true', 'jerk_int_ok', 'excess_rate', 'contact_any', 'reject', 'n'):
            print('RES', r, q, g(q), flush=True)
    save(out, dict(speeds=SPEEDS, dirs=DIRS, runs=res))


def yaw(per=64, offs=(-60, -30, 0, 30, 60), vgs=(0., 0.1)):
    """The same starts with different approach yaws (offset from the bearing, sign: towards the side of the initial velocity)."""
    N = per * len(SPEEDS) * len(DIRS)
    c = make(mode='physics', num_envs=N, seed=72000, **ISO)
    env = GraspEnv(c, DEV, physics(c), record=True)
    cells(env, per)
    res, S = [], {}
    with torch.inference_mode():
        for v in vgs:
            for o in offs:
                env.gen.manual_seed(c.seed)
                env.reset(torch.ones(N, dtype=torch.bool, device=DEV))      # look at the starts first, then draw the same again
                to = env.grasp_p[:, :2] - env.ref[0][:, :2]
                cr = to[:, 0] * env.ref[1][:, 1] - to[:, 1] * env.ref[1][:, 0]
                sg = torch.where(cr >= 0, 1., -1.)
                env.gen.manual_seed(c.seed)
                k = E.rollout(env, lambda e: E.scripted(e, vg=v, dyaw=sg * o * math.pi / 180 + 1e-9))
                S[(v, o)] = (k['true_success'] > 0, k['jerk_int'], k['excess_max'], k['time'])
                print('RES', v, o, float(S[(v, o)][0].float().mean()), flush=True)
    cell = torch.arange(N, device=DEV) // per
    for v in vgs:
        ok = torch.stack([S[(v, o)][0] for o in offs], 1)
        cost = torch.stack([torch.where(S[(v, o)][0], S[(v, o)][1], 1e9) for o in offs], 1)
        best = cost.argmin(1)
        z = offs.index(0)
        for i in range(len(SPEEDS) * len(DIRS)):
            s = cell == i
            both = s & ok[:, z]
            res.append(dict(vg=v, speed=SPEEDS[i // len(DIRS)], dir=DIRS[i % len(DIRS)], success_by_offset=[float(ok[s, j].float().mean()) for j in range(len(offs))],
                            any_success=float(ok[s].any(1).float().mean()), jerk_bearing=float(cost[both, z].median()) if both.any() else None, jerk_best=float(cost[both].amin(1).median()) if both.any() else None,
                            best_share=[float((best[s & ok.any(1)] == j).float().mean()) for j in range(len(offs))]))
    save('yaw', dict(offsets_deg=offs, rows=res))
    for r in res:
        print('RES', r['vg'], r['speed'], r['dir'], 'succ', [round(x, 2) for x in r['success_by_offset']], 'any', round(r['any_success'], 2), 'jerk', r['jerk_bearing'] and round(r['jerk_bearing'], 1), r['jerk_best'] and round(r['jerk_best'], 1), 'best', [round(x, 2) for x in r['best_share']], flush=True)


# ------------------------------------------------------------------ figures
def plots():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
    lab = lambda r: r.replace('results/', '').replace('stage2/', '')
    for f in sorted(OUT.glob('heat*.json')):
        d = json.load(open(f))
        runs, S, D = d['runs'], d['speeds'], d['dirs']
        items = (('success_true', 'true success [%]', 100, 'Blues', (0, 100)), ('success_proxy', 'proxy success [%]', 100, 'Blues', (0, 100)), ('contact_any', 'table contact [%]', 100, 'Oranges', (0, 10)),
                 ('excess_rate', 'excess depth > 1 mm [%]', 100, 'Oranges', (0, 100)), ('excess_max', 'largest excess, mean [mm]', 1000, 'Oranges', (0, 60)), ('jerk_int_ok', 'squared jerk integral [m2/s5]', 1, 'Oranges', (2, 14)),
                 ('jerk_max_ok', 'largest jerk [m/s3]', 1, 'Oranges', (2, 6)), ('time_ok', 'time [s]', 1, 'Oranges', (2.5, 6)), ('corrected_rate', 'plans with stretched time [%]', 100, 'Oranges', (0, 100)))
        fig, ax = plt.subplots(len(items), len(runs), figsize=(2.9 * len(runs) + 1, 2.5 * len(items)), squeeze=False)
        for j, (r, m) in enumerate(runs.items()):
            for i, (k, t, sc, cm, lim) in enumerate(items):
                x = np.array([c[k] if c[k] is not None else np.nan for c in m], float).reshape(len(S), len(D)) * sc
                a = ax[i, j]
                a.imshow(x, cmap=cm, vmin=lim[0], vmax=lim[1], aspect='auto')
                for (u, v), y in np.ndenumerate(x):
                    a.text(v, u, '-' if np.isnan(y) else f'{y:.0f}' if sc == 100 or abs(y) >= 10 else f'{y:.1f}', ha='center', va='center', color='white' if (y - lim[0]) / (lim[1] - lim[0]) > 0.6 else 'black', fontsize=8)
                a.set_xticks(range(len(D)), [f'{p:.0f}-{q:.0f}' for p, q in D] if i == len(items) - 1 else [], fontsize=7)
                a.set_yticks(range(len(S)), [f'{p:.1f}-{q:.1f}' if q else '0' for p, q in S] if j == 0 else [], fontsize=7)
                a.set_title((lab(r) + '\n' if i == 0 else '') + t, fontsize=8)
                if j == 0:
                    a.set_ylabel('initial speed [m/s]', fontsize=7)
                if i == len(items) - 1:
                    a.set_xlabel('velocity to object direction [deg]', fontsize=7)
        fig.tight_layout()
        fig.savefig(f.with_suffix('.png'), dpi=100)
        plt.close(fig)
        print(f.with_suffix('.png'))


# ------------------------------------------------------------------ 14. solver settings against speed and grasp quality
def speed(over):
    import time
    c = make(mode='physics', stage='S5', seed=73000, **{'num_envs': 4096, **over})
    back = physics(c)
    env = GraspEnv(c, DEV, back)
    with torch.inference_mode():
        a = lambda: 0.6 * torch.randn(env.N, c.act_dim, device=DEV)
        for _ in range(5):
            env.step(a())
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(30):
            env.step(a())
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t) / 30
        mem = torch.cuda.mem_get_info()
        env = GraspEnv(c, DEV, back, record=True)
        k = E.rollout(env, lambda e: E.scripted(e, vg=0.1))
        s = E.summarize(k)
    r = dict(over=over, num_envs=env.N, step_ms=1000 * dt, policy_steps_per_s=env.N / dt, gpu_mem_gb=(mem[1] - mem[0]) / 2 ** 30,
             **{q: s[q] for q in ('success_true', 'success_proxy', 'knocked', 'true_drop', 'slip_obj_ok', 'tilt_ok', 'track_err_ok', 'v_at_ir_ok', 'ir_to_hold_ok', 'contact_any', 'sim_fault', 'timeout')})
    open(OUT / 'speed.jsonl', 'a').write(json.dumps(r) + '\n')
    print('RES', json.dumps(r), flush=True)


def starts():
    """One start of the simulator with the drop test only (results/sim_events.jsonl)."""
    physics(make(mode='physics', stage='S5', **parse_set(sys.argv[sys.argv.index('--set') + 1:])))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('what')
    ap.add_argument('--runs', nargs='*', default=[])
    ap.add_argument('--part', default='normal')
    ap.add_argument('--episodes', type=int, default=1024)
    ap.add_argument('--tasks', nargs='*')
    ap.add_argument('--out')
    ap.add_argument('--set', nargs='*')
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    {'table': lambda: table(a.runs), 'grasp': lambda: grasp(a.part), 'grasp_report': grasp_report, 'tune': tune, 'jerk': jerk, 'limits': limits, 'vg': vg,
     'tasks': lambda: tasks(a.runs, a.episodes, a.tasks, a.out or 'tasks'), 'speed': lambda: speed(parse_set(a.set)), 'starts': starts, 'plots': plots, 'heat': lambda: heat(a.runs, out=a.out or 'heat'), 'yaw': yaw}[a.what]()
    sys.stdout.flush()
    if 'sim' in sys.modules and sys.modules['sim']._app is not None:
        os._exit(0)
