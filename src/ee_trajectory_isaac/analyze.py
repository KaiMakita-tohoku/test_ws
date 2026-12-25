"""Stage 2 diagnostics (no learning). Each command is one process and writes results/stage2/<command>*.json.

  python analyze.py table      contact detection of the proxies on the 51 contacts of stage 1 (physics)
  python analyze.py grasp      confusion matrices of the hold proxy, thresholds chosen on other episodes (physics)
  python analyze.py jerk       accuracy of the Savitzky-Golay jerk (analytic trajectories, PhysX noise)
  python analyze.py limits     duration stretching: boundary states, limits between the samples, infeasible plans
  python analyze.py vg         grasping while moving: speed at the waypoint against success (physics)
  python analyze.py tune       settings of the tuned baseline (geometric)
  python analyze.py tasks      T0..T6 for the baseline and stored policies (physics), --runs ...
  python analyze.py heat       initial speed x direction maps (physics), --runs ...
  python analyze.py yaw        the same starts with different grasp yaws (physics, diagnosis only), then yaw_report
  python analyze.py jerk_contact   the same filter during the grasp contact (800 Hz physics)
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
from config import TASKS, make, parse_set, replace, run_info
from env import REASONS, GraspEnv
from trajectory import CLOSING, HOLDING, OPEN, Planner, decode, group_norms, jerk_integral, poly, savgol

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results/stage2'
STAGE1 = dict(table_proxy='actual', open_tol_hi=0.006)
DEV = 'cuda:0'


def save(name, x):
    OUT.mkdir(parents=True, exist_ok=True)
    x = dict(run=run_info(), **x) if isinstance(x, dict) else dict(run=run_info(), rows=x)
    json.dump(x, open(OUT / f'{name}.json', 'w'), indent=1)
    print('->', OUT / f'{name}.json', flush=True)


def physics(c):
    import sim
    return sim.PhysicsBackend(c)


def policy(run, env, c, task='T2'):
    """'scripted', 'scripted tuned' (settings of tune.json for the condition) or a run directory -> plan function."""
    if run == 'scripted':
        return E.scripted
    if run == 'scripted brake':                                             # stops first, then the plain baseline
        return E._brake_first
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
# weak: slips while closing or lifting; pull: a downward force on the held object tears it out during the exit
WEAK = dict(normal={}, weak=dict(friction=0.02, grip_force=1.0), mid=dict(friction=0.02, grip_force=2.0), pull={})
SEP = 0.08                                                                  # centre distance object - TCP beyond which the object has left the gripper


def grasp_collect(kind, seed, back, N):
    """Provoked mix of outcomes. Every episode runs on (no end by success or by the proxy under test), 8 s."""
    c = make(mode='physics', stage='S5', num_envs=N, seed=seed, open_tol=1., open_tol_hi=1., hold_time=99., max_time=8.0, **WEAK[kind])
    env = GraspEnv(c, DEV, back, record=True)
    env.gen.manual_seed(seed)
    g = torch.Generator(DEV).manual_seed(seed + 1)
    u = lambda lo, hi: lo + (hi - lo) * torch.rand(N, generator=g, device=DEV)
    pick = torch.rand(N, generator=g, device=DEV) if kind != 'pull' else torch.zeros(N, device=DEV)
    side, fwd, up, dy, vg = u(-0.035, 0.035) * (pick > 0.25), u(-0.03, 0.03) * (pick > 0.25), u(0., 0.045) * (pick > 0.5), u(-0.7, 0.7) * (pick > 0.6), u(0., 0.3) * (pick > 0.4)
    early, fast, wait, force = (pick > 0.92), u(0.3, 1.7), u(0.1, 1.5), u(5., 60.)

    def fn(e):
        if kind == 'pull':
            on = (e.first_hold > 0) & (e.t > e.first_hold + wait) & (e.t < e.first_hold + wait + 0.4)
            f = torch.zeros(N, 1, 3, device=DEV)
            f[:, 0, 2] = -force * on
            back.object.permanent_wrench_composer.set_forces_and_torques_index(forces=f, torques=f * 0, env_ids=torch.arange(N, device=DEV, dtype=torch.int32), is_global=True)
        e.ir = torch.where(early & (e.t > 0.8), True, e.ir)
        t = E.targets(e, vg=vg, dyaw=dy + 1e-9)
        yg = t['pm'][:, 3]
        t['pm'] = t['pm'].clone()
        wp = torch.stack((torch.cos(yg) * fwd - torch.sin(yg) * side, torch.sin(yg) * fwd + torch.cos(yg) * side, up), -1)
        t['pm'][:, :3] += wp * (e.grip.state == OPEN)[:, None]
        t['Te'] = torch.minimum(t['Te'], fast)
        return e.planner.plan(*e.ref, t)
    X = {k: [] for k in ('dop', 'st', 'held', 'live', 'lift', 'tilt', 'moved', 'dist')}

    def tick(f, a):
        s = env.scene
        for k, x in dict(dop=G.opening(f['q'].mean(-1)) - s['d'], st=f['state'], live=a, held=f['held'], lift=f['obj'][:, 2] - s['h'] / 2 - s['top'], tilt=torch.arccos(f['axis'][:, 2].clamp(-1, 1)),
                         moved=(f['obj'][:, :2] - s['obj'][:, :2]).norm(dim=-1), dist=(f['obj'] - f['p'][:, :3]).norm(dim=-1)).items():
            X[k].append(x.cpu())
    with torch.inference_mode():
        episodes(env, fn, tick)
    return {k: torch.stack(v, 1) for k, v in X.items()}


def runs_of(x, w):
    """[N, K] bool -> [N, K]: true for the last w ticks."""
    y = torch.nn.functional.pad(x.float(), (w - 1, 0))[:, None]
    return -torch.nn.functional.max_pool1d(-y, w, 1)[:, 0] > 0.5


def classify(X):
    """Outcome from simulator truth. Loss = the object has left the gripper (distance), not a flickering contact: a tilted
    object swings between the fingers and breaks the velocity condition of the strict hold without being lost."""
    N, K = X['live'].shape
    last = (X['live'].long() * torch.arange(1, K + 1)).amax(1).clamp_min(1) - 1
    ar = torch.arange(N)
    held = X['held'] & X['live']
    ever = runs_of(held, 10).any(1)
    gone = X['dist'][ar, last] > SEP
    inside = held & (X['dist'] < SEP)
    tilt = torch.where(inside, X['tilt'], torch.nan).nanquantile(0.9, dim=1).nan_to_num(0.)
    lifted = torch.where(inside, X['lift'], -9.).amax(1) > 0.02
    closed = ((X['st'] == HOLDING) & X['live']).any(1)
    moved = (X['moved'][ar, last] > 0.02) | (X['tilt'][ar, last] > 0.5)
    cls = torch.full((N,), 6)
    cls[closed & ~ever & ~moved] = 2
    cls[~ever & moved] = 5
    cls[ever & gone & ~lifted] = 3
    cls[ever & gone & lifted] = 4
    cls[ever & ~gone & (tilt <= 0.15)] = 0
    cls[ever & ~gone & (tilt > 0.15)] = 1
    return cls, last


def grasp(part):
    N = 1024
    back = physics(make(mode='physics', stage='S5', num_envs=N, seed=61000, **WEAK[part]))
    sets = {name: [grasp_collect(part, s, back, N) for s in seeds] for name, seeds in (('calibration', (61000, 61001)), ('test', (62000, 62001)))}
    torch.save(sets, OUT / f'grasp_{part}.pt')
    print('RES', {n: [torch.bincount(classify(X)[0], minlength=7).tolist() for X in Xs] for n, Xs in sets.items()}, flush=True)


def grasp_report():
    data = [torch.load(OUT / f'grasp_{p}.pt') for p in WEAK]
    C = {n: [(X, *classify(X)) for d in data for X in d[n]] for n in ('calibration', 'test')}
    fits = lambda X, lo, hi: (X['st'] == HOLDING) & (X['dop'] > -lo) & (X['dop'] < hi) & X['live']

    def matrix(split, lo, hi):
        """rows: class; n, proxy hold at the end of the episode, proxy hold (0.1 s) at any time"""
        m = torch.zeros(7, 3, dtype=torch.long)
        for X, cls, last in C[split]:
            r = runs_of(fits(X, lo, hi), 10)
            end, any_ = r[torch.arange(len(last)), last], r.any(1)
            for k in range(7):
                q = cls == k
                m[k] += torch.tensor([int(q.sum()), int((q & end).sum()), int((q & any_).sum())])
        return m
    good = lambda m: (float(m[:2, 1].sum() / m[:2, 0].sum()), float(m[2:, 1].sum() / m[2:, 0].sum()))
    sweep = [dict(lo=lo, hi=hi, true_positive=good(m)[0], false_positive=good(m)[1]) for hi in (0.004, 0.006, 0.008, 0.010, 0.012, 0.016, 0.020, 0.030) for lo in (0.004, 0.006, 0.010)
             for m in (matrix('calibration', lo, hi),)]
    best = max(sweep, key=lambda r: (round(r['true_positive'] - r['false_positive'], 4), -r['hi']))
    out = dict(classes=CLASSES, separation=SEP, sweep_calibration=sweep, best_calibration=best, test={}, success_delay={})
    c = make()
    for n, (lo, hi) in {'stage 1 (-6/+6 mm)': (.006, .006), 'config': (c.open_tol, c.open_tol_hi)}.items():
        m = matrix('test', lo, hi)
        out['test'][n] = dict(lo=lo, hi=hi, true_positive=good(m)[0], false_positive=good(m)[1],
                              rows={CLASSES[k]: dict(n=int(m[k, 0]), proxy_hold_at_end=int(m[k, 1]), proxy_hold_at_any_time=int(m[k, 2])) for k in range(7)})
    # when is a loss noticed, and what does a longer required hold buy? loss: distance > SEP after a true hold
    lag, rows = [], {h: [0, 0, 0] for h in (0.1, 0.3, 0.5, 0.8, 1.2, 2.0)}
    for X, cls, last in C['test']:
        f = fits(X, c.open_tol, c.open_tol_hi)
        lost = (X['dist'] > SEP) & X['live'] & (runs_of(X['held'], 10).cumsum(1) > 0)
        i = ((cls == 3) | (cls == 4)) & lost.any(1)
        t_loss = lost.float().argmax(1)
        K = f.shape[1]
        t_off = torch.where(f, torch.arange(K), -1).amax(1) + 1              # first tick after the last fitting one
        lag.append((t_off - t_loss)[i & f.any(1)] * 0.01)
        for h in rows:
            r = runs_of(f, round(h * 100))
            t = torch.where(r.any(1), r.float().argmax(1), K - 1)
            hit = r.any(1)
            away = X['dist'][torch.arange(len(t)), t] > SEP
            later = ((cls == 3) | (cls == 4)) & ~away
            for k, v in enumerate((hit, hit & away, hit & later)):
                rows[h][k] += int(v.sum())
    lag = torch.cat(lag)
    out['proxy_end_minus_loss_s'] = dict(n=len(lag), min_5_50_95_max=[round(float(v), 3) for v in lag.quantile(torch.tensor([0., .05, .5, .95, 1.]))]) if len(lag) else None
    out['success_delay'] = {f'{h} s': dict(credited=a, object_already_gone=b, lost_later=d) for h, (a, b, d) in rows.items()}
    save('grasp', out)
    print(json.dumps({k: v for k, v in out.items() if k != 'sweep_calibration'}, indent=0))
    for r in sweep:
        print({k: round(v, 4) for k, v in r.items()})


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


def jerk_contact():
    """Grasping motion with 800 Hz physics, velocity recorded at every physics step. Reference: the same filter length in
    seconds on the 800 Hz signal; the 100 Hz estimate must agree. Shorter filters show how much a 0.25 s window hides."""
    N = 512
    c = make(mode='physics', stage='S5', num_envs=N, seed=63000, substeps=8)
    back = physics(c)
    env = GraspEnv(c, DEV, back, record=True)
    vs, up = [], back.scene.update

    def update(dt):
        up(dt)
        vs.append(back.robot.data.joint_vel.torch[:, back.jid][:, :4].clone())
    st, lv, tcon = [], [], []

    def tick(f, a):
        st.append(f['state'])
        lv.append(a)
        tcon.append(f['contact'] * 0 + back.touch)
    back.scene.update = update
    with torch.inference_mode():
        episodes(env, lambda e: E.scripted(e, vg=0.05), tick)
    back.scene.update = up
    st, lv = torch.stack(st, 1), torch.stack(lv, 1)
    v8 = torch.stack(vs, 1)
    v1 = v8[:, 7::8]
    K = v1.shape[1]
    res = {}
    for name, w in (('0.25 s', 25), ('0.15 s', 15), ('0.09 s', 9)):
        lo = savgol(v1, 0.01, w, 3, 2)                                      # centre tick i + w // 2
        hi = savgol(v8, 0.00125, w * 8 + 1, 3, 2)                           # centre step i + 4 w
        m = w // 2
        cen = torch.arange(m, K - m, device=DEV)
        idx = cen * 8 + 7 - 4 * w
        good = (idx >= 0) & (idx < hi.shape[1])
        a, b = lo[:, good], hi[:, idx[good]]
        s1, l1 = st[:, cen[good]], lv.unfold(1, w, 1).all(-1)[:, good]
        closing = (st == CLOSING).unfold(1, w, 1).any(-1)[:, good]
        for ph, mask in (('approach', l1 & (s1 == OPEN) & ~closing), ('closing in the window', l1 & closing), ('exit', l1 & (s1 == HOLDING) & ~closing)):
            r = lambda x, k: float(x[..., k].square().sum(-1)[mask].mean().sqrt())
            tr, yw = slice(0, 3), slice(3, 4)
            res[f'{name} {ph}'] = dict(rms_100Hz=r(a, tr), rms_800Hz=r(b, tr), error_rms=r(a - b, tr), yaw_rms_100Hz=r(a, yw), yaw_rms_800Hz=r(b, yw), yaw_error_rms=r(a - b, yw))
            print('RES', name, ph, {k: round(x, 3) for k, x in res[f'{name} {ph}'].items()}, flush=True)
    raw = (v8[:, 1:] - v8[:, :-1]) / 0.00125                                # acceleration per physics step: contact impulses
    raw = raw[:, :-1] * lv.repeat_interleave(8, 1)[:, 2:raw.shape[1] + 1][..., None]
    res['largest acceleration per physics step, median over episodes [m/s2]'] = float(raw[..., :3].norm(dim=-1).amax(1).median())
    save('jerk_contact', res)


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
                    # why does no duration help? first remedy that makes the plan feasible
                    bad, cause = ~feas, {}
                    if bad.any():
                        i = bad.nonzero()[:, 0]
                        tg = {q: x[i] for q, x in decode(c, a, ref[0], e.grip.state, e.grasp_p, e.yaw_l).items()}
                        z4 = torch.zeros(len(i), 4, device=DEV)
                        r0 = [x[i] for x in ref]
                        fine, short = tuple(torch.logspace(0, math.log10(60), 48).tolist()), tuple(torch.logspace(-1, math.log10(60), 72).tolist())
                        trial = lambda st, t_max, v0, a0, vm: Planner(replace(c, stretch=st, t_max=t_max), DEV).plan(r0[0], v0, a0, {**tg, 'vm': vm})['ratio'] <= 1
                        left = torch.ones(len(i), dtype=torch.bool, device=DEV)
                        for q, ok in (('other duration factors', trial(fine, c.t_max, r0[1], r0[2], tg['vm'])), ('segment longer than t_max', trial(fine, 30., r0[1], r0[2], tg['vm'])),
                                      ('shorter than requested', trial(short, 30., r0[1], r0[2], tg['vm'])), ('waypoint velocity', trial(short, 30., r0[1], r0[2], z4)),
                                      ('initial acceleration', trial(short, 30., r0[1], z4, z4)), ('initial velocity', trial(short, 30., z4, z4, z4))):
                            cause[q] = float((left & ok).float().mean())
                            left &= ~ok
                        cause['other'] = float(left.float().mean())
                    out[f'{task} {method} {("OPEN", "CLOSING", "HOLDING")[state]}'] = dict(
                        start_error=[mx(s0[k][:, 0] - ref[k]) for k in range(3)], waypoint_error=mx((L[0][:, 0] - pl['pm'])[two]),
                        c2_error=[mx((L[k] - R[k])[two]) for k in range(3)], end_error=[mx(Z[0][:, 0] - pl['pe']), mx(Z[1]), mx(Z[2])],
                        causes=cause, raw_violation=f(pl['raw_ratio'] > 1), infeasible=f(~feas), infeasible_ratio_median_max=[float(x) for x in pl['ratio'][~feas].quantile(torch.tensor([.5, 1.], device=DEV))] if (~feas).any() else [],
                        infeasible_by_order=[f(pl['orders'][:, k] > 1) for k in range(3)],
                        between_samples=f(feas & (dense.amax(-1) > 1)), between_samples_max=float(dense[feas].max()), between_samples_over_2pct=f(feas & (dense.amax(-1) > 1.02)),
                        corrected=f(pl['corrected']), correction_median=float(pl['correction'].median()), correction_max=float(pl['correction'].max()),
                        at_t_max=f((T1 >= c.t_max - 1e-4) | (T2 >= c.t_max - 1e-4)))
    save('limits', out)
    for k, r in out.items():
        print('RES', k, f"raw {r['raw_violation']:.3f} infeasible {r['infeasible']:.4f} {['%.2f' % x for x in r['infeasible_ratio_median_max']]} orders {['%.4f' % x for x in r['infeasible_by_order']]} between {r['between_samples']:.3f} max {r['between_samples_max']:.3f} >2% {r['between_samples_over_2pct']:.4f} "
              f"corr {r['corrected']:.2f} med {r['correction_median']:.2f} max {r['correction_max']:.1f} tmax {r['at_t_max']:.3f} C2 {['%.0e' % x for x in r['c2_error']]} wp {r['waypoint_error']:.0e} start {['%.0e' % x for x in r['start_error']]} causes { {q: round(x, 2) for q, x in r['causes'].items()} }")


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
        for r in ['scripted', 'scripted tuned', 'scripted brake'] + runs:
            c = cfg_of(r, exit_share=1.0, **TASKS[t], mode='physics', num_envs=n, seed=70000)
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
            print('RES', t, r, ' '.join(f'{q} {s[q]:.3f}' for q in ('success_true', 'success_in_limits', 'success_proxy', 'table', 'contact_table', 'knocked', 'timeout', 'excess_rate', 'excess_max', 'viol_rate', 'corrected_rate', 'time_ok', 'jerk_int_ok', 'jerk_dimless_ok', 'jact_rms_ok', 'reject', 'sim_fault')), 'bad starts', int((~good).sum()), flush=True)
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
    for r in ['scripted', 'scripted tuned', 'scripted brake'] + runs:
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


YAWS = {'T0': TASKS['T0'], 'T4': TASKS['T4'], 'T5': TASKS['T5'], 'T6': TASKS['T6'], 'T4+T6': {**TASKS['T4'], 'obj_corner': 1.0}}


def yaw(names=None, n=1024, offs=(-75, -50, -25, 0, 25, 50, 75), v=0.1):
    """Diagnosis only, never used by a policy: the same starts grasped with different yaws (offset from the bearing of the
    object at the start, positive = counter-clockwise), baseline motion passing the waypoint with 0.1 m/s along the yaw."""
    wrap = lambda x: torch.remainder(x + math.pi, 2 * math.pi) - math.pi
    back = physics(make(mode='physics', stage='S5', num_envs=n, seed=72000))
    for t in names or YAWS:
        c = make(**{**YAWS[t], 'task': t}, mode='physics', num_envs=n, seed=72000)
        env = GraspEnv(c, DEV, back, record=True)
        rec = {}
        with torch.inference_mode():
            for o in offs:
                env.gen.manual_seed(c.seed)
                k = E.rollout(env, lambda e: E.scripted(e, vg=v, dyaw=o * math.pi / 180 + 1e-9))
                rec[o] = {q: k[q].cpu() for q in ('true_success', 'jerk_int', 'jerk_yaw_int', 'excess_max', 'time', 'return', 'reason', 'knocked', 'exec_ratio', 'path')}
                print('RES', t, o, 'success', round(float(rec[o]['true_success'].mean()), 3), 'return', round(float(rec[o]['return'].mean()), 2), flush=True)
            env.gen.manual_seed(c.seed)
            env.reset(torch.ones(n, dtype=torch.bool, device=DEV))          # the same starts again: covariates
            s, (p, v0, _) = env.scene, env.ref
            to = env.grasp_p[:, :2] - p[:, :2]
            b = torch.atan2(to[:, 1], to[:, 0])
            exit_ = s['region'] - s['obj'][:, :2]
            cov = dict(yaw_error=wrap(p[:, 3] - b), v_side=(torch.cos(b) * v0[:, 1] - torch.sin(b) * v0[:, 0]) / 0.5, v_along=(torch.cos(b) * v0[:, 0] + torch.sin(b) * v0[:, 1]) / 0.5, yaw_rate=v0[:, 3],
                       edge_side=wrap(torch.atan2(-s['edge_n'][:, 1], -s['edge_n'][:, 0]) - b), distance=to.norm(dim=-1),
                       exit_side=wrap(torch.atan2(-exit_[:, 1], -exit_[:, 0]) - b) if c.exit_mode == 'region' else torch.zeros(n, device=DEV))
        torch.save(dict(offs=offs, rec=rec, cov={q: x.cpu() for q, x in cov.items()}, run=run_info(), config=c.__dict__), OUT / f'yaw_{t}.pt')


def yaw_report():
    """exit_side, edge_side: yaw offset for which the way straight back points to the exit disc / leaves perpendicular to the edge."""
    out = {}
    deg = 180 / math.pi
    for f in sorted(OUT.glob('yaw_*.pt')):
        d = torch.load(f)
        offs, rec, cov = list(d['offs']), d['rec'], d['cov']
        M = {q: torch.stack([rec[o][q] for o in offs], 1).float() for q in rec[0]}
        ok, z = M['true_success'] > 0, offs.index(0)
        O = torch.tensor(offs).float()
        n = len(ok)
        half = torch.arange(n) % 2 == 0
        r = dict(by_offset={o: dict(success=float(ok[:, i].float().mean()), **{q: float(M[q][ok[:, i], i].median()) for q in ('jerk_int', 'jerk_yaw_int', 'time', 'path')}, excess_mm=float(1000 * M['excess_max'][ok[:, i], i].median()),
                                    excess_rate=float((M['excess_max'][ok[:, i], i] > 1e-3).float().mean()), knocked=float((M['knocked'][:, i] > 0).float().mean()), ret=float(M['return'][:, i].mean()),
                                    exit_misalignment_deg=float((O[i] - cov['exit_side'] * deg).abs().median())) for i, o in enumerate(offs)}, objectives={})
        fit_cols = [q for q in cov if float(cov[q].std()) > 1e-6]
        X = torch.stack([cov[q] for q in fit_cols] + [torch.ones(n)], 1)
        for name, score in (('jerk', torch.where(ok, M['jerk_int'], 1e6)), ('excess', torch.where(ok, 1000 * M['excess_max'] + 1e-3 * M['jerk_int'], 1e6)), ('time', torch.where(ok, M['time'], 1e6)), ('reward', -M['return'])):
            use = ok.any(1)
            best = score.argmin(1)
            y = O[best]
            rank = lambda x: x.argsort().argsort().float()
            rho = {q: float(torch.corrcoef(torch.stack((rank(cov[q][use]), rank(y[use]))))[0, 1]) for q in fit_cols}
            # is it usable? linear cost model per offset on one half, applied to the other half
            tr, te = half & use, ~half
            cost = torch.where(ok, score, score[ok].max() + score[ok].std()) if name != 'reward' else score
            Q = torch.cat((X, X[:, :-1] ** 2), 1)
            W = torch.linalg.lstsq(Q[tr], cost[tr]).solution
            pick = (Q @ W).argmin(1)
            ar = torch.arange(n)

            def stat(i):
                g = ok[ar, i] & te
                both = g & ok[:, z]
                return dict(success=float(ok[ar, i][te].float().mean()), jerk=float(M['jerk_int'][ar, i][both].median()), excess_mm=float(1000 * M['excess_max'][ar, i][both].mean()), time=float(M['time'][ar, i][both].median()), ret=float(M['return'][ar, i][te].mean()))
            fixed = int(torch.stack([cost[tr, i].mean() for i in range(len(offs))]).argmin())
            r['objectives'][name] = dict(best_offset_share=[float((best[use] == i).float().mean()) for i in range(len(offs))], spearman_best_offset=rho,
                                         held_out=dict(bearing=stat(torch.full((n,), z)), best_fixed_offset=dict(offset=offs[fixed], **stat(torch.full((n,), fixed))), rule_from_state=stat(pick), hindsight=stat(best)))
        # reward and success by the side of the exit
        bins = {}
        if 'exit_side' in fit_cols:
            e = cov['exit_side'] * deg
            for lo, hi in ((-180, -60), (-60, -20), (-20, 20), (20, 60), (60, 180)):
                q = (e >= lo) & (e < hi)
                bins[f'{lo}..{hi}'] = dict(n=int(q.sum()), success=[round(float(ok[q, i].float().mean()), 3) for i in range(len(offs))], jerk=[round(float(M['jerk_int'][q & ok[:, i], i].median()), 2) for i in range(len(offs))],
                                           ret=[round(float(M['return'][q, i].mean()), 2) for i in range(len(offs))])
        r['by_exit_side_deg'] = bins
        out[f.stem[4:]] = r
    save('yaw', dict(offsets_deg=offs, conditions=out))
    for t, r in out.items():
        print('==', t)
        for o, x in r['by_offset'].items():
            print('  ', o, {k: round(v, 3) for k, v in x.items()})
        for k, x in r['objectives'].items():
            print('  *', k, 'share', [round(v, 2) for v in x['best_offset_share']], 'rho', {q: round(v, 2) for q, v in x['spearman_best_offset'].items()})
            for q, y in x['held_out'].items():
                print('       ', q, {a: round(v, 3) for a, v in y.items()})
        for k, x in r['by_exit_side_deg'].items():
            print('   exit', k, x)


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
    # squared jerk against excess depth: success alone does not separate the methods
    d = {k: v for f in ('tasks_T0_T3', 'tasks_T4_T6') for k, v in json.load(open(OUT / f'{f}.json')).items()}
    fig, ax = plt.subplots(1, 4, figsize=(15, 4.4), sharey=True)
    for a, t in zip(ax, ('T2', 'T4', 'T5', 'T6')):
        for r, name in (('scripted', 'straight'), ('scripted tuned', 'tuned'), ('scripted brake', 'stop first'), ('results/phys_D0', 'stage-1 D0'), ('results/stage2/T5_D0', 'D0'), ('results/stage2/T5_D05', 'D0.5')):
            v = d.get(f'{t} {r}')
            if not isinstance(v, dict) or t == 'T6' and r == 'scripted tuned':      # T6: the tuned numbers equal the straight motion
                continue
            x, y = v['jerk_int_ok'], 100 * v['excess_rate']
            up = r == 'results/phys_D0' or r.startswith('scripted') and not (r == 'scripted' and t in ('T2', 'T6'))
            a.scatter(x, y, s=70, color='#8a8984' if r.startswith('scripted') else '#257de0', edgecolor='white', zorder=3)
            a.annotate(f"{name}\n{100 * v['success_true']:.0f} %", (x, y), xytext=(0, 7 if up else -7), textcoords='offset points', ha='center', va='bottom' if up else 'top', fontsize=8)
        a.set(xlim=(3.5, 13), ylim=(-13, 78), xlabel='squared jerk integral, successes [m2/s5]')
        a.set_title({'T2': 'T2 fast start', 'T4': 'T4 demanded exit region', 'T5': 'T5 moving start + exit region', 'T6': 'T6 object at a corner'}[t], fontsize=10)
        a.grid(color='#e8e7e3')
    ax[0].set_ylabel('episodes with excess depth > 1 mm [%]')
    fig.suptitle('Lower left is better. Labels: true success. Grey: scripted baselines, blue: learned (one seed, D0 and D0.5 after 5 M). 1024 episodes each. D1 (4-23 % success) not shown.', fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / 'tradeoff.png', dpi=110)
    plt.close(fig)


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
    r = dict(run=run_info(), over=over, num_envs=env.N, step_ms=1000 * dt, policy_steps_per_s=env.N / dt, gpu_mem_gb=(mem[1] - mem[0]) / 2 ** 30,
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
     'tasks': lambda: tasks(a.runs, a.episodes, a.tasks, a.out or 'tasks'), 'speed': lambda: speed(parse_set(a.set)), 'starts': starts, 'plots': plots, 'heat': lambda: heat(a.runs, out=a.out or 'heat'), 'yaw': lambda: yaw(a.tasks), 'yaw_report': yaw_report, 'jerk_contact': jerk_contact}[a.what]()
    sys.stdout.flush()
    if 'sim' in sys.modules and sys.modules['sim']._app is not None:
        os._exit(0)
