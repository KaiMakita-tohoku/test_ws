"""Stages 3 and 4: evaluation of all methods on identical initial conditions, paired comparison, failure classes.

  python compare.py collect --tasks T5 T5H --runs straight tuned brake zero D05@20M=results/stage3/D05_20M/model_20M.pt
  python compare.py report --name paired                     # results/<stage>/paired.json, --stage stage4 is the default
  python compare.py figures --stage stage3                                # curves.png, tradeoff.png, against_brake.png
  python compare.py stalled --runs D05@20M=results/stage3/D05_20M/model_20M.pt   # episodes that never reach the object
  python compare.py d1 --runs results/stage2/T5_D1/model.pt results/stage3/D05_20M/model_20M.pt --episodes 1024
  python compare.py reward --tasks T5                       # reward terms of the reference motions, w_jerk 4 / 8 / 16

One simulator start per task list: table and object sizes depend on the environment index and the seed only, all other
initial values on the seed of the reset, so lane i is the same episode for every method ('i_key' is checked). Per-lane
values go to results/<stage>/ep/<task>_<label>.pt (not in git), only summaries are written as JSON. Every file carries a key of the
checkpoint, all settings and the code: a file with another key is moved to ep/old and collected again, never reused.
Uncertainty: 95 % intervals over episodes (one trained policy). They say nothing about the spread between training seeds.
"""
import argparse
import hashlib
import json
import math
import sys
from dataclasses import asdict, replace
from pathlib import Path

import torch

import evaluate as E
from config import TASKS, Config, make, parse_set, run_info

HERE = Path(__file__).resolve().parent
OUT, DEV = HERE / 'results/stage4', 'cuda:0'                                # --stage
EP = OUT / 'ep'
BASE = {'straight': 'scripted', 'tuned': 'scripted tuned', 'brake': 'scripted brake', 'zero': 'zero'}
SEED = 80000
PAIRS = ('D05@20M:brake D05@20M:straight D05@20M:tuned D05@20M:D0@20M D05@20M:D05@5M D05@20M:D05@15M D0@20M:brake D05@20M+keep:D05@20M D05@20M+keep:brake+keep D0@20M+keep:D0@20M brake+keep:brake '
         'D1lift@5M:D05@20M D1lift@5M:brake D1lift@5M+keep:brake+keep D1lift@5M+keep:D05@20M+keep env8192_r64@10min:env4096_r64@10min env8192_r32@10min:env4096_r64@10min '
         'env8192_r64@5M:env4096_r64@5M env8192_r32@5M:env4096_r64@5M env8192_r64@10min:env8192_r32@10min').split()


def short(x):
    return {k: short(v) for k, v in x.items()} if isinstance(x, dict) else [short(v) for v in x] if isinstance(x, (list, tuple)) else float(f'{x:.5g}') if isinstance(x, float) else x


def save(name, x):
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(dict(run=run_info(), **short(x)), open(OUT / f'{name}.json', 'w'), separators=(',', ':') if name == 'paired' else None, indent=None if name == 'paired' else 1)
    print('->', OUT / f'{name}.json')


# ------------------------------------------------------------------ collection
def plan_fn(env, c, task, label, path):
    if label == 'zero':                                                     # constraint handling alone
        return lambda e: e.make_plan(torch.zeros(e.N, c.act_dim, device=DEV))
    if label in BASE:
        import analyze
        return analyze.policy(BASE[label], env, c, 'T5' if task == 'T5H' else task)
    from train import load_policy
    act = load_policy(path, env, c)
    return lambda e: e.make_plan(act(e))


def cfg_of(label, path, over):
    if label in BASE:
        return make(**{**dict(method='D0'), **over})
    return make(**{**json.load(open(Path(path).parent / 'config.json')), **over})    # all settings of the training, then the evaluation condition


CODE = ('env.py', 'trajectory.py', 'gripper.py', 'sim.py', 'map_provider.py', 'config.py', 'evaluate.py')
PHYS = ('tick', 'substeps', 'solver_pos', 'solver_vel', 'friction', 'grip_force', 'finger_kp', 'finger_kd', 'ee_kp', 'ee_kd', 'ee_force', 'yaw_kp', 'yaw_kd', 'yaw_torque', 'table_w', 'table_d', 'table_t', 'obj_d', 'obj_h', 'obj_m', 'random_physics', 'num_envs', 'seed')


def key_of(c, label, path):
    """Identity of one result: settings, weights, code and, for the tuned baseline, its settings."""
    h = hashlib.sha256(json.dumps([asdict(c), BASE.get(label)], sort_keys=True).encode())
    for f in [HERE / x for x in CODE] + ([Path(path)] if path else []) + ([HERE / 'results/stage2/tune.json'] if label == 'tuned' else []):
        h.update(hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()[:16]


def collect(tasks, runs, n, over, tag=''):
    import sim
    EP.mkdir(parents=True, exist_ok=True)
    todo = []
    for t in tasks:
        for l, p in runs:
            c = cfg_of(l, p, {**TASKS[t], 'exit_share': 1.0, 'mode': 'physics', 'num_envs': n, 'seed': SEED, **over})
            f, key = EP / f'{t}_{l}{tag}.pt', key_of(c, l, p)
            if f.exists():
                old = torch.load(f, weights_only=False).get('key')
                if old == key:
                    continue
                (EP / 'old').mkdir(exist_ok=True)
                f.rename(EP / 'old' / f'{f.stem}.{old}.pt')
                print('other checkpoint, settings or code, collected again:', f.name, flush=True)
            todo.append((t, l, p, c, key))
    if not todo:
        return
    back = sim.PhysicsBackend(make(mode='physics', stage='S5', num_envs=n, seed=SEED))
    keys = {}
    for t, l, p, c, key in todo:
        assert all(getattr(c, q) == getattr(back.cfg, q) for q in PHYS), 'the running simulation has other physics settings'
        if c.exit_mode == 'region' and l not in BASE and not c.obs_exit:
            print('RES', t, l, 'not applicable: the policy does not observe the demanded exit')
            continue
        env = E_env(c, back)
        env.gen.manual_seed(SEED)
        with torch.inference_mode():
            k = E.rollout(env, plan_fn(env, c, t, l, p))
        assert torch.equal(keys.setdefault(t, k['i_key']), k['i_key']), 'initial conditions differ between the methods'
        torch.save(dict(k={q: x.cpu() for q, x in k.items()}, run=run_info(), label=l, path=p, over=over, config=asdict(c), key=key), EP / f'{t}_{l}{tag}.pt')
        s = E.summarize(k)
        print('RES', t, l + tag, ' '.join(f'{q} {s[q]:.3f}' for q in ('success_true', 'success_in_limits', 'ir', 'knocked', 'table', 'timeout', 'excess_rate', 'jerk_int_ok', 'time_ok', 'viol_rate', 'exec_viol_episodes', 'sim_fault')), flush=True)


def E_env(c, back):
    from env import GraspEnv
    return GraspEnv(c, DEV, back, record=True)


# ------------------------------------------------------------------ statistics
CLASSES = ('table contact', 'pushed before IR', 'never reached', 'closed without a grasp', 'lost after the grasp', 'demanded exit not reached', 'other')


def masks(k):
    ok = k['true_success'] > 0
    return ok, ok & (k['exec_ratio'] <= 1.01)


def classes(k):
    """Exclusive reason of every episode without true success (simulator truth, evaluation only); -1: success."""
    ok, _ = masks(k)
    g = k['true_grasp'] > 0
    c = torch.full_like(k['reason'], 6).long()
    for i, m in ((5, g & (k['reason'] == 5)), (4, g & (k['true_drop'] > 0)), (3, ~g & (k['ir_object'] > 0)), (2, ~g & (k['ir_object'] == 0) & (k['knocked'] == 0)),
                 (1, k['knocked'] > 0), (0, (k['reason'] == 2) | (k['contact_table_all'] > 2))):
        c[m] = i
    return torch.where(ok, -1, c)


METRICS = {'jerk_int': lambda k: k['jerk_int'], 'excess_mm': lambda k: 1000 * k['excess_max'], 'excess_over_1mm': lambda k: (k['excess_max'] > 1e-3).float(), 'time': lambda k: k['time'],
           'jerk_rms': lambda k: (k['jerk_int'] / k['time'].clamp_min(1e-3)).sqrt(), 'jerk_yaw_int': lambda k: k['jerk_yaw_int'], 'jact_rms': lambda k: k['jact_rms'],
           'excess_ref_mm': lambda k: 1000 * k.get('excess_ref_max', k['excess_max'] * math.nan), 'v_at_ir': lambda k: k['v_at_ir'], 'path': lambda k: k['path']}


def boot(x, B=4000, seed=0):
    """Mean with a 95 % percentile bootstrap interval over the episodes."""
    x = x.double()
    if len(x) < 2:
        return [float('nan')] * 3
    g = torch.Generator().manual_seed(seed)
    m = torch.cat([x[torch.randint(len(x), (200, len(x)), generator=g)].mean(1) for _ in range(B // 200)])
    return [float(x.mean()), *(float(v) for v in m.quantile(torch.tensor([.025, .975], dtype=torch.float64)))]


def wilson(m):
    n, p, z = len(m), float(m.float().mean()), 1.96
    if not n:
        return [float('nan')] * 3
    c, h = (p + z * z / (2 * n)) / (1 + z * z / n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [p, c - h, c + h]


def quality(k, m):
    q = lambda x: [round(float(v), 4) for v in x[m].float().quantile(torch.tensor([.25, .5, .75, .95, 1.]))] if m.any() else None    # last: maximum
    return dict(n=int(m.sum()), **{a: boot(f(k)[m]) for a, f in METRICS.items()}, jerk_int_q=q(k['jerk_int']), excess_mm_q=q(1000 * k['excess_max']), excess_ref_mm_q=q(METRICS['excess_ref_mm'](k)), time_q=q(k['time']))


def one(k):
    ok, lim = masks(k)
    c, yaw = classes(k), wrapd(k['yaw_at_ir'] - k['i_bearing'])
    ir = k['ir_object'] > 0
    ov = k['excess_max'] > 1e-3
    share = lambda m: [round(x, 4) for x in wilson(m)]
    st = k['steps']
    return dict(n=len(ok), success=share(ok), success_in_limits=share(lim), ir=share(ir), pushed=share(k['knocked'] > 0), excess_rate=share(ov), corrected=float((k['corrected'] / st).mean()),
                infeasible=float((k['viol'] / st).mean()), v_waypoint_ir=float(k['v_way'][ir].mean()) if ir.any() else None, v_at_ir=float(k['v_at_ir'][ir].mean()) if ir.any() else None,
                yaw_offset_ir_deg=[round(float(v) * 57.2958, 1) for v in yaw[ir].quantile(torch.tensor([.05, .25, .5, .75, .95]))] if ir.any() else None,
                failures={CLASSES[i]: int((c == i).sum()) for i in range(7)}, all=quality(k, torch.ones_like(ok)), succeeded=quality(k, ok), succeeded_in_limits=quality(k, lim),
                failed={CLASSES[i]: quality(k, c == i) for i in range(7) if (c == i).any()},
                excess_by_outcome=dict(success=share(ov[ok]), failure=share(ov[~ok]), reached_ir=share(ov[ir]), no_ir=share(ov[~ir])))


def timing(k):
    """Put-off grasp times, standing still in front of the grasp point, state at the IR reading, continued plans."""
    st, ir, lim = k['steps'], k['ir_object'] > 0, lambda m: round(float(m.float().mean()), 4)
    q = lambda x: [round(float(v), 4) for v in x[ir].quantile(torch.tensor([.25, .5, .75, .95]))] if ir.any() else None
    return dict(put_off_per_episode=float(k['late_n'].mean()), put_off_s_per_episode=float(k['late_s'].mean()), put_off_s_q=[round(float(v), 3) for v in k['late_s'].quantile(torch.tensor([.5, .95, 1.]))],
                stalled_1s=lim(k['stall_max'] >= 1.), speed_at_ir_q=q(k['v_at_ir']), yaw_error_at_ir_deg_q=q(k['yaw_err_ir'] * 57.2958), kept_for_time=float((k['eta_kept'] / st).mean()), kept_for_time_open=float(k['eta_kept'].sum() / k['eta_steps'].sum().clamp_min(1)),
                limits_before_time=float((k['eta_free'] / st).mean()), episodes_limits_before_time=lim(k['eta_free'] > 0), new_time_after_arrival=lim(k['retry'] > 0), kept_for_limits=float((k['kept'] / st).mean()) if 'kept' in k else None,
                old_rule=dict(success=lim(k['true_old'] > 0), success_in_limits=lim((k['true_old'] > 0) & (k['exec_ratio_old'] <= 1.01)), only_old=int(((k['true_old'] > 0) & (k['true_success'] == 0)).sum()), only_new=int(((k['true_old'] == 0) & (k['true_success'] > 0)).sum())))


def wrapd(a):
    return torch.remainder(a + math.pi, 2 * math.pi) - math.pi


def pair(a, b):
    """a - b on the same initial conditions."""
    out = {}
    for n, i in (('success', 0), ('success_in_limits', 1)):
        x, y = masks(a)[i], masks(b)[i]
        n10, n01 = int((x & ~y).sum()), int((~x & y).sum())
        m = n10 + n01
        p = min(1., 2 * sum(math.exp(math.lgamma(m + 1) - math.lgamma(j + 1) - math.lgamma(m - j + 1) - m * math.log(2)) for j in range(min(n10, n01) + 1))) if m else 1.
        out[n] = dict(diff=boot(x.float() - y.float()), only_a=n10, only_b=n01, both=int((x & y).sum()), neither=int((~x & ~y).sum()), mcnemar_p=p)
    for n, i in (('both_succeed', 0), ('both_succeed_in_limits', 1)):
        m = masks(a)[i] & masks(b)[i]
        out[n] = dict(n=int(m.sum()), **{q: dict(a=float(f(a)[m].mean()), b=float(f(b)[m].mean()), diff=boot((f(a) - f(b))[m]), a_lower=float((f(a) < f(b))[m].float().mean())) for q, f in METRICS.items()} if m.any() else {})
    return out


SPEED, DIR = ((.3, .4), (.4, .5)), ((0, 30), (30, 60), (60, 90), (90, 120), (120, 180))


def strata(k):
    d, yw = k['i_dir'] * 57.2958, k['i_yaw_err'] * 57.2958
    out = {f'{a}-{b} m/s, {p}-{q} deg': (k['i_speed'] >= a) & (k['i_speed'] < b) & (d >= p) & (d < q) for a, b in SPEED for p, q in DIR}
    out.update({'start yaw error < 20 deg': yw < 20, 'start yaw error 20-40 deg': (yw >= 20) & (yw < 40), 'start yaw error > 40 deg': yw >= 40,
                'exit turned < 25 deg from the way back': k['i_exit_turn'] * 57.2958 < 25, 'exit turned > 50 deg': k['i_exit_turn'] * 57.2958 > 50})
    return out


def touch(k):
    """First contact gripper - object. Side of the finger: object centre outside the opening between the fingers."""
    push = k['knocked'] > 0
    r = {}
    for n, m in (('pushed before IR', push), ('true success', masks(k)[0])):
        m = m & (k['ft_t'] > 0)
        if not m.any():
            continue
        q = lambda x: [round(float(v), 4) for v in x[m].quantile(torch.tensor([.05, .25, .5, .75, .95]))]
        b, y, w = k['ft_body'][m].long(), k['ft_y'][m].abs(), k['ft_opening'][m] / 2
        r[n] = dict(n=int(m.sum()), body={x: int((b == i).sum()) for i, x in enumerate(('gripper body', 'finger 1', 'finger 2'))}, before_ir=float(k['ft_before_ir'][m].mean()), while_closing=float((k['ft_state'][m] == 1).float().mean()),
                    object_ahead_of_tip=float((k['ft_x'][m] - k['i_d'][m] / 2 > 0.03).float().mean()), centre_outside_the_opening=float((y > w).float().mean()), lateral_m=q(k['ft_y'].abs()), forward_m=q(k['ft_x']),
                    speed_forward=q(k['ft_vx']), speed_lateral=q(k['ft_vy'].abs()), yaw_rate=q(k['ft_w'].abs()), tracking_error_m=q(k['ft_err']), tracking_error_yaw=q(k['ft_err_yaw']), yaw_to_planned_deg=q(k['ft_yaw_to_plan'].abs() * 57.2958),
                    time_to_waypoint=q(k['ft_eta']), distance_to_waypoint=q(k['ft_dist']), opening=q(k['ft_opening']))
    return r


def violations(k):
    st, lim = k['steps'], lambda m: float(m.float().mean())
    ev = k['exec_viol'] > 0
    f = lambda p: {n: float((k[f'{p}_{n}'] / st).mean()) for n in ('start', 'policy', 'state')}
    ref_ok = k['exec_ratio'] <= 1.01
    return dict(whole_plan=f('inf'), executed=f('ev'), episodes_with_executed_violation=lim(ev), episodes_by_cause={n: lim(k[f'ev_{n}'] > 0) for n in ('start', 'policy', 'state')},
                exec_ratio_q=[round(float(v), 3) for v in k['exec_ratio'].quantile(torch.tensor([.5, .9, .95, .99, 1.]))],
                reference_ok_but_measured_velocity_over_2pct=lim(ref_ok & (k['act_v'] > 1.02)), reference_ok_but_measured_acceleration_over_5pct=lim(ref_ok & (k['act_a'] > 1.05)),
                kept=float((k['kept'] / st).mean()) if 'kept' in k else None, braked=float((k['braked'] / st).mean()) if 'braked' in k else None)


def load():
    D = {}
    for f in sorted(EP.glob('*.pt')):
        t, l = f.stem.split('_', 1)
        x = torch.load(f, weights_only=False)
        D.setdefault(t, {})[l] = x['k']
    for t, m in D.items():                                                  # lane i has to be the same episode everywhere
        k0 = next(iter(m.values()))['i_key']
        assert all(torch.equal(k0, k['i_key']) for k in m.values()), t
        good = next(iter(m.values()))['start_ok'] > 0
        for l in m:
            m[l] = {q: v[good] for q, v in m[l].items()}
    return D


def report(pairs, name='report'):
    D, out = load(), {}
    for t, m in D.items():
        out[t] = dict(methods={l: dict(**one(k), violations=violations(k), first_touch=touch(k), **({'timing': timing(k)} if 'late_n' in k else {})) for l, k in m.items()},
                      pairs={f'{a} - {b}': pair(m[a], m[b]) for a, b in pairs if a in m and b in m},
                      strata={s: {l: dict(n=int(i.sum()), success=round(float(masks(k)[0][i].float().mean()), 4), in_limits=round(float(masks(k)[1][i].float().mean()), 4), excess_rate=round(float((k['excess_max'][i] > 1e-3).float().mean()), 4),
                                          jerk_ok=float(k['jerk_int'][i & masks(k)[0]].mean()), time_ok=float(k['time'][i & masks(k)[0]].mean())) for l, k in m.items()} for s, i in strata(next(iter(m.values()))).items() if i.any()})
    save(name, dict(seed=SEED, tasks=out))
    f3 = lambda x: f'{100 * x[0]:5.1f} [{100 * x[1]:.1f},{100 * x[2]:.1f}]'
    for t, o in out.items():
        for l, r in o['methods'].items():
            q = r['succeeded']
            print(t, f'{l:14s}', 'succ', f3(r['success']), 'lim', f3(r['success_in_limits']), 'exc', f"{100 * r['excess_rate'][0]:.1f}", 'exc|ok', f"{100 * q['excess_over_1mm'][0]:.1f}", 'jerk', f"{q['jerk_int'][0]:.2f}", 'time', f"{q['time'][0]:.2f}", 'fail', list(r['failures'].values()),
                  *((lambda u: ('| late', f"{u['put_off_per_episode']:.1f} {u['put_off_s_per_episode']:.2f}s stall {100 * u['stalled_1s']:.1f} kept {100 * u['kept_for_time_open']:.1f} free {100 * u['episodes_limits_before_time']:.1f} old {100 * u['old_rule']['success']:.1f}/{100 * u['old_rule']['success_in_limits']:.1f}"))(r['timing']) if 'timing' in r else ()))
        for p, r in o['pairs'].items():
            b = r['both_succeed']
            print('  ', p, 'dsucc', f3(r['success']['diff']), 'n', b['n'], *(f"{q} {b[q]['diff'][0]:+.3f} [{b[q]['diff'][1]:+.3f},{b[q]['diff'][2]:+.3f}]" for q in ('jerk_int', 'excess_mm', 'excess_over_1mm', 'time') if b['n']))
    return out


# ------------------------------------------------------------------ 4. reward
def reward(task, n=512, weights=(4., 8., 16.)):
    """Reference motions, per-lane rewards. The weight enters the executed jerk term linearly; the predicted terms have their own weight."""
    import sim
    c = make(**{**TASKS[task], 'mode': 'physics', 'num_envs': n, 'seed': 123, 'exit_share': 1.0})
    env = E_env(c, sim.PhysicsBackend(c))
    M = {k: E.MOTIONS[k] for k in ('brakes first', 'baseline (straight, back)', 'smooth pass 0.1 m/s', 'hard stop at the grasp', 'deep', 'extremely slow', 'still', 'empty closing (at the object)', 'knocks the object', 'fast, high jerk',
                                   'approach 2.4 s, exit 2.2 s', 'approach 3.2 s, exit 3.0 s', 'approach 4.2 s, exit 4.0 s')}
    M['smooth stop at the grasp, 2.4 s'] = lambda e: E.scripted(e, eta0=2.4, t_exit=1.7)
    M['breaks the limits (0.6 m/s at the waypoint)'] = lambda e: E.scripted(e, vg=0.6)

    def announced(e):                                                       # same motion until the hold, longer exit in the plan
        t = E.targets(e)
        t['Te'] = torch.where(e.grip.state == 2, t['Te'], 4.0)
        return e.plan(t)
    M['baseline, announces a 4 s exit'] = announced
    K = {}
    with torch.inference_mode():
        for m, fn in M.items():
            env.gen.manual_seed(123)
            K[m] = {q: x.cpu() for q, x in E.rollout(env, fn).items()}
    good = next(iter(K.values()))['start_ok'] > 0
    K = {m: {q: x[good] for q, x in k.items()} for m, k in K.items()}
    tot = lambda k, w, d=False: (k['discounted'] + (w / c.w_jerk - 1) * k['d_jerk']) if d else (k['return'] + (w / c.w_jerk - 1) * k['r_jerk'])
    rows, st = {}, lambda k: k['steps'].clamp_min(1)
    for m, k in K.items():
        ok, lim = masks(k)
        mean = lambda x, i=None: float((x if i is None else x[i]).mean()) if i is None or i.any() else None
        rows[m] = dict(success=mean(ok.float()), success_in_limits=mean(lim.float()), jerk_ok=mean(k['jerk_int'], ok), time_ok=mean(k['time'], ok), excess_mm_ok=mean(1000 * k['excess_max'], ok), parts={q[2:]: mean(x) for q, x in k.items() if q.startswith('r_')},
                       parts_ok={q[2:]: mean(x, ok) for q, x in k.items() if q.startswith('r_')}, discounted_parts={q[2:]: mean(x) for q, x in k.items() if q.startswith('d_')}, pred_shares_ok={q[2:]: mean(x, ok) for q, x in k.items() if q.startswith('p_')},
                       plan_time=mean(k['plan_time'] / st(k)), requested_time=mean(k['req_time'] / st(k)), pred_over_executed_jerk=mean(k['pred_jerk_mean'] * c.dt, ok) / mean(k['jerk_cost'], ok) if ok.any() else None,
                       **{f'return_{w:g}': mean(tot(k, w)) for w in weights}, **{f'discounted_{w:g}': mean(tot(k, w, True)) for w in weights}, **{f'return_ok_{w:g}': mean(tot(k, w), ok) for w in weights}, **{f'discounted_ok_{w:g}': mean(tot(k, w, True), ok) for w in weights})
    # equal success, time and excess depth on the same start: does the smoother motion earn more?
    match, names = {}, [m for m in K if m not in ('deep', 'extremely slow', 'still', 'knocks the object', 'empty closing (at the object)')]
    for w in weights:
        for d in (False, True):
            hit = tot_n = 0
            for i, a in enumerate(names):
                for b in names[i + 1:]:
                    x, y = K[a], K[b]
                    s = masks(x)[1] & masks(y)[1] & ((x['time'] - y['time']).abs() < 0.15) & ((x['excess_max'] - y['excess_max']).abs() < 1e-3) & ((x['jerk_int'] / y['jerk_int']).log().abs() > 0.1)
                    hit += int((((x['jerk_int'] < y['jerk_int']) == (tot(x, w, d) > tot(y, w, d))) & s).sum())
                    tot_n += int(s.sum())
            match[f"w_jerk {w:g}{' discounted' if d else ''}"] = dict(pairs=tot_n, smoother_earns_more=hit / max(tot_n, 1))
    # the same lanes: motion a against 'brakes first', both successful
    versus = {m: {f'{w:g}': boot((tot(K[m], w) - tot(K['brakes first'], w))[masks(K[m])[0] & masks(K['brakes first'])[0]]) for w in weights} for m in names if m != 'brakes first'}
    versus_d = {m: {f'{w:g}': boot((tot(K[m], w, True) - tot(K['brakes first'], w, True))[masks(K[m])[0] & masks(K['brakes first'])[0]]) for w in weights} for m in names if m != 'brakes first'}
    save(f'reward_{task}', dict(task=task, n=int(good.sum()), motions=rows, matched_pairs=match, minus_brake_both_succeed=versus, minus_brake_both_succeed_discounted=versus_d))
    for m, r in rows.items():
        print('RES', f'{m:44s}', f"succ {r['success']:.2f} jerk {r['jerk_ok'] or 0:.2f} time {r['time_ok'] or 0:.2f} exc {r['excess_mm_ok'] or 0:.1f} | return", *(f"{r[f'return_{w:g}']:.2f}" for w in weights), '| disc', *(f"{r[f'discounted_{w:g}']:.2f}" for w in weights),
              '| ok disc', *(f"{r[f'discounted_ok_{w:g}'] or 0:.2f}" for w in weights), '| jerk exec/pred', f"{r['parts']['jerk']:.2f} {(r['pred_shares_ok'].get('jerk') or 0):.3f}", 'pred/exec cost', r['pred_over_executed_jerk'] and round(r['pred_over_executed_jerk'], 2), 'planT', round(r['plan_time'], 2))
    print('RES', json.dumps(match))
    print('RES', json.dumps(versus))


# ------------------------------------------------------------------ 8. D1
NAMES = ('grasp yaw', 'time to waypoint', 'exit x', 'exit y', 'exit z', 'exit time', 'v forward', 'v lateral', 'v vertical', 'yaw rate', 'exit yaw')


def d1(path, ref, n=1024, task='T5'):
    """Distributions and time series of the action components of a D1 policy, then the same policy with components
    switched off, and the D0.5 policy (ref) with the extra components of D1 switched on at random."""
    import sim
    from train import load_policy
    back = sim.PhysicsBackend(make(mode='physics', stage='S5', num_envs=n, seed=SEED))
    out = {}
    c = cfg_of('D1', path, {**TASKS[task], 'exit_share': 1.0, 'mode': 'physics', 'num_envs': n, 'seed': SEED})
    env = E_env(c, back)
    act, log = load_policy(path, env, c), []

    def watch(e):
        a = act(e)
        pl = e.make_plan(a)
        op = (e.grip.state == 0) & ~pl['single']
        k = e.episode_length_buf
        ini = e.hist_ok
        log.append(dict(raw=a.clone(), op=op, step=k.clone(), T_req=pl['T1'] * 0 + e.cfg.t_grasp[0] * (e.cfg.t_grasp[1] / e.cfg.t_grasp[0]) ** ((a[:, 1].clamp(-1, 1) + 1) / 2),
                        T1=pl['T1'], eta=torch.where(ini, e.eta, pl['T1']), raw_ratio=pl['raw_orders'].clone(), ratio=pl['ratio'], dist=(e.grasp_p - e.ref[0][:, :3]).norm(dim=-1), speed=e.ref[1][:, :3].norm(dim=-1), moved=(back.obj_p - e.scene['obj']).norm(dim=-1)))
        return pl
    env.gen.manual_seed(SEED)
    with torch.inference_mode():
        k = E.rollout(env, watch)
    first = torch.stack([x['step'] for x in log]).diff(dim=0) <= 0           # lanes after their first episode are left out
    live = torch.cat((torch.ones(1, n, dtype=torch.bool, device=DEV), first.cumsum(0) == 0))
    L = {q: torch.stack([x[q] for x in log]) for q in log[0]}
    op = L['op'] & live
    q5 = lambda x: [round(float(v), 3) for v in x.float().quantile(torch.tensor([.05, .25, .5, .75, .95], device=x.device))]
    phases = {'0-0.5 s': (0, 5), '1-2 s': (10, 20), '3-5 s': (30, 50), '8-14 s': (80, 140)}
    out['components_open'] = {ph: {NAMES[i]: dict(q=q5(L['raw'][a:b, :, i][op[a:b]]), beyond_1=float((L['raw'][a:b, :, i][op[a:b]].abs() > 1).float().mean())) for i in range(11)} | dict(lanes=int(op[a:b].any(0).sum())) for ph, (a, b) in phases.items() if op[a:b].any()}
    out['approach'] = {ph: {q: q5(L[q][a:b][op[a:b]]) for q in ('dist', 'speed', 'T_req', 'T1', 'moved')} | dict(time_put_off=float(((L['T1'] - L['eta'])[a:b][op[a:b]] > 0.02).float().mean()), raw_velocity_ratio=q5(L['raw_ratio'][a:b, :, 0][op[a:b]]), infeasible=float((L['ratio'][a:b][op[a:b]] > 1.001).float().mean())) for ph, (a, b) in phases.items() if op[a:b].any()}
    k = {q: x.cpu() for q, x in k.items()}
    out['as trained'] = one(k)
    out['first_touch'] = touch(k)
    never = classes(k) == 2
    end = torch.stack([L['dist'], L['speed'], L['T1']], 0)[:, 130].cpu()
    out['never reached: distance, speed, planned time at 13 s'] = [q5(x[never]) for x in end] if never.any() else None

    save('d1_diagnosis', out)

    def run(name, fn, cc=c):
        e = E_env(cc, back)
        e.gen.manual_seed(SEED)
        with torch.inference_mode():
            x = one({q: v.cpu() for q, v in E.rollout(e, fn(e)).items()})
        out.setdefault('variants', {})[name] = x
        print('RES', f'{name:46s}', 'succ', x['success'][0], 'ir', x['ir'][0], 'pushed', x['pushed'][0], 'infeasible', round(x['infeasible'], 3), x['failures'], flush=True)

    def off(idx):
        def fn(e):
            p = load_policy(path, e, c)

            def g(e_):
                a = p(e_).clone()
                a[:, idx] = 0.
                return e_.make_plan(a)
            return g
        return fn
    run('D1 as trained', off([]))
    run('v = 0', off([6, 7, 8]))
    run('v lateral = 0', off([7]))
    run('v forward = 0', off([6]))
    run('v vertical = 0', off([8]))
    run('yaw rate = 0', off([9]))
    run('exit yaw = 0', off([10]))
    run('v = 0, yaw rate = 0', off([6, 7, 8, 9]))
    run('all extra components = 0 (decodes like D0)', off([6, 7, 8, 9, 10]))
    rc = cfg_of('D05', ref, {**TASKS[task], 'exit_share': 1.0, 'mode': 'physics', 'num_envs': n, 'seed': SEED})

    from env import GraspEnv
    e5 = GraspEnv(replace(rc, mode='geometric', num_envs=16), DEV)            # only gives the network its sizes

    def swap(use):
        """D1 with components replaced by those of the D0.5 policy."""
        def fn(e):
            p, r5 = load_policy(path, e, c), load_policy(ref, e5, rc)

            def g(e_):
                a, b = p(e_).clone(), r5(e_)
                x = torch.cat((b[:, :6], (b[:, 6:7].clamp(-1, 1) + 1) / 2 * rc.vg_max / c.vg_xy, torch.zeros_like(a[:, 7:])), -1)
                a[:, use] = x[:, use]
                return e_.make_plan(a)
            return g
        return fn
    run('grasp yaw of D0.5', swap([0]))
    run('time of D0.5', swap([1]))
    run('exit of D0.5', swap([2, 3, 4, 5, 10]))
    run('v, yaw rate of D0.5', swap([6, 7, 8, 9]))
    run('v, yaw rate, grasp yaw of D0.5', swap([0, 6, 7, 8, 9]))
    run('v, yaw rate, time of D0.5', swap([1, 6, 7, 8, 9]))
    run('v, yaw rate, grasp yaw, time of D0.5', swap([0, 1, 6, 7, 8, 9]))
    run('everything of D0.5 (decoder check)', swap(list(range(11))))

    def noisy(idx, std):
        def fn(e):
            r5 = load_policy(ref, e5, rc)
            g_ = torch.Generator(DEV).manual_seed(1)

            def g(e_):
                b = r5(e_)
                a = torch.cat((b[:, :6], (b[:, 6:7].clamp(-1, 1) + 1) / 2 * rc.vg_max / c.vg_xy, torch.zeros(e_.N, 4, device=DEV)), -1)
                a[:, idx] += std * torch.randn(e_.N, len(idx), device=DEV, generator=g_)
                return e_.make_plan(a)
            return g
        return fn
    for s in (0.15, 0.3, 0.6):
        run(f'D0.5 + noise {s} on v', noisy([6, 7, 8], s))
        run(f'D0.5 + noise {s} on yaw rate', noisy([9], s))
        run(f'D0.5 + noise {s} on exit yaw', noisy([10], s))
        run(f'D0.5 + noise {s} on the 6 shared components', noisy([0, 1, 2, 3, 4, 5], s))
    save('d1_diagnosis', out)


def figures():
    """Figures of README, stage 3, from results/stage3/paired.json (python compare.py report --name paired ...)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e8e7e3', 'axes.axisbelow': True, 'font.size': 9})
    T = json.load(open(OUT / 'paired.json'))['tasks']
    col, ink = {'D05': '#257de0', 'D0': '#f47230'}, '#666666'
    name = {'D05': 'D0.5', 'D0': 'D0', 'brake': 'stop, then straight', 'straight': 'straight', 'tuned': 'straight, tuned'}
    P = {'success': ('true success [%]', lambda r: [100 * x for x in r['success']]), 'limits': ('true success within limits [%]', lambda r: [100 * x for x in r['success_in_limits']]),
         'pushed': ('object pushed before IR [%]', lambda r: [100 * x for x in r['pushed']]), 'excess': ('excess depth > 1 mm [% of all episodes]', lambda r: [100 * x for x in r['excess_rate']]),
         'jerk': ('squared jerk integral, successes [m2/s5]', lambda r: r['succeeded']['jerk_int']), 'time': ('time, successes [s]', lambda r: r['succeeded']['time'])}
    M = T['T5']['methods']
    fig, ax = plt.subplots(2, 3, figsize=(14, 7))
    for a, (t, f) in zip(ax.flat, P.values()):
        for m in col:
            y = [f(M[f'{m}@{x}M']) for x in (5, 10, 15, 20)]
            a.errorbar((5, 10, 15, 20), [v[0] for v in y], [[v[0] - v[1] for v in y], [v[2] - v[0] for v in y]], color=col[m], lw=2, marker='o', ms=6, elinewidth=1)
            a.text(20.4, y[-1][0], name[m], va='center', color='#191919')
        for m, x in (('brake', 5.5), ('straight', 11.5), ('tuned', 13)):
            v = f(M[m])[0]
            a.axhline(v, color=ink, lw=1, ls='--')
            a.annotate(name[m], (x, v), xytext=(0, -3 if m == 'tuned' and t.startswith('true success [') else 3), textcoords='offset points', va='top' if m == 'tuned' and t.startswith('true success [') else 'bottom', fontsize=7.5, color=ink)
        a.set_title(t, fontsize=10)
        a.set(xlabel='million transitions', xlim=(4.3, 22.5), xticks=(5, 10, 15, 20))
    fig.suptitle('T5, 2048 identical episodes, mean action, one training seed. Bars: 95 % interval over episodes. Dashed: methods without learning', fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, .97))
    fig.savefig(OUT / 'curves.png', dpi=110)

    fig, ax = plt.subplots(2, 3, figsize=(14, 8.5))
    for row, (t, w) in zip(ax, (('T5', 'T5'), ('T5H', 'T5, only 0.4-0.5 m/s and 30-90 deg'))):
        for a, (x, y) in zip(row, (('jerk', 'success'), ('excess', 'success'), ('time', 'jerk'))):
            for m, l in (('D05', 'D05@20M'), ('D0', 'D0@20M'), ('brake', 'brake'), ('straight', 'straight'), ('tuned', 'tuned')):
                r = T[t]['methods'][l]
                u, v = P[x][1](r), P[y][1](r)
                a.errorbar(u[0], v[0], [[v[0] - v[1]], [v[2] - v[0]]], [[u[0] - u[1]], [u[2] - u[0]]], color=col.get(m, ink), marker='o', ms=8, elinewidth=1)
                right = u[0] < sum(P[x][1](T[t]['methods'][q])[0] for q in ('brake', 'tuned')) / 2 if x != 'time' else m not in ('D05', 'tuned')
                right &= (x, m) != ('excess', 'D0')
                a.annotate(name[m], (u[0], v[0]), xytext=(9 if right else -9, -13 if (x, m) == ('time', 'tuned') else 7), textcoords='offset points', ha='left' if right else 'right', fontsize=8.5)
            a.set(xlabel=P[x][0], ylabel=P[y][0])
            a.margins(.14)
        row[1].set_title(w, fontsize=10)
    fig.suptitle('2048 identical episodes per method, 20 M transitions, one training seed. Bars: 95 % interval over episodes', fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, .97))
    fig.savefig(OUT / 'tradeoff.png', dpi=110)

    fig, ax = plt.subplots(1, 4, figsize=(14, 4), sharey=True)
    ts = ('T0', 'T1', 'T2', 'T3', 'T4', 'T5', 'T5H', 'T6')
    for a, (q, t, s) in zip(ax, (('success', 'true success [points]', 100), ('jerk_int', 'squared jerk integral [m2/s5]', 1), ('excess_over_1mm', 'excess depth > 1 mm [points]', 100), ('time', 'time [s]', 1))):
        for m, o in (('D05', -.14), ('D0', .14)):
            for i, k in enumerate(ts):
                p = T[k]['pairs'][f'{m}@20M - brake']
                d = [s * x for x in (p[q]['diff'] if q == 'success' else p['both_succeed'][q]['diff'])]
                a.errorbar(d[0], i + o, xerr=[[d[0] - d[1]], [d[2] - d[0]]], color=col[m], marker='o', ms=6, elinewidth=1.5, label=name[m] if i == 0 else None)
        a.axvline(0, color=ink, lw=1)
        a.set_title(t, fontsize=10)
    ax[0].set_yticks(range(len(ts)), ts)
    ax[0].invert_yaxis()
    ax[0].legend(frameon=False, loc='upper left')
    fig.suptitle('Learned policy (20 M) minus "stop, then straight" on the same episodes; all but success: only episodes where both succeed. Bars: 95 % interval over episodes', fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, .96))
    fig.savefig(OUT / 'against_brake.png', dpi=110)


def stalled(runs, n=2048, task='T5'):
    """State of the approach of every policy 12-13 s after the start, for the episodes that never reach the object."""
    import sim
    from train import load_policy
    back, out = sim.PhysicsBackend(make(mode='physics', stage='S5', num_envs=n, seed=SEED)), {}
    for label, path in runs:
        c = cfg_of(label, path, {**TASKS[task], 'exit_share': 1.0, 'mode': 'physics', 'num_envs': n, 'seed': SEED})
        env, log = E_env(c, back), []
        act = load_policy(path, env, c)

        def watch(e):
            pl, k = e.make_plan(act(e)), e.episode_length_buf
            if len(log) < 130:
                obj = back.obj_p - e.scene['obj']
                log.append(dict(step=k.clone(), dist=(e.grasp_p - e.ref[0][:, :3]).norm(dim=-1), speed=e.ref[1][:, :3].norm(dim=-1), v_way=pl['c2'][:, :2, 1].norm(dim=-1), T1=pl['T1'],
                                put_off=torch.where(e.hist_ok, pl['T1'] - e.eta, 0 * pl['T1']), moved=obj.norm(dim=-1), infeasible=(pl['ratio'] > 1.001).float()))
            return pl
        env.gen.manual_seed(SEED)
        with torch.inference_mode():
            k = {q: x.cpu() for q, x in E.rollout(env, watch).items()}
        L = {q: torch.stack([x[q] for x in log]).float().cpu() for q in log[0]}
        never = classes(k) == 2
        q5 = lambda x: [round(float(v), 4) for v in x.flatten().quantile(torch.tensor([.05, .25, .5, .75, .95]))]
        out[label] = dict(n=int(never.sum()), first_episode=bool((L['step'][-1, never] > 120).all()), **{q: q5(L[q][120:130][:, never]) for q in L if q not in ('step', 'put_off', 'infeasible')} if never.any() else {},
                          put_off_share=float((L['put_off'][120:130][:, never] > 0.02).float().mean()), infeasible_share=float(L['infeasible'][120:130][:, never].mean()),
                          per_episode={q: [round(float(v), 4) for v in L[q][120:130][:, never].mean(0)] for q in ('dist', 'v_way', 'T1', 'moved')})
        print('RES', label, out[label], flush=True)
    save('stalled', out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('what', choices=('collect', 'report', 'reward', 'd1', 'stalled', 'figures'))
    ap.add_argument('--tasks', nargs='*', default=['T5'])
    ap.add_argument('--runs', nargs='*', default=[])
    ap.add_argument('--pairs', nargs='*', default=PAIRS, help='a:b')
    ap.add_argument('--episodes', type=int, default=2048)
    ap.add_argument('--tag', default='')
    ap.add_argument('--stage', default='stage4', help='directory under results')
    ap.add_argument('--name', default='report')
    ap.add_argument('--set', nargs='*')
    a = ap.parse_args()
    OUT = HERE / 'results' / a.stage
    EP = OUT / 'ep'
    if a.what == 'collect':
        collect(a.tasks, [tuple(r.split('=', 1)) if '=' in r else (r, None) for r in a.runs], a.episodes, parse_set(a.set), a.tag)
        sys.stdout.flush()
        import os
        os._exit(0)
    if a.what in ('reward', 'd1', 'stalled'):
        reward(a.tasks[0], a.episodes) if a.what == 'reward' else stalled([r.split('=', 1) for r in a.runs], a.episodes, a.tasks[0]) if a.what == 'stalled' else d1(*a.runs, n=a.episodes, task=a.tasks[0])
        sys.stdout.flush()
        import os
        os._exit(0)
    if a.what == 'figures':
        sys.exit(figures())
    report([tuple(p.split(':')) for p in a.pairs], a.name)
