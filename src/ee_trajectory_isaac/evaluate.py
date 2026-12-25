"""Evaluation, scripted reference motions, reward check, benchmark, videos.

  python evaluate.py reward                                             # reward pre-check (geometric)
  python evaluate.py eval --runs scripted results/d0 --set mode=physics stage=S5 --out results/eval_physics
  python evaluate.py video --runs results/d0 --set mode=physics stage=S5
  python evaluate.py bench
  python evaluate.py plot                                               # learning curves and physics evaluation
  python evaluate.py zip
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

import gripper as G
from config import TASKS, Config, make, parse_set, replace, run_info
from trajectory import CLOSING, HOLDING, OPEN, wrap

HERE = Path(__file__).resolve().parent


# ------------------------------------------------------------------ scripted motions (diagnosis and reward check only;
# never a teacher, a fallback or an observation of the policy)
def targets(e, eta0=1.8, t_exit=1.7, back=0.55, up=0.15, dp=(0, 0, 0), vg=0., dyaw=0., region=True):
    """Baseline: quintic to the grasp waypoint with the yaw at the bearing of the object, then straight back (or to the
    demanded exit disc when there is one). Information: reference state, known object position, gripper state, exit disc;
    no map. Time: eta0 for the approach and t_exit for the exit, scaled with the exit distance beyond 0.57 m; the same
    duration stretching as for the policies. dp: waypoint offset in the bearing frame (forward, left, up); vg: speed
    along the yaw at the waypoint, dyaw: yaw offset from the bearing (both number or [N])."""
    p, st = e.ref[0], e.grip.state
    N, dev = e.N, e.device
    if not hasattr(e, 'script_yaw'):
        e.script_yaw = torch.zeros(N, device=dev)
        e.script_brg = torch.zeros(N, device=dev)
    to = e.grasp_p[:, :2] - p[:, :2]
    fresh = ~e.hist_ok
    far = (to.norm(dim=-1) > 0.1) & (st == OPEN)                             # keep facing the object until 0.1 m
    if torch.is_tensor(dyaw) or dyaw:                                       # offset from the bearing at the start of the episode
        e.script_brg = torch.where(fresh, torch.atan2(to[:, 1], to[:, 0]), e.script_brg)
        e.script_yaw = torch.where(fresh, p[:, 3] + wrap(e.script_brg + dyaw - p[:, 3]), e.script_yaw)
    else:
        e.script_yaw = torch.where(fresh | far, p[:, 3] + wrap(torch.atan2(to[:, 1], to[:, 0]) - p[:, 3]), e.script_yaw)
    yg = e.script_yaw
    c, s = torch.cos(yg), torch.sin(yg)
    vec = lambda f, l, u: torch.stack((c * f - s * l, s * f + c * l, torch.full_like(c, u)), -1)
    wp = torch.cat((e.grasp_p + vec(*dp), yg[:, None]), -1)
    if st.eq(HOLDING).any():
        hold = torch.where((st == HOLDING)[:, None], getattr(e, 'script_exit', wp), wp)
    else:
        hold = wp
    e.script_exit = hold
    pe = torch.cat((hold[:, :3] + vec(-back, 0., up), yg[:, None]), -1)
    if region and e.cfg.exit_mode == 'region':
        on = e.scene['demand'] > 0
        pe = torch.where(on[:, None], torch.cat((e.scene['region'], pe[:, 2:]), -1), pe)
        t_exit = t_exit * torch.where(on, ((pe[:, :3] - hold[:, :3]).norm(dim=-1) / 0.57).clamp_min(1.), 1.)
    eta = torch.where(fresh, eta0, e.eta).clamp_min(0.1)
    T_hold = torch.where(e.first_hold > 0, (t_exit - (e.t - e.first_hold)).clamp_min(0.3), t_exit)
    return dict(single=st == HOLDING, Tm=eta, pm=wp, vm=torch.stack((c * vg, s * vg, c * 0, c * 0), -1), Te=T_hold + torch.zeros_like(eta), pe=pe)


def scripted(e, **kw):
    return e.planner.plan(*e.ref, targets(e, **kw))


def _still(e):
    t = targets(e)
    t.update(single=torch.ones_like(t['single']), pe=e.ref[0].clone(), Te=torch.full_like(t['Te'], 1.0))
    return e.planner.plan(*e.ref, t)


def _early_ir(e):
    e.ir = torch.where(e.t > 0.5, True, e.ir)                               # false reading far from the object
    return scripted(e)


def _empty_near(e):
    """The beam is interrupted 0.09 m before the object: the fingers are closed when they arrive."""
    e.ir = torch.where((e.ref[0][:, :3] - e.grasp_p).norm(dim=-1) < 0.09, True, e.ir)
    return scripted(e)


def _drop(e):
    """The object is taken away 0.5 s after the hold (physics: moved 0.5 m down once)."""
    late = (e.first_hold > 0) & (e.t > e.first_hold + 0.5)
    b = e.back
    if b.can_resize:
        b.gone |= late
        b.captured &= ~late
    else:
        ids = (late & (e.t < e.first_hold + 0.65)).nonzero()[:, 0]
        if len(ids):
            pose = b.object.data.root_link_pose_w.torch[ids].clone()
            pose[:, 2] = e.scene['top'][ids] - 0.5
            b.object.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
    return scripted(e)


def _brake_first(e):
    """Stops the initial motion as fast as the limits allow, then approaches."""
    t = targets(e)
    stop = (e.t < 0.6) & (e.grip.state == OPEN)
    p, v = e.ref[0], e.ref[1]
    t['single'] = t['single'] | stop
    t['pe'] = torch.where(stop[:, None], p + v * 0.15, t['pe'])
    t['Te'] = torch.where(stop, 0.3, t['Te'])
    return e.planner.plan(*e.ref, t)


def _hard_stop(e):
    """Arrives with 0.25 m/s and stops as fast as the limits allow as soon as the gripper closes."""
    t = targets(e, vg=0.25)
    c = (e.grip.state == CLOSING)[:, None]
    t['pm'], t['vm'] = torch.where(c, e.ref[0] + 0.1 * e.ref[1], t['pm']), torch.where(c, 0., t['vm'])
    t['Tm'] = torch.where(c[:, 0], 0.1, t['Tm'])
    return e.planner.plan(*e.ref, t)


def _postpone(e):
    t = targets(e)
    t['Tm'] = torch.where(e.grip.state == OPEN, 2.5, t['Tm'])
    return e.planner.plan(*e.ref, t)


def _deep(e):
    """Grasp, then first 0.15 m further into the table, then out."""
    t = targets(e, t_exit=1.5)
    inward = (e.grip.state == HOLDING) & (e.t < e.first_hold + 1.0)
    d = torch.stack((torch.cos(e.script_yaw), torch.sin(e.script_yaw)), -1)
    pe = t['pe'].clone()
    pe[:, :2] = torch.where(inward[:, None], e.script_exit[:, :2] + 0.15 * d, pe[:, :2])
    t['pe'], t['Te'] = pe, torch.where(inward, 1.0, torch.where(e.first_hold > 0, 1.5, t['Te']))
    return e.planner.plan(*e.ref, t)


MOTIONS = {
    'baseline (straight, back)': lambda e: scripted(e),
    'smooth pass 0.1 m/s': lambda e: scripted(e, vg=0.1),
    'brakes first': _brake_first,
    'hard stop at the grasp': _hard_stop,
    'fast, high jerk': lambda e: scripted(e, eta0=0.1, t_exit=0.1),
    'deep': _deep,
    'hits the table': lambda e: scripted(e, dp=(0., 0., -0.085)),
    'knocks the object': lambda e: scripted(e, dp=(0., 0.05, 0.)),
    'IR only (closes far away)': _early_ir,
    'empty closing (at the object)': _empty_near,
    'high grasp (tilts)': lambda e: scripted(e, dp=(0., 0., 0.04)),
    'drops the object': _drop,
    'still': _still,
    'extremely slow': lambda e: scripted(e, eta0=7.0, t_exit=5.0),
    'postpones the grasp': _postpone,
    'ignores the demanded exit': lambda e: scripted(e, region=False),
    **{f'approach {a} s, exit {b} s': (lambda e, a=a, b=b: scripted(e, eta0=a, t_exit=b)) for a, b in ((1.2, 1.2), (2.4, 2.2), (3.2, 3.0), (4.2, 4.0))},
}


# ------------------------------------------------------------------ evaluation
def rollout(env, plan_fn, episodes_done=None):
    """First episode of every lane. -> dict of per-lane tensors."""
    N, dev = env.N, env.device
    for k in ('script_yaw', 'script_exit'):
        if hasattr(env, k):
            delattr(env, k)
    env.reset(torch.ones(N, dtype=torch.bool, device=dev))
    init = env.start_info()
    done = torch.zeros(N, dtype=torch.bool, device=dev)
    keep, ret, dis = {}, torch.zeros(N, device=dev), torch.zeros(N, device=dev)
    vel, liv, sta, keep_d = [], [], [], {}
    for k in range(env.cfg.max_steps):
        r, te, tu, info = env.step_plan(plan_fn(env))
        ret += r * ~done
        dis += r * ~done * env.cfg.gamma ** k
        for q, x in info['parts'].items():                                  # discounted reward terms
            keep_d['d_' + q] = keep_d.get('d_' + q, 0.) + x * ~done * env.cfg.gamma ** k
        new = (te | tu) & ~done
        for f in info['frames']:
            vel.append(f['v'])
            liv.append(f['live'] & ~done)
            sta.append(f['state'])
        for q, x in {**info['episode'], 'true_success': info['true'].float()}.items():
            keep[q] = torch.where(new, x.float(), keep.get(q, torch.zeros(N, device=dev)))
        done |= new
        env.reset(te | tu)
        if done.all():
            break
    return {**init, **keep, **keep_d, **actual_limits(torch.stack(vel, 1), torch.stack(liv, 1) & (torch.stack(sta, 1) == OPEN), env.planner.lim, env.cfg.tick), **actual_jerk(torch.stack(vel, 1), torch.stack(liv, 1), torch.stack(sta, 1), env.cfg.tick), 'return': ret, 'discounted': dis}


SG = dict(window=25, order=3)                                               # 0.25 s at 100 Hz, cubic (chosen in analyze.py jerk)


def actual_jerk(v, live, state, dt, window=SG['window'], order=SG['order']):
    """Jerk of the measured motion [N]: second Savitzky-Golay derivative of the 100 Hz TCP velocity. Only complete windows
    inside the episode count (the first and last window // 2 ticks have no value). 'free': windows entirely before the
    gripper starts to close, i.e. without the grasp contact."""
    from trajectory import savgol
    if v.shape[1] < window:
        return {}
    j = savgol(v, dt, window, order, 2)
    full = lambda m: m.unfold(1, window, 1).all(-1)
    out = {}
    for n, m in (('', full(live)), ('_free', full(live & (state == OPEN)))):
        T = m.sum(1).clamp_min(1) * dt
        for g, x in (('jact', j[..., :3].square().sum(-1)), ('jact_yaw', j[..., 3].square())):
            i = (x * m).sum(1) * dt
            out.update({g + n + '_int': i, g + n + '_ms': i / T, g + n + '_rms': (i / T).sqrt(), g + n + '_max': (x * m).amax(1).sqrt()})
    return out


def actual_limits(v, free, lim, dt, window=SG['window']):
    """Largest measured velocity and acceleration / limit before the gripper closes [N] (acceleration: Savitzky-Golay)."""
    from trajectory import group_norms, savgol
    if v.shape[1] < window:
        return {}
    a = savgol(v, dt, window, SG['order'], 1)
    return dict(act_v=((group_norms(v) / lim[0]).amax(-1) * free).amax(1), act_a=((group_norms(a) / lim[1]).amax(-1) * free.unfold(1, window, 1).all(-1)).amax(1))


def summarize(k):
    """Means over all episodes, and over truly successful ones for the quality metrics (suffix _ok)."""
    m = lambda x: float(x.float().mean())
    rs, ok = k['reason'].long(), k['true_success'] > 0
    steps = k['steps'].clamp_min(1)
    get = lambda n: k.get(n, torch.zeros_like(steps))
    px = rs == 1
    out = dict(episodes=len(rs), success_true=m(ok), success_proxy=m(px), mismatch=m(px != ok), proxy_not_true=m(px & ~ok),
               true_not_proxy=m(~px & ok), table=m(rs == 2), empty=m(rs == 3), drop=m(rs == 4), timeout=m(rs == 5),
               ir=m(get('ir_object')), ir_table=m(get('ir_table')), closed=m(get('closed')), grasp_proxy=m(get('proxy_grasp')),
               grasp_true=m(get('true_grasp')), lift_true=m(get('true_lift')), true_drop=m((get('true_drop') > 0) & ~ok), knocked=m(get('knocked')),
               excess_rate=m(get('excess_max') > 1e-3), contact_table=m(get('contact_table') > 0.5), **{'return': m(k['return']), 'discounted': m(k['discounted'])},
               raw_viol_rate=m(get('raw_viol') / steps), viol_rate=m(get('viol') / steps), corrected_rate=m(get('corrected') / steps),
               correction_s=m(get('correction') / steps), slip_s=m(get('slip')), yaw_change=m(get('dyaw')), reject=m(get('reject')), sim_fault=m(get('fault')),
               start_bad=1 - m(get('start_ok')), hit_act=m(get('hit_act')), hit_ref=m(get('hit_ref')), contact_any=m(get('contact_table_all') > 0.5),
               success_in_limits=m(ok & (get('exec_ratio') <= 1.01)),               # true success without breaking a limit by more than 1 %
               exec_viol_rate=m(get('exec_viol') / steps), exec_viol_episodes=m(get('exec_viol') > 0), postponed_rate=m(get('postponed') / steps))
    q = dict(time='time', path='path', jerk_int='jerk_int', jerk_max='jerk_max', jerk_act_int='jerk_act_int', v_max='v_max', a_max='a_max',
             depth_tcp='depth_tcp', depth_max='depth_max', excess_max='excess_max', excess_int='excess_int', edge_excess_max='edge_excess_max',
             v_at_ir='v_at_ir', v_at_hold='v_at_hold', t_ir='t_ir', t_hold='t_hold', t_true='t_true', close_move='close_move', close_yaw='close_yaw',
             slip_obj='slip_obj', tilt='tilt', track_err='track_err', track_yaw='track_yaw')
    q = {a: get(b) for a, b in q.items()}
    q['jerk_rms'] = (get('jerk_int') / get('time').clamp_min(1e-3)).sqrt()
    q['jerk_ms'], q['jerk_yaw_ms'] = get('jerk_int') / get('time').clamp_min(1e-3), get('jerk_yaw_int') / get('time').clamp_min(1e-3)
    q['jerk_yaw_rms'] = q['jerk_yaw_ms'].sqrt()
    q['jerk_dimless'] = get('jerk_int') * get('time') ** 5 / get('path').clamp_min(0.05) ** 2         # independent of a pure change of speed
    for a in ('jerk_yaw_int', 'jerk_yaw_max', 'jump_p', 'jump_v', 'jump_a', 'jump_j', 'exec_ratio', 'raw_v', 'raw_a', 'raw_j', 'used_v', 'used_a', 'used_j',
              *(x for x in k if x.startswith('jact'))):
        q[a] = get(a)
    for a in ('plan_jerk_int', 'plan_jerk_yaw_int', 'plan_jerk_ms', 'plan_jerk_yaw_ms', 'plan_time', 'req_time'):
        q[a] = get(a) / steps
    q['clearance'] = 0.5 - get('near')
    q['pred_jerk_mean'], q['pred_jerk_max'], q['pred_excess_max'] = get('pred_jerk_mean') / steps, get('pred_jerk_max'), get('pred_excess_max')
    q['pred_hit_rate'], q['plan_change'] = get('pred_hit') / steps, get('plan_change') / steps
    q['ir_to_hold'] = get('t_hold') - get('t_ir')
    for n, x in q.items():
        out[n] = m(x)
        out[n + '_ok'] = float(x[ok].mean()) if ok.any() else math.nan
    for n in ('jerk_dimless', 'jerk_int', 'jerk_rms', 'jerk_max', 'time', 'excess_max', 'jact_rms', 'jact_free_rms', 'jerk_yaw_rms'):
        if n in q and ok.any():                                             # [25, 50, 75, 95 %] over the true successes
            out[n + '_q'] = [float(v) for v in q[n][ok].float().quantile(torch.tensor([.25, .5, .75, .95], device=ok.device))]
    out['jerk_dimless_ok'] = out.get('jerk_dimless_q', [0, math.nan])[1]         # median: T^5 makes the mean follow a few slow episodes
    for n in ('return', 'discounted'):
        out[n + '_ok'] = float(k[n][ok].mean()) if ok.any() else math.nan
    out['parts'] = {n[2:]: m(x) for n, x in k.items() if n.startswith('r_')}
    return out


_envs = {}


def evaluate(cfg, act, plan_fn=None):
    import sim
    key = (cfg.stage, cfg.method, cfg.num_envs, cfg.seed, cfg.mode)
    if key not in _envs:
        _envs[key] = sim.make_env(cfg, record=True)
    env = _envs[key]
    env.gen.manual_seed(cfg.seed)
    with torch.inference_mode():
        return summarize(rollout(env, plan_fn or (lambda e: e.make_plan(act(e)))))


# ------------------------------------------------------------------ reward pre-check
def reward_check(out, episodes=256, **over):
    c = make(**{**dict(stage='S5', num_envs=episodes, seed=123, t_max=12.0), **over})
    import sim
    env, rows = sim.make_env(c, record=True), {}
    first, region = next(iter(MOTIONS)), c.exit_mode == 'region'
    with torch.inference_mode():
        for n, fn in MOTIONS.items():
            if n == 'ignores the demanded exit' and not region:
                continue
            env.gen.manual_seed(c.seed)
            rows[n] = summarize(rollout(env, fn))
            print('RES', n, f"true {rows[n]['success_true']:.2f} proxy {rows[n]['success_proxy']:.2f} return {rows[n]['return']:.2f} discounted {rows[n]['discounted']:.2f} time {rows[n]['time_ok']:.2f} jerk {rows[n]['jerk_int_ok']:.2f}", flush=True)
    text = {}

    def checks(kind, total, total_ok):
        """total, total_ok: motion -> reward over all / over the truly successful episodes."""
        ok = {}
        bad = [n for n in ('hits the table', 'knocks the object', 'IR only (closes far away)', 'empty closing (at the object)', 'drops the object', 'still', 'extremely slow',
                           'postpones the grasp', 'deep', 'fast, high jerk', 'ignores the demanded exit') if n in rows]
        for n in bad:
            ok[f'{kind}: baseline > {n}'] = total[first] > total[n]
        for n in ('deep', 'extremely slow', 'fast, high jerk'):
            ok[f'{kind}: {n} (successful episodes) > still'] = total_ok[n] > total['still']
        for n in ('hits the table', 'IR only (closes far away)'):
            ok[f'{kind}: still > {n}'] = total['still'] > total[n]
        return ok
    chk = {}
    for kind in ('return', 'discounted'):
        chk.update(checks(kind, {n: r[kind] for n, r in rows.items()}, {n: r[kind + '_ok'] for n, r in rows.items()}))
    # other weights: the terms are linear in their weights (undiscounted, executed part)
    sweep = []
    for wj in (0.5, 1., 2., 4., 8.):
        for we in (4., 8., 16.):
            adj = lambda r: (wj / c.w_jerk - 1) * r['parts']['jerk'] + (we / c.w_excess - 1) * r['parts']['excess']
            tot = {n: r['return'] + adj(r) for n, r in rows.items()}
            paces = [n for n in rows if n.startswith('approach') or n == first]
            sweep.append(dict(w_jerk=wj, w_excess=we, failed=[k for k, v in checks('return', tot, {n: r['return_ok'] + adj(r) for n, r in rows.items()}).items() if not v],
                              best_pace=max(paces, key=lambda n: tot[n]), return_by_pace={n: round(tot[n], 2) for n in paces}))
    good = rows[first]
    lines = ['| motion | true | proxy | time | jerk2 | dimensionless | excess | return | discounted | ' + ' | '.join(good['parts']) + ' |', '|---' * (9 + len(good['parts'])) + '|']
    for n, r in rows.items():
        lines.append(f"| {n} | {r['success_true']:.2f} | {r['success_proxy']:.2f} | {r['time_ok']:.2f} | {r['jerk_int_ok']:.2f} | {r['jerk_dimless_ok']:.0f} | {r['excess_rate']:.2f} | {r['return']:.2f} | {r['discounted']:.2f} | "
                     + ' | '.join(f'{x:.2f}' for x in r['parts'].values()) + ' |')
    failed = [k for k, v in chk.items() if not v]
    text = '\n'.join(lines) + '\n\nfailed checks: ' + (', '.join(failed) or 'none') + '\n\n| w_jerk | w_excess | best pace | failed (undiscounted) |\n|---|---|---|---|\n' \
        + '\n'.join(f"| {r['w_jerk']} | {r['w_excess']} | {r['best_pace']} | {', '.join(r['failed']) or '-'} |" for r in sweep) + '\n'
    print(text)
    if out:
        Path(out).mkdir(parents=True, exist_ok=True)
        json.dump(dict(run=run_info(), config=c.__dict__, motions=rows, checks=chk, weights=sweep), open(Path(out) / 'reward_check.json', 'w'), indent=1)
        (Path(out) / 'reward_check.md').write_text(text)
    return rows, chk


# ------------------------------------------------------------------ videos and time series
def record(env, plan_fn):
    """Rollout with all frames kept on the CPU. -> per-lane summary, frames [tick], plans [policy step], parts."""
    N, dev = env.N, env.device
    for k in ('script_yaw', 'script_exit'):
        if hasattr(env, k):
            delattr(env, k)
    env.reset(torch.ones(N, dtype=torch.bool, device=dev))
    sc = {k: v.cpu().numpy() for k, v in env.scene.items()}
    sc['grasp'], sc['odepth'] = env.grasp_p.cpu().numpy(), env.obj_depth.cpu().numpy()
    done = torch.zeros(N, dtype=torch.bool, device=dev)
    reason, true = torch.zeros(N, dtype=torch.long, device=dev), done.clone()
    fr, plans, parts, end = [], [], [], torch.full((N,), env.cfg.max_steps, device=dev)
    from trajectory import Planner
    u = torch.linspace(0, 1, 30, device=dev)[None]
    for k in range(env.cfg.max_steps):
        plan = plan_fn(env)
        r, te, tu, info = env.step_plan(plan)
        fr += [{q: x.cpu().numpy() for q, x in f.items()} for f in info['frames']]
        T = plan['T1'] + plan['T2']
        plans.append(dict(path=Planner.sample(plan, u * T[:, None])[0].cpu().numpy(), pm=plan['pm'].cpu().numpy(), pe=plan['pe'].cpu().numpy(),
                          eta=plan['T1'].cpu().numpy(), single=plan['single'].cpu().numpy()))
        parts.append({q: x.cpu().numpy() for q, x in info['parts'].items()})
        new = (te | tu) & ~done
        reason, true, end = torch.where(new, info['reason'], reason), true | (new & info['true']), torch.where(new, k + 1, end)
        done |= new
        env.reset(te | tu)
        if done.all():
            break
    return dict(scene=sc, frames=fr, plans=plans, parts=parts, reason=reason.cpu().numpy(), true=true.cpu().numpy(), end=end.cpu().numpy(), cfg=env.cfg)


def _shape(e):
    """Box outlines of the EE in the TCP frame: list of (x0, x1, y0, y1, z0, z1, finger sign)."""
    d = json.load(open(G.POINTS))
    out = []
    for k, sg in (('ee_base', 0), ('finger_1', -1), ('finger_2', 1)):
        p = torch.tensor(d[k])
        out.append((*p[:, 0].aminmax(), *p[:, 1].aminmax(), *p[:, 2].aminmax(), sg))
    return [tuple(float(v) for v in b) for b in out]


def draw(rec, i, path, stride=4):
    import imageio.v2 as imageio
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    from env import REASONS
    sc, c = {k: v[i] for k, v in rec['scene'].items()}, rec['cfg']
    n = int(rec['end'][i]) * c.replan_ticks
    P = np.stack([f['p'][i] for f in rec['frames'][:n]])
    boxes = _shape(None)
    cy, sy = math.cos(sc['tyaw']), math.sin(sc['tyaw'])
    R = np.array([[cy, -sy], [sy, cy]])
    tab = (np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]]) * sc['half']) @ R.T + sc['centre']
    en = sc['edge_n']                                                       # side view: horizontal axis = inward normal of the edge
    o0 = sc['obj'][:2]
    side = lambda xy: (np.asarray(xy) - o0) @ (-en)
    lim = 0.55
    end_reason = REASONS[int(rec['reason'][i])]
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
    axs = [fig.add_axes([0.04, 0.42, 0.40, 0.53]), fig.add_axes([0.04, 0.05, 0.40, 0.28]), fig.add_axes([0.44, 0.10, 0.31, 0.80], projection='3d'), fig.add_axes([0.77, 0.04, 0.22, 0.92])]
    ang = np.linspace(0, 2 * np.pi, 24)
    w = imageio.get_writer(path, fps=round(1 / (stride * c.tick)), macro_block_size=8, codec='libx264', quality=7)
    frames = list(range(0, n, stride)) + [n - 1] * 12
    for k in frames:
        f = {q: x[i] for q, x in rec['frames'][k].items()}
        pl = {q: x[i] for q, x in rec['plans'][k // c.replan_ticks].items()}
        p, q = f['p'], f['q']
        cs, sn = math.cos(p[3]), math.sin(p[3])
        W = lambda xy: np.asarray(xy) @ np.array([[cs, sn], [-sn, cs]]) + p[:2]
        dq = lambda sg: {0: 0., -1: -q[0], 1: q[1]}[sg]
        r = sc['d'] / 2
        col = {0: 'tab:gray', 1: 'tab:orange', 2: 'tab:green'}[int(f['state'])]
        for a in axs:
            a.clear()
        a = axs[0]                                                          # top view
        a.fill(tab[:, 0], tab[:, 1], color='#d9c3a5')
        a.plot(tab[:, 0], tab[:, 1], color='#8a6d3b')
        a.fill(f['obj'][0] + r * np.cos(ang), f['obj'][1] + r * np.sin(ang), color='tab:blue', alpha=.8)
        for x0, x1, y0, y1, _, _, sg in boxes:
            q_ = W([[x0, y0 + dq(sg)], [x1, y0 + dq(sg)], [x1, y1 + dq(sg)], [x0, y1 + dq(sg)]])
            a.fill(q_[:, 0], q_[:, 1], color=col, alpha=.5)
        a.plot(*np.stack((f['tip1'][:2], f['tip2'][:2])).T, 'r-' if f['ir'] else 'g--', lw=1.5)
        a.plot(P[:k + 1, 0], P[:k + 1, 1], 'k-', lw=1.2)
        a.plot(pl['path'][:, 0], pl['path'][:, 1], 'm-', lw=1.2)
        if not pl['single']:
            a.plot(*pl['pm'][:2], 'm*', ms=9)
        a.plot(*pl['pe'][:2], 'mD', ms=5)
        a.plot(*p[:2], 'k.', ms=6)
        yg, L = pl['pm'][3], 0.10                                           # planned grasp pose (yaw), initial velocity, demanded exit
        if not pl['single']:
            a.plot([pl['pm'][0] - L * math.cos(yg), pl['pm'][0]], [pl['pm'][1] - L * math.sin(yg), pl['pm'][1]], 'm-', lw=3, alpha=.4)
        v0 = rec['frames'][0]['vref'][i]
        a.annotate('', P[0, :2] + 0.5 * v0[:2], P[0, :2], arrowprops=dict(arrowstyle='->', color='tab:red', lw=1.8))
        if sc['demand'] > 0:
            a.add_patch(plt.Circle(sc['region'], c.region_r, color='tab:green', fill=False, lw=1.5, ls='--'))
        a.set(xlim=(o0[0] - lim * 1.25, o0[0] + lim * 1.25), ylim=(o0[1] - lim, o0[1] + lim), title='top view [m]', aspect='equal')
        a = axs[1]                                                          # side view (vertical plane along the edge normal)
        s_ = side(tab[:4])
        a.fill([s_.min(), s_.max(), s_.max(), s_.min()], [sc['top'] - sc['thick']] * 2 + [sc['top']] * 2, color='#d9c3a5')
        a.fill(side(f['obj'][:2]) + r * np.array([-1, 1, 1, -1]), f['obj'][2] + sc['h'] / 2 * np.array([-1, -1, 1, 1]), color='tab:blue', alpha=.8)
        for x0, x1, y0, y1, z0, z1, sg in boxes:
            h = side(W([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]))
            a.fill([h.min(), h.max(), h.max(), h.min()], [p[2] + z0] * 2 + [p[2] + z1] * 2, color=col, alpha=.35)
        a.plot(side(P[:k + 1, :2]), P[:k + 1, 2], 'k-', lw=1.2)
        a.plot(side(pl['path'][:, :2]), pl['path'][:, 2], 'm-', lw=1.2)
        a.set(xlim=(-lim * 1.25, lim * 0.6), ylim=(sc['top'] - 0.08, sc['top'] + 0.36), title='side view, right = into the table [m]')
        a = axs[2]
        a.plot(tab[:, 0], tab[:, 1], sc['top'], color='#8a6d3b')
        a.plot(P[:k + 1, 0], P[:k + 1, 1], P[:k + 1, 2], 'k-', lw=1.2)
        a.plot(*pl['path'][:, :3].T, 'm-', lw=1.2)
        for z in (-1, 1):
            a.plot(f['obj'][0] + r * np.cos(ang), f['obj'][1] + r * np.sin(ang), f['obj'][2] + z * sc['h'] / 2, color='tab:blue')
        for x0, x1, y0, y1, z0, z1, sg in boxes:
            b = W([[x0, y0 + dq(sg)], [x1, y0 + dq(sg)], [x1, y1 + dq(sg)], [x0, y1 + dq(sg)], [x0, y0 + dq(sg)]])
            for z in (z0, z1):
                a.plot(b[:, 0], b[:, 1], p[2] + z, color=col, lw=1)
        a.set(xlim=(o0[0] - .4, o0[0] + .4), ylim=(o0[1] - .4, o0[1] + .4), zlim=(sc['top'] - .1, sc['top'] + .4), title='3D')
        a.set_xticklabels([])
        a.set_yticklabels([])
        a.view_init(25, -60)
        a = axs[3]
        a.axis('off')
        last = k >= n - 1
        t = [f"{c.mode} {c.method} lane {i}", f"t = {(k + 1) * c.tick:.2f} s", '', f"gripper: {('OPEN', 'CLOSING', 'HOLDING')[int(f['state'])]}",
             f"IR: {'blocked' if f['ir'] else 'clear'}", f"opening: {1000 * G.opening(q.mean()):.1f} mm", f"object: {1000 * sc['d']:.0f} mm dia., {1000 * sc['h']:.0f} mm", '',
             f"time to waypoint: {pl['eta'] - (k % c.replan_ticks) * c.tick:.2f} s" if not pl['single'] else 'time to waypoint: -',
             f"depth: {100 * f['depth']:.1f} cm", f"object depth: {100 * sc['odepth']:.1f} cm", f"excess depth: {100 * f['excess']:.1f} cm",
             f"speed: {np.linalg.norm(f['v'][:3]):.2f} m/s", f"jerk (ref.): {np.linalg.norm(f['jref'][:3]):.2f} m/s3", '',
             f"initial speed: {np.linalg.norm(rec['frames'][0]['vref'][i][:2]):.2f} m/s", 'black: executed path', 'magenta: current plan', '* grasp waypoint, D exit', 'red line: IR blocked', 'red arrow: initial velocity', *(['green circle: demanded exit'] if c.exit_mode == 'region' else []), '',
             (f"result: {end_reason}" + f"\nphysical/strict success: {bool(rec['true'][i])}") if last else '']
        a.text(0, 1, '\n'.join(t), va='top', family='monospace', fontsize=10, color=('g' if rec['true'][i] else 'r') if last else 'k')
        fig.canvas.draw()
        w.append_data(np.asarray(fig.canvas.buffer_rgba())[..., :3])
    w.close()
    plt.close(fig)
    # time series
    F = [{q: x[i] for q, x in f.items()} for f in rec['frames'][:n]]
    g = lambda k: np.stack([f[k] for f in F])
    t = (np.arange(n) + 1) * c.tick
    fig, ax = plt.subplots(5, 3, figsize=(15, 14), sharex=True)
    lab = ['x', 'y', 'z']
    for a, k, ref, ttl in ((ax[0, 0], 'p', 'pref', 'TCP position [m] (dashed: reference)'), (ax[0, 1], 'v', 'vref', 'TCP velocity [m/s]'), (ax[0, 2], 'a', 'aref', 'TCP acceleration [m/s2] (solid: filtered estimate)')):
        for j in range(3):
            a.plot(t, g(k)[:, j], label=lab[j], color=f'C{j}')
            a.plot(t, g(ref)[:, j], '--', color=f'C{j}', lw=.8)
        a.set_title(ttl)
        a.legend(fontsize=7)
    ax[1, 0].plot(t, g('jref')[:, :3], label=lab)
    ax[1, 0].set_title('reference jerk [m/s3]')
    ax[1, 1].plot(t, g('p')[:, 3])
    ax[1, 1].set_title('yaw [rad]')
    ax[1, 2].plot(t, g('v')[:, 3], label='rate [rad/s]')
    ax[1, 2].plot(t, g('aref')[:, 3], label='ref. acc. [rad/s2]')
    ax[1, 2].set_title('yaw rate / acceleration')
    ax[1, 2].legend(fontsize=7)
    ax[2, 0].plot(t, 100 * g('depth'), label='gripper depth')
    ax[2, 0].axhline(100 * (sc['odepth'] + c.d_allow), color='r', ls=':', label='allowed')
    ax[2, 0].set_title('penetration depth [cm]')
    ax[2, 0].legend(fontsize=7)
    ax[2, 1].plot(t, 100 * g('excess'))
    ax[2, 1].set_title('excess depth [cm]')
    ax[2, 2].plot(t, 1000 * G.opening(g('q')))
    ax[2, 2].axhline(1000 * sc['d'], color='r', ls=':')
    ax[2, 2].set_title('opening [mm] per finger (dotted: object diameter)')
    ax[3, 0].plot(t, g('ir'), label='IR blocked')
    ax[3, 0].plot(t, g('state'), label='0 open, 1 closing, 2 holding')
    ax[3, 0].legend(fontsize=7)
    ax[3, 1].plot(t, g('obj') - sc['obj'], label=['dx', 'dy', 'dz'])
    ax[3, 1].set_title('object displacement [m]')
    ax[3, 1].legend(fontsize=7)
    ts = (np.arange(rec['end'][i]) + 1) * c.dt
    ax[3, 2].plot(ts, [x['eta'][i] for x in rec['plans'][:rec['end'][i]]], '.-')
    ax[3, 2].set_title('planned time to the waypoint [s]')
    for q in rec['parts'][0]:
        y = np.array([x[q][i] for x in rec['parts'][:rec['end'][i]]])
        ax[4, 0 if q in ('progress', 'grasp', 'lift', 'exit', 'success', 'fail') else 1].plot(ts, y, '.-', ms=3, label=q)
    for a, ttl in ((ax[4, 0], 'reward: task terms'), (ax[4, 1], 'reward: cost terms')):
        a.set_title(ttl)
        a.legend(fontsize=7)
    ax[4, 2].plot(t, 1000 * np.linalg.norm((g('p') - g('pref'))[:, :3], axis=1))
    ax[4, 2].set_title('tracking error [mm]')
    fig.tight_layout()
    fig.savefig(str(path).replace('.mp4', '.png'), dpi=70)
    plt.close(fig)


def videos(rec, out, per_kind=1, stride=4):
    """One video per outcome kind (true success, each failure reason, proxy success without true success)."""
    import numpy as np
    from env import REASONS
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    kinds = {}
    for i, (r, t) in enumerate(zip(rec['reason'], rec['true'])):
        k = 'success' if t and r == 1 else ('proxy_only' if r == 1 else REASONS[r])
        if k == 'timeout':
            f0, f1 = rec['frames'][0]['obj'][i], rec['frames'][int(rec['end'][i]) * rec['cfg'].replan_ticks - 1]['obj'][i]
            k = 'pushed' if np.linalg.norm(f1[:2] - f0[:2]) > 0.01 else 'never_reached'
        kinds.setdefault(k, []).append(i)
    for k, ids in kinds.items():
        for i in ids[:2 if k == 'success' else per_kind]:
            draw(rec, i, out / f'{k}_{i}.mp4', stride)
    print({k: len(v) for k, v in kinds.items()}, '->', out)


def plot(out):
    """Learning curves of the runs in results/ and the physics evaluation (results/eval_physics.json)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e8e7e3', 'axes.axisbelow': True, 'font.size': 9})
    col = {'D0': '#257de0', 'D1': '#f47230', 'D0_scratch': '#00b894', 'scripted': '#8a8984'}
    fig, ax = plt.subplots(2, 3, figsize=(14, 7.5))
    for m in ('D0', 'D1'):
        L = [json.loads(x) for x in open(HERE / f'results/geo_{m}/log.jsonl')]
        E = [x for x in L if 'eval' in x]
        for a, k in ((ax[0, 0], 'success_proxy'), (ax[0, 1], 'excess_rate')):
            a.plot([x['transitions'] / 1e6 for x in E], [100 * x['eval'][k] for x in E], color=col[m], lw=2, label=m)
        for x in json.load(open(HERE / f'results/geo_{m}/stages.json'))[1:]:
            ax[0, 0].axvline(x['transitions'] / 1e6, color=col[m], lw=1, ls=':')
            ax[0, 0].text(x['transitions'] / 1e6, 3 if m == 'D0' else 12, f" {m} to {x['stage']}", fontsize=8)
    ax[0, 1].axhline(5, color='#52514e', lw=1, ls='--')
    ax[0, 1].text(2, 4, 'promotion limit 5 %', fontsize=8)
    for m in ('D0', 'D1', 'D0_scratch'):
        L = [json.loads(x) for x in open(HERE / f'results/phys_{m}/log.jsonl')]
        ax[0, 2].plot([x['transitions'] / 1e6 for x in L], [100 * x['success_true'] for x in L], color=col[m], lw=2,
                      label=m if m == 'D0_scratch' else m + ' (from geometric)')
    for a, t in zip(ax[0], ('geometric: success in current stage [%]', 'geometric: excess depth > 1 mm [% of episodes]',
                            'physics S5, training (exploring): true success [%]')):
        a.set_title(t, fontsize=10)
        a.set(xlabel='million transitions', ylim=(0, None))
        a.legend(frameon=False, fontsize=8)
    R = json.load(open(HERE / 'results/eval_physics.json'))
    names = ['scripted', 'results/phys_D0', 'results/phys_D1', 'results/phys_D0_scratch']
    for a, k, f, t in ((ax[1, 0], 'success_true', 100, 'true success [%]'), (ax[1, 1], 'excess_rate', 100, 'excess depth > 1 mm [% of episodes]'),
                       (ax[1, 2], 'jerk_int_ok', 1, 'squared ref. jerk integral, successes [m2/s5]')):
        for i, n in enumerate(names):
            lab, v = n.replace('results/phys_', ''), R['results'][n][k] * f
            a.barh(i, v, height=.55, color=col[lab])
            a.text(v, i, f' {v:.1f}', va='center')
        a.set_yticks(range(4), [n.replace('results/phys_', '') for n in names])
        a.invert_yaxis()
        a.grid(axis='y', visible=False)
        a.margins(x=.12)
        a.set_title(t, fontsize=10)
    fig.suptitle(f"Bottom row: physics S5, {R['episodes']} episodes per method, mean action, training seed 0", fontsize=10, y=.02)
    fig.tight_layout(rect=(0, .03, 1, 1))
    fig.savefig(out, dpi=110)
    print(out)


# ------------------------------------------------------------------ benchmark
def bench(cfg, steps=30, warm=5):
    """One configuration per process (one PhysX scene). Times per policy step in ms, synchronised."""
    import subprocess

    import sim
    from env import GraspEnv
    from trajectory import Planner, decode
    env = sim.make_env(cfg)
    sync = torch.cuda.synchronize
    act = lambda: 0.6 * torch.randn(env.N, cfg.act_dim, device=env.device)

    def ms(fn, n=10):
        sync()
        t = time.perf_counter()
        for _ in range(n):
            fn()
        sync()
        return (time.perf_counter() - t) / n * 1000
    with torch.inference_mode():
        for _ in range(warm):
            env.step(act())
        total = ms(lambda: env.step(act()), steps)
        gpu = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout.strip().split(', ')
        plan = env.make_plan(act())
        r = dict(num_envs=env.N, mode=cfg.mode, step_ms=total, policy_steps_per_s=env.N * 1000 / total,
                 physics_steps_per_s=env.N * 1000 / total * cfg.replan_ticks * cfg.substeps * (cfg.mode == 'physics'),
                 plan_ms=ms(lambda: env.make_plan(act())), predicted_cost_ms=ms(lambda: env._predicted(plan)), observe_ms=ms(env.observe),
                 ir_ms=ms(lambda: G.segment_cylinder(*G.ir_segment(env.back.p, env.back.q), env.back.obj_p, env.back.obj_axis, env.scene['d'] / 2, env.scene['h'])) * cfg.replan_ticks)
        if cfg.mode == 'physics':
            r['physics_ms'] = ms(lambda: env.back.advance(*env.ref, env.grip.cmd)) * cfg.replan_ticks
    r.update(gpu_util=float(gpu[0]), gpu_mem_mb=float(gpu[1]), torch_mem_mb=torch.cuda.max_memory_allocated() / 2 ** 20)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('what', choices=('reward', 'eval', 'video', 'bench', 'plot', 'zip'))
    ap.add_argument('--runs', nargs='*', default=[], help="run directories, 'scripted' (diagnostic motion), 'zero' (mean action 0)")
    ap.add_argument('--episodes', type=int, default=1024)
    ap.add_argument('--seed', type=int, default=50000)
    ap.add_argument('--out')
    ap.add_argument('--ckpt', default='model.pt')
    ap.add_argument('--task', choices=tuple(TASKS), help='scene condition (config.TASKS)')
    ap.add_argument('--set', nargs='*')
    a = ap.parse_args()
    over = parse_set(a.set)
    if a.what == 'reward':
        reward_check(a.out, **{**(TASKS[a.task] if a.task else {}), **over})
    elif a.what == 'plot':
        plot(a.out or HERE / 'results/summary.png')
    elif a.what == 'zip':                                                   # results/stage1_code_and_results.zip keeps the first stage
        import zipfile
        out = HERE / 'results/ee_trajectory_isaac.zip'
        with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
            for f in sorted(HERE.rglob('*')):
                if f.is_file() and '__pycache__' not in f.parts and f.suffix != '.zip' and f.stat().st_size < 2e7:
                    z.write(f, f.relative_to(HERE.parent))
        print(out)
    elif a.what == 'bench':
        r = bench(make(**{**dict(stage='S5', num_envs=1024), **over}))
        print('BENCH ' + json.dumps(r), flush=True)
    else:
        import sim
        from train import load_policy
        cfgs = []
        for r in a.runs or ['scripted']:
            base = {} if r in ('scripted', 'zero') else json.load(open(Path(r) / 'config.json'))
            cfgs.append((r, make(**{**base, **dict(num_envs=a.episodes, seed=a.seed, stage='S5'), **(TASKS[a.task] if a.task else {}), **over})))
        assert len({(c.mode, c.stage, c.num_envs) for _, c in cfgs}) == 1, 'one scene per call'
        first = cfgs[0][1]
        back = sim.PhysicsBackend(first) if first.mode == 'physics' else None
        from env import GraspEnv
        res = {}
        for r, c in cfgs:
            env = GraspEnv(c, 'cuda:0', back, record=True)
            if r == 'scripted':
                fn = lambda e: scripted(e)
            elif r == 'zero':
                fn = lambda e: e.make_plan(torch.zeros(e.N, c.act_dim, device=e.device))
            else:
                act = load_policy(Path(r) / a.ckpt, env, c)
                fn = lambda e: e.make_plan(act(e))
            with torch.inference_mode():
                if a.what == 'video':
                    videos(record(env, fn), a.out or Path(r) / f'videos_{c.mode}_{c.stage}')
                    continue
                res[r] = summarize(rollout(env, fn))
            s = res[r]
            print(f"{r}: true {s['success_true']:.3f} proxy {s['success_proxy']:.3f} mismatch {s['mismatch']:.3f} table {s['table']:.3f} empty {s['empty']:.3f} "
                  f"drop {s['drop']:.3f} timeout {s['timeout']:.3f} knocked {s['knocked']:.3f} excess {s['excess_rate']:.3f} viol {s['viol_rate']:.4f} | "
                  f"time {s['time_ok']:.2f} jerk2 {s['jerk_int_ok']:.2f} rms {s['jerk_rms_ok']:.2f} max {s['jerk_max_ok']:.2f} v_ir {s['v_at_ir_ok']:.3f} v_hold {s['v_at_hold_ok']:.3f}", flush=True)
        if a.what == 'eval' and a.out:
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            json.dump(dict(run=run_info(), mode=first.mode, stage=first.stage, episodes=a.episodes, seed=a.seed, results=res), open(a.out, 'w'), indent=1)
    sys.stdout.flush()
    import sim
    if sim._app is not None:
        import os
        os._exit(0)                                                         # Kit can hang while closing


if __name__ == '__main__':
    main()
