"""Evaluation of the long-range task on identical episodes, reward check, figures, videos.

  python far_eval.py collect --levels L0 L1 L2 --runs B0 B1 B2 B3 D05=<model.pt> D2A=<model.pt>    # results/ep (not in git) + results/<name>.json
  python far_eval.py report --name baselines
  python far_eval.py reward --levels L2                 # P1, P2, P3 and the weights on the diagnostic motions
  python far_eval.py figures --name ...
  python far_eval.py video --levels L2 --runs D2A=<model.pt>
Intervals: 95 % over the episodes of one trained policy, not over training seeds.
"""
import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import torch

from far_config import HERE, LEVELS, asdict, make, parse_set, run_info
from far_base import Old, Script
from far_env import REASONS, FarEnv
from trajectory import quintic

OUT, EP, DEV, SEED = HERE / 'results', HERE / 'results/ep', 'cuda:0', 80000
CODE = [HERE / f for f in ('far_check.py', 'far_env.py', 'far_policy.py', 'far_config.py', 'far_base.py', 'far_eval.py')] + [HERE.parent / 'ee_trajectory_isaac' / f for f in ('trajectory.py', 'gripper.py', 'sim.py', 'map_provider.py', 'env.py', 'config.py')]


def backend(c, tiles=1):
    import sim
    import far_fast
    b = far_fast.backend(c, tiles)                                                 # FAR_SLOW=1: every command through the wrappers of Isaac Lab, as up to stage 7
    import far_check
    far_check.run(b, c)                                                     # known motions; restarts the process if one fails
    return b


def leave(code=0):
    sys.stdout.flush()
    os._exit(code)                                                          # Kit can hang while closing


def method(env, label, path):
    if label in ('B0', 'B1', 'B2', 'B3'):
        return Script(env, label)
    if label == 'zero':
        return lambda e: e.make_plan(torch.zeros(e.N, 9, device=e.device))
    if label.startswith('D05'):
        return Old(env, path)
    from far_train import load_policy
    act = load_policy(path, env, env.cfg)
    if label.endswith('_off'):                                              # D3-G without its candidates: the switch stays off
        return lambda e: e.make_plan(torch.cat((act(e)[:, :16], torch.full((e.N, 1), -1., device=e.device)), -1))
    return lambda e: e.make_plan(act(e))


def cfg_of(label, path, over):
    base = json.load(open(Path(path).parent / 'config.json')) if label.startswith(('D2', 'D3')) else {}
    return make(**{**base, **over})


TAIL = 10                                                                   # steps (1 s) that go on after a success of the proxies
VERDICT = ('', 'true at the end', 'true within the tail', 'never held', 'held, never passed', 'lost before the end', 'lost in the tail', 'table contact')


def rollout(env, fn, keep_frames=False, stop=10 ** 9):
    """First episode of every lane. The proxies (no simulator truth) end an episode as in the training. After a success of the proxies the same policy goes on
    for TAIL steps so that the strict criterion (truly passed, then held for pass_time) can finish: the proxies need the passage slightly deeper inside the
    disc, or see it slightly earlier. The object has to be past the exit when the proxies end the episode and must not be lost until then. All
    other statistics (time, jerk, intrusion, reward) end with the episode of the proxies. The policy never sees any of this."""
    N, dev, dt = env.N, env.device, env.cfg.tick
    env.last_plan = None
    if hasattr(env, 'j_last'):
        del env.j_last
    env.reset(torch.ones(N, dtype=torch.bool, device=dev))
    table = env.map                                                         # of these episodes: a lane that has ended gets a new scene (until stage 10 the outline saved for the drawings was that of the new one)
    G2, pw = {.995: torch.zeros(N, device=dev), .998: torch.zeros(N, device=dev)}, lambda g, k: g ** k      # the same rewards under both discount factors
    init, done, K, disc, d_r, tr, rec, vs = env.start_info(), torch.zeros(N, dtype=torch.bool, device=dev), {}, torch.zeros(N, device=dev), {}, [], [], []
    left, intact, late, peak = torch.zeros(N, dtype=torch.long, device=dev), torch.zeros(N, dtype=torch.bool, device=dev), torch.zeros(N, dtype=torch.bool, device=dev), torch.zeros(N, device=dev)
    for k in range(min(env.cfg.max_steps + TAIL, stop)):                    # stop: what has not ended by then has no result and is no success
        r, te, _, info = env.step_plan(fn(env))
        for f in info['frames'] if bool((left > 0).any()) else []:
            peak = torch.maximum(peak, f['contact'] * (left > 0))
            intact &= f['truep'] | (left == 0)
            late |= (left > 0) & intact & (f['pass_t'] >= env.cfg.pass_time - 1e-4) & (peak <= 2.)
        disc += r * ~done * env.cfg.gamma ** k
        for g in G2:
            G2[g] += r * ~done * pw(g, k)
        for q, x in info['parts'].items():
            d_r['d_' + q] = d_r.get('d_' + q, 0.) + x * ~done * env.cfg.gamma ** k
        new = te & ~done
        for q, x in {**info['episode'], 'reason': info['reason'].float(), 'true_success': info['true'].float(), 'fault': info['fault'].float()}.items():
            K[q] = torch.where(new, x.float(), K.get(q, torch.zeros(N, device=dev)))
        F = info['frames']
        tr.append(torch.stack([torch.stack([f['jref'][:, :3].square().sum(-1) * f['live'] * ~done for f in F], 1), torch.stack([(f['live'] & ~done).float() for f in F], 1)]))
        vs.append([{q: f[q] for q in ('v', 'p', 'obj', 'state', 'pref', 'vref', 'aref', 'jref', 'depth')} for f in F])
        if keep_frames:
            rec.append((info['plan'], F, done.clone()))
        over, left = left == 1, (left - 1).clamp_min(0)
        won = new & (info['reason'] == 1)
        if bool(won.any()):                                                 # the rest of this step already belongs to the tail
            for f in info['frames']:
                past = won & ~f['live']
                intact = torch.where(won & f['live'], f['truep'], intact & (f['truep'] | ~past))
                peak = torch.where(won & f['live'], env.max_contact, torch.maximum(peak, f['contact'] * past))
                late |= past & intact & (f['pass_t'] >= env.cfg.pass_time - 1e-4) & (peak <= 2.)
            K['held_at_end'] = torch.where(won, info['episode']['held_now'], K.get('held_at_end', torch.zeros(N, device=dev)))
            K['passed_at_end'] = torch.where(won, info['episode']['passed_now'], K.get('passed_at_end', torch.zeros(N, device=dev)))
            left = torch.where(won, TAIL, left)
        done |= new
        env.reset((te & (left == 0)) | over)
        if done.all() and not bool((left > 0).any()):
            break
    K['true_at_end'] = K['true_success']
    prox, was = K['reason'] == 1, K['true_at_end'] > 0
    K['true_success'] = (was | (prox & late)).float()
    g = lambda q: K.get(q, torch.zeros(N, device=dev)) > 0
    K['verdict'] = torch.where(~prox, 0, torch.where(was, 1, torch.where(late, 2, torch.where(~g('true_grasp'), 3, torch.where(peak > 2., 7, torch.where(~g('held_at_end'), 5, torch.where(~g('passed_at_end'), 4, 6))))))).float()
    K['kept_in_tail'] = (prox & intact).float()
    j2, live = torch.cat(tr, 2)
    cs = torch.cat((torch.zeros(N, 1, device=dev), (j2.double() * dt).cumsum(1).float()), 1)
    w, L = round(.5 / dt), j2.shape[1]
    K['jerk_local_max'] = (cs[:, w:] - cs[:, :-w]).amax(1)                    # largest integral over any 0.5 s
    i = (K['t_ir'] / dt).round().long()
    ar = torch.arange(N, device=dev)
    K['jerk_grasp'] = torch.where(i > 0, cs[ar, (i + w).clamp_max(L)] - cs[ar, (i - w).clamp_min(0)], 0.)        # 0.5 s before and after the IR reading
    K['jerk_dimless'] = K['jerk_int'] * K['time'] ** 5 / K['path'].clamp_min(.05) ** 2
    K.update(motion(torch.cat([torch.stack([f['v'][:, :2] for f in F], 1) for F in vs], 1), torch.cat([torch.stack([torch.cat((f['p'], f['v'][:, 3:], f['obj'][:, :2]), -1) for f in F], 1) for F in vs], 1),
                    torch.cat([torch.stack([f['state'] for f in F], 1) for F in vs], 1), live > 0, K, dt))
    st = lambda q: torch.cat([torch.stack([f[q] for f in F], 1) for F in vs], 1)
    K.update(sections(st('pref'), st('vref'), st('aref'), st('jref'), st('state'), live > 0, init['i_obj'], K['t_ir'], dt))
    K.update(path_choice(st('p')[..., :2], st('depth'), live > 0, init, K['t_ir'], table, dt))
    K['disc995'], K['disc998'] = G2[.995], G2[.998]
    K['return'] = sum(K[q] for q in K if q.startswith('r_'))
    out = {q: x.cpu() for q, x in {**init, **K, **d_r, 'discounted': disc}.items()}
    return (out, rec) if keep_frames else out


def motion(v, x, st, live, K, dt):
    """Taking the object along in motion (evaluation only, no reward): directions before and after the grasp, reversals, speeds, preparation of the yaw.
    v [N, T, 2], x [N, T, 7] = x y z yaw, yaw rate, object x y. Directions are means over 0.3 s; below 0.05 m/s there is no direction (nan)."""
    N, T, dev = *v.shape[:2], v.device
    t, ar, nan, w = torch.arange(T, device=dev)[None], torch.arange(N, device=dev), math.nan, round(.3 / dt)
    first = lambda m: torch.where(m.any(1), m.float().argmax(1), -1)
    ir, shut = (K['t_ir'] / dt).round().long() - 1, first((st == 2) & live)
    on = ir >= 0
    both = on & (shut > 0)
    mean = lambda a, b: (v * ((t >= a[:, None]) & (t < b[:, None]) & live)[..., None]).sum(1) / ((t >= a[:, None]) & (t < b[:, None]) & live).sum(1).clamp_min(1)[:, None]
    ang = lambda a, b: torch.where((a.norm(dim=-1) > .05) & (b.norm(dim=-1) > .05), torch.arccos((torch.nn.functional.normalize(a, dim=-1) * torch.nn.functional.normalize(b, dim=-1)).sum(-1).clamp(-1, 1)) * 180 / math.pi, nan)
    pick = lambda m, y: torch.where(m, y, nan)
    b0, a0, a1 = mean(ir - w, ir), mean(shut, shut + w), mean(ir, ir + w)
    sp = v.norm(dim=-1)
    near = (t >= ir[:, None] - 50) & (t <= shut[:, None] + 50) & live
    i, s = ir.clamp(0, T - 1), shut.clamp(0, T - 1)
    pi, ps = x[ar, i], x[ar, s]
    yaw = pi[:, 3]
    fwd = torch.stack((torch.cos(yaw), torch.sin(yaw)), -1)
    vi = v[ar, i]
    # reversals: the direction of 0.1 s means turned by more than 90 deg from the last counted one
    n = T // 10
    vm, lv = v[:, :n * 10].view(N, n, 10, 2).mean(2), live[:, :n * 10].view(N, n, 10).all(2)
    last, cnt = torch.zeros(N, 2, device=dev), torch.zeros(N, device=dev)
    for k in range(n):
        ok = lv[:, k] & (vm[:, k].norm(dim=-1) > .05)
        turn = ok & ((vm[:, k] * last).sum(-1) < 0)
        cnt += turn
        new = ok & (turn | (last.norm(dim=-1) == 0) | ((torch.nn.functional.normalize(vm[:, k], dim=-1) * last).sum(-1) > .3))
        last = torch.where(new[:, None], torch.nn.functional.normalize(vm[:, k], dim=-1), last)
    # distance to the object from which the yaw stays within 10 deg of the yaw at the beam reading
    off = ((torch.remainder(x[..., 3] - yaw[:, None] + math.pi, 2 * math.pi) - math.pi).abs() > 10 * math.pi / 180) & (t < ir[:, None])
    k = (off * (t + 1)).amax(1).clamp_max(T - 1)
    obj0 = x[:, 0, 5:7]
    k0 = (i - w).clamp_min(0)                                               # yaw against the direction to the object 0.3 s before the reading
    fast = (t >= shut[:, None]) & (sp > .3) & live
    lo = torch.where(near, sp, 9.).amin(1)
    half = round(.5 / dt)
    fresh = (t >= ir[:, None] - half) & (t <= ir[:, None] + half) & live
    wide = (t >= ir[:, None] - 2 * half) & (t <= shut[:, None] + 2 * half) & live
    way = (sp * wide).sum(1) * dt                                          # 1 s before the reading .. 1 s after the hold
    w2, vw = wide[:, :n * 10].view(N, n, 10).all(2) & (vm.norm(dim=-1) > .05), torch.atan2(vm[..., 1], vm[..., 0])
    bend = ((torch.remainder(vw[:, 1:] - vw[:, :-1] + math.pi, 2 * math.pi) - math.pi).abs() * w2[:, 1:] * w2[:, :-1]).sum(1)
    along = (a0 * torch.nn.functional.normalize(b0, dim=-1)).sum(-1)       # speed after the hold along the direction of the approach, < 0: back
    return dict(v_min_ir=pick(on, torch.where(fresh, sp, 9.).amin(1)), v_along=pick(both & (b0.norm(dim=-1) > .05), along), grasp_path=pick(both, way), grasp_bend=pick(both, bend * 180 / math.pi), grasp_curv=pick(both, bend / way.clamp_min(.05)),
                turn_ir=pick(on, ang(b0, a1)), turn_grasp=pick(both, ang(b0, a0)), reversals=cnt, v_min_grasp=pick(both, lo), reaccel=pick(both & fast.any(1), (fast.float().argmax(1) - shut) * dt), prep_dist=pick(on, (x[ar, k, :2] - obj0).norm(dim=-1)),
                v_fwd_ir=pick(on, (vi * fwd).sum(-1)), v_side_ir=pick(on, (vi[:, 0] * -fwd[:, 1] + vi[:, 1] * fwd[:, 0]).abs()), w_ir=pick(on, x[ar, i, 4].abs() * 180 / math.pi), yaw_ir=pick(on, (torch.remainder(torch.atan2(obj0[:, 1] - x[ar, k0, 1], obj0[:, 0] - x[ar, k0, 0]) - yaw + math.pi, 2 * math.pi) - math.pi).abs() * 180 / math.pi), close_time=pick(both, (shut - ir) * dt), close_move=pick(both, (ps[:, :2] - pi[:, :2]).norm(dim=-1)), close_yaw=pick(both, (torch.remainder(ps[:, 3] - yaw + math.pi, 2 * math.pi) - math.pi).abs() * 180 / math.pi),
                obj_before_hold=pick(both, (ps[:, 5:7] - obj0).norm(dim=-1)))


def path_choice(p, depth, live, init, t_ir, m, dt):
    """Which way to the object (evaluation only). side: direction object -> TCP against the outward normal of the nearest edge, 0 = open side, 180 = behind the table."""
    N, T, dev = *p.shape[:2], p.device
    ar, t = torch.arange(N, device=dev), torch.arange(T, device=dev)[None]
    ir = torch.where(t_ir > 0, (t_ir / dt).round().long() - 1, live.sum(1) - 1).clamp(0, T - 1)
    d = p - init['i_obj'][:, None]
    r, a = d.norm(dim=-1), torch.atan2(d[..., 1], d[..., 0])
    side = torch.remainder(a - a[:, :1] + init['i_side'][:, None] + math.pi, 2 * math.pi) - math.pi
    pre = live & (t <= ir[:, None])
    back = lambda on: ((r - torch.where(on, r, 99.).cummin(1).values) * on).amax(1)      # largest distance regained after having been nearer
    first = ((depth > 0) & pre).float().argmax(1)
    deg = lambda i: side[ar, i].abs() * 180 / math.pi
    every = torch.arange(0, T, 20, device=dev)                              # every 0.2 s: track in the frame of the edge normal (x outwards), object at the origin
    n = a[:, 0] - init['i_side']
    c, s = torch.cos(n)[:, None], torch.sin(n)[:, None]
    q = torch.where(live[:, every, None], d[:, every], math.nan)
    corner = torch.stack([m.centre + torch.stack((torch.cos(m.yaw) * u * m.half[:, 0] - torch.sin(m.yaw) * w * m.half[:, 1], torch.sin(m.yaw) * u * m.half[:, 0] + torch.cos(m.yaw) * w * m.half[:, 1]), -1) for u, w in ((1, 1), (-1, 1), (-1, -1), (1, -1))], 1) - init['i_obj'][:, None]
    turn = lambda x: torch.stack((c * x[..., 0] + s * x[..., 1], -s * x[..., 0] + c * x[..., 1]), -1)
    track = torch.full((N, 130, 2), math.nan, device=dev)
    track[:, :min(len(every), 130)] = turn(q)[:, :130]
    return dict(away=back(pre), away_late=back(pre & (t >= 200)), side_entry=deg(first), side_ir=deg(ir), track=track, table=turn(corner))


SECTIONS = ('far', 'approach', 'ir', 'closing', 'leaving')


def sections(P, V, A, J, st, live, obj, t_ir, dt):
    """Jerk of the reference by phase, translation and yaw apart (evaluation only). far: before the beam reading, more than 0.6 m from the initial place of the
    object; approach: nearer; closing: reading .. fingers at rest; leaving: afterwards; ir: 0.25 s before and after the reading (overlaps its neighbours).
    need_*: smallest integral for the same end states and time (one quintic, without speed limit, table and yaw), a lower bound."""
    N, T = live.shape
    t, i = torch.arange(T, device=P.device)[None], torch.where(t_ir > 0, (t_ir / dt).round().long() - 1, T)[:, None]
    d = (P[..., :2] - obj[:, None]).norm(dim=-1)
    before, shut = live & (t < i), live & (st == 2)
    M = dict(far=before & (d > .6), approach=before & (d <= .6), ir=live & ((t - i).abs() <= round(.25 / dt)), closing=live & (t >= i) & ~shut, leaving=shut)
    j2, jy, vh = J[..., :3].square().sum(-1), J[..., 3].square(), V[..., :3].norm(dim=-1)
    out = {}
    for q, m in {**M, 'all': live}.items():
        s = lambda x: (x * m).double().sum(1).float() * dt
        D, L, Y = s(torch.ones_like(vh)), s(vh), s(V[..., 3].abs())
        jt, jw, on = s(j2), s(jy), D > .05
        nan = lambda x: torch.where(on, x, math.nan)
        out.update({f's_{q}_int': nan(jt), f's_{q}_rms': nan((jt / D).sqrt()), f's_{q}_dimless': nan(jt * D ** 5 / L.clamp_min(.02) ** 2), f's_{q}_yaw_int': nan(jw), f's_{q}_yaw_rms': nan((jw / D).sqrt()), f's_{q}_yaw_dimless': nan(jw * D ** 5 / Y.clamp_min(.05) ** 2), f's_{q}_time': nan(D)})
    # speeding up and slowing down in turns, winding: from 0.1 s values
    n = T // 10
    at = lambda x: x[:, 4:n * 10:10]
    v, a, m, spd = at(V)[..., :2], at(A)[..., :2], at(M['far']), at(V)[..., :2].norm(dim=-1)
    al = (v * a).sum(-1) / spd.clamp_min(.05) * (m & (spd > .05))
    last, flips = torch.zeros(N, device=P.device), torch.zeros(N, device=P.device)
    for k in range(n):
        s = torch.where(al[:, k].abs() > .3, al[:, k].sign(), 0.)
        flips += (s * last) < 0
        last = torch.where(s != 0, s, last)
    h = torch.atan2(v[..., 1], v[..., 0])
    bend = torch.remainder(h[:, 1:] - h[:, :-1] + math.pi, 2 * math.pi) - math.pi
    out.update(far_flips=flips, far_bend=(bend.abs() * (m & (spd > .1))[:, 1:] * (m & (spd > .1))[:, :-1]).sum(1) * 180 / math.pi)
    ar = torch.arange(N, device=P.device)

    def need(i0, i1, ok):
        s = [x[ar, j, :3].double() for j in (i0, i1) for x in (P, V, A)]
        D = ((i1 - i0).clamp_min(1) * dt).double()
        c = quintic(*s, D)[..., 3:] * torch.tensor([6., 24., 60.], device=P.device).double()
        c0, c1, c2 = c.unbind(-1)
        x = D[:, None]
        g = (c0 ** 2 * x + c0 * c1 * x ** 2 + (c1 ** 2 + 2 * c0 * c2) * x ** 3 / 3 + c1 * c2 * x ** 4 / 2 + c2 ** 2 * x ** 5 / 5).sum(-1).float()
        return torch.where(ok, g, math.nan)
    end = (live.sum(1) - 1).clamp_min(0)
    seen, s0 = t_ir > .3, torch.where(shut.any(1), shut.float().argmax(1), 0)
    out.update(need_in=need(0 * end, i[:, 0].clamp_max(T - 1), seen), need_out=need(s0, end, shut.sum(1) > 30))
    return out


MOTION = ('v_min_ir', 'v_along', 'grasp_path', 'grasp_bend', 'grasp_curv', 'turn_ir', 'turn_grasp', 'reversals', 'v_min_grasp', 'reaccel', 'prep_dist', 'v_fwd_ir', 'v_side_ir', 'w_ir', 'close_time', 'close_move', 'close_yaw', 'obj_before_hold', 'slip_hold')


# ------------------------------------------------------------------ collection
def key_of(c, label, path):
    h = hashlib.sha256(json.dumps([asdict(c), label], sort_keys=True).encode())
    for f in CODE + ([Path(path)] if path else []):
        h.update(hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()[:16]


def collect(levels, runs, n, over, tag=''):
    EP.mkdir(parents=True, exist_ok=True)
    todo = []
    for l in levels:
        for m, p in runs:
            c = cfg_of(m, p, {**LEVELS[l], 'num_envs': n, 'seed': SEED, **over})
            f, key = EP / f'{l}_{m}{tag}.pt', key_of(c, m, p)
            if f.exists():
                if (old := torch.load(f, weights_only=False)['key']) == key:
                    continue
                (EP / 'old').mkdir(exist_ok=True)
                f.rename(EP / 'old' / f'{f.stem}.{old}.pt')
            todo.append((l, m, p, c, key, f))
    if not todo:
        return
    back, sizes = None, None
    for l, m, p, c, key, f in todo:
        if back is None:
            back, sizes = backend(c), (c.table_w, c.table_d, c.obj_d)
        assert (c.table_w, c.table_d, c.obj_d) == sizes, 'other sizes (L5): own process'
        env = FarEnv(c, DEV, back, record=True)
        env.gen.manual_seed(SEED)
        with torch.inference_mode():
            k = rollout(env, method(env, m, p))
        torch.save(dict(k=k, key=key, config=asdict(c), path=p, run=run_info()), f)
        print('RES', line(l, m + tag, one(k)), flush=True)


# ------------------------------------------------------------------ statistics
Q = ('time', 'path', 'path_in', 'overlap', 'overlap_yaw', 't_ir', 'v_max', 'v_mean', 'v_at_ir', 'v_at_hold', 'v_at_pass', 'stall', 'stop_time', 'stop_after_grasp', 'plan_change', 'jerk_int', 'jerk_rms', 'jerk_max', 'jerk_yaw_int', 'jerk_grasp', 'jerk_local_max', 'jerk_dimless',
     'depth_max', 'depth_ref_max', 'depth_pred_max', 'depth_tcp_max', 'depth_base', 'depth_fingers', 'in_time', 'in_time_ref', 'in_int_ref', 'in_sq_ref', 'tcp_in_time', 'in_int', 'in_sq', 'contact_table', 'track_err', 'jump_p', 'jump_v', 'jump_a', 'jump_j')


def wilson(m):
    n, p, z = len(m), float(m.float().mean()), 1.96
    c, h = (p + z * z / (2 * n)) / (1 + z * z / n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(x, 4) for x in (p, c - h, c + h)]


def masks(k):
    ok = k['true_success'] > 0
    return ok, ok & (k['exec_ratio'] <= 1.01)


def one(k):
    good = k['i_ok'] > 0
    k = {q: x[good] for q, x in k.items()}
    st = k['steps'].clamp_min(1)
    k['v_mean'], k['jerk_rms'], k['plan_change'], k['overlap'], k['overlap_yaw'] = k['path'] / k['time'].clamp_min(.01), (k['jerk_int'] / k['time'].clamp_min(.01)).sqrt(), k['plan_change'] / st, k['overlap'] / k['overlap_n'].clamp_min(1), k['overlap_yaw'] / k['overlap_n'].clamp_min(1)
    ok, lim = masks(k)
    g = lambda q: round(float((k[q] > 0).float().mean()), 4)
    q3 = lambda x: [float(f'{v:.4g}') for v in (float(x.mean()), *x.quantile(torch.tensor([.5, .95, 1.])).tolist())] if len(x) else None
    out = dict(n=len(ok), success=wilson(ok), success_at_end=wilson(k['true_at_end'] > 0), verdict={v: int((k['verdict'] == i).sum()) for i, v in enumerate(VERDICT) if i}, kept_in_tail=int((k['kept_in_tail'] > 0).sum()), carried=wilson(ok | (k['carried'] > 0)), success_in_limits=wilson(lim), true_grasp=wilson(k['true_grasp'] > 0), true_pass=g('true_pass'), proxy_success=round(float((k['reason'] == 1).float().mean()), 4), proxy_not_true=int(((k['reason'] == 1) & ~ok).sum()), true_not_proxy=int(((k['reason'] != 1) & ok).sum()),
               reasons={r: int((k['reason'] == i).sum()) for i, r in enumerate(REASONS) if i}, ir=g('ir_object'), knocked=g('knocked'), dropped_after_grasp=g('true_drop'), table_contact=round(float((k['contact_table'] > .5).float().mean()), 4), exec_violation_episodes=g('exec_viol'),
               kept=float((k['kept'] / st).mean()), braked=float((k['braked'] / st).mean()), unsafe=float((k['unsafe'] / st).mean()), unsafe_episodes=g('unsafe'), corrected=float((k['corrected'] / st).mean()), sim_fault=int(k['fault'].sum()),
               success_stats={q: q3(k[q][ok].float()) for q in Q}, all_stats={q: q3(k[q].float()) for q in ('depth_max', 'in_time', 'contact_table', 'time')}, returned=float(k['return'].mean()), discounted=float(k['discounted'].mean()), parts={q[2:]: round(float(x.mean()), 3) for q, x in k.items() if q.startswith('r_')})
    fin = lambda x: x[x == x]
    seen = k['t_ir'] > 0                                                    # state at the beam reading, all episodes that got there
    out['reached'] = dict(n=int(seen.sum()), speed=q3(fin(k['v_at_ir'][seen])), yaw=q3(fin(k['yaw_ir'][seen])), side_speed=q3(fin(k['v_side_ir'][seen])), hold_speed=q3(fin(k['v_at_hold'][k['v_at_hold'] > 0])))
    if 'away' in k:
        b = (k['i_side'].abs() * 180 / math.pi >= 135) & ok
        f = lambda x: round(float(x.float().mean()), 4)
        out['path_choice'] = dict(moves_away_20cm=f(k['away'][ok] > .2), moves_away_20cm_after_2s=f(k['away_late'][ok] > .2), behind=dict(n=int(b.sum()), moves_away_20cm=f(k['away'][b] > .2), moves_away_20cm_after_2s=f(k['away_late'][b] > .2), enters_from_the_side=f(k['side_entry'][b] < 100), enters_at_the_open_side=f(k['side_entry'][b] < 60),
                                  shallow_17cm=f(k['depth_max'][b] < .17), shallow_20cm=f(k['depth_max'][b] < .20), path_in=f(k['path_in'][b])))
        out['disc995'], out['disc998'] = float(k['disc995'].mean()), float(k['disc998'].mean())
    out['start_rejected'] = float(k['i_rejected'].mean())
    out['motion'] = {q: q3(fin(k[q][ok])) for q in MOTION}
    out['motion']['directions_defined'] = float((k['turn_grasp'] == k['turn_grasp'])[ok].float().mean()) if ok.any() else None
    out['jerk_sections'] = {q: q3(fin(x[ok])) for q, x in k.items() if q.startswith(('s_', 'need_', 'far_'))}
    if 'asked' in k:
        o, c = k['open_steps'].clamp_min(1), k['commit_first'] > 0
        out['candidate'] = dict(episodes_used=g('commit_first'), used_at_ir=g('commit_ir'), share_of_open_steps=float((k['committed'] / st).mean()), asked=float((k['asked'] / o).mean()), refused_of_asked=float(k['refused'].sum() / k['asked'].sum().clamp_min(1)), gave_up=q3(k['gave_up']), switches=q3(k['switches']), first_distance=q3(k['commit_first'][c]))
    if 'cand_steps' in k:
        out['candidate_update'] = {q: q3(k[q] / k['cand_steps'].clamp_min(1)) for q in ('cand_pos', 'cand_yaw', 'cand_exit', 'cand_speed')}
    sd = k['i_side'].abs() * 180 / math.pi
    out['side'] = {n: dict(n=int(m.sum()), success=wilson(ok[m]), carried=wilson((ok | (k['carried'] > 0))[m]), grasp=wilson(k['true_grasp'][m] > 0), depth_max=float(k['depth_max'][m & ok].mean()), intrusion={q: q3(k[q][m & ok]) for q in ('depth_max', 'depth_ref_max', 'in_time', 'in_int', 'in_sq')}, in_time=float(k['in_time'][m & ok].mean()), jerk_int=float(k['jerk_int'][m & ok].mean()), time=float(k['time'][m & ok].mean())) for n, m in
                   (('front <45', sd < 45), ('side 45-135', (sd >= 45) & (sd < 135)), ('back >135', sd >= 135), ('corner', k['i_corner'] > 0)) if m.any()}
    b = torch.tensor([1., 2., 3., 4., 5.001])
    out['grid'] = [[(lambda m: [int(m.sum())] + ([round(float(x), 4) for x in (ok[m].float().mean(), k['depth_max'][m].mean(), k['jerk_int'][m & ok].mean())] if m.any() else []))((k['i_dist'] >= b[i]) & (k['i_dist'] < b[i + 1]) & (sd >= a) & (sd < a + 30)) for a in range(0, 180, 30)] for i in range(4)]
    out['speed_limit'] = {f'{a}-{a + .5}': dict(n=int(m.sum()), success=wilson(ok[m]), v_max=float(k['v_max'][m & ok].mean()), time=float(k['time'][m & ok].mean())) for a in (1., 1.5, 2., 2.5) if (m := (k['i_v_lim'] >= a) & (k['i_v_lim'] <= a + .5)).any()}
    return out


def line(l, m, r):
    s = r['success_stats']
    v = lambda q, i=0: s[q][i] if s[q] else float('nan')
    return (f"{l} {m:10s} succ {100 * r['success'][0]:5.1f} [{100 * r['success'][1]:.1f},{100 * r['success'][2]:.1f}] at end {100 * r['success_at_end'][0]:5.1f} lim {100 * r['success_in_limits'][0]:5.1f} grasp {100 * r['true_grasp'][0]:5.1f} side " + '/'.join(f"{100 * x['success'][0]:.0f}" for x in r['side'].values())
            + f" | time {v('time'):.2f} path {v('path'):.2f} vmax {v('v_max'):.2f} vir {v('v_at_ir'):.2f} vpass {v('v_at_pass'):.2f} jerk {v('jerk_int'):.1f} loc {v('jerk_local_max'):.1f} depth {100 * v('depth_max'):.1f}cm in {v('in_time'):.2f}s | fail " + ' '.join(f'{q}:{n}' for q, n in r['reasons'].items() if n and q != 'success')
            + f" | kept {100 * r['kept']:.1f} brk {100 * r['braked']:.1f} uns {100 * r['unsafe']:.2f} mism {r['proxy_not_true']}+{r['true_not_proxy']} ({'/'.join(str(x) for x in r['verdict'].values())}) fault {r['sim_fault']} ret {r['returned']:.1f}")


def report(name):
    D, keys = {}, {}
    for f in sorted(EP.glob('*.pt')):
        l, m = f.stem.split('_', 1)
        if m.endswith(('_v1', '_F1')):                                      # other speed limits or start directions: other episodes
            l, m = l + m[-3:], m[:-3]
        x = torch.load(f, weights_only=False)
        assert torch.equal(keys.setdefault(l, x['k']['i_key']), x['k']['i_key']), f'{f.name}: other initial conditions'
        D.setdefault(l, {})[m] = one(x['k'])
        print(line(l, m, D[l][m]))
    json.dump(dict(run=run_info(), seed=SEED, levels=D), open(OUT / f'{name}.json', 'w'), separators=(',', ':'))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('what', choices=('collect', 'report', 'reward', 'figures', 'video'))
    ap.add_argument('--levels', nargs='*', default=['L0'])
    ap.add_argument('--runs', nargs='*', default=[])
    ap.add_argument('--episodes', type=int, default=2048)
    ap.add_argument('--tag', default='')
    ap.add_argument('--name', default='report')
    ap.add_argument('--set', nargs='*')
    a = ap.parse_args()
    runs = [tuple(r.split('=', 1)) if '=' in r else (r, None) for r in a.runs]
    if a.what == 'collect':
        collect(a.levels, runs, a.episodes, parse_set(a.set), a.tag)
        leave()
    if a.what == 'report':
        report(a.name)
    else:
        import far_show
        {'reward': far_show.reward, 'figures': far_show.figures, 'video': far_show.video}[a.what](a, runs)
