"""Stage 15, diagnosis of the speed at the hold (nothing is trained, no reward is changed). Validation starts (sizes 13, starts 130001), never the 512 of the evaluation.

  python far_speed.py       -> results/stage15/speed.json;  python far_speed.py potential
1. Speed at the beam and the hold along the training: R3, the models at 3.9 M and 7.9 M of S0 and S1, all seeds.
2. What the reward pays for speed: 1,024 starts x 8 episodes of R3 with the noise of the training; inside each start the change of every part of the return with the speed at the hold.
3. Does the bonus reach the grasp? Time from the hold to its payment, direct weight of GAE, and how much of a bonus that is already earned (0.6 s after the hold) the critic knows: slope of V against the bonus still to be paid, same start."""
import json
import math
import time

import torch

import far_d5 as D5
import far_eval as FE
import far_fifteen as X
import far_flow as W
import far_g as S
from far_config import HERE, run_info

DEV, OUT = X.DEV, HERE / 'results/stage15'
PARTS = ('progress', 'grasp', 'lift', 'exit', 'pass', 'success', 'fail', 'in_time', 'in_depth', 'jerk', 'jerk_yaw', 'time', 'limit', 'request', 'flow', 'reach')
LOOK = ('v_at_ir', 'v_at_hold', 'v_flow', 'depth_max', 'jerk_int', 'time', 'close_time')


def ways(k):
    a = S.sides(k)
    return dict(all=a > -1, front=a < 45, side=(a >= 45) & (a < 135), behind=a >= 135)


def slope(y, x, m):
    """Change of y with x inside the starts [starts, 8] over the episodes m, and its error (starts as units)."""
    n = m.sum(1, keepdim=True).clamp_min(1)
    c = lambda v: torch.where(m, v - (torch.where(m, v, 0.)).sum(1, keepdim=True) / n, 0.)
    u, w = (c(x) * c(y)).sum(1), c(x).square().sum(1)
    b = u.sum() / w.sum()
    e = (u - b * w).square().sum().sqrt() / w.sum()
    return float(b), float(e)


def curve(n=1024):
    c = D5.settings(n, S.K, S.SIZES_VAL)
    env = X.env_of(c, FE.backend(c, tiles=S.K), S.K, 'S1', record=True)      # the reward changes nothing for a given policy; S1: the cost of F1 is counted
    files = {'R3': X.START}
    for s in (0, 1, 2):
        for m in ('S0', 'S1'):
            for f, q in (('model_half', '4M'), ('model', '8M')):
                files[f'{m} seed {s} {q}'] = OUT / X.folder(m, s) / f'{f}.pt'
    names, r = [q for q, f in files.items() if f.exists()], {}
    for a in range(0, len(names), S.K):
        part = names[a:a + S.K]
        nets = [W.load(env, files[q])['B'] for q in part]
        B, _, _ = W.rollout(env, S.SEED_VAL, [(w, 'mode') for w in nets + nets[:1] * (S.K - len(nets))])
        for q, k in zip(part, B):
            ok = k['true_success'] > 0
            r[q] = dict(success=round(float(ok.float().mean()), 4), **{w: {i: round(float(k[i][m & ok].mean()), 4) for i in LOOK} | dict(cost=round(float(-k['d_reach'][m].mean()), 3) if 'd_reach' in k else None) for w, m in ways(k).items()})
            print('CURVE', q, r[q]['success'], r[q]['all'], 'hold front/side/behind', [r[q][w]['v_at_hold'] for w in ('front', 'side', 'behind')], flush=True)
    return r, X.env_of(c, env.back, S.K, 'S0', record=True)


def noisy(env, n=1024):
    """R3 as it acts in the training: first decision drawn (wide), noise at 10 Hz."""
    w = W.load(env, X.START)['B']
    A, V, H = w['actor'], [], []

    def fn(e):
        o = e.get_observations()
        due = S.at_first(e)
        g = A.global_dist(o).sample(mode=True)
        if bool(due.any()):
            g = torch.where(due[:, None], w['first'].global_dist(o).sample(), g)
        e.set_global(g)
        o = e.after_decision(o)
        a = A(o, stochastic_output=True)
        e.keep_noise(A.drawn)
        V.append(w['critic'](o)[:, 0].clone())
        H.append(torch.where(e.at_got >= 0, e.clock - e.at_got, -1))        # ticks since the hold
        return e.make_plan(a)
    env.gen.manual_seed(S.SEED_VAL + 1), torch.manual_seed(1)
    with torch.inference_mode():
        k = FE.rollout(env, fn, stop=W.STOP)
    k = {q: v.float().cpu() for q, v in k.items() if v.dim() == 1}
    V, H = torch.stack(V).cpu(), torch.stack(H).cpu()                       # [steps, lanes]
    by = lambda x: x.view(S.K, n).T
    ok, v = by(k['true_success']) > 0, by(k['v_at_hold'])
    held = ok & (v > 0)
    r = dict(episodes=int(ok.numel()), success=round(float(ok.float().mean()), 4), spread_of_v_hold_inside_a_start=round(float(torch.stack([v[i][held[i]].std() for i in range(n) if held[i].sum() > 2]).mean()), 3))
    side = by(S.sides(k))[:, 0]
    r['points_per_0.1_m_s_at_the_hold'] = {}
    for name, m in dict(all=side > -1, front=side < 45, side=(side >= 45) & (side < 135), behind=side >= 135).items():
        z = {}
        for p in PARTS:
            if f'd_{p}' in k:
                b, e = slope(by(k[f'd_{p}'])[m], v[m], held[m])
                z[p] = [round(.1 * b, 3), round(.1 * e, 3)]
        one = by(sum(k[f'd_{p}'] for p in PARTS if f'd_{p}' in k and p != 'reach'))
        z['whole return S0'] = [round(.1 * q, 3) for q in slope(one[m], v[m], held[m])]
        two = by(sum(k[f'd_{p}'] for p in PARTS if f'd_{p}' in k and p not in ('reach', 'in_time', 'in_depth')) - 0.)
        z['whole return without the intrusion'] = [round(.1 * q, 3) for q in slope(two[m], v[m], held[m])]
        for q in ('v_flow', 'v_at_ir', 'depth_max', 'jerk_int', 'close_time'):
            z[f'{q} itself'] = [round(.1 * x, 4) for x in slope(by(k[q])[m], v[m], held[m])]
        r['points_per_0.1_m_s_at_the_hold'][name] = z
        print('SLOPE', name, z, flush=True)
    # success against speed: slow grasps are safer?
    q = torch.tensor([0., .1, .2, .3, .4, .5, 2.])
    u, g = k['v_at_hold'], k['t_hold'] > 0
    r['success_by_speed_at_the_hold'] = {f'{a:.1f} - {b:.1f}': [round(float((k['true_success'][g & (u >= a) & (u < b)] > 0).float().mean()), 4), int((g & (u >= a) & (u < b)).sum())] for a, b in zip(q, q[1:])}
    f = k['v_flow']
    good = k['true_success'] > 0
    r['bonus'] = dict(v_flow_zero=round(float((f[good] < .01).float().mean()), 3), correlation_v_hold_v_flow=round(float(torch.corrcoef(torch.stack((u[good], f[good])))[0, 1]), 3), of_those_with_zero_v_hold=round(float(u[good & (f < .01)].mean()), 3))
    # how far the payment is from the grasp
    steps, t_hold = k['steps'], k['t_hold'] * 10
    lag = (steps - t_hold)[good]
    w8 = lambda x: float(((.998 * .95) ** x).mean())
    r['payment'] = dict(seconds_after_the_hold=[round(float(x) / 10, 2) for x in lag.quantile(torch.tensor([.1, .5, .9]))], direct_weight_at_the_hold=round(w8(lag), 3), direct_weight_0_5_s_before=round(w8(lag + 5), 3), if_paid_0_5_s_after_the_hold=dict(at_the_hold=round(w8(torch.full((1,), 5.)), 3), half_a_second_before=round(w8(torch.full((1,), 10.)), 3)))
    # what the critic knows
    pay = k['d_flow']
    out = {}
    for lo, hi, what in ((-1e9, 0, None), (60, 70, '0.6 s after the hold (bonus fixed)'), (0, 10, 'at the hold')):
        if what is None:
            continue
        on = (H >= lo) & (H < hi)
        i = torch.where(on.any(0), on.float().argmax(0), -1)
        m = (i >= 0) & good & (torch.arange(len(i)) >= 0)
        a = torch.arange(len(i))
        val = V[i.clamp_min(0), a]
        todo = pay / .998 ** i.clamp_min(0)
        rest = sum(k[f'd_{p}'] for p in PARTS if f'd_{p}' in k)
        b, e = slope(by(val), by(todo), by(m.float()) > 0)
        out[what] = dict(points_of_V_per_point_of_bonus=[round(b, 3), round(e, 3)], episodes=int(m.sum()))
    r['critic'] = out
    print('NOISY', json.dumps({q: v for q, v in r.items() if q != 'points_per_0.1_m_s_at_the_hold'}, indent=1), flush=True)
    return r


def potential():
    """Reward for coming nearer while the fingers close: its potential is measured from the FIRST place of the object, so a gripper that goes on with the object in it seems to leave it. Saved motions, no physics -> results/stage15/potential.json"""
    out = {}
    for name in ('R3', 'S0', 'S0_1', 'S0_2', 'S1', 'S1_1', 'S1_2'):
        d = torch.load(HERE.parent / f'ee_reachability/cache/motion_{name}.pt', weights_only=False, map_location='cpu')
        m, k, s, n = d['motion'], d['stats'], d['scene'], len(d['ticks'])
        e = X.env_of(D5.settings(n, 1, mode='geometric'), None, 1, 'S0')
        e.reset(torch.ones(n, dtype=torch.bool, device=DEV))
        for q in ('obj', 'd', 'h', 'top'):
            e.scene[q] = s[q].to(DEV)
        e.grasp_p = torch.cat((s['obj'][:, :2], (s['top'] + (s['h'] / 2).clamp_min(e.cfg.grasp_h_min))[:, None]), -1).to(DEV)
        e.d0 = (m['pref'][:, 0, :3].to(DEV) - e.grasp_p).norm(dim=-1)
        ir, got, i = (k['t_ir'] * 100).round().long() - 1, (k['t_hold'] * 100).round().long() - 1, torch.arange(n)
        ok = (k['true_success'] > 0) & (ir > 0) & (got > 0)
        at = lambda c: m['p'][i, c.clamp(0, m['p'].shape[1] - 1)].to(DEV)
        with torch.inference_mode():
            best = torch.stack([e._approach(at(torch.minimum(ir + j, got))).cpu() for j in range(0, 40, 2)]).amax(0)
            lost = best - e._approach(at(got)).cpu()
        way, v = (at(got)[:, :2] - at(ir)[:, :2]).norm(dim=-1).cpu(), k['v_at_hold']
        c = lambda a, b: torch.cov(torch.stack((a[ok], b[ok])))
        out[name] = dict(moved_while_closing_cm=round(100 * float(way[ok].mean()), 2), points_lost=round(float(lost[ok].mean()), 3), points_per_cm=round(.01 * float(c(way, lost)[0, 1] / way[ok].var()), 3), points_per_0_1_m_s=round(.1 * float(c(v, lost)[0, 1] / v[ok].var()), 3), correlation_with_the_way=round(float(torch.corrcoef(torch.stack((way[ok], lost[ok])))[0, 1]), 3))
        print('POTENTIAL', name, out[name], flush=True)
    json.dump(out, open(OUT / 'potential.json', 'w'), indent=1)


if __name__ == '__main__':
    import sys
    if 'potential' in sys.argv:
        potential()
        sys.exit()
    t0 = time.time()
    c, env = curve()
    out = dict(run=run_info(), starts='validation, 1,024', curve=c, noisy=noisy(env), seconds=0)
    out['seconds'] = round(time.time() - t0)
    json.dump(out, open(OUT / 'speed.json', 'w'), indent=1)
    print('END', out['seconds'], 's', flush=True)
    FE.leave()
