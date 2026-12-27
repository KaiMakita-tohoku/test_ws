"""Checks of D4 before any training (physics, L4, F1, 2048 starts of the common evaluation). Nothing here is a teacher: via states set by hand are only used to see what the
plans can express.

  python far_pre4.py ability      # none / one / two via states set by hand, passing speed, change under way
  python far_pre4.py explore      # untrained: D3-G noise against drawn via states
  python far_pre4.py signal       # returns and advantages over sections, critic taken over from D3-G against realised returns
  python far_pre4.py report
"""
import json
import math
import sys

import torch

import far_eval as FE
from far_base import route
from far_config import HERE, LEVELS, run_info
from far_d4 import GlobalEnv, advantages, build4, cfg4, policy4
from trajectory import rot2, wrap

DEV, D3G, OUT, EP = 'cuda:0', HERE / 'results/stage5/D3G_g998/model.pt', HERE / 'results/stage6', HERE / 'results/ep/stage6'
N = 2048


def hand(kind='two', speed=.8, last=.4, gap=.30, corner=.33, pace=.8, change=False, angle=0., out=None, along=None):
    """Diagnosis: via states from the way round the table of B3 (at most two of its points). kind 'front': one point before the open side; 'corner': one point, the last corner of
    the way; 'two': last corner and the point before the open side (where the way has fewer points: those)."""
    def choose(e):
        due = e.decide.clone()
        way_out = due & e.first & e.was_held
        new = due & e.first & ~e.was_held
        e.decide[:], e.since = False, torch.where(due, 0., e.since)
        if change and bool((late := (e.t - 1.).abs() < .01).any()):         # the way chosen after 1 s: other side of the first via state by 0.3 m
            P = e.via_p + torch.where(torch.arange(2, device=DEV)[None, :, None] == 0, .3, 0.) * torch.nn.functional.normalize(e.via_p - e.grasp_p[:, None, :2], dim=-1)
            e.set_via(late & e.via_on & (e.via_i == 0), P, e.via_v, e.via_n, 0 * e.t + pace)
        e.first = e.first & ~due
        if out is not None and bool(way_out.any()):
            leave(e, way_out)
        if not bool(new.any()):
            return
        o, p, s, ar = e.grasp_p[:, :2], e.ref[0][:, :2], e.scene, torch.arange(e.N, device=DEV)
        pre = o + s['edge_n'] * (e.obj_depth + gap)[:, None]
        if angle:                                                           # beside: comes in at this angle to the normal, from the side the gripper is on
            q = p - o
            sd = torch.where(s['edge_n'][:, 0] * q[:, 1] - s['edge_n'][:, 1] * q[:, 0] >= 0, 1., -1.) * angle * math.pi / 180
            w = rot2(sd, s['edge_n'])
            pre = o + w * ((e.obj_depth + gap) / math.cos(angle * math.pi / 180)).clamp_max(1.)[:, None]
        R, n = route(e.map, p, pre, .28, corner)                            # n points, the last one is pre
        near = (p - pre).norm(dim=-1) < .3
        c = R[ar, (n - 2).clamp_min(0)]                                     # last corner before pre
        two = n > 1
        un = lambda x: torch.nn.functional.normalize(x, dim=-1)
        if kind == 'front':
            P, m = torch.stack((pre, pre), 1), 0 * n + 1
        elif kind == 'corner':
            P, m = torch.stack((c, c), 1), two.long()
        else:
            P, m = torch.stack((torch.where(two[:, None], c, pre), pre), 1), 1 + two.long()
        vm = .9 * s['v_max']
        a = un(un(P[:, 1] - P[:, 0]) + un(P[:, 0] - p)) if kind == 'two' else un(un(o - P[:, 0]) + un(P[:, 0] - p))
        final = un(o - pre)
        V0 = torch.where((m > 1)[:, None], a * torch.minimum(vm, 0 * vm + speed)[:, None], final * last if kind != 'corner' else a * torch.minimum(vm, 0 * vm + speed)[:, None])
        if along is None:
            e.set_via(new & (m > 0) & ~near, P, torch.stack((V0, final * last), 1), m, 0 * e.t + pace)
        else:                                                               # fingers and motion from the last via state to the object, leaving turned by `along` deg towards the open side
            y, nn = torch.atan2(final[:, 1], final[:, 0]), torch.atan2(s['edge_n'][:, 1], s['edge_n'][:, 0])
            q = wrap(nn - y)
            e.set_via(new & (m > 0) & ~near, P, torch.stack((V0, final * last), 1), m, 0 * e.t + pace, y, y + q.sign() * torch.minimum(q.abs(), 0 * q + along * math.pi / 180))

    def leave(e, m):
        """Out over the nearest edge at the angle `out` to its normal, on the side the gripper is moving to, then the last corner before the exit (where there is one)."""
        o, s, ar, v = e.grasp_p[:, :2], e.scene, torch.arange(e.N, device=DEV), e.ref[1][:, :2]
        nn = s['edge_n']
        sd = torch.where(nn[:, 0] * v[:, 1] - nn[:, 1] * v[:, 0] >= 0, 1., -1.) * out * math.pi / 180
        w = rot2(sd, nn)
        a = o + w * ((e.obj_depth + gap + .1) / math.cos(out * math.pi / 180)).clamp_max(1.)[:, None]
        R, n = route(e.map, a, s['region'], .28, corner)
        un = lambda x: torch.nn.functional.normalize(x, dim=-1)
        c, top = R[ar, (n - 2).clamp_min(0)], torch.minimum(.9 * s['v_max'], 0 * n + speed)[:, None]
        two = n > 1
        nxt = torch.where(two[:, None], c, s['region'])
        Va = un(un(nxt - a) + un(a - e.ref[0][:, :2])) * top
        e.set_via(m, torch.stack((a, c), 1), torch.stack((Va, un(un(s['region'] - c) + un(c - a)) * top), 1), 1 + two.long(), 0 * e.t + pace)
    return choose


class Bench:
    def __init__(self, **over):
        self.c = cfg4(D3G, **{**LEVELS['L4'], 'num_envs': N, 'seed': FE.SEED, 'noise_gain': 1., **over})
        self.back, self.key = FE.backend(self.c), None
        EP.mkdir(parents=True, exist_ok=True), OUT.mkdir(parents=True, exist_ok=True)

    def env(self, **over):
        from dataclasses import replace
        e = GlobalEnv(replace(self.c, **over), DEV, self.back, record=True)
        alg = build4(e, e.cfg, D3G)
        alg.actor.eval(), alg.critic.eval()
        e.gen.manual_seed(FE.SEED)
        return e, alg

    def run(self, name, make, seed=0, trace=False, **over):
        """make(env, alg) -> fn(env) -> plan. trace: values of the critic taken over from D3-G and rewards of every step, for the advantages."""
        e, alg = self.env(**over)
        torch.manual_seed(seed)
        fn = make(e, alg)
        if trace:
            H, over_ = dict(r=[], done=[], on=[], pre=[], post=[]), torch.zeros(N, dtype=torch.bool, device=DEV)
            obs, after, step = e.get_observations, e.after_decision, e.step_plan

            def get():
                o = obs()
                H['on'].append(e.decide & ~over_), H['pre'].append(alg.critic(o)[:, 0])
                return o

            def post(o):
                o = after(o)
                H['post'].append(alg.critic(o)[:, 0])
                return o

            def spy(pl):
                x = step(pl)
                H['r'].append(x[0] * ~over_), H['done'].append(x[1] | over_)
                over_.logical_or_(x[1])
                return x
            e.get_observations, e.after_decision, e.step_plan = get, post, spy
        with torch.inference_mode():
            k = FE.rollout(e, fn)
        if trace:
            H = {q: torch.stack(x[:len(H['r'])]) for q, x in H.items()}
            alive = torch.cat((torch.ones_like(H['done'][:1]), ~H['done'][:-1]))
            al, ag, n = advantages(H['r'], H['done'], H['on'], H['pre'], H['post'], 0 * H['r'][0], self.c.gamma, self.c.lam, self.c.g_lam)
            G = torch.zeros_like(H['r'])
            g = 0 * G[0]
            for t in reversed(range(len(G))):
                g = G[t] = H['r'][t] + self.c.gamma * ~H['done'][t] * g
            early = al[:20] * alive[:20]
            k.update({q: x.float().cpu() for q, x in dict(sig_global=ag[0], sig_steps=n[0], sig_return=G[0], sig_value=H['pre'][0], sig_local=early.sum(0) / alive[:20].sum(0), sig_local_std=al[alive].std().expand(N), sig_global_std=ag[H['on']].std().expand(N), sig_decisions=H['on'].sum(0)).items()})
            k['sig_all'] = torch.stack((ag[H['on']], G[H['on']] - H['pre'][H['on']], n[H['on']]), 1).cpu()      # every decision: critic, realised, length
        self.key = k['i_key'] if self.key is None else self.key
        assert torch.equal(self.key, k['i_key'])
        for q in list(k):                                                   # one curve per lane is enough
            if k[q].dim() > 2 and q not in ('track', 'table'):
                del k[q]
        torch.save(dict(k=k, name=name, seed=seed, run=run_info()), EP / f'{name}.pt')
        print('RES', line(name, k), flush=True)
        return k


def table(k, base=None):
    """Numbers of one run: all starts and those from behind the table."""
    ok, sd = k['true_success'] > 0, k['i_side'].abs() * 180 / math.pi
    f = lambda x: round(float(x.float().nanmean()), 4) if len(x) else None
    out = {}
    for w, m in (('all', sd > -1), ('front', sd < 45), ('side', (sd >= 45) & (sd < 135)), ('behind', sd >= 135), ('behind, limit > 2 m/s', (sd >= 135) & (k['i_v_lim'] > 2))):
        s, ir = m & ok, m & (k['t_ir'] > 0)
        r = dict(n=int(m.sum()), reached=f(k['t_ir'][m] > 0), grasp=f(k['true_grasp'][m] > 0), success=f(ok[m]), depth=f(k['depth_max'][s]), depth_median=round(float(k['depth_max'][s].median()), 4) if s.any() else None, below_20cm=f(k['depth_max'][s] < .2), depth_int=f(k['in_int'][s]), time=f(k['time'][s]), path_in=f(k['path_in'][s]), jerk=f(k['jerk_int'][s]), jerk_yaw=f(k['jerk_yaw_int'][s]), hold_speed=f(k['v_at_hold'][s]), v_min_ir=f(k['v_min_ir'][s]), turn=round(float(k['turn_grasp'][s].nanmedian()), 1) if s.any() else None,
                 jerk_far=f(k['s_far_int'][s]), jerk_approach=f(k['s_approach_int'][s]), jerk_leaving=f(k['s_leaving_int'][s]), overlap=f((k['overlap'] / k['overlap_n'].clamp_min(1))[s]), overlap_yaw=f((k['overlap_yaw'] / k['overlap_n'].clamp_min(1))[s]), discounted=round(float(k['discounted'][m].mean()), 2), violations=int((k['exec_viol'][m] > 0).sum()), table_contact=int((k['contact_table'][m] > .5).sum()), unsafe=int((k['unsafe'][m] > 0).sum()), jump_p=float(k['jump_p'][m].max()), jump_v=float(k['jump_v'][m].max()), jump_a=float(k['jump_a'][m].max()))
        if 'depth_in' in k:
            r.update({q: f(k[q][s]) for q in ('depth_in', 'depth_close', 'depth_out')})
        if 'via_passed' in k:
            q = m & (k.get('via_passed', 0 * k['time']) > 0)
            r.update(decisions=f(k['g_decisions'][m]) if 'g_decisions' in k else 0., new_ways=f(k['g_new'][m]) if 'g_new' in k else 0., out_of_reach=f(k['g_out_of_reach'][m]) if 'g_out_of_reach' in k else 0., passed=f(k['via_passed'][m]) if 'via_passed' in k else 0., pass_speed=f((k['via_speed'] / k['via_passed'].clamp_min(1))[q]), lowest_speed=f(2 - k['via_slow'][q]) if 'via_slow' in k else None, miss_mm=round(1000 * float((k['via_miss'] / k['via_passed'].clamp_min(1))[q].mean()), 2) if q.any() else None)
        if base is not None:                                                # against the mean action of D3-G from the same start
            b = ir & (base['t_ir'] > 0)
            d = k['depth_max'] - base['depth_max']
            r.update(shallower_10cm_of_reached=f(d[b] < -.10), shallower_10cm_and_success=f((d < -.10)[m] & ok[m] & (base['t_ir'][m] > 0)), below_20cm_and_success=f((k['depth_max'] < .2)[m] & ok[m]), success_of_shallower=f(ok[b & (d < -.10)]))
        out[w] = r
    return out


def line(name, k):
    t = table(k)
    a, b = t['all'], t['behind']
    return f"{name:34s} succ {100 * a['success']:5.1f} behind {100 * b['success']:5.1f} | depth {100 * (a['depth'] or 0):4.1f} behind {100 * (b['depth'] or 0):4.1f} (<20: {100 * (b['below_20cm'] or 0):3.0f} %) | time {a['time']} / {b['time']} jerk {a['jerk']} / {b['jerk']} in/closing/out {b.get('depth_in')}/{b.get('depth_close')}/{b.get('depth_out')} hold {b['hold_speed']} turn {b['turn']} disc {a['discounted']} / {b['discounted']} | passed {b.get('passed')} at {b.get('pass_speed')} slowest {b.get('lowest_speed')} miss {b.get('miss_mm')} mm, given up {b.get('out_of_reach')} viol {a['violations']} contact {a['table_contact']}"


def forced(**k):
    return lambda e, alg: policy4(alg.actor, choose=hand(**k))


def ability():
    b = Bench()
    b.run('none', lambda e, alg: policy4(alg.actor, choose=lambda q: q.decide.zero_()))
    for name, h in dict(one_corner=dict(kind='corner'), two=dict(), two_stop=dict(speed=0., last=0.), two_changed=dict(change=True), two_out=dict(out=45.),
                        one_grasp_75=dict(kind='front', angle=75., gap=.12, along=45.), two_grasp_0=dict(angle=.1, gap=.25, along=45.), two_grasp_45=dict(angle=45., gap=.2, along=45.), two_grasp_75=dict(angle=75., gap=.12, along=45.), two_grasp_90=dict(angle=85., gap=.03, along=45.),
                        two_grasp_75_out=dict(angle=75., gap=.12, along=45., out=60.), two_grasp_75_slow=dict(angle=75., gap=.12, along=45., speed=.6, last=.3)).items():
        b.run(name, forced(**h))
    FE.leave()


def explore(tries='4'):
    """Same starts, four tries each, nothing trained for via states."""
    b = Bench()
    none = lambda q: q.decide.zero_()
    if tries == '1':
        b.run('probe', lambda e, alg: policy4(alg.actor, explore=True, local_noise=False), seed=1, trace=True)
        FE.leave()
    if tries == 'more':                                                     # the first decision hardly ever is 'none'
        for i in (1, 2, 3, 4):
            b.run(f'ex_more_{i}', lambda e, alg: policy4(alg.actor, explore=True, local_noise=False), seed=i, trace=True, g_first=(.1, .45, .45))
        FE.leave()
    b.run('ex_mean', lambda e, alg: policy4(alg.actor, choose=none), trace=True)
    for i in (1, 2, 3, 4):
        b.run(f'ex_d3g_{i}', lambda e, alg: policy4(alg.actor, explore=True, choose=none), seed=i, trace=True, noise_gain=3.)
        b.run(f'ex_d4_{i}', lambda e, alg: policy4(alg.actor, explore=True), seed=i, trace=True)
        b.run(f'ex_global_{i}', lambda e, alg: policy4(alg.actor, explore=True, local_noise=False), seed=i, trace=True)
        b.run(f'ex_free_{i}', lambda e, alg: policy4(alg.actor, explore=True, local_noise=False), seed=i, trace=True, g_prior='free')
    FE.leave()


# ------------------------------------------------------------------ results
def load(n):
    return torch.load(EP / f'{n}.pt', weights_only=False)['k']


def b3():
    return torch.load(HERE / 'results/ep/L4_B3_F1.pt', weights_only=False)['k']


def report():
    """results/stage6/pre.json: what the plans can express, exploration, learning signal."""
    base, out = load('ex_mean'), dict(run=run_info(), ability={}, explore={}, signal={})
    out['ability']['B3'] = table(b3())
    assert torch.equal(b3()['i_key'], base['i_key'])
    for f in sorted(EP.glob('*.pt')):
        if not f.stem.startswith(('ex_', 'probe')):
            out['ability'][f.stem] = table(load(f.stem))
    b = base['i_side'].abs() * 180 / math.pi >= 135
    for m in ('d3g', 'd4', 'global', 'free', 'more'):
        K = [load(f'ex_{m}_{i}') for i in (1, 2, 3, 4) if (EP / f'ex_{m}_{i}.pt').exists()]
        if not K:
            continue
        cat = lambda q: torch.stack([k[q] if q in k else 0 * k['time'] for k in K])      # [tries, starts]
        ok, ir = cat('true_success') > 0, (cat('t_ir') > 0) & (base['t_ir'] > 0)[None]
        d, din = cat('depth_max') - base['depth_max'], cat('depth_in') - base['depth_in']
        x = dict(found=(d < -.10) & ir, found_and_success=(d < -.10) & ok, below_20cm_and_success=(cat('depth_max') < .2) & ok, way_in_found=(din < -.10) & ir, way_in_found_and_success=(din < -.10) & ok, reached=cat('t_ir') > 0, success=ok)
        r = {}
        for w, g in (('behind', b), ('all', b | True)):
            r[w] = {}
            for q, y in x.items():
                y = y[:, g].float()
                den = ir[:, g].float() if q in ('found', 'way_in_found') else torch.ones_like(y)      # as in stage 5: of the tries that reached the object
                per = torch.stack((y.sum(0), den.sum(0)), 1)
                torch.manual_seed(0)
                z = per[torch.randint(len(per), (2000, len(per)))].sum(1)
                z = (z[:, 0] / z[:, 1]).sort().values
                r[w][q] = [round(float(v), 4) for v in (per[:, 0].sum() / per[:, 1].sum(), z[50], z[1950])]
            s, y = ok[:, g], (cat('sig_steps') > 15)[:, g]                    # first decision: a way (held at least 2 s), not 'none' (asked again after 1 s)
            if m != 'd3g':
                r[w]['of_the_ways_tried'] = dict(share=round(float(y.float().mean()), 4), **{q: round(float(x[q][:, g][y].float().mean()), 4) for q in ('found', 'found_and_success', 'way_in_found_and_success')})
            r[w].update(tries=int(g.sum()) * len(K), depth=round(float(cat('depth_max')[:, g][s].mean()), 4), jerk=round(float(cat('jerk_int')[:, g][s].mean()), 1), time=round(float(cat('time')[:, g][s].mean()), 2), success_of_found=round(float(ok[:, g][x['found'][:, g]].float().mean()), 4), discounted=round(float(cat('discounted')[:, g].mean()), 2), violations=int((cat('exec_viol')[:, g] > 0).sum()), table_contact=int((cat('contact_table')[:, g] > .5).sum()), unsafe=int((cat('unsafe')[:, g] > 0).sum()),
                        decisions=round(float(cat('g_decisions')[:, g].mean()), 2), new_ways=round(float(cat('g_new')[:, g].mean()), 2), out_of_reach=round(float(cat('g_out_of_reach')[:, g].mean()), 3))
        out['explore'][m] = r
        print('EXPLORE', m, json.dumps(r['behind']), flush=True)
        # learning signal at the start of the episode, starts from behind
        G, extra = cat('sig_return'), cat('path_in') - base['path_in']
        real = G - (G.sum(0) - G) / (len(K) - 1)                            # against the other tries from the same start: no critic
        glob = m != 'd3g'
        adv = cat('sig_global') / cat('sig_global_std') if glob else cat('sig_local') / cat('sig_local_std')
        way = cat('via_passed') > 0
        C = {'shallower by 10 cm, success': (d < -.10) & ok, '  .. extra way below 1.5 m': (d < -.10) & ok & (extra < 1.5), '  .. extra way above 1.5 m': (d < -.10) & ok & (extra >= 1.5), 'about as deep, success': (d.abs() <= .05) & ok, 'deeper by 5 cm, success': (d > .05) & ok, 'long way (> 3 m extra), not shallower': (extra > 3) & (d > -.05) & ok, 'grasp or carrying failed': ~ok}
        S = {}
        for q, y in C.items():
            y = y & b[None]
            if y.sum() > 4:
                f = lambda v: [round(float(v[y].mean()), 3), round(float(v[y].std() / y.sum() ** .5), 3)]
                S[q] = dict(n=int(y.sum()), advantage_critic_in_std=f(adv), realised_against_same_start=f(real), realised_against_mean_action=f(G - base['sig_return']), section_steps=round(float(cat('sig_steps')[y].mean()), 1), parts={p: round(float((cat('d_' + p) - base['d_' + p])[y].mean()), 2) for p in ('grasp', 'exit', 'pass', 'success', 'fail', 'in_time', 'in_depth', 'jerk', 'jerk_yaw', 'time', 'request')})
        V = cat('sig_value')[:, b].flatten()
        g = G[:, b].flatten()
        out['signal'][m] = dict(kind='one global decision, whole section' if glob else 'mean of the local advantages of the first 2 s', real_std=round(float(real[:, b].std()), 2), explained_at_start=round(float(1 - (g - V).var() / g.var()), 3), bias_at_start=round(float((g - V).mean()), 2), classes=S)
        if glob:
            a = torch.cat([k['sig_all'] for k in K])
            out['signal'][m]['all_decisions'] = dict(n=len(a), length_steps=[round(float(v), 1) for v in (a[:, 2].mean(), *a[:, 2].quantile(torch.tensor([.1, .5, .9])))], correlation_critic_realised=round(float(torch.corrcoef(a[:, :2].T)[0, 1]), 3))
        for q, y in S.items():
            print('SIGNAL', m, f'{q:40s}', y['n'], 'critic', y['advantage_critic_in_std'], 'same start', y['realised_against_same_start'], 'mean action', y['realised_against_mean_action'], y['parts'], flush=True)
    json.dump(out, open(OUT / 'pre.json', 'w'), indent=1)


LOOK = {'none': ('no via state = D3-G', '#f47230'), 'one_corner': ('one', '#19a06e'), 'two': ('two', '#257de0'), 'two_grasp_75': ('two, grasp along the edge', '#8a4fd0'), 'two_grasp_75_out': ('.. and via states on the way out', '#c23a6b')}


def whole(e, i):
    """Horizontal curve held by lane i: from the reference state through the via states left."""
    from trajectory import poly, quintic
    pad = lambda x: torch.nn.functional.pad(x, (0, 2))
    flat4 = lambda x: pad(x[:, :2])
    s, T, out = tuple(flat4(x)[i:i + 1] for x in e.ref), e.via_eta[i:i + 1], []
    for j in range(int(e.via_i[i]), int(e.via_n[i])):
        g = (pad(e.via_p[i:i + 1, j]), pad(e.via_v[i:i + 1, j]), torch.zeros(1, 4, device=DEV))
        out.append(poly(quintic(*s, *g, T), torch.linspace(0, 1, 40, device=DEV)[None] * T[:, None])[0][0, :, :2])
        s, T = g, e.via_T[i:i + 1, 1]
    return torch.cat(out).cpu().numpy()


def figures():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 9})
    K, B = {m: load(m) for m in LOOK}, b3()
    k0 = K['none']
    sd, ok = k0['i_side'].abs() * 180 / math.pi, torch.stack([k['true_success'] > 0 for k in K.values()]).all(0) & (k0['i_dist'] > 2)
    fig, ax = plt.subplots(2, 4, figsize=(19, 9.6))
    pick = [int((ok & (sd >= lo) & (sd < hi)).nonzero()[j, 0]) for lo, hi, j in ((165, 180, 0), (165, 180, 3), (140, 165, 1), (80, 100, 1))]
    for q, n in zip(ax[0], pick):                                           # same start, other via states
        q.fill(*k0['table'][n].numpy().T, color='#8a6d3b', alpha=.18, lw=0)
        for m, k in K.items():
            q.plot(*k['track'][n].numpy().T, color=LOOK[m][1], lw=1.6, label=f"{LOOK[m][0]}: {100 * float(k['depth_max'][n]):.0f} cm")
        q.plot(0, 0, 'o', color='#191919', ms=5), q.set_aspect('equal'), q.legend(frameon=False, fontsize=7), q.set_title(f'episode {n}, start {float(sd[n]):.0f} deg from the open side, {float(k0["i_dist"][n]):.1f} m')
    # change of the via states under way (torch only)
    c = settings(mode='geometric', num_envs=256)
    e = GlobalEnv(c, DEV, record=True)
    act = build4(e, c, D3G).actor.eval()
    e.gen.manual_seed(FE.SEED)
    e.reset(torch.ones(256, dtype=torch.bool, device=DEV))
    fn, S, V, R = policy4(act, choose=hand(change=True)), [], [], []
    with torch.inference_mode():
        for t in range(34):
            pl = fn(e)
            if t == 0:
                far = e.via_on & (e.via_n > 1) & (e.via_eta > 2.2)
                n = int(far.nonzero()[2, 0])
            if t in (0, 5, 9, 10, 15, 25) and bool(e.via_on[n]):
                S.append((t, whole(e, n), e.via_p[n, :, :].cpu().numpy(), e.ref[0][n, :2].cpu().numpy()))
            _, _, _, info = e.step_plan(pl)
            V += [(f['vref'][n, :2].cpu().numpy(), f['aref'][n, :2].cpu().numpy()) for f in info['frames']]
            R += [f['pref'][n, :2].cpu().numpy() for f in info['frames']]
    q = ax[1, 0]
    hx, cx, y = e.scene['half'][n].cpu().numpy(), e.scene['centre'][n].cpu().numpy(), float(e.scene['tyaw'][n])
    rot = np.array([[math.cos(y), math.sin(y)], [-math.sin(y), math.cos(y)]])
    q.fill(*((np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)]) * hx) @ rot + cx).T, color='#8a6d3b', alpha=.18, lw=0)
    for t, w, p, x in S:
        q.plot(*w.T, color='#f47230' if t < 10 else '#257de0', lw=1.2, alpha=.8, label={0: 'plans before the change (0, 0.5, 0.9 s)', 10: 'plans after it (1.0, 1.5, 2.5 s)'}.get(t))
        q.plot(*p.T, 'x', color='#f47230' if t < 10 else '#257de0', ms=8)
    q.plot(*np.array(R).T, color='#191919', lw=2, ls=':', label='executed')
    q.plot(*e.scene['obj'][n, :2].cpu().numpy(), 'o', color='#191919'), q.set_aspect('equal'), q.legend(frameon=False, fontsize=7), q.set_title('first via state moved by 0.3 m after 1 s (crosses)')
    q = ax[1, 1]
    t = np.arange(1, len(V) + 1) * .01
    v, a = (np.array([x[j] for x in V]) for j in (0, 1))
    q.plot(t, np.linalg.norm(v, axis=1), color='#257de0', label='speed [m/s]'), q.plot(t, np.linalg.norm(a, axis=1), color='#9a9a9a', label='acceleration [m/s^2]'), q.axvline(1., color='#f47230', lw=1), q.set(title='reference of the same episode: no step at the change', xlabel='s'), q.legend(frameon=False, fontsize=8)
    names = {**{m: LOOK[m][0] for m in LOOK}, 'B3': 'B3 (stops)'}
    T = {m: table(k)['behind'] for m, k in K.items()}
    q, x = ax[1, 2], np.arange(len(K))
    for j, (z, lb, co) in enumerate((('depth_in', 'on the way in', '#9cc3f0'), ('depth_close', 'while closing', '#257de0'), ('depth_out', 'leaving', '#17406e'))):
        q.bar_label(q.bar(x + (j - 1) * .27, [100 * T[m][z] for m in K], .25, color=co, label=lb), fmt='%.0f', fontsize=7)
    q.axhline(20, color='#c23a6b', lw=1, ls='--'), q.set_xticks(x, [LOOK[m][0].replace(' = ', '\n= ').replace(', ', ',\n').replace('grasp along', 'grasp\nalong').replace('.. and via states on', '.. and on') for m in K], fontsize=7), q.set_ylim(0, 38), q.set_title('from behind: mean largest intrusion by phase [cm]'), q.legend(frameon=False, fontsize=8, ncol=3)
    q = ax[1, 3]
    for j, (z, lb, co) in enumerate((('jerk_far', 'far', '#9cc3f0'), ('jerk_approach', 'last 0.6 m', '#257de0'), ('jerk_leaving', 'leaving', '#17406e'))):
        q.bar_label(q.bar(x + (j - 1) * .27, [T[m][z] for m in K], .25, color=co, label=lb), fmt='%.0f', fontsize=7)
    q.set_xticks(x, [LOOK[m][0].replace(' = ', '\n= ').replace(', ', ',\n').replace('grasp along', 'grasp\nalong').replace('.. and via states on', '.. and on') for m in K], fontsize=7), q.set_title('from behind: squared jerk integral by phase'), q.legend(frameon=False, fontsize=8)
    fig.tight_layout(), fig.savefig(OUT / 'ways.png', dpi=100)

    D = json.load(open(OUT / 'pre.json'))
    lab = {'d3g': 'D3-G,\nnoise x3', 'free': 'D4,\nany angle', 'global': 'D4,\nglobal choice', 'd4': 'D4, global\n+ local noise', 'more': 'D4, rarely\n"none"'}
    fig, ax = plt.subplots(1, 3, figsize=(18, 4.8))
    for j, (z, lb, co) in enumerate((('found', 'whole episode, of those that reached the object', '#9cc3f0'), ('found_and_success', 'and grasped and left, of all', '#257de0'), ('way_in_found_and_success', 'way in only, and grasped and left, of all', '#17406e'))):
        y = np.array([D['explore'][m]['behind'][z] for m in lab]) * 100
        ax[0].bar_label(ax[0].bar(np.arange(5) + (j - 1) * .27, y[:, 0], .25, yerr=[y[:, 0] - y[:, 1], y[:, 2] - y[:, 0]], color=co, label=lb, error_kw=dict(lw=.8)), fmt='%.1f', fontsize=7, padding=2)
    ax[0].axhline(20, color='#c23a6b', lw=1, ls='--'), ax[0].set_xticks(range(5), lab.values(), fontsize=8), ax[0].legend(frameon=False, fontsize=7), ax[0].set_title('from behind, untrained: 10 cm shallower than D3-G [%]'), ax[0].set_ylim(0, 44)
    for q, z, t in ((ax[1], 'advantage_critic_in_std', 'advantage from the critic at the start [std]'), (ax[2], 'realised_against_same_start', 'realised return against other tries from the same start')):
        C = list(D['signal']['global']['classes'])
        for j, (m, co) in enumerate((('d3g', '#f47230'), ('global', '#257de0'))):
            S = D['signal'][m]['classes']
            q.barh(np.arange(len(C)) + (j - .5) * .36, [S[c_][z][0] if c_ in S else 0 for c_ in C], .33, xerr=[1.96 * S[c_][z][1] if c_ in S else 0 for c_ in C], color=co, label=lab[m].replace('\n', ' '), error_kw=dict(lw=.8))
        q.set_yticks(range(len(C)), C, fontsize=8), q.invert_yaxis(), q.axvline(0, color='#555', lw=.8), q.set_title(t), q.legend(frameon=False, fontsize=8)
    fig.tight_layout(), fig.savefig(OUT / 'explore.png', dpi=100)


# ------------------------------------------------------------------ for far_film.py
WAYS = {'none': (None, None), 'one': (dict(kind='corner'), None), 'two': (dict(angle=30., gap=.2), None), 'two_along': (dict(angle=75., gap=.12, along=45.), None)}


def settings(**k):
    return cfg4(D3G, **{**LEVELS['L4'], 'num_envs': N, 'seed': FE.SEED, 'noise_gain': 1., **k})


def ready(c, back, way):
    e = GlobalEnv(c, DEV, back, record=True)
    alg = build4(e, c, D3G)
    alg.actor.eval()
    e.gen.manual_seed(FE.SEED)
    h, g = WAYS[way]
    return e, policy4(alg.actor, choose=hand(**h) if h else lambda q: q.decide.zero_(), change=g)


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
