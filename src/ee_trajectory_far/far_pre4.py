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
    b.run('ex_mean', lambda e, alg: policy4(alg.actor, choose=none), trace=True)
    for i in (1, 2, 3, 4):
        b.run(f'ex_d3g_{i}', lambda e, alg: policy4(alg.actor, explore=True, choose=none), seed=i, trace=True, noise_gain=3.)
        b.run(f'ex_d4_{i}', lambda e, alg: policy4(alg.actor, explore=True), seed=i, trace=True)
        b.run(f'ex_global_{i}', lambda e, alg: policy4(alg.actor, explore=True, local_noise=False), seed=i, trace=True)
        b.run(f'ex_free_{i}', lambda e, alg: policy4(alg.actor, explore=True, local_noise=False), seed=i, trace=True, g_prior='free')
    FE.leave()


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
