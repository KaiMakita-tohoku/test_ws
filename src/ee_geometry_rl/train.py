"""PPO on whole motions with physics and simple geometry only: one actor, one Gaussian, the number of via states drawn by the policy, eight motions per start, advantage = reward minus the mean of the other seven (actor5.py). No evaluator, no choice among candidates.

  python -m ee_geometry_rl.train check          at most 2 updates of 4,096 motions, new weights that nobody goes on with -> results/check/, cache/check_*.pt
  python -m ee_geometry_rl.train check RUN SPLINE=cut PITCH=1   the same for other settings, no time series kept
  python -m ee_geometry_rl.train main RUN G [SPLINE=cut ..]     part G (0 ..) of a main training: the 25 rounds of starts of main_starts_<G>.pt; goes on from cache/<RUN>_state.pt. Only with the user's approval"""
import json
import os
import sys
import time

import torch

from . import config as K
from . import geometry as G
from . import trajectory as T
from .reward import reward

import actor5 as A
import main5 as M5
import train5 as T5

DEV, SIDES = K.DEV, M5.SIDES


def tiled(s, n):
    row = torch.arange(n, device=DEV).repeat_interleave(K.GROUP)
    return {k: v[row] if torch.is_tensor(v) and v.dim() and len(v) == n else v for k, v in s.items()}


class World(T5.World):
    """The same physics; besides the judgement what the pitch really did (measured, not planned)."""

    def run(self, s, R, ticks):
        import judge5
        was, seen = judge5.judge, {}

        def judge(O, *a, **k):
            j = {q: v.to(DEV) for q, v in was(O, *a, **k).items()}
            O = {q: O[q].to(DEV) for q in ('p', 'v', 'pref', 'end', 'state', 'contact')}
            O['vplan'] = torch.nn.functional.pad(O['pref'][:, 1:, 4] - O['pref'][:, :-1, 4], (1, 0)) / K.DT
            t = torch.arange(O['p'].shape[1], device=DEV)[None]
            th, on = O['p'][..., 4], t < O['end'][:, None]
            m = (t >= j['beam'][:, None]) & (t <= j['hold'][:, None]) & (j['beam'] >= 0)[:, None] & (j['hold'] >= 0)[:, None]
            top = lambda x, w: torch.where(w, x, torch.tensor(-9., device=DEV)).amax(1)
            fast, first = (O['v'][..., 4].abs() > 1.1 * T.M.V_LIM[3]) & on, lambda x: torch.where(x.any(1), x.float().argmax(1), -1)
            # a measured pitch rate more than 10 % over the limit of the plans: how long, when against the beam, gripper closing (1) or closed (2) or open (0), gripper on the board
            seen.update(over_ticks=fast.sum(1), over_first=first(fast), over_longest=_longest(fast), over_closing=(fast & (O['state'] == 1)).sum(1), over_held=(fast & (O['state'] == 2)).sum(1), over_board=(fast & (O['contact'] > 0)).sum(1), over_planned=(fast & (O['vplan'].abs() > .9 * T.M.V_LIM[3])).sum(1))
            seen.update(pitch_low=-top(-th, m), pitch_high=top(th, m), pitch_rate=top(O['v'][..., 4].abs(), on), pitch_off=top((th - O['pref'][..., 4]).abs(), on), pitch_window=m.any(1))
            return j | seen
        judge5.judge = judge
        try:
            return super().run(s, R, ticks)
        finally:
            judge5.judge = was


def _longest(m):
    """Longest unbroken run of True [N]."""
    t = torch.arange(1, m.shape[1] + 1, device=m.device)[None]
    return ((t - torch.where(~m, t, 0).cummax(1).values) * m).amax(1)


def one_round(world, actor, s, gen):
    """Draw, plan, run, reward. -> everything of one round of motions."""
    sync = lambda: (torch.cuda.synchronize(), time.time())[1]
    with torch.no_grad():
        t0, o = sync(), T.observe(s)
        k, c, x = actor.draw(o, gen)
        plan = T.plans(s, k, x)
        t1 = sync()
        geo = G.costs(plan, s)
        t2 = sync()
        j = world.run(s | dict(region=plan['exit']), plan['R'], plan['ticks'])
        t3 = sync()
        r, part = reward(j, plan, geo)
    return dict(o=o, k=k, c=c, x=x, plan=plan, geo=geo, j=j, r=r, part=part, side=M5.side_of(s), seconds=dict(plans=t1 - t0, geometry=t2 - t1, physics=t3 - t2))


def kl_parts(actor, a, o):
    """Exact KL old -> new of one round, split: choice of the kind, pitch numbers, all others; mean over the starts, and the mean numbers of the pitch in degrees."""
    with torch.no_grad():
        b, use = actor.dist(o), actor.use.clone()
        g = (b['log_std'] - a['log_std'] + ((2 * a['log_std']).exp() + (a['mean'] - b['mean']).square()) / (2 * (2 * b['log_std']).exp()) - .5)[:, :, 0] * use[None]
        w, p = a['kind'].exp(), torch.zeros(T.M.SIZE, dtype=torch.bool, device=o.device)
        p[list(A.PITCHES)] = True
        f = lambda s: round(float((w * (g * s).sum(-1)).sum(1).mean()), 5)
        k = (w * a['kind']).sum(1) - (w * b['kind']).sum(1)
        r = lambda x, y: [round(float(v), 2) for v in (y[0] + (y[1] - y[0]) * (x.clamp(-1, 1) + 1) / 2).quantile(torch.tensor([.05, .5, .95], device=o.device))]
        mean = (a['mean'][:, :, 0] * w[..., None]).sum(1)
        return dict(pitch=f(p), others=f(~p), kind=round(float(k.mean()), 5), pitch_numbers=int(p.sum()), mean_action_deg=dict(grasp=r(mean[:, T.G0 + 4], K.PITCH_GRASP), leaving_via=r(mean[:, 2 * T.M.VIA + 6], K.PITCH_WAY), exit=r(mean[:, T.E0 + 3], K.PITCH_WAY)))


def pitches(q, m):
    """Pitch of the motions of one round: planned, and measured between beam and hold."""
    P, j, f = q['plan'], q['j'], q['plan']['fine']
    th, t = P['R'][0][..., 4] * 180 / 3.141592653589793, torch.arange(P['R'][0].shape[1], device=DEV)[None] * K.DT
    on, w = t < P['ticks'][:, None] * K.DT, f & j['pitch_window']
    before, behind = on & (t < P['tg'][:, None] - K.PITCH_HOLD[0]), on & (t > P['tg'][:, None] + K.PITCH_HOLD[1])
    qs = lambda x: [round(float(v), 1) for v in x.quantile(torch.tensor([.05, .5, .95], device=DEV))] if len(x) else None
    big = lambda o: torch.where(o, th.abs(), 0.).amax(1)
    deg = 180 / 3.141592653589793
    y = T.to_plan(q['x'])
    line = lambda v, r: r[0] + (r[1] - r[0]) * (v + 1) / 2
    low = lambda o: -torch.where(o, -th, torch.tensor(-99., device=DEV)).amax(1)
    high = lambda o: torch.where(o, th, torch.tensor(-99., device=DEV)).amax(1)
    sec = {n: [qs(low(o)[f & o.any(1)]), qs(high(o)[f & o.any(1)])] for n, o in dict(approach=before, grasp=on & ~before & ~behind, leaving=behind).items()}
    sat = lambda x: K.W['yaw'] * x / (x + K.W['yaw_half'])
    more = sat(j['jerk_yaw'] + j['jerk_pitch']) - sat(j['jerk_yaw'])
    asked = dict(grasp=line(y[:, T.G0 + 4], K.PITCH_GRASP), leaving_via=line(y[:, 2 * T.M.VIA + 6], K.PITCH_WAY), exit=line(y[:, T.E0 + 3], K.PITCH_WAY))
    o = f & (j['over_ticks'] > 0)
    over = dict(share=m(j['over_ticks'] > 0, f), ticks=qs(j['over_ticks'][o].float()), longest_ticks=qs(j['over_longest'][o].float()), first_from_the_beam_s=qs(((j['over_first'] - j['beam']) * K.DT)[o & (j['beam'] >= 0)]), share_of_its_ticks={n: round(float(j[f'over_{n}'][o].sum() / j['over_ticks'][o].sum().clamp_min(1)), 3) for n in ('closing', 'held', 'board', 'planned')}, strict_grasp=m(j['held_after'], o), strict_grasp_of_the_others=m(j['held_after'], f & ~o))
    return dict(pitch_more=dict(low_and_high_by_section=sec, smallest=round(float(low(on)[f].min()), 1), largest=round(float(high(on)[f].max()), 1), asked_for={n: qs(v[f]) for n, v in asked.items()}, asked_minus_made_deg=qs(P['pitch_cut'][f] * deg), cost_of_its_jerk=m(more, f), over_the_rate=over),
                pitch=dict(grasp_planned=qs(P['grasp'][f, 4] * deg), largest_before=qs(big(before)[f]), largest_behind=qs(big(behind)[f]), measured_beam_to_hold=[qs(j['pitch_low'][w] * deg), qs(j['pitch_high'][w] * deg)], outside_of_the_grasp_range_by_1_deg=m((j['pitch_low'] * deg < K.PITCH_GRASP[0] - 1) | (j['pitch_high'] * deg > K.PITCH_GRASP[1] + 1), w), brought_nearer_for_lack_of_time=m(P['pitch_cut'] > 1 / deg, f), largest_measured_rate_deg_s=round(float(j['pitch_rate'][f].max()) * deg, 1), off_the_reference_deg=qs(j['pitch_off'][f] * deg)), jerk_pitch=m(j['jerk_pitch'], f))


def figures(q, actor):
    """Numbers of one round."""
    fine, got, geo, j, sd, r = q['plan']['fine'], q['plan']['fine'] & q['j']['held_after'], q['geo'], q['j'], q['side'], q['r']
    flow = (j['slowest'] >= .2) & (j['turn'] <= 90)
    m = lambda v, w=None: round(float(v.float().mean() if w is None else v[w].float().mean()), 4) if w is None or bool(w.any()) else None
    d = actor.dist(q['o'])
    hc, hn = actor.head.entropies(d)
    b, std = r.view(-1, K.GROUP), actor.head.log_std.exp()

    def some(w):
        g, f = w & got, w & fine
        return dict(motions=int(w.sum()), reward=m(r, w), strict_grasp=m(got, w), grasp_no_stop=m(got & flow, w), stops=m(j['slowest'] < .2, g), turns_back=m(j['turn'] > 90, g), v_hold=m(j['v_hold'], g), slowest=m(j['slowest'], g), rear=m(geo['rear'], f), rear_seconds=m(geo['rear_seconds'], f), rear_leaving=m(geo['rear_leaving'], f), rear_approach=m(geo['rear_approach'] + geo['rear_grasp'], f), deep_leaving=m(geo['deep_leaving'], f), weak_normal=m(geo['weak_normal'], f), over=m(geo['over'], f), deep=m(geo['deep'], f), depth=m(geo['depth'], f),
                    back={h: m(geo[h], f) for h in ('back', 'back_approach', 'back_grasp', 'back_leaving')}, back_seconds=m(geo['back_seconds'], f), crossing=m(geo['crossing'], f), around_and_grasped=m(got & ~geo['crossing'], w), kinds=[m(q['k'] == h, w) for h in range(3)])
    return dict(motions=len(r), fine=m(fine), all=some(sd >= 0), by_side={n: some(sd == i) for i, n in enumerate(SIDES)}, parts={h: m(v) for h, v in q['part'].items()}, reward_error=round(float(b.mean(1).std() / len(b) ** .5), 4), success=m(fine & j['success']), jerk=m(j['jerk'], fine), jerk_yaw=m(j['jerk_yaw'], fine), seconds=m(q['plan']['ticks'] * K.DT, fine),
                **(pitches(q, m) if K.PITCH else {}),
                why={h: m(fine & (j['why'] == i)) for i, h in enumerate(('', 'table', 'pushed', 'empty', 'drop', 'outside', 'time', 'no beam')) if i}, table_contact=m(fine & (j['contact'] > 2.)), entropy_choice=m(hc), entropy_numbers=m(hn), std=dict(mean=m(std), least=round(float(std.min()), 3)), outside_of_the_range=m((q['x'].abs() > 1)[actor.use[q['k']]]),
                share_of_the_spread_within_a_start=round(float(b.var(1).mean() / b.var()), 3))


def learn(name, g=0, updates=None, keep=False, **change):
    """change: settings of config.py that differ from its defaults (part 0 only); later parts take everything from the saved state."""
    for k, v in change.items():
        assert g == 0 and k in K.FORM, k
        setattr(K, k, type(getattr(K, k))(v))
    out, state = K.RESULTS / name, K.CACHE / f'{name}_state.pt'
    out.mkdir(parents=True, exist_ok=True), K.CACHE.mkdir(exist_ok=True)
    if g:
        z = torch.load(state, map_location=DEV, weights_only=False)
        K.restore(z, name)
        assert z['W'] == K.W, 'another reward than before'
    pool, n = torch.load(K.OLD_CACHE / f'main_starts_{g}.pt', weights_only=False), K.STARTS
    t_all = time.time()
    world = World(tiled({q: v.to(DEV) for q, v in pool[0].items()}, n))
    actor = A.Actor(T.observe(T5.ready(pool[0])).shape[1], pitch=bool(K.PITCH), seed=K.SEED, head='gaussian').to(DEV)
    opt, gen, u = torch.optim.Adam(actor.parameters(), K.PPO['lr']), torch.Generator(device=DEV).manual_seed(M5.SEEDS[0] + K.SEED), 0
    save = lambda: torch.save(dict(net=actor.state_dict(), F=actor.net[0].in_features, update=u, form=K.form(), W=K.W), K.CACHE / f'{name}_u{u}.pt')
    if g == 0:
        assert not (out / 'log.jsonl').exists(), f'{name} exists already'
        json.dump(dict({k: v for k, v in vars(K).items() if k.isupper() and isinstance(v, (int, float, str, dict))}, head='gaussian', parameters=sum(p.numel() for p in actor.parameters()), starts=f'src/ee_motion/cache/main_starts_{g}.pt'), open(out / 'config.json', 'w'), indent=1)
        save()
    else:
        actor.load_state_dict(z['net']), opt.load_state_dict(z['opt']), gen.set_state(z['gen'].cpu())
        u = z['update']
        assert u == 25 * g, (u, g)
    log = open(out / 'log.jsonl', 'a')
    print('READY', round(time.time() - t_all, 1), 's', json.dumps(K.form()), flush=True)
    (K.CACHE / f'{name}_rounds').mkdir(exist_ok=True)
    for number, s0 in enumerate(pool[:updates]):
        t0, s = time.time(), tiled(T5.ready(s0), n)
        q = one_round(world, actor, s, gen)
        l = dict(update=u, **figures(q, actor))
        with torch.no_grad():
            old = {h: v.clone() for h, v in actor.dist(q['o']).items()}
            l['std_pitch'] = [round(float(v), 3) for v in actor.head.log_std.detach().exp()[0, list(A.PITCHES)]]
        t1 = time.time()
        l['update_'] = {h: round(v, 5) for h, v in A.update(actor, opt, q['o'], q['k'], q['c'], q['x'], A.advantage(q['r'].view(n, K.GROUP)).reshape(-1), gen=gen, **{h: v for h, v in K.PPO.items() if h != 'lr'}).items()}
        l['kl_parts'] = kl_parts(actor, old, q['o'])
        assert all(bool(torch.isfinite(w).all()) for w in actor.parameters()) and bool(torch.isfinite(q['r']).all()), 'weights or rewards not finite'
        # limits of the motions that were run, seen on the samples: a wrong plan would show here
        lim = T.M.limits(s['v_max'])                                         # [N, 3, 4]: speed, acceleration, jerk of level, vertical, yaw, pitch
        l['largest_share_of_the_limits'] = [round(float(((T.M.groups(z).amax(1) / lim[:, i]).amax(1) * q['plan']['fine']).max()), 3) for i, z in enumerate(q['plan']['R'][1:])]
        assert max(l['largest_share_of_the_limits']) < 1.1, l['largest_share_of_the_limits']
        l |= {f'seconds_{h}': round(v, 2) for h, v in q['seconds'].items()} | dict(seconds_ppo=round(time.time() - t1, 2), seconds_all=round(time.time() - t0, 2), motions_per_second=round(len(q['r']) / (time.time() - t0), 1), memory_gb=round(torch.cuda.max_memory_reserved() / 2 ** 30, 1))
        # enough to make every motion again and to see why it was worth what: numbers drawn, starts, parts of the reward, judgement, costs. No time series
        cpu = lambda d_: {k: v.cpu() for k, v in d_.items()}
        torch.save(dict(update=u, starts=(f'main_starts_{g}.pt', number), form=K.form(), W=K.W, kind=q['k'].cpu(), action=q['x'].cpu(), r=q['r'].cpu(), part=cpu(q['part']), judged=cpu(q['j']), geo=cpu(q['geo']), fine=q['plan']['fine'].cpu(), tg=q['plan']['tg'].cpu(), ticks=q['plan']['ticks'].cpu(), side=q['side'].cpu(), std=actor.head.log_std.detach().exp().cpu()), K.CACHE / f'{name}_rounds/{u}.pt')
        if keep:
            P = q['plan']
            torch.save(dict(motion=dict(pref=P['R'][0].cpu(), vref=P['R'][1].cpu(), aref=P['R'][2].cpu(), jref=P['R'][3].cpu()), ticks=P['ticks'].cpu(), t_grasp=P['tg'].cpu(), fine=P['fine'].cpu(), scene={k: v.cpu() for k, v in s.items() if torch.is_tensor(v) and v.dim() and len(v) == len(q['r'])}, kind=q['k'].cpu(), action=q['x'].cpu(), judged={k: v.cpu() for k, v in q['j'].items()}, geo={k: v.cpu() for k, v in q['geo'].items()}, r=q['r'].cpu(), part={k: v.cpu() for k, v in q['part'].items()}, side=q['side'].cpu(), name=f'{name}_{u}', starts=len(q['r'])), K.CACHE / f'cand_{name}_{u}.pt')
        u += 1
        log.write(json.dumps(l) + '\n'), log.flush()
        a = l['all']
        print('UPDATE', u, 'reward', a['reward'], 'grasp', a['strict_grasp'], 'no stop', a['grasp_no_stop'], 'v', a['v_hold'], 'rear', a['rear'], 'of it leaving', a['rear_leaving'], 'deep', a['deep'], 'back', a['back']['back'], 'across', a['crossing'], 'kinds', a['kinds'], 'kl', l['update_']['kl'], 'steps', l['update_']['steps'], 'all', l['seconds_all'], 's', flush=True)
        if u % 5 == 0 or updates:
            save()
        torch.save(dict(net=actor.state_dict(), opt=opt.state_dict(), gen=gen.get_state(), update=u, form=K.form(), W=K.W), state)
    print('PART', g, 'done', round(time.time() - t_all), 's', flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == '__main__':
    if sys.argv[1] == 'check':
        learn(sys.argv[2] if len(sys.argv) > 2 else 'check', updates=2, keep=len(sys.argv) < 3, **dict(a.split('=') for a in sys.argv[3:]))
    elif sys.argv[1] == 'main':
        learn(sys.argv[2], int(sys.argv[3]), **dict(a.split('=') for a in sys.argv[4:]))
