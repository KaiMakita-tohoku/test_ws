"""PPO on whole motions with physics and simple geometry only: one actor, one Gaussian, the number of via states drawn by the policy, eight motions per start, advantage = reward minus the mean of the other seven (actor5.py). No evaluator, no choice among candidates.

  python -m ee_geometry_rl.train check          at most 2 updates of 4,096 motions, new weights that nobody goes on with -> results/check/, cache/check_*.pt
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
    world = T5.World(tiled({q: v.to(DEV) for q, v in pool[0].items()}, n))
    actor = A.Actor(T.observe(T5.ready(pool[0])).shape[1], seed=K.SEED, head='gaussian').to(DEV)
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
        t1 = time.time()
        l['update_'] = {h: round(v, 5) for h, v in A.update(actor, opt, q['o'], q['k'], q['c'], q['x'], A.advantage(q['r'].view(n, K.GROUP)).reshape(-1), gen=gen, **{h: v for h, v in K.PPO.items() if h != 'lr'}).items()}
        assert all(bool(torch.isfinite(w).all()) for w in actor.parameters()) and bool(torch.isfinite(q['r']).all()), 'weights or rewards not finite'
        # limits of the motions that were run, seen on the samples: a wrong plan would show here
        lim = T.M.limits(s['v_max'])                                         # [N, 3, 4]: speed, acceleration, jerk of level, vertical, yaw, pitch
        l['largest_share_of_the_limits'] = [round(float(((T.M.groups(z)[..., :3].amax(1) / lim[:, i, :3]).amax(1) * q['plan']['fine']).max()), 3) for i, z in enumerate(q['plan']['R'][1:])]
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
        if u % 5 == 0 or name == 'check':
            save()
        torch.save(dict(net=actor.state_dict(), opt=opt.state_dict(), gen=gen.get_state(), update=u, form=K.form(), W=K.W), state)
    print('PART', g, 'done', round(time.time() - t_all), 's', flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == '__main__':
    if sys.argv[1] == 'check':
        learn('check', updates=2, keep=True)
    elif sys.argv[1] == 'main':
        learn(sys.argv[2], int(sys.argv[3]), **dict(a.split('=') for a in sys.argv[4:]))
