"""Training of method C (event.py).   python -m ee_geometry_rl.event_train check [NAME]  -> results/<NAME>/log.jsonl: at most 2 updates, weights that nobody goes on with.
main RUN G: part G of a main training (25 / 24 rounds), only with the user's approval"""
import json
import os
import sys
import time

import torch

from . import config as K
from . import event as X
from . import train as L

import actor5 as A
import main5 as M5
import train5 as T5

DEV, SIDES = K.DEV, M5.SIDES


def figures(ep, j, total, second, reached, part, geo, side, O):
    m = lambda v, w=None: round(float(v.float().mean() if w is None else v[w].float().mean()), 4) if w is None or bool(w.any()) else None
    got, flow = ep.fine & ~(reached & ~ep.good) & j['held_after'].bool(), (j['slowest'] >= .2) & (j['turn'] <= 90)
    late = (ep.hold + 1) * K.DT - ep.tg                                       # hold against plan
    q = lambda v: [round(float(z), 3) for z in v.quantile(torch.tensor([0., .05, .5, .95, 1.], device=v.device))] if len(v) else None

    def some(w):
        f, h = w & ep.fine, w & reached & ep.good
        return dict(motions=int(w.sum()), reward=m(total, w), strict_grasp=m(got, w), grasp_no_stop=m(got & flow, w), reached=m(reached, w), leaving_planned=m(ep.good, w & reached), v_hold=m(j['v_hold'], w & got), slowest=m(j['slowest'], w & got), rear=m(geo['rear'], f), rear_leaving=m(geo['rear_leaving'], h), rear_approach=m(geo['rear_approach'] + geo['rear_grasp'], f), deep=m(geo['deep'], f), deep_leaving=m(geo['deep_leaving'], h), back_before=m(geo['back_approach'] + geo['back_grasp'], f), crossing=m(geo['crossing'], f), around_and_grasped=m(got & ~geo['crossing'], w), kinds=[m(ep.k == i, w) for i in range(3)])
    return dict(motions=len(total), fine=m(ep.fine), second_decisions=int(reached.sum()), calls=ep.calls, second_reward=m(second, reached), hold_minus_plan_s=q(late[reached]), held_before_the_plan=int((late[reached] < 0).sum()), held_while_slowing_down=int((late[reached] > X.GLIDE).sum()), all=some(side >= 0), by_side={n: some(side == i) for i, n in enumerate(SIDES)}, parts={h: m(v) for h, v in part.items()}, jerk=m(j['jerk'], ep.fine), jerk_yaw=m(j['jerk_yaw'], ep.fine), seconds=m(ep.end * K.DT, ep.fine),
                why={h: m(ep.fine & (j['why'] == i)) for i, h in enumerate(('', 'table', 'pushed', 'empty', 'drop', 'outside', 'time', 'no beam')) if i}, table_contact=m(ep.fine & (j['contact'] > 2.)))


def learn(name, g=0, updates=None):
    out, state, n = K.RESULTS / name, K.CACHE / f'{name}_state.pt', K.STARTS
    out.mkdir(parents=True, exist_ok=True), (K.CACHE / f'{name}_rounds').mkdir(parents=True, exist_ok=True)
    pool = torch.load(K.OLD_CACHE / f'main_starts_{g}.pt', weights_only=False)
    world = X.World(L.tiled({q: v.to(DEV) for q, v in pool[0].items()}, n))
    a = X.Actor(K.SEED).to(DEV)
    opt, gen, u = torch.optim.Adam(a.parameters(), K.PPO['lr']), torch.Generator(device=DEV).manual_seed(M5.SEEDS[0] + K.SEED), 0
    way = dict(decisions=2, glide=X.GLIDE, slow=X.SLOW, timeout=X.TIMEOUT, W=K.W, worst=X.WORST, PPO=K.PPO)
    save = lambda: torch.save(dict(net=a.state_dict(), update=u, way=way), K.CACHE / f'{name}_u{u}.pt')
    if g == 0:
        assert not (out / 'log.jsonl').exists(), f'{name} exists already'
        json.dump(way | dict(parameters=sum(p.numel() for p in a.parameters())), open(out / 'config.json', 'w'), indent=1), save()
    else:
        z = torch.load(state, map_location=DEV, weights_only=False)
        assert z['way'] == way, 'other settings than before'
        a.load_state_dict(z['net']), opt.load_state_dict(z['opt']), gen.set_state(z['gen'].cpu())
        u = z['update']
    log = open(out / 'log.jsonl', 'a')
    for number, s0 in enumerate(pool[:updates]):
        t0, s = time.time(), L.tiled(T5.ready(s0), n)
        ep = X.Episode(s, a, gen)
        j, O = world.play(s, ep)
        torch.cuda.synchronize()
        t1 = time.time()
        total, second, reached, part, geo = X.rewards(ep, j)
        side = M5.side_of(s)
        l = dict(update=u, **figures(ep, j, total, second, reached, part, geo, side, O))
        lim, P = X.M.limits(s['v_max']), ep.plan()
        on = (torch.arange(P['R'][0].shape[1], device=DEV)[None] < ep.end[:, None])[..., None]
        l['largest_share_of_the_limits'] = [round(float((((X.M.groups(z)[..., :3] * on).amax(1) / lim[:, i, :3]).amax(1) * ep.fine).max()), 3) for i, z in enumerate(P['R'][1:])]
        # what the gripper did around the hold, measured
        sp, h = O['v'][..., :2].norm(dim=-1), ep.hold.clamp_min(0)
        i = (h[:, None] + torch.arange(-50, 101, 25, device=DEV)[None]).clamp(0, sp.shape[1] - 1)
        ok = reached & ep.good & j['held_after'].bool()
        l['measured_speed_from_05_s_before_to_1_s_behind_the_hold'] = [round(float(v), 3) for v in sp.gather(1, i)[ok].median(0).values] if ok.any() else None
        b = X.batch(ep, total, second, reached)
        l['update_'] = {q: round(v, 5) for q, v in A.update(a, opt, b['o'], b['k'], b['c'], b['x'], b['a'], gen=gen, **{q: v for q, v in K.PPO.items() if q != 'lr'}).items()}
        assert all(bool(torch.isfinite(w).all()) for w in a.parameters()) and bool(torch.isfinite(total).all())
        assert max(l['largest_share_of_the_limits']) < 1.1, l['largest_share_of_the_limits']
        cpu = lambda d: {q: v.cpu() for q, v in d.items()}
        torch.save(dict(update=u, starts=(f'main_starts_{g}.pt', number), way=way, kind=ep.k.cpu(), x1=ep.x1.cpu(), x2=ep.x2.cpu(), o2=ep.o2.cpu(), hold=ep.hold.cpu(), good=ep.good.cpu(), tg=ep.tg.cpu(), end=ep.end.cpu(), fine=ep.fine.cpu(), total=total.cpu(), second=second.cpu(), part=cpu(part), judged=cpu(j), geo=cpu(geo), side=side.cpu()), K.CACHE / f'{name}_rounds/{u}.pt')
        u += 1
        l |= dict(seconds_physics_and_decisions=round(t1 - t0, 1), seconds_all=round(time.time() - t0, 1), memory_gb=round(torch.cuda.max_memory_reserved() / 2 ** 30, 1), std=round(float(a.head.log_std.exp().mean()), 4))
        log.write(json.dumps(l) + '\n'), log.flush()
        v = l['all']
        print('UPDATE', u, 'reward', v['reward'], 'grasp', v['strict_grasp'], 'no stop', v['grasp_no_stop'], 'reached', v['reached'], 'leaving planned', v['leaving_planned'], 'hold - plan', l['hold_minus_plan_s'], 'rear leaving', v['rear_leaving'], 'deep', v['deep'], 'kl', l['update_']['kl'], 'steps', l['update_']['steps'], l['seconds_all'], 's', flush=True)
        if u % 5 == 0 or u in (1, 2):
            save()
        torch.save(dict(net=a.state_dict(), opt=opt.state_dict(), gen=gen.get_state(), update=u, way=way), state)
    print('PART', g, 'done', flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == '__main__':
    if sys.argv[1] == 'check':
        learn(sys.argv[2] if len(sys.argv) > 2 else 'check_c', updates=2)
    elif sys.argv[1] == 'main':
        learn(sys.argv[2], int(sys.argv[3]))
