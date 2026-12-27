"""PPO (RSL-RL 5) with levels in one process.

  python far_train.py --out results/stage2/D2A_near --levels L-2 L-1 L0 L1 L2 --transitions 10000000 --gate 5
  python far_train.py --out ... --levels L0 --init <model.pt> --transitions 7500000                 # cumulative count

Mean-action evaluation on a fixed set every --eval-every transitions. Next level after two evaluations in a row with true grasp >= 80 % and true success
>= 70 %; a level once passed is evaluated again at the marks. --gate M: stop at M million transitions if the true grasp hardly ever happens.
The count never exceeds --transitions: a rollout that would is not started.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch

from far_config import LEVELS, make, parse_set, replace, run_info
from far_env import REASONS, FarEnv


def runner_cfg(c):
    from train import runner_cfg as old
    d = old(c)
    if c.method != 'D2A':
        d['actor']['class_name'] = 'far_policy:CandidateActor'
    if c.noise_tau > 0:
        assert c.method != 'D2A', 'correlated exploration: only with the actor of far_policy'
        d['actor']['distribution_cfg']['class_name'], d['obs_groups']['critic'] = 'far_policy:Noise', ['policy', 'noise']
    d['algorithm'].update(schedule='adaptive', desired_kl=c.kl)
    return d


def build(env, c):
    from rsl_rl.runners import OnPolicyRunner
    return OnPolicyRunner(env, runner_cfg(c), log_dir=None, device=str(env.device)).alg


def load_policy(path, env, c):
    alg = build(env, c)
    alg.load(torch.load(path, map_location=env.device, weights_only=False)['alg'], None, True)
    alg.eval_mode()
    net = alg.get_policy()
    return lambda e: net(e.get_observations())


def at_level(c, level, over):
    return replace(c, **{**{k: tuple(v) if isinstance(v, list) else v for k, v in LEVELS[level].items()}, **over})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--levels', nargs='+', choices=tuple(LEVELS), default=['L0'])
    ap.add_argument('--transitions', type=int, default=5_000_000, help='cumulative over --init, never exceeded')
    ap.add_argument('--minutes', type=float, default=90)
    ap.add_argument('--init')
    ap.add_argument('--eval-every', type=float, default=.5, help='million transitions')
    ap.add_argument('--marks', type=float, nargs='*', default=[1, 2, 5, 10], help='checkpoints and evaluation of all levels passed so far')
    ap.add_argument('--check', nargs='*', default=[], choices=tuple(LEVELS), help='levels evaluated at the start and at the marks (forgetting)')
    ap.add_argument('--hold', type=float, default=0, help='million transitions at least in every level')
    ap.add_argument('--mix', type=float, nargs=2, default=[0., 0.], help='L4 only: share of lanes as in L2, as in L3')
    ap.add_argument('--gate', type=float, default=0, help='million transitions')
    ap.add_argument('--stop-check', type=float, default=0, help='at this mark: stop unless the intrusion of starts from behind has improved against the start of the run (needs L4 in --check). Limits fixed before the run')
    ap.add_argument('--set', nargs='*')
    a = ap.parse_args()
    over = {k: tuple(v) if isinstance(v, list) else v for k, v in parse_set(a.set).items()}
    lv = 0
    c = make(**{**LEVELS[a.levels[0]], **over})
    out = Path(a.out)
    assert not (out.exists() and any(out.iterdir())), f'{out} is not empty'
    torch.manual_seed(c.seed)
    back = None
    if c.mode == 'physics':
        import far_eval
        back = far_eval.backend(c)                                          # may restart the process (self check, far_check)
    env = FarEnv(c, 'cuda:0', back)
    out.mkdir(parents=True, exist_ok=True)
    c.save(out / 'config.json')
    json.dump(dict(**run_info(), levels=a.levels, args=vars(a)), open(out / 'run.json', 'w'), indent=1)
    import far_eval as FE                                                   # now: the files may change during the run
    alg, n = build(env, c), 0
    if a.init:
        ck = torch.load(a.init, map_location=env.device, weights_only=False)
        if c.method == 'D3G' and not any(k.startswith('head_c') for k in ck['alg']['actor_state_dict']):
            from far_policy import from_d2a
            from_d2a(ck, alg)                                               # new optimizer
        else:
            alg.load(ck['alg'], None, True)
        alg.learning_rate = ck['alg']['optimizer_state_dict']['param_groups'][0]['lr']
        for g in alg.optimizer.param_groups:
            g['lr'] = alg.learning_rate
        n = ck['transitions']
        torch.manual_seed(c.seed + n)
        env.gen.manual_seed(c.seed + n)

    def start(level):
        """New level or back from an evaluation (the simulator is shared): all lanes begin again, not together."""
        nonlocal c, env, level_n
        c, level_n = at_level(c, level, over), n if level != c.task else level_n
        gen = env.gen
        env = FarEnv(replace(c, mix=tuple(a.mix)) if level == 'L4' else c, 'cuda:0', back)
        env.gen = gen
        env.reset(torch.ones(env.N, dtype=torch.bool, device=env.device))
        env.episode_length_buf = torch.randint(0, c.max_steps // 2, (env.N,), device=env.device)
        env.t = env.episode_length_buf * c.dt
        return env.get_observations()

    def evaluate(level):
        torch_state = torch.cuda.get_rng_state()
        e = FarEnv(at_level(c, level, over), 'cuda:0', back, record=True)
        e.gen.manual_seed(FE.SEED)
        alg.eval_mode()
        net = alg.get_policy()
        with torch.inference_mode():
            r = FE.one(FE.rollout(e, lambda e_: e_.make_plan(net(e_.get_observations()))))
        torch.cuda.set_rng_state(torch_state)
        s = r['success_stats']
        row = dict(transitions=n, level=level, grasp=r['true_grasp'][0], success=r['success'][0], in_limits=r['success_in_limits'][0], ir=r['ir'], reasons=r['reasons'], jerk=s['jerk_int'] and s['jerk_int'][0], time=s['time'] and s['time'][0], depth=s['depth_max'] and s['depth_max'][0], v_ir=r['reached'].get('speed'), yaw_ir=r['reached'].get('yaw'), candidate=r.get('candidate'), proxy_not_true=r['proxy_not_true'], success_at_end=r['success_at_end'][0], verdict=r['verdict'], back_depth=(q := r['side'].get('back >135', {})).get('depth_max'), back_int=(q.get('intrusion') or {}).get('in_int'), path_choice=r.get('path_choice'), returned=r['returned'], discounted=r['discounted'], disc995=r.get('disc995'), disc998=r.get('disc998'), parts=r['parts'], turn=r['motion']['turn_grasp'])
        ev.write(json.dumps(row) + '\n')
        ev.flush()
        print(f"EVAL {n / 1e6:6.2f}M {level:4s} mean action: true grasp {100 * row['grasp']:.1f} success {100 * row['success']:.1f} IR {100 * row['ir']:.1f}", {q: x for q, x in row['reasons'].items() if x}, row['candidate'] and {q: row['candidate'][q] for q in ('episodes_used', 'used_at_ir', 'asked', 'refused_of_asked')}, flush=True)
        return row

    ev, log = open(out / 'eval.jsonl', 'w'), open(out / 'log.jsonl', 'w')
    save = lambda name: torch.save(dict(alg=alg.save(), transitions=n, level=a.levels[lv]), out / name)
    level_n = n
    first = {l: evaluate(l) for l in (a.check if a.init else [])}
    obs, t0, it, good, next_ev = start(a.levels[0]), time.time(), 0, 0, n + a.eval_every * 1e6
    G = {q: torch.zeros(env.N, device=env.device) for q in ('returned', 'discounted', 'weight')}
    G['weight'] += 1
    marks, per, stop, recent = sorted(x for x in a.marks if x * 1e6 > n), c.rollout * c.num_envs, 'budget', []
    while n + per <= a.transitions and time.time() - t0 < a.minutes * 60:
        alg.train_mode()
        t1, acc, parts, cnt = time.time(), {}, {}, 0
        ended = dict(grasp=0., true=0., returned=0., discounted=0.)
        with torch.inference_mode():
            for _ in range(c.rollout):
                act = alg.act(obs)
                held = env.was_true.clone()
                if c.noise_tau > 0:
                    env.keep_noise(alg.actor.drawn)
                obs, r, done, ex = env.step(act)
                ex.pop('time_outs')                                         # the time limit is part of the task and observed: a true end
                alg.process_env_step(obs, r, done, ex)
                i = env.info
                G['returned'], G['discounted'], G['weight'] = G['returned'] + r, G['discounted'] + G['weight'] * r, G['weight'] * c.gamma
                for q in ('returned', 'discounted'):                        # episodes that end, with exploration
                    ended[q] += (G[q] * done.bool()).sum()
                    G[q] = G[q] * ~done.bool()
                G['weight'] = torch.where(done.bool(), 1., G['weight'])
                ended['grasp'] += ((held | i['true']) & done.bool()).float().sum()
                ended['true'] += (i['true'] & done.bool()).float().sum()
                cnt = cnt + torch.bincount(i['reason'], minlength=len(REASONS))
                for k, x in dict(reward=r, kept=env.kept, braked=env.braked, unsafe=env.unsafe, corrected=i['plan']['corrected'], plan_time=i['plan']['T2'], clipped=(act.abs() > 1).float().mean(-1), speed=env.back.v[:, :2].norm(dim=-1), held=env.was_held, **(dict(committed=env.commit, asked=env.asked, refused=env.refused, switch=act[:, 16]) if c.method == 'D3G' else {})).items():
                    acc[k] = acc.get(k, 0) + x.float().mean() / c.rollout
                for k, x in i['parts'].items():
                    parts['r_' + k] = parts.get('r_' + k, 0) + x.mean() / c.rollout
            alg.compute_returns(obs)
            st = alg.storage
            adv, ret = (st.returns - st.values).flatten(), st.returns.flatten()
            q_ = adv[::4].quantile(torch.tensor([.05, .5, .95], device=adv.device)).tolist()
            learn = dict(value_mean=float(st.values.mean()), value_rmse=float(adv.square().mean().sqrt()), value_explained=float(1 - adv.var() / ret.var().clamp_min(1e-6)), adv_mean=float(adv.mean()), adv_std=float(adv.std()), adv_q05=q_[0], adv_median=q_[1], adv_q95=q_[2])
        torch.cuda.synchronize()
        t2 = time.time()
        loss = alg.update()
        t3, it, n = time.time(), it + 1, n + per
        cnt = cnt.tolist()
        tot = max(sum(cnt[1:]), 1)
        row = dict(transitions=n, level=a.levels[lv], seconds=round(t3 - t0, 1), episodes=tot, **{q: cnt[j] / tot for j, q in enumerate(REASONS) if j}, true_grasp=float(ended['grasp']) / tot, true_success=float(ended['true']) / tot, episode_return=float(ended['returned']) / tot, episode_discounted=float(ended['discounted']) / tot, ppo_updates=it * c.epochs * c.minibatches, **learn, **{k: float(v) for k, v in acc.items()}, std=float(alg.actor.distribution.log_std_param.exp().mean()),
                   lr=float(alg.learning_rate), collect_s=t2 - t1, update_s=t3 - t2, throughput=per / (t3 - t1), vram_mb=torch.cuda.memory_reserved() / 2 ** 20, **{k: float(v) for k, v in parts.items()}, **{k: float(v) for k, v in loss.items()})
        log.write(json.dumps(row) + '\n')
        log.flush()
        if it % 5 == 0:
            print(f"{n:>10d} {row['level']} rew {row['reward']:.3f} true grasp {row['true_grasp']:.2f} true success {row['true_success']:.2f} " + ' '.join(f'{q}:{row[q]:.2f}' for q in REASONS[2:]) + f" std {row['std']:.2f} lr {row['lr']:.1e} T {row['plan_time']:.2f} v {row['speed']:.2f} {row['throughput']:.0f}/s", flush=True)
        mark = marks and n + per > marks[0] * 1e6                           # last rollout that ends at or before the mark
        if n >= next_ev or mark:
            next_ev = n + a.eval_every * 1e6
            e = evaluate(a.levels[lv])
            recent.append(e)
            if mark:
                save(f'model_{marks[0]:g}M.pt')
                rows = {l: evaluate(l) for l in dict.fromkeys(a.check + a.levels[:lv])}           # forgotten?
                m = marks.pop(0)
                if a.stop_check and m == a.stop_check:
                    x, y = first['L4'], rows['L4']
                    s0, s1 = (z['path_choice']['behind']['shallow_20cm'] for z in (x, y))
                    same = dict(depth=y['back_depth'] >= .30, integral=y['back_int'][0] >= .95 * x['back_int'][0], shallow=s1 < s0 + .05)
                    print('STOP CHECK', m, 'from behind: depth', x['back_depth'], '->', y['back_depth'], 'integral', x['back_int'][0], '->', y['back_int'][0], 'below 20 cm', s0, '->', s1, 'not improved:', same, flush=True)
                    if all(same.values()):
                        stop = f'no improvement of the intrusion from behind at {m} M'
                        break
                if a.gate and m == a.gate and lv == 0 and max(x['grasp'] for x in recent[-3:]) < .1:
                    stop = f'gate at {m} M: true grasp below 10 %'
                    break
            good = good + 1 if e['grasp'] >= .8 and e['success'] >= .7 else 0
            if good >= 2 and lv + 1 < len(a.levels) and n + per - level_n >= a.hold * 1e6:
                save(f'model_{a.levels[lv]}.pt')
                lv, good = lv + 1, 0
                print('LEVEL', a.levels[lv], 'from', n, flush=True)
            obs = start(a.levels[lv])
            G['returned'], G['discounted'], G['weight'] = G['returned'] * 0, G['discounted'] * 0, G['weight'] * 0 + 1
        if it % 20 == 0:
            save('model.pt')
    save('model.pt')
    evaluate(a.levels[lv])
    print('finished', n, 'transitions', round(time.time() - t0), 's, stopped by:', stop, 'level', a.levels[lv], flush=True)
    if back is not None:
        sys.stdout.flush()
        os._exit(0)


if __name__ == '__main__':
    main()
