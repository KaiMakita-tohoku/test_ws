"""PPO (RSL-RL 5) training.

  python train.py --out results/d0 --set method=D0 --transitions 8000000                     # geometric, S1 -> S5
  python train.py --out results/d1 --set method=D1 --transitions 8000000
  python train.py --out results/d0_phys --set mode=physics stage=S5 num_envs=2048 --init results/d0/model.pt

Geometric mode: curriculum with promotion on a fixed evaluation set (>= 90 % success, <= 1 % table contact, <= 5 %
episodes with excess depth, <= 1 % plans over the limits, twice in a row); each stage widens the previous one. Physics mode: one stage per process (sizes are fixed per simulation). --init continues the same policy.
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch

from config import STAGES, TASKS, make, run_info, parse_set, replace


def runner_cfg(c):
    net = dict(class_name='MLPModel', hidden_dims=list(c.hidden), activation='elu', obs_normalization=True)
    return dict(num_steps_per_env=c.rollout, save_interval=10 ** 9, obs_groups=dict(actor=['policy'], critic=['policy']),
                actor=dict(net, distribution_cfg=dict(class_name='GaussianDistribution', init_std=c.init_std, std_type='log')),
                critic=dict(net), multi_gpu=None,
                algorithm=dict(class_name='PPO', num_learning_epochs=c.epochs, num_mini_batches=c.minibatches, learning_rate=c.lr,
                               schedule='fixed', gamma=c.gamma, lam=c.lam, clip_param=c.clip, entropy_coef=c.entropy,
                               max_grad_norm=c.max_grad_norm, value_loss_coef=1.0, use_clipped_value_loss=True, desired_kl=None,
                               rnd_cfg=None, symmetry_cfg=None))


def build(env, c):
    from rsl_rl.runners import OnPolicyRunner
    return OnPolicyRunner(env, runner_cfg(c), log_dir=None, device=str(env.device)).alg


def load_policy(path, env, c):
    """-> action function of the environment (mean action)."""
    alg = build(env, c)
    alg.load(torch.load(path, map_location=env.device, weights_only=False)['alg'], None, True)
    alg.eval_mode()
    net = alg.get_policy()
    return lambda e: net(e.get_observations())


def lift_d05(ck, c, std=0.15):
    """Checkpoint of a D0.5 policy -> weights for D1 with the same mean trajectory (forward waypoint speed: same linear map in
    the units of D1; lateral, vertical, yaw rate, exit yaw: 0 with a small exploration std). Equal while the speed action of
    D0.5 is inside [-1, 1]; outside, D0.5 clips the speed at 0 or vg_max and D1 does not. The optimizer starts anew."""
    a = {k: v.clone() for k, v in ck['alg']['actor_state_dict'].items()}
    f = c.vg_max / (2 * c.vg_xy)                                            # v = (x + 1) / 2 vg_max = (f x + f) vg_xy
    last = max((k for k in a if k.startswith('mlp.') and k.endswith('.weight')), key=lambda k: int(k.split('.')[1]))
    w, b = a[last], a[last.replace('weight', 'bias')]
    assert w.shape[0] == 7, 'not a D0.5 policy'
    a[last] = torch.cat((w[:6], f * w[6:], w.new_zeros(4, w.shape[1])))
    a[last.replace('weight', 'bias')] = torch.cat((b[:6], f * b[6:] + f, b.new_zeros(4)))
    k = next(k for k in a if 'log_std' in k)
    s = a[k].reshape(-1)
    a[k] = torch.cat((s[:6], (s[6:] + math.log(f)).clamp_min(math.log(std)), torch.full((4,), math.log(std), device=s.device))).reshape(*a[k].shape[:-1], 11)
    return a, ck['alg']['critic_state_dict']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--transitions', type=int, default=8_000_000)
    ap.add_argument('--minutes', type=float, default=60, help='hard limit on the wall time')
    ap.add_argument('--init', help='checkpoint to continue from (policy, critic, optimizer)')
    ap.add_argument('--resume', action='store_true', help='with --init: --transitions and the log count from the start of the first run')
    ap.add_argument('--new-optimizer', action='store_true', help='with --init: weights only, the optimizer starts anew as with --lift (fair comparison D0.5 against D1)')
    ap.add_argument('--lift', help='D0.5 checkpoint to start a D1 policy from (same mean trajectory, new components at 0)')
    ap.add_argument('--save-at', type=float, nargs='*', default=[], help='keep a checkpoint model_<x>M.pt at these million transitions')
    ap.add_argument('--eval-every', type=int, default=8, help='PPO iterations between evaluations (geometric)')
    ap.add_argument('--last-stage', default='S5')
    ap.add_argument('--task', choices=tuple(TASKS), help='scene condition (config.TASKS)')
    ap.add_argument('--set', nargs='*')
    a = ap.parse_args()
    c = make(**{**(TASKS[a.task] if a.task else {}), **parse_set(a.set)})
    out = Path(a.out)
    assert not (out.exists() and any(out.iterdir())), f'{out} is not empty'
    torch.manual_seed(c.seed)

    import sim
    env = sim.make_env(c)                                                   # may restart the process (sim self check)
    out.mkdir(parents=True, exist_ok=True)
    c.save(out / 'config.json')
    json.dump(run_info(), open(out / 'run.json', 'w'), indent=1)
    alg = build(env, c)
    n0 = 0
    if a.init:
        ck = torch.load(a.init, map_location=env.device, weights_only=False)
        if a.new_optimizer:
            alg.actor.load_state_dict(ck['alg']['actor_state_dict'])
            alg.critic.load_state_dict(ck['alg']['critic_state_dict'])
        else:
            alg.load(ck['alg'], None, True)
        if a.resume:                                                        # policy, critic, normalisation, optimizer continue; the episodes start anew
            n0 = ck['transitions']
            torch.manual_seed(c.seed + n0)                                  # not the same exploration and starts again
            env.gen.manual_seed(c.seed + n0)
            env.reset(torch.ones(env.N, dtype=torch.bool, device=env.device))
    if a.lift:
        actor, critic = lift_d05(torch.load(a.lift, map_location=env.device, weights_only=False), c)
        alg.actor.load_state_dict(actor)
        alg.critic.load_state_dict(critic)
    marks = sorted(x for x in a.save_at if x * 1e6 > n0)
    geometric = c.mode == 'geometric'
    if geometric:
        from evaluate import evaluate
    stages, streak, n, it = [dict(stage=c.stage, transitions=n0)], 0, n0, 0
    obs, t0 = env.get_observations(), time.time()
    log = open(out / 'log.jsonl', 'w')

    def save(name):
        torch.save(dict(alg=alg.save(), transitions=n, stage=c.stage), out / name)

    while n < a.transitions and time.time() - t0 < a.minutes * 60:
        alg.train_mode()
        t1 = time.time()
        acc, rew = {}, 0.
        parts = {}
        with torch.inference_mode():
            for _ in range(c.rollout):
                act = alg.act(obs)
                obs, r, done, ex = env.step(act)
                pl, op = env.info['plan'], env.info['state0'] == 0           # OPEN at the start of the step
                for k, x in dict(corrected=pl['corrected'], infeasible=pl['ratio'] > 1.001, eta_kept=env.eta_kept, eta_free=env.eta_free, open_corrected=pl['corrected'] & op, open_share=op,
                                 clipped=(act.abs() > 1).float().mean(-1), correction_s=pl['correction'],
                                 v_waypoint=pl['c2'][:, :2, 1].norm(dim=-1) * op).items():
                    acc[k] = acc.get(k, 0) + x.float().mean()
                mu = alg.transition.distribution_params[0] if getattr(alg.transition, 'distribution_params', None) is not None else act
                acc['mu'] = acc.get('mu', 0) + mu.clamp(-1, 1).mean(0)
                fo = env.info['final_obs']
                if fo is not None:                                          # time limit: bootstrap from the final state
                    r = r + c.gamma * alg.critic(fo).squeeze(-1) * ex.pop('time_outs')
                ex.pop('time_outs', None)
                alg.process_env_step(obs, r, done, ex)
                rew = rew + r.mean()
                rs = env.info['reason']
                acc['reason'] = acc.get('reason', 0) + torch.bincount(rs, minlength=6)
                acc['fault'] = acc.get('fault', 0) + env.info['fault'].sum()
                acc['true'] = acc.get('true', 0) + (env.info['true'] & (rs == 1)).sum()
                for k, x in env.info['parts'].items():
                    parts[k] = parts.get(k, 0) + x.mean()
            alg.compute_returns(obs)
        torch.cuda.synchronize()
        t2 = time.time()
        loss = alg.update()
        t3 = time.time()
        it += 1
        n += c.rollout * env.N
        cnt = acc['reason'].tolist()
        tot = max(sum(cnt[1:]), 1)
        row = dict(transitions=n, stage=c.stage, seconds=round(t3 - t0, 1), reward=float(rew) / c.rollout, episodes=tot,
                   success=cnt[1] / tot, success_true=float(acc['true']) / tot, table=cnt[2] / tot, empty=cnt[3] / tot, drop=cnt[4] / tot,
                   timeout=cnt[5] / tot, sim_fault=int(acc['fault']), std=float(alg.get_policy().output_std.mean()), collect_s=t2 - t1, update_s=t3 - t2,
                   throughput=c.rollout * env.N / (t3 - t1), **{k: float(acc[k]) / c.rollout for k in ('corrected', 'infeasible', 'eta_kept', 'eta_free', 'open_corrected', 'open_share', 'clipped', 'correction_s', 'v_waypoint')},
                   action_mean=[round(x, 3) for x in (acc['mu'] / c.rollout).tolist()], action_std=[round(x, 3) for x in alg.get_policy().output_std.reshape(-1, c.act_dim)[0].tolist()], **{'r_' + k: float(x) for k, x in parts.items()}, **{k: float(v) for k, v in loss.items()})
        if geometric and it % a.eval_every == 0:
            alg.eval_mode()
            net = alg.get_policy()
            ev = evaluate(replace(c, num_envs=512, seed=9000), lambda e: net(e.get_observations()))
            row['eval'] = {k: ev[k] for k in ('success_true', 'success_proxy', 'table', 'excess_rate', 'viol_rate', 'time', 'jerk_int')}
            good = ev['success_true'] >= 0.9 and ev['table'] <= 0.01 and ev['excess_rate'] <= 0.05 and ev['viol_rate'] <= 0.01
            streak = streak + 1 if good else 0
            names = list(STAGES)
            if streak >= 2 and c.stage != a.last_stage:
                save(f'model_{c.stage}.pt')
                c = replace(c, stage=names[names.index(c.stage) + 1])
                env = sim.make_env(c)
                obs, streak = env.get_observations(), 0
                stages.append(dict(stage=c.stage, transitions=n))
        log.write(json.dumps(row) + '\n')
        log.flush()
        e = row.get('eval')
        print(f"{n:>10d} {row['stage']} rew {row['reward']:.3f} succ {row['success']:.2f}/{row['success_true']:.2f} tab {row['table']:.2f} "
              f"empty {row['empty']:.2f} drop {row['drop']:.2f} to {row['timeout']:.2f} std {row['std']:.2f} {row['throughput']:.0f}/s"
              + (f"  eval {e['success_true']:.2f} tab {e['table']:.2f} exc {e['excess_rate']:.2f} viol {e['viol_rate']:.3f}" if e else ''), flush=True)
        if it % 20 == 0:
            save('model.pt')
        while marks and n >= marks[0] * 1e6:
            save(f'model_{marks.pop(0):g}M.pt')
    save('model.pt')
    (out / 'stages.json').write_text(json.dumps(stages, indent=1))
    print('finished', n, 'transitions', round(time.time() - t0), 's', flush=True)
    if not geometric:
        import os
        import sys
        sys.stdout.flush()
        os._exit(0)                                                         # Kit can hang while closing


if __name__ == '__main__':
    main()
