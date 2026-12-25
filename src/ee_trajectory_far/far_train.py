"""PPO (RSL-RL 5) for D2-A, one level per process.

  python far_train.py --out results/L0 --level L0 --transitions 5000000
  python far_train.py --out results/L1 --level L1 --init results/L0/model.pt --transitions 7500000     # cumulative count
"""
import argparse
import json
import time
from pathlib import Path

import torch

from far_config import LEVELS, make, parse_set, run_info
from far_env import REASONS, FarEnv


def runner_cfg(c):
    from train import runner_cfg as old
    d = old(c)
    if c.method != 'D2A':
        d['actor']['class_name'] = 'far_policy:CandidateActor'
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--level', choices=tuple(LEVELS), default='L0')
    ap.add_argument('--transitions', type=int, default=5_000_000, help='cumulative over --init')
    ap.add_argument('--minutes', type=float, default=30)
    ap.add_argument('--init')
    ap.add_argument('--save-at', type=float, nargs='*', default=[])
    ap.add_argument('--set', nargs='*')
    a = ap.parse_args()
    c = make(**{**LEVELS[a.level], **parse_set(a.set)})
    out = Path(a.out)
    assert not (out.exists() and any(out.iterdir())), f'{out} is not empty'
    torch.manual_seed(c.seed)
    back = None
    if c.mode == 'physics':
        import sim
        back = sim.PhysicsBackend(c)                                        # may restart the process (self check)
    env = FarEnv(c, 'cuda:0', back)
    out.mkdir(parents=True, exist_ok=True)
    c.save(out / 'config.json')
    json.dump(run_info(), open(out / 'run.json', 'w'), indent=1)
    alg, n = build(env, c), 0
    if a.init:
        ck = torch.load(a.init, map_location=env.device, weights_only=False)
        alg.load(ck['alg'], None, True)
        n = ck['transitions']
        torch.manual_seed(c.seed + n)
        env.gen.manual_seed(c.seed + n)
    env.reset(torch.ones(env.N, dtype=torch.bool, device=env.device))
    env.episode_length_buf = torch.randint(0, c.max_steps // 2, (env.N,), device=env.device)          # lanes do not end together
    env.t = env.episode_length_buf * c.dt
    marks, obs, t0, log = sorted(x for x in a.save_at if x * 1e6 > n), env.get_observations(), time.time(), open(out / 'log.jsonl', 'w')
    save = lambda name: torch.save(dict(alg=alg.save(), transitions=n, level=a.level), out / name)
    it = 0
    while n < a.transitions and time.time() - t0 < a.minutes * 60:
        alg.train_mode()
        t1, acc, parts, cnt = time.time(), {}, {}, 0
        with torch.inference_mode():
            for _ in range(c.rollout):
                act = alg.act(obs)
                obs, r, done, ex = env.step(act)
                ex.pop('time_outs')                                         # the time limit is part of the task and observed: a true end
                alg.process_env_step(obs, r, done, ex)
                i = env.info
                cnt = cnt + torch.bincount(i['reason'], minlength=len(REASONS))
                for k, x in dict(reward=r, true=i['true'] & (i['reason'] == 1), kept=env.kept, braked=env.braked, unsafe=env.unsafe, corrected=i['plan']['corrected'], plan_time=i['plan']['T2'], clipped=(act.abs() > 1).float().mean(-1), speed=env.back.v[:, :2].norm(dim=-1), held=env.was_held, passed=env.passed).items():
                    acc[k] = acc.get(k, 0) + x.float().mean() / c.rollout
                for k, x in i['parts'].items():
                    parts['r_' + k] = parts.get('r_' + k, 0) + x.mean()
            alg.compute_returns(obs)
        torch.cuda.synchronize()
        t2 = time.time()
        loss = alg.update()
        t3, it, n = time.time(), it + 1, n + c.rollout * env.N
        cnt = cnt.tolist()
        tot = max(sum(cnt[1:]), 1)
        row = dict(transitions=n, level=a.level, seconds=round(t3 - t0, 1), episodes=tot, **{q: cnt[j] / tot for j, q in enumerate(REASONS) if j}, success_true=float(acc.pop('true')) * c.rollout * env.N / tot, **{k: float(v) for k, v in acc.items()}, std=float(alg.get_policy().output_std.mean()),
                   lr=float(alg.learning_rate), collect_s=t2 - t1, update_s=t3 - t2, throughput=c.rollout * env.N / (t3 - t1), vram_mb=torch.cuda.memory_reserved() / 2 ** 20, **{k: float(v) for k, v in parts.items()}, **{k: float(v) for k, v in loss.items()})
        log.write(json.dumps(row) + '\n')
        log.flush()
        print(f"{n:>10d} {a.level} rew {row['reward']:.3f} succ {row['success']:.2f}/{row['success_true']:.2f} held {row['held']:.2f} " + ' '.join(f'{q}:{row[q]:.2f}' for q in REASONS[2:]) + f" std {row['std']:.2f} lr {row['lr']:.1e} keep {row['kept']:.2f} v {row['speed']:.2f} {row['throughput']:.0f}/s", flush=True)
        if it % 10 == 0:
            save('model.pt')
        while marks and n >= marks[0] * 1e6:
            save(f'model_{marks.pop(0):g}M.pt')
    save('model.pt')
    print('finished', n, 'transitions', round(time.time() - t0), 's', flush=True)
    if back is not None:
        import os
        import sys
        sys.stdout.flush()
        os._exit(0)


if __name__ == '__main__':
    main()
