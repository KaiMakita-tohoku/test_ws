"""PPO training with the stage curriculum (promotion only by the fixed evaluation set).

  python train.py --out results/E3_C --method C --transitions 200000000
  python train.py --out results/short_C --method C --transitions 2000000 --eval-every 500000   # short check
Promotion: success >= promote_success on the fixed evaluation set of the current stage in `promote_streak`
consecutive evaluations, and with a table also excess-episode rate <= promote_excess. No automatic promotion
otherwise. Writes config.json, log.jsonl (one line per update), eval.jsonl, model.pt (latest) and
model_stage<k>.pt (at each promotion). An existing output directory is never overwritten.
"""
import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import Config  # noqa: E402
from env import REASONS, Env  # noqa: E402
from evaluate import evaluate, policy_actor  # noqa: E402
from ppo import PPO  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', required=True)
    p.add_argument('--config')
    p.add_argument('--method')
    p.add_argument('--seed', type=int)
    p.add_argument('--transitions', type=int)
    p.add_argument('--eval-every', type=int)
    p.add_argument('--start-stage', help='first stage of the curriculum (default: the first of cfg.stages); earlier stages are still rehearsed')
    p.add_argument('--set', nargs='*', default=[], help='key=value (JSON value) overrides')
    a = p.parse_args()
    over = {}
    for kv in a.set:
        k, v = kv.split('=', 1)
        over[k] = json.loads(v)
    for k, v in (('method', a.method), ('seed', a.seed), ('total_transitions', a.transitions), ('eval_every', a.eval_every)):
        if v is not None:
            over[k] = v
    cfg = Config.load(a.config, **over)
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        sys.exit(f'{out} exists and is not empty: choose a new directory')
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device('cuda' if (cfg.device == 'auto' and torch.cuda.is_available()) else ('cpu' if cfg.device == 'auto' else cfg.device))
    torch.manual_seed(cfg.seed)
    stages = list(cfg.stages)
    cfg = replace(cfg, stage=a.start_stage or stages[0])
    assert cfg.stage in stages
    (out / 'config.json').write_text(cfg.to_json())
    env = Env(cfg, dev, seed=cfg.seed)
    agent = PPO(cfg, env, dev)
    log, evlog = open(out / 'log.jsonl', 'a'), open(out / 'eval.jsonl', 'a')
    streak, next_eval, t_start = 0, cfg.eval_every, time.perf_counter()
    stage_log = [dict(stage=cfg.stage, transitions=0)]
    while agent.transitions < cfg.total_transitions:
        t0 = time.perf_counter()
        reasons = agent.collect()
        stats = agent.update()
        dt = time.perf_counter() - t0
        b = agent.buf
        ended = reasons[1:len(REASONS)].sum().clamp_min(1)
        row = dict(transitions=agent.transitions, stage=cfg.stage, seconds=round(time.perf_counter() - t_start, 1),
                   throughput=round(cfg.rollout_steps * env.N / dt), reward=float(b['rew'].mean()),
                   **{f'{r}_share': float(reasons[i] / ended) for i, r in enumerate(REASONS) if i},
                   std=float(agent.model.log_std.detach().exp().mean()), **stats,
                   **{f't_{k}': round(v, 3) for k, v in agent.timing.items()})
        log.write(json.dumps(row) + '\n')
        log.flush()
        if agent.transitions >= next_eval or agent.transitions >= cfg.total_transitions:
            next_eval += cfg.eval_every
            agent.model.eval()
            ev = evaluate(cfg, policy_actor(agent.model), dev, cfg.eval_episodes, cfg.eval_seed + cfg.stages.index(cfg.stage))['summary']
            agent.model.train()
            ok = ev['success_rate'] >= cfg.promote_success
            if cfg.flags()['table']:
                ok &= ev['excess_episode_rate'] <= cfg.promote_excess
            streak = streak + 1 if ok else 0
            rec = dict(transitions=agent.transitions, stage=cfg.stage, streak=streak,
                       **{k: ev[k] for k in ('success_rate', 'table_collision_rate', 'out_of_bounds_rate', 'timeout_rate',
                                             'excess_episode_rate', 'max_excess', 'time_success', 'jerk_rms_lin',
                                             'lam_mean', 'fallback_rate', 'violation_rate')}, by=ev['by'])
            evlog.write(json.dumps(rec) + '\n')
            evlog.flush()
            print(json.dumps(rec), flush=True)
            torch.save(agent.state(), out / 'model.pt')
            if streak >= cfg.promote_streak and stages.index(cfg.stage) + 1 < len(stages):
                torch.save(agent.state(), out / f'model_stage{cfg.stage}.pt')
                cfg = replace(cfg, stage=stages[stages.index(cfg.stage) + 1])
                env.cfg = cfg
                env.reset(torch.ones(env.N, dtype=torch.bool, device=dev))
                agent.cfg, agent.obs = cfg, env.observe()
                streak = 0
                stage_log.append(dict(stage=cfg.stage, transitions=agent.transitions))
                print(f'promoted to stage {cfg.stage} at {agent.transitions}', flush=True)
        else:
            print(f"{agent.transitions:>11d} stage {cfg.stage} reward {row['reward']:.3f} success {row['success_share']:.3f} "
                  f"collision {row['table_collision_share']:.3f} {row['throughput']}/s", flush=True)
    torch.save(agent.state(), out / 'model.pt')
    (out / 'stages.json').write_text(json.dumps(stage_log, indent=1))


if __name__ == '__main__':
    main()
