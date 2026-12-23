"""Train one PPO policy (single actor). Usage:
  python train.py --config configs/stage1_C.json --out runs/stage1_C [--set key=value ...]
Writes config.json, learning.jsonl, evaluation_<transitions>.json, checkpoint.pt and model.pt to --out."""
import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ee_traj.config import Config  # noqa: E402
from ee_traj.env import EETrajectoryEnv  # noqa: E402
from ee_traj.evaluate import evaluate, policy_actor  # noqa: E402
from ee_traj.ppo import PPO  # noqa: E402


def pick_device(name):
    if name == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if name == 'cuda' and not torch.cuda.is_available():
        raise SystemExit('CUDA requested but not available')
    return torch.device(name)


def schedule(cfg):
    return list(cfg.stages) if cfg.stages else [(cfg.stage, cfg.total_transitions)]


def parse_set(items):
    out = {}
    for it in items:
        k, v = it.split('=', 1)
        out[k] = json.loads(v) if v[:1] in '[{"0123456789-tfn' else v
    return out


def train(cfg, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    device = pick_device(cfg.device)
    torch.manual_seed(cfg.seed)
    (out / 'config.json').write_text(cfg.to_json())
    log = open(out / 'learning.jsonl', 'w')
    ppo, done_total, next_eval = None, 0, cfg.eval_every
    start = time.perf_counter()
    for stage, budget in schedule(cfg):
        scfg = replace(cfg, stage=stage).check()
        env = EETrajectoryEnv(scfg, device, seed=cfg.seed + 1000 * stage)
        if ppo is None:
            ppo = PPO(scfg, env, device)
        else:                                   # same policy continues (curriculum stage change)
            ppo.env, ppo.cfg, ppo.obs = env, scfg, env.observe()
        target = done_total + budget
        while ppo.transitions < target:
            t0 = time.perf_counter()
            counts = ppo.collect()
            stats = ppo.update()
            dt = time.perf_counter() - t0
            ended = counts[1:].sum().clamp_min(1).item()
            row = dict(transitions=ppo.transitions, stage=stage, seconds=dt,
                       transitions_per_second=scfg.rollout_steps * env.N / dt,
                       episodes=int(counts[1:].sum()), **{f'{r}_rate': counts[i].item() / ended
                       for i, r in enumerate(('running', 'success', 'collision', 'out_of_bounds', 'timeout')) if i},
                       **stats, timing={k: v for k, v in ppo.timing.items()})
            log.write(json.dumps(row) + '\n')
            log.flush()
            if ppo.transitions >= next_eval:
                ev = evaluate(scfg, policy_actor(ppo.model), device, cfg.eval_episodes, cfg.eval_seed)
                ev['transitions'], ev['stage'] = ppo.transitions, stage
                (out / f'evaluation_{ppo.transitions}.json').write_text(json.dumps(ev))
                print(f"[{ppo.transitions}] stage {stage} eval success {ev['summary']['success_rate']:.3f} "
                      f"collision {ev['summary']['collision_rate']:.3f} timeout {ev['summary']['timeout_rate']:.3f} "
                      f"| {row['transitions_per_second']:.0f} tr/s", flush=True)
                torch.save(dict(model=ppo.model.state_dict(), opt=ppo.opt.state_dict(), transitions=ppo.transitions,
                                config=json.loads(cfg.to_json())), out / 'checkpoint.pt')
                next_eval += cfg.eval_every
        done_total = target
    torch.save(dict(model=ppo.model.state_dict(), transitions=ppo.transitions, config=json.loads(cfg.to_json())),
               out / 'model.pt')
    ev = evaluate(scfg, policy_actor(ppo.model), device, cfg.eval_episodes, cfg.eval_seed)
    ev['transitions'], ev['stage'] = ppo.transitions, scfg.stage
    (out / 'evaluation_final.json').write_text(json.dumps(ev))
    summary = dict(wall_seconds=time.perf_counter() - start, transitions=ppo.transitions,
                   timing=ppo.timing, final=ev['summary'])
    (out / 'summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary['final'], indent=1))
    return ppo


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config')
    p.add_argument('--out', required=True)
    p.add_argument('--set', nargs='*', default=[])
    a = p.parse_args()
    train(Config.load(a.config, **parse_set(a.set)), a.out)


if __name__ == '__main__':
    main()
