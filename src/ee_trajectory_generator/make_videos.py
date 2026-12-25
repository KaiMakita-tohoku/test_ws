"""Evaluation videos of a trained policy: successes and failures (collision, stagnation = timeout,
out of bounds) and the episode with the largest replanning jumps (trajectory oscillation).
Usage: python make_videos.py --run runs/curriculum_C --out runs/curriculum_C/videos [--stage 3]"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare import load_policy  # noqa: E402
from ee_traj.evaluate import policy_actor  # noqa: E402
from ee_traj.render import find_episodes, rollout, write_video  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--stage', type=int, default=3)
    p.add_argument('--tries', type=int, default=300)
    p.add_argument('--seed', type=int, default=70_000)
    a = p.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cfg, model = load_policy(a.run, device)
    act = policy_actor(model)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    seeds = range(a.seed, a.seed + a.tries)
    eps = find_episodes(cfg, act, device, dict(success=2, collision=2, timeout=1, out_of_bounds=1, base_collision=1, out_of_reach=1), seeds,
                        stage=a.stage, aux_prediction=False)
    # oscillation: the largest mean replanning jump among the first 40 seeds
    worst, worst_jump = None, -1.0
    for s in list(seeds)[:40]:
        ep = rollout(cfg, act, device, s, stage=a.stage, aux_prediction=False)
        jump = ep['metrics']['replan_jump_sum'] / max(1, len(ep['frames']))
        if jump > worst_jump:
            worst, worst_jump = ep, jump
            worst['seed'] = s
    if worst is not None:
        worst['outcome'] = f"oscillation_{worst['outcome']}"
        eps.append(worst)
    index = []
    for ep in eps:
        path = out / f"stage{a.stage}_{ep['outcome']}_{ep['seed']}.mp4"
        write_video(ep, path)
        index.append(dict(file=path.name, seed=ep['seed'], outcome=ep['outcome'], steps=len(ep['frames']),
                          replan_jump_mean=ep['metrics']['replan_jump_sum'] / max(1, len(ep['frames']))))
        print('video', path, flush=True)
    (out / 'videos.json').write_text(json.dumps(index, indent=1))


if __name__ == '__main__':
    main()
