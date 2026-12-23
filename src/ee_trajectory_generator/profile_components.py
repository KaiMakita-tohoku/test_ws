"""Time each component separately (CUDA-synchronised). Usage: python profile_components.py [num_envs ...]"""
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ee_traj import trajectory as traj  # noqa: E402
from ee_traj.config import Config  # noqa: E402
from ee_traj.env import EETrajectoryEnv  # noqa: E402
from ee_traj.ppo import PPO  # noqa: E402


def timed(fn, n=30):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / n * 1000


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    assert device.type == 'cuda', 'profiling is meant for the GPU'
    rows = []
    for n in [int(x) for x in sys.argv[1:]] or [1024, 4096]:
        for mode in 'ABC':
            cfg = Config(num_envs=n, action_mode=mode, stage=3)
            env = EETrajectoryEnv(cfg, device)
            ppo = PPO(cfg, env, device)
            obs = env.observe()
            a = ppo.model.act(obs)[0]
            S = cfg.executed * cfg.collision_substeps
            poses = env.pose[:, None].expand(n, S, 3).contiguous()
            ppo.collect()
            row = dict(num_envs=n, mode=mode,
                       actor_ms=timed(lambda: ppo.model.act(obs)),
                       trajectory_ms=timed(lambda: traj.plan(cfg, a, env.pose, env.vel, env.filter_fn)),
                       observation_ms=timed(env.observe),
                       collision_ms=timed(lambda: env.collide(poses)),
                       reset_scene_ms=timed(env._scene),
                       env_step_ms=timed(lambda: env.step(a)),
                       ppo_update_ms=timed(ppo.update, n=3))
            row['transitions_per_second_collect'] = n / ((row['actor_ms'] + row['env_step_ms']) / 1000)
            rows.append(row)
            print(json.dumps({k: round(v, 2) if isinstance(v, float) else v for k, v in row.items()}), flush=True)
    return rows


if __name__ == '__main__':
    main()
