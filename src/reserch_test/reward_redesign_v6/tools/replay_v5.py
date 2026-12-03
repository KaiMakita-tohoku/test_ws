"""Replay old checkpoints with their original reward and a common set of seeds."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np
import torch

from check import ROOT, activate

archive = activate()
from stable_baselines3 import PPO
from single_pickplace.design import GAMMAS, rescore
from single_pickplace.rl.planar_grasp.config import TwistConfig
from single_pickplace.sensors import Sensors
from single_pickplace.state import dump, numeric
from single_pickplace.transport import Reward, TransportEnv

run = Path(sys.argv[1])
mode = sys.argv[2]
task = json.loads((run / f'{mode}_task.json').read_text())
config = TwistConfig(**json.loads((run / mode / 'protocol.json').read_text())['config'])
model = PPO.load(run / mode / 'latest_single_ppo.zip', device='cpu')
assert model.gamma == config.gamma
seeds = list(range(20000, 20020))
traces = [[] for _ in seeds]
env = TransportEnv(config, len(seeds), 'cpu', archive['region'], Reward(**task['reward']),
                   Sensors(**task['sensors']), auto_reset=False, evaluation=True, capture_trace=True)
try:
    env._reset_indices(list(range(len(seeds))), seeds)
    obs = env.observation().cpu().numpy()
    done = np.zeros(len(seeds), dtype=bool)
    while not done.all():
        with torch.no_grad():
            value = model.policy.predict_values(model.policy.obs_to_tensor(obs)[0]).flatten().numpy()
        action = model.predict(obs, deterministic=True)[0]
        obs, rewards, finished, info = env.step(action)
        for i in np.flatnonzero(~done):
            row = info[i]
            traces[i].append(dict(
                reason=row['reason'], duration_s=row['duration_s'], reward_components=row['reward_components'],
                positive_progress_components=row['positive_progress_components'],
                reward=float(rewards[i]), value=float(value[i]), base_speed=row['base_speed'],
                ee_distance_m=row['ee_distance_m'], lidar_clearance_m=row['lidar_clearance_m'],
                idle_seconds=row['idle_seconds']))
        done |= finished
finally:
    env.close()
summary = []
for seed, trace in zip(seeds, traces):
    returns = {str(g): rescore(trace,g) for g in GAMMAS}
    discounted = 0.
    nominal = 0.
    for i,row in enumerate(trace):
        nominal += row['reward']
        discounted += config.gamma**i * row['reward']
        row.update(cumulative=nominal, discounted_cumulative=discounted,
                   rtg={g:v['rtg'][i] for g,v in returns.items()},
                   value_error=row['value']-returns[str(config.gamma)]['rtg'][i])
    summary.append(dict(seed=seed,reason=trace[-1]['reason'],seconds=trace[-1]['duration_s'],
                        discounted={g:v['discounted'] for g,v in returns.items()},
                        mae=float(np.mean([abs(r['value_error']) for r in trace])),
                        discounted_parts={k:sum(config.gamma**i*r['reward_components'][k] for i,r in enumerate(trace))
                                          for k in trace[0]['reward_components']}))
with gzip.open(ROOT / f'v5_replay_{mode}.json.gz', 'wt') as stream:
    json.dump(numeric(dict(seeds=seeds,traces=traces)),stream)
dump(ROOT / f'v5_replay_{mode}_summary.json',summary)
print(mode, len(summary), flush=True)
