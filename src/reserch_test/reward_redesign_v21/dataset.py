import gzip
import json
from collections import Counter
from hashlib import sha256

import numpy as np

from common import GAMMA, PREVIOUS, HERE, read, write
from reward import FEATURES, features


def split(seed):
    # The only complete success witness and all branches share this one seed.
    if seed == 90016:
        return 'optimization'
    digit = int.from_bytes(sha256(str(seed).encode()).digest()[:4], 'big') % 10
    return 'optimization' if digit < 6 else 'validation' if digit < 8 else 'test'


def records(directory):
    for path in sorted(PREVIOUS.glob('physical_*.json.gz')):
        with gzip.open(path, 'rt') as stream:
            value = json.load(stream)
        for episode, rows in zip(value['episodes'], value['histories']):
            yield path.name, 'v20_physical', value['kind'], value['mode'], episode, rows
    for file in ('branches.json', 'witness.json'):
        value = read(PREVIOUS / file)
        for key, item in value.get('branch', value).items():
            yield file, file, key, 'angle', item['episode'], item['rows']
    for path in sorted(directory.glob('collection_*.json.gz')):
        with gzip.open(path, 'rt') as stream:
            value = json.load(stream)
        for episode, rows in zip(value['episodes'], value['histories']):
            yield path.name, value['group'], value['kind'], 'angle', episode, rows


def prepare(directory):
    metadata, discounted, unweighted = [], [], []
    for source, family, kind, mode, episode, rows in records(directory):
        matrix = np.asarray([features(r) for r in rows])
        row = {k: episode.get(k) for k in ('seed','reason','success','grasp','entry','ee_min','elapsed')}
        row.update(source=source, family=family, kind=kind, mode=mode, split=split(row['seed']),
                   transitions=len(rows), unsafe=any(r['cost'] for r in rows),
                   censored=rows[-1]['reason']=='running')
        metadata.append(row)
        discounted.append((GAMMA ** np.arange(len(rows))) @ matrix)
        unweighted.append(matrix.sum(axis=0))
    directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(directory/'features.npz', discounted=np.array(discounted), undiscounted=np.array(unweighted))
    write(directory/'dataset.json', dict(features=FEATURES, records=metadata,
        counts=dict(Counter(r['split'] for r in metadata))))
    return metadata


def collect(directory, checkpoint=None, steps=50, kinds=('stop','deterministic','stochastic')):
    import torch
    from stable_baselines3 import PPO
    from runtime import load
    from common import BASE
    from reward import environment
    _, config, region, sensors, _ = load()
    from single_pickplace.diagnostics_v20 import trace_step, analyze_episode
    from single_pickplace.training import make_model
    seeds = list(range(21000,21020))
    directory.mkdir(parents=True, exist_ok=True)
    model = PPO.load(checkpoint, device='cpu') if checkpoint else None
    checkpoint_id = checkpoint.parent.name + '_final' if checkpoint else 'initial'
    for kind in kinds:
        env = environment(config,region,sensors,len(seeds),'cpu',BASE)
        try:
            env.reset()
            env._reset_indices(list(range(len(seeds))),seeds)
            policy = model or make_model(env,env.c,42,'cpu',rollout_steps=4,sde_freq=4)
            histories = [[] for _ in seeds]
            ended = np.zeros(len(seeds), dtype=bool)
            torch.manual_seed(91021)
            for k in range(steps):
                obs = env.observation().cpu().numpy()
                if kind=='stochastic' and k%4==0:
                    policy.policy.reset_noise(len(seeds))
                raw = values = log_probs = None
                if kind=='stop':
                    actions=np.zeros((len(seeds),5))
                    actions[:,0]=0. if config.allow_reverse else -1.
                    actions[:,2:]=(2*(env.u-env.lower)/(env.upper-env.lower)-1).clamp(-1,1).cpu().numpy()
                else:
                    with torch.no_grad():
                        tensor=policy.policy.obs_to_tensor(obs)[0]
                        sampled, value, log_prob=policy.policy(tensor,deterministic=kind=='deterministic')
                    raw=sampled.cpu().numpy()
                    values=value.cpu().numpy().reshape(-1)
                    log_probs=log_prob.cpu().numpy()
                    actions=np.clip(raw,env.action_space.low,env.action_space.high)
                _, rewards, dones, infos = env.step(actions)
                for lane,info in enumerate(infos):
                    if not ended[lane]:
                        row=trace_step(info,config)
                        row.update(trajectory_id=f'{checkpoint_id}/{kind}/{seeds[lane]}',
                            episode_id=seeds[lane], seed=seeds[lane],checkpoint_id=checkpoint_id,
                            timestep=k,action_mode='angle',terminated=bool(dones[lane]),
                            truncated=bool(not dones[lane] and k+1==steps),
                            environment_action=actions[lane].tolist(),
                            actor_action=None if raw is None else raw[lane].tolist(),
                            log_probability=None if log_probs is None else float(log_probs[lane]),
                            critic_value=None if values is None else float(values[lane]),
                            advantage=None,
                            training_reward=float(rewards[lane]),components=info['reward_components'],
                            reference_components=info['v21_reference_components'],
                            safety_cost=info['safety_cost'],executed=info['action_adapter'],
                            grasp_range_distance=info['grasp_distance_m'],
                            terminal_reason=info['reason'],actual_dt=row['step_elapsed'],
                            joint=info.get('joint_state'),collision_parts=info.get('collision_parts'),
                            ir_first=bool(info['v21_reference_components']['ir_first']),
                            moving_grasp=bool(info['v21_reference_components']['grasp']),
                            transport_goal_distance=info.get('transport_distance_m'))
                        histories[lane].append(row)
                ended |= dones
                if ended.all():
                    break
        finally:
            env.close()
        episodes=[analyze_episode(rows,seed,config) for seed,rows in zip(seeds,histories)]
        with gzip.open(directory/f'collection_{checkpoint_id}_{kind}.json.gz','wt') as out:
            json.dump(dict(group=checkpoint_id,kind=kind,episodes=episodes,histories=histories),out)
    return len(seeds)*len(kinds)
