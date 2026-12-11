"""Lossless, compressed PPO diagnostics, indexed by rollout step then lane."""
from pathlib import Path
import os

import numpy as np

from common import write
from reward import FEATURES


class RolloutCapture:
    def __init__(self):
        self.rows=[]
        self.batches=[]

    def record(self, locals_):
        infos=locals_['infos']
        self.rows.append(dict(components=[dict(i['reward_components']) for i in infos],
            features=[i['v21_features'] for i in infos], speed=[i['base_speed'] for i in infos],
            distance=[i['ee_distance_m'] for i in infos], phase=[i['task_phase'] for i in infos],
            safety=[i['safety_cost'] for i in infos], reason=[i['reason'] for i in infos],
            elapsed=[i['step_elapsed'] for i in infos], done=locals_['dones'].copy(),
            raw_reward=locals_['rewards'].copy(), next_obs=locals_['new_obs'].copy(),
            terminal_observation={n:np.array(i['terminal_observation'],copy=True) for n,i in enumerate(infos)
                                  if 'terminal_observation' in i},
            truncated=[bool(i.get('TimeLimit.truncated',False)) for i in infos]))

    def record_batch(self, indices, samples, normalize):
        import torch
        with torch.no_grad():
            advantage=samples.advantages
            if normalize and len(advantage)>1:
                advantage=(advantage-advantage.mean())/(advantage.std()+1e-8)
            self.batches.append((np.array(indices,copy=True),advantage.detach().cpu().numpy().copy()))

    def save(self, folder, model):
        folder.mkdir(parents=True,exist_ok=True)
        if not self.rows:
            raise ValueError('No rollout telemetry to save')
        shape=(len(self.rows),len(self.rows[0]['speed']))
        buffer=model.rollout_buffer
        def buffer_order(key):
            src=np.asarray(getattr(buffer,key))
            return (src.reshape(shape[1],shape[0],*src.shape[1:]).swapaxes(0,1)
                    if buffer.generator_ready and key!='episode_starts' else src)
        keep=('observations','actions','episode_starts','log_probs','values','advantages','returns')
        payload={k:buffer_order(k) for k in keep}
        if self.batches:
            payload['minibatch_indices']=np.concatenate([indices for indices,_ in self.batches])
            payload['minibatch_advantage']=np.concatenate([adv for _,adv in self.batches])
            payload['minibatch_offsets']=np.r_[0,np.cumsum([len(indices) for indices,_ in self.batches])]
        payload['buffer_rewards']=np.asarray(buffer.rewards).copy()
        adv=payload['advantages'].reshape(shape)
        payload['rollout_normalized_advantage']=(adv-adv.mean())/(adv.std()+1e-8)
        keys=tuple(self.rows[0]['components'][0])
        payload['reward_component_names']=np.array(keys)
        payload['reward_components']=np.array([[[entry[k] for k in keys] for entry in row['components']]
                                               for row in self.rows])
        payload['feature_names']=np.array(FEATURES)
        for key in ('features','speed','distance','phase','safety','reason','elapsed','done','raw_reward','next_obs','truncated'):
            payload[key]=np.array([row[key] for row in self.rows])
        coords=[(k,lane) for k,row in enumerate(self.rows) for lane in row['terminal_observation']]
        payload['terminal_coords']=np.asarray(coords,dtype=int).reshape(-1,2)
        payload['terminal_observations']=np.asarray([self.rows[k]['terminal_observation'][lane]
                                                     for k,lane in coords]).reshape(-1,model.observation_space.shape[0])
        path=folder/f'rollout_{model.num_timesteps:09d}.npz'
        temporary=path.with_suffix('.tmp')
        with temporary.open('wb') as file:
            np.savez_compressed(file,**payload)
        os.replace(temporary,path)
        near=(payload['distance']<=.20)&(payload['phase']<2)
        dt=payload['elapsed']
        front=payload['reward_components'][:,:,keys.index('broad_front')]
        speed=np.abs(payload['speed'])
        lane_dwell=(dt*near).sum(axis=0)
        lane_direction=(front*near).sum(axis=0)
        association=(float(np.corrcoef(lane_dwell,lane_direction)[0,1])
                     if np.ptp(lane_dwell)>0 and np.ptp(lane_direction)>0 else None)
        approach={str(threshold):dict(
            count=int((payload['distance']<=threshold).sum()),
            mean_advantage=float(adv[payload['distance']<=threshold].mean())
            if (payload['distance']<=threshold).any() else None)
            for threshold in (.30,.15,.10)}
        pre=np.zeros(shape,dtype=bool)
        for k,lane in np.argwhere(payload['safety']>0):
            for previous in range(k-1,max(-1,k-11),-1):
                if payload['done'][previous,lane]:
                    break
                pre[previous,lane]=True
        write(path.with_suffix('.json'),dict(steps=model.num_timesteps,shape=list(shape),minibatches=len(self.batches),
            speed_quantiles=np.quantile(speed,[0,.1,.5,.9,1]).tolist(),
            stopped_s=float(dt[speed<.01].sum()),elapsed_agent_s=float(dt.sum()),
            near_s=float(dt[near].sum()),near_direction_reward=float(front[near].sum()),
            far_direction_reward=float(front[~near].sum()),
            near_direction_vs_dwell_pearson=association,
            near_by_lane_s=lane_dwell.tolist(),near_direction_by_lane=lane_direction.tolist(),
            approach=approach,
            near_advantage_mean=float(adv[near].mean()) if near.any() else None,
            pre_violation_within_rollout_count=int(pre.sum()),
            pre_violation_advantage_mean=float(adv[pre].mean()) if pre.any() else None))
        return path
