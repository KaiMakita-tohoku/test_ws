"""Recompute archived v22 measurements without changing source artifacts."""
from runner23 import OLD, HERE, read, write
from algorithm23 import metrics
import numpy as np
import torch
from stable_baselines3 import PPO
from core import MultiPPO

def audit():
    result={}
    for folder in sorted((OLD/'runs/gpu').glob('V22-*')):
        final=read(folder/'evaluation_65536.json')['deterministic']
        row=dict(episodes=len(final),ee_min=float(np.mean([e['ee_min'] for e in final])),
                 velocity=float(np.mean([e['mean_base_speed'] for e in final])),
                 stopped=float(np.mean([e['stop_fraction'] for e in final])),
                 near30=sum(e['ee_min']<=.3 for e in final),unsafe=sum(e['unsafe'] for e in final),
                 grasp=sum(e['valid_moving_grasp'] for e in final),success=sum(e['success'] for e in final),
                 rollouts=[])
        import json
        summaries={e['steps']:e for line in (folder/'rollouts.jsonl').read_text().splitlines() if (e:=json.loads(line))}
        episode_rewards,episode_values=[],[]
        mc_runs=[]
        for path in sorted((folder/'rollouts').glob('*.npz')):
            with np.load(path) as a:
                val=a['head_values'].reshape(-1,4 if folder.name!='V22-A' else 1)
                y=(a['head_returns'] if 'head_returns' in a else a['returns']).reshape(val.shape)
                def describe(x):
                    return dict(mean=x.mean(0).tolist(),std=x.std(0).tolist(),
                                quantiles=np.quantile(x,[.01,.1,.5,.9,.99],axis=0).tolist())
                item=dict(steps=int(path.stem),returns=describe(y),values=describe(val),accuracy=metrics(y,val),
                     advantage=describe(a['advantages'].reshape(val.shape)),source=summaries[int(path.stem)])
                post_model=(PPO if folder.name=='V22-A' else MultiPPO).load(
                    folder/f'checkpoint_{int(path.stem)}.zip',device='cpu')
                with torch.no_grad():
                    obs=torch.as_tensor(a['observations'].reshape(-1,147))
                    fn=post_model.policy.predict_values if folder.name=='V22-A' else post_model.policy.component_values
                    prior_shape=val.shape
                    post=fn(obs).cpu().numpy().reshape(prior_shape)
                item['post_update_in_sample']=metrics(y,post)
                item['target_type']='GAE frozen during rollout'
                if 'td' in a:
                    item['td']=describe(a['td'].reshape(val.shape))
                row['rollouts'].append(item)
                reward=a['head_rewards'] if val.shape[-1]==4 else a['raw_reward'][...,None]
                values=val.reshape(reward.shape)
                y_mc, v_mc=[],[]
                completed=0
                for lane,start in enumerate(a['episode_starts'][0]):
                    if len(episode_rewards)<=lane:
                        episode_rewards.append([])
                        episode_values.append([])
                    for t in range(len(reward)):
                        if a['episode_starts'][t,lane]:
                            episode_rewards[lane]=[]
                            episode_values[lane]=[]
                        episode_rewards[lane].append(reward[t,lane])
                        episode_values[lane].append(values[t,lane])
                        if not a['done'][t,lane]:
                            continue
                        if not a['truncated'][t,lane]:
                            target=np.asarray(episode_rewards[lane]).copy()
                            for k in range(len(target)-2,-1,-1):
                                target[k]+=.995*target[k+1]
                            y_mc.append(target)
                            v_mc.append(np.asarray(episode_values[lane]))
                            completed+=1
                        episode_rewards[lane]=[]
                        episode_values[lane]=[]
                if y_mc:
                    target, after=np.concatenate(y_mc),np.concatenate(v_mc)
                    mc_runs.append(dict(last_rollout=int(path.stem),episodes=completed, transitions=len(target),
                                        accuracy=metrics(target,after)))
        row['monte_carlo']=dict(method='actual discounted rewards, complete non-truncated episodes; may cross policy updates',
                                rollouts=mc_runs)
        result[folder.name]=row
    write(HERE/'runs/v22_audit.json',result)
    return result
if __name__=='__main__':
    torch.set_num_threads(1)
    for mode,x in audit().items():
        print(mode,{k:v for k,v in x.items() if k!='rollouts'},len(x['rollouts']))
