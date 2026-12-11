from pathlib import Path
import json
import numpy as np
from provenance import HERE,OLD

def audit(models=False):
    tracks={}
    events=[]
    for trial in sorted((OLD/'runs/checkpoints/v21_stage2_fixed8').glob('trial_*')):
        label=f'W{int(trial.name.split("_")[-1])}'
        final=json.loads((trial/'evaluation_65536.json').read_text())
        tracks[label]={'evaluation':{m:{'episodes':len(final[m]),'grasp':sum(r['grasp'] and not r['unsafe'] for r in final[m]),
                  'success':sum(r['success'] for r in final[m]),'mean_base_speed':float(np.mean([r['mean_base_speed'] for r in final[m]]))}
                  for m in ('rows','stochastic')}}
        if label!='W2':
            continue
        paths=sorted((trial/'rollouts').glob('*.npz'))
        hist=[]
        per_lane=[[] for _ in range(64)]
        proximity={str(d):[] for d in (.30,.15,.10)}
        offsets=np.zeros(64,dtype=int)
        for path in paths:
            step=int(path.stem.split('_')[-1])
            with np.load(path,allow_pickle=False) as data:
                names=list(data['reward_component_names'])
                components=data['reward_components']
                phase=data['phase']
                adv=data['rollout_normalized_advantage'].reshape(phase.shape)
                starts=data['episode_starts'].reshape(phase.shape)
                close=(phase<2)&(data['safety']==0)
                for radius,samples in proximity.items():
                    samples.extend(adv[close&(data['distance']<=float(radius))].tolist())
                n,lanes=phase.shape
                ids=np.cumsum(starts,axis=0).astype(int)+offsets
                offsets=ids[-1]
                for lane in range(lanes):
                    per_lane[lane].extend((int(ids[k,lane]),int(step-n*lanes+k*lanes+lane+1),
                        int(phase[k,lane]),float(data['elapsed'][k,lane]),bool(data['done'][k,lane]),
                        str(data['reason'][k,lane]),float(adv[k,lane]),bool(data['safety'][k,lane]))
                        for k in range(n))
                indices=data['minibatch_indices']
                used=data['minibatch_advantage']
                flatvals=data['values'].reshape(phase.shape)
                hist.append(dict(step=step,transport=int((phase==2).sum()),
                         raw_forward=float(data['actions'][...,0].mean()),
                         raw_forward_std=float(data['actions'][...,0].std()),
                         saturated_fraction=float((data['actions'][...,0]<=-1).mean()),
                         speed=float(np.abs(data['speed']).mean()),
                         value_rmse=float(np.sqrt(np.mean((data['returns'].reshape(phase.shape)-flatvals)**2)))))
                for k,lane in np.argwhere(components[...,names.index('grasp')]>0):
                    idx=int(lane*n+k)
                    event=dict(step=int(step-n*lanes+k*lanes+lane+1),rollout=step,lane=int(lane),
                        episode=int(ids[k,lane]),reason=str(data['reason'][k,lane]),
                        unsafe=bool(data['safety'][k,lane]),same_episode_window=[])
                    for j in range(max(0,k-6),min(n,k+7)):
                        if ids[j,lane]!=ids[k,lane]:
                            continue
                        event['same_episode_window'].append(dict(index=int(j),
                            **{name:np.asarray(data[name][j,lane]).tolist() for name in
                            ('observations','actions','speed','distance','phase','reason','done','log_probs')},
                            components=dict(zip(names,components[j,lane].tolist())),
                            advantage=float(data['advantages'].reshape(phase.shape)[j,lane]),
                            normalized=float(adv[j,lane]),value=float(flatvals[j,lane]),
                            returns=float(data['returns'].reshape(phase.shape)[j,lane])))
                    event['actual_minibatch_advantage']=used[indices==idx].tolist()
                    event['observation']=data['observations'][k,lane].tolist()
                    event['action']=data['actions'][k,lane].tolist()
                    event['td']=float(data['buffer_rewards'][k,lane]-.0-flatvals[k,lane]+(
                        .995*flatvals[k+1,lane] if not data['done'][k,lane] and k+1<n else 0)) if k+1<n or data['done'][k,lane] else None
                    events.append(event)
        danger=[]
        for lane in per_lane:
            for i,response in enumerate(lane):
                if response[-1]:
                    danger.extend((i-j,lane[j][-2]) for j in range(max(0,i-10),i)
                                  if lane[j][0]==response[0])
        tracks[label]['before_violation']={str(k):dict(n=len(vals),mean=float(np.mean(vals)) if vals else None)
                    for k in range(1,11) for vals in [[v for lag,v in danger if lag==k]]}
        for event in events:
            rows=[r for r in per_lane[event['lane']] if r[0]==event['episode'] and r[1]>=event['step']]
            event['logged_post_grasp_phase2_s']=sum(r[3] for r in rows if r[2]==2)
            event['episode_terminal_reason']=next((r[5] for r in rows if r[4]),None)
        tracks[label]['rollouts']=hist
        tracks[label]['pregrasp_safe_proximity']={k:dict(n=len(v),mean=float(np.mean(v)) if v else None) for k,v in proximity.items()}
        tracks[label]['transport_transitions']=sum(h['transport'] for h in hist)
    if models:
        import torch
        import sys
        sys.path.insert(0,str(OLD))
        from runtime import load
        load()
        from stable_baselines3 import PPO
        torch.set_num_threads(1)
        for path in sorted(trial_path().glob('checkpoint_*.zip'),key=lambda p:int(p.stem.split('_')[-1])):
            model=PPO.load(path,device='cpu')
            for event in events:
                with torch.no_grad():
                    obs=model.policy.obs_to_tensor(np.asarray(event['observation'],dtype=np.float32))[0]
                    a=torch.tensor([event['action']],dtype=torch.float32)
                    dist=model.policy.get_distribution(obs).distribution
                    _,lp,_=model.policy.evaluate_actions(obs,a)
                event.setdefault('checkpoint_reassessment',[]).append(dict(steps=int(path.stem.split('_')[-1]),
                    log_prob=float(lp[0]),mean=dist.mean[0].tolist(),std=dist.stddev[0].tolist()))
    result=dict(conditions=tracks,grasp_reward_events=events,unavailable=[
        'v21 rollout NPZ lacks explicit world EE and base angular velocity',
        'Full simulator snapshot and per-transition RNG are absent',
        'True holding, sensor holding and gripper-relative pose cannot be recovered explicitly from these NPZs',
        'Checkpoint reassessment is on fixed logged observations and sampled actions'])
    (HERE/'runs/v21_w2_audit.json').write_text(json.dumps(result,indent=2))
    return result


def trial_path():
    return OLD/'runs/checkpoints/v21_stage2_fixed8/trial_00002'

if __name__=='__main__':
    print([(e['step'],e['reason']) for e in audit(True)['grasp_reward_events']])
