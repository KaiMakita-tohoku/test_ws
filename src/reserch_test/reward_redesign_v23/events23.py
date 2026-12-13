"""Package named event windows and checkpoint rescoring of grasp transitions."""
import numpy as np
import torch
from algorithm23 import StablePPO, MultiPPO
from runner23 import CONDITIONS, write
from pathlib import Path

def summarize_events(folder):
    folder=Path(folder)
    for condition in CONDITIONS:
        path=folder/condition
        events=[]
        states=[]
        for file in sorted((path/'rollouts').glob('*.npz')):
            with np.load(file) as d:
                flags=d['grasp']
                for t,lane in np.argwhere(flags):
                    episode=int(d['episode_id'][t,lane])
                    keys=('transition','elapsed','speed','yaw_rate','relative','phase','distance','ir','entry',
                          'held','truth_held','goal_distance','safety','reason','head_rewards','reward_components',
                          'head_values','advantages','log_probs','post_log_prob')
                    window=[dict((k,d[k][j,lane].tolist()) for k in keys)
                            for j in range(max(0,t-10),min(len(flags),t+21)) if d['episode_id'][j,lane]==episode]
                    events.append(dict(transition=int(d['transition'][t,lane]),lane=int(lane),episode=episode,
                         checkpoint=int(file.stem),valid=bool(d['safety'][t,lane]==0),window=window,
                         window_limits='same rollout and same episode, up to 10 preceding and 20 following steps'))
                    states.append((d['observations'][t,lane],d['actions'][t,lane]))
        if not events:
            continue
        for file in sorted(path.glob('checkpoint_*.zip')):
            step=int(file.stem.split('_')[-1])
            indices=[i for i,e in enumerate(events) if step>=e['checkpoint']]
            if not indices:
                continue
            model=(MultiPPO if condition=='V23-A' else StablePPO).load(file,device='cpu')
            with torch.no_grad():
                obs,act=zip(*(states[i] for i in indices))
                _,lp,_=model.policy.evaluate_actions(torch.as_tensor(np.asarray(obs)),torch.as_tensor(np.asarray(act)))
            for i,value in zip(indices,lp.tolist()):
                events[i].setdefault('checkpoint_log_probs',{})[step]=value
        write(folder.parent/'events'/folder.name/f'{condition}.json',events)
