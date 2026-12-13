"""Diagnostic five-way reward split. The last two use zero-baseline TD traces."""
from diagnostics23 import actor_data, ROOT, write
from algorithm23 import cosine
from core import actor_state, gae
import torch as th
import numpy as np

def split_diagnostic():
    result={}
    for step in (4096,32768,65536):
        model,d=actor_data(step)
        names=d['reward_component_names'].tolist()
        safety=d['reward_components'][..., [names.index(x) for x in ('safety_penalty','obstacle_entry')]].sum(-1)
        other=d['head_rewards'][...,3]-safety
        pair=np.stack([safety,other],-1)
        z=np.zeros_like(pair)
        a,_=gae(pair,z,z,d['done'])
        advantages=np.concatenate([d['advantages'][...,:3],a],-1).reshape(-1,5)
        i=np.union1d(np.arange(0,4096,16),np.where(d['safety'].flatten()>0)[0])
        params=[p for name,p in model.policy.named_parameters() if name in actor_state(model.policy)]
        _,lp,_=model.policy.evaluate_actions(th.as_tensor(d['observations'].reshape(-1,147)[i]),
                                             th.as_tensor(d['actions'].reshape(-1,5)[i]))
        matrix=th.stack([th.cat([g.flatten() for g in th.autograd.grad((lp*head).mean(),params,retain_graph=True)])
                         for head in th.as_tensor(advantages[i]).T])
        result[step]=dict(labels=['approach','grasp','transport','safety','time_other'],
                         method='last two heads use zero baseline and truncated GAE at rollout boundaries',
                         cosine=cosine(matrix),norm=matrix.norm(dim=1).tolist(),sample_count=len(i))
    write(ROOT/'five_way_gradient.json',result)
    return result

def w2_actor_diagnostic():
    from stable_baselines3 import PPO
    from diagnostics23 import actor_trial,DEFAULT_NORMALIZER,OLD
    folder=OLD.parent/'reward_redesign_v21/runs/checkpoints/v21_stage2_fixed8/trial_00002'
    output={}
    for step in (32768,36864,40960):
        path=folder/'rollouts'/f'rollout_{step:09}.npz'
        model=PPO.load(folder/f'checkpoint_{step-4096}.zip',device='cpu')
        with np.load(path) as archive:
            d=dict(archive)
        names=d['reward_component_names'].tolist()
        from core import GROUPS
        groups=[d['reward_components'][...,[names.index(x) for x in g]].sum(-1) for g in GROUPS]
        d['head_rewards']=np.stack([*groups,d['raw_reward']-sum(groups)],-1)
        zeros=np.zeros_like(d['head_rewards'])
        d['advantages'],_=gae(d['head_rewards'],zeros,zeros,d['done'])
        d.update(head_values=zeros,head_returns=d['advantages'],actor_advantage=d['rollout_normalized_advantage'],
                 grasp=groups[1]>1,entry=np.zeros_like(d['done']))
        modes={m:actor_trial(model,d,DEFAULT_NORMALIZER,m) for m in ('sum','pcgrad','time_priority')}
        modes['scalar']=actor_trial(model,d,None,'existing')
        output[step]=dict(modes=modes,entry_available=False,component_baseline='zero, archived W2 has only one critic',
                          scalar_baseline='archived rollout-normalized PPO advantage')
    write(ROOT/'w2_fixed_actor.json',output)
    return output

def w2_rare_critic():
    """Train/validation split by lane, with rough zero-tail component targets."""
    from diagnostics23 import fixed_fit,K
    from core import GROUPS
    from runner23 import OLD
    folder=OLD.parent/'reward_redesign_v21/runs/checkpoints/v21_stage2_fixed8/trial_00002/rollouts'
    examples=[]
    samples={}
    for step in (32768,36864,40960,45056):
        with np.load(folder/f'rollout_{step:09}.npz') as d:
            names=d['reward_component_names'].tolist()
            head=[d['reward_components'][...,[names.index(x) for x in g]].sum(-1) for g in GROUPS]
            reward=np.stack([*head,d['raw_reward']-sum(head)],-1)
            zeros=np.zeros_like(reward)
            target,_=gae(reward,zeros,zeros,d['done'],lam=1.)
            examples.append((d['observations'],target))
            samples[step]=dict(grasp=int((head[1]>1).sum()),carrying=int((d['phase']==2).sum()))
    # Two complete grasp lanes in train and one in validation, based on archived event mapping.
    positions=[]
    for step in (32768,36864,40960):
        with np.load(folder/f'rollout_{step:09}.npz') as d:
            positions.extend(np.where(d['reward_components'][...,list(d['reward_component_names']).index('grasp')]>0)[1].tolist())
    rare_validation=positions[-1]
    valid=[rare_validation]+[i for i in range(63,-1,-1) if i not in positions][:15]
    train=[i for i in range(64) if i not in valid]
    data=[(th.as_tensor(np.concatenate([o[:,lanes].reshape(-1,147) for o,_ in examples])),
           th.as_tensor(np.concatenate([y[:,lanes].reshape(-1,4) for _,y in examples]),dtype=th.float32)) for lanes in (train,valid)]
    result=dict(samples=samples,grasp_lanes=positions,validation_lanes=valid,
        target='discounted observed component rewards with zero tail; approximate diagnostic only',
        fits={name:fixed_fit(K[name],data) for name in ('K0','K2','K7')})
    write(ROOT/'w2_fixed_critic.json',result)
    return result
