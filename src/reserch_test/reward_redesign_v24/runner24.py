"""v24 training, using V23-D's archived settings and fresh initialization."""
import time, math
from pathlib import Path
import numpy as np
import torch
from distribution24 import HERE,V23,LatentPolicy,ExplorationCapture
from runner23 import (make as make23, load, env_for, actor_hash, StablePPO, BASE, W2,
                      save_rollout, read, write, atomic_save)

SETTINGS=read(V23/'runs/gpu/V23-D/config.json')
assert SETTINGS['weights']==W2
SPEC=SETTINGS['spec']
SEEDS=SETTINGS['evaluation_seeds']
POINTS=SETTINGS['evaluation_points']
CONDITIONS={f'V24-{label}':dict(period=period,bounded=bounded)
            for label,period,bounded in [('A',4,False),('B',16,False),('C',4,True),('D',16,True)]}

def options():
    p=HERE/'runs/selected_parameters.json'
    period=read(p)['long_period'] if p.exists() else 16
    return {c:dict(v,period=period if c in ('V24-B','V24-D') else v['period']) for c,v in CONDITIONS.items()}

def model_for(env, exp, seed=42, device='cpu', steps=64):
    model=make23('V23-D',env,seed,device,steps,SETTINGS['critic'],SETTINGS['normalizer'],SETTINGS['surgery'])
    model.sde_sample_freq=exp['period']
    if exp['bounded']:
        # Both policies have identical parameters and construction. Dispatch
        # the alternate observation/action interface on this fresh policy.
        model.policy.__class__=LatentPolicy
        model.policy_class=LatentPolicy
        model.policy._squash_output=True
    scales=exp.get('scales')
    if scales is not None:
        with torch.no_grad():
            model.policy.log_std.add_(torch.as_tensor(scales,device=model.device).log())
    return model

def autocorrelation(values, starts, lag):
    a,b=values[:-lag],values[lag:]
    valid=np.ones(starts[lag:].shape,dtype=bool)
    for k in range(1,lag+1):
        valid &= ~starts[k:len(starts)-lag+k].astype(bool)
    if valid.sum()<2:
        return [None]*values.shape[-1]
    a,b=a[valid],b[valid]
    a,b=a-a.mean(0),b-b.mean(0)
    return ((a*b).mean(0)/np.maximum(a.std(0)*b.std(0),1e-12)).tolist()

def train(condition,folder,device='cpu',n=64,steps=64,budget=65536,seed=42,seeds=SEEDS,points=POINTS,
          resume=False,exp=None,progress=print):
    from evaluation24 import evaluate_policy
    _,cfg,region,sensors,_=load()
    from single_pickplace.training import rng_restore
    exp=exp or options()[condition]
    if budget<=0 or budget%(n*steps):
        raise ValueError('Budget must be divisible by rollout size')
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=resume)
    env=env_for('V22-D',cfg,region,sensors,n,device,True,SPEC)
    settings=dict(SETTINGS,condition=condition,exploration=exp,n=n,steps=steps,seed=seed,device=device,
                  evaluation_seeds=list(seeds),evaluation_points=list(points))
    started=time.monotonic()
    try:
        if resume:
            saved=read(folder/'config.json')
            keys=set(settings)-{'evaluation_points','evaluation_seeds','device','budget'}
            assert all(settings[k]==saved[k] for k in keys)
            last=read(folder/'latest.json')
            model=StablePPO.load(folder/last['checkpoint'],env=env,device=device)
            rng_restore(torch.load(folder/last['rng'],map_location='cpu',weights_only=False))
            model.last_event_states={}
            model.open_approaches={}
            initial=read(folder/'initial.json')['actor_sha256']
        else:
            model=model_for(env,exp,seed,device,steps)
            model.episode_offsets=np.zeros(n,dtype=int)
            initial=actor_hash(model.policy)
            write(folder/'config.json',settings)
            write(folder/'initial.json',dict(actor_sha256=initial))
            atomic_save(model,folder)
        callback=ExplorationCapture()
        def evaluate():
            if seeds:
                det=evaluate_policy(model,exp,seeds,False,cfg,region,sensors,device)
                metrics={'deterministic':det}
                if model.num_timesteps in (49152,budget):
                    metrics['stochastic']=evaluate_policy(model,exp,seeds,True,cfg,region,sensors,device)
                write(folder/f'evaluation_{model.num_timesteps}.json',metrics)
        if not resume and 0 in points:
            evaluate()
        while model.num_timesteps<budget:
            model.learn(n*steps,reset_num_timesteps=False,callback=callback)
            d=callback.data
            d['ppo']['exploration']=dict(
                latent_entropy=float(d['latent_entropy'].mean()),
                sample_neg_log_prob=float(d['transformed_neg_log_prob'].mean()),
                entropy_meaning='transformed differential entropy estimate' if exp['bounded'] else 'latent Gaussian; clipped has point masses',
                raw_stop=float((d['actions'][...,0]<=-1).mean()),stop_command=float(d['zero_command'].mean()),
                true_stationarity=float(((abs(d['speed'])<.01)&(abs(d['yaw_rate'])<.01)).mean()),
                autocorrelation={str(lag):autocorrelation(d['exploration_noise'],d['episode_starts'],lag)
                                 for lag in (1,4,8,16) if lag<steps},
                clipping_or_tanh_tail=(np.abs(d['applied_actions'])>=.99).mean(axis=(0,1)).tolist(),
                resampled_steps=np.where(d['resampled'][:,0])[0].tolist(),
                c2_projection=float(d['c2_projection'].mean()),fallback=float(d['fallback'].mean()))
            with torch.no_grad():
                obs=torch.as_tensor(d['observations'].reshape(-1,147),device=model.device)
                actions=torch.as_tensor(d['actions'].reshape(-1,5),device=model.device)
                lp=model.policy.evaluate_actions(obs,actions)[1].cpu().numpy()
            final_log_ratio=lp-d['log_probs'].reshape(-1)
            d['final_log_ratio']=final_log_ratio.reshape(d['log_probs'].shape)
            d['ppo']['exploration']['final_log_ratio_quantiles']=np.quantile(final_log_ratio,[0,.1,.5,.9,1]).tolist()
            events=getattr(callback,'approach_events',[])
            d['ppo']['exploration']['safe_approach_events']=events
            save_rollout(folder,model,callback)
            atomic_save(model,folder)
            if model.num_timesteps in points or model.num_timesteps==budget:
                evaluate()
            elapsed=time.monotonic()-started
            if progress:
                progress(f'{condition} {model.num_timesteps}/{budget} | elapsed {elapsed:.1f}s | ETA {elapsed*(budget/model.num_timesteps-1):.1f}s')
        result=dict(steps=model.num_timesteps,seconds=time.monotonic()-started,initial_actor=initial,final_actor=actor_hash(model.policy))
        write(folder/'complete.json',result)
        return result
    finally:
        env.close()
