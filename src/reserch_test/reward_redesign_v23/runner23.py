"""Local v23 experiment entry points used by the notebook."""
from pathlib import Path
import time
from dataclasses import replace
import numpy as np
import torch
from integrity import HERE, OLD
from algorithm23 import StablePPO,StablePolicy,Capture23,metrics
from core import Capture, MultiPPO, actor_hash, actor_state
from experiment import W2, SEEDS, POINTS, env_for, load, model_for, save_rollout, read, write, atomic_save
from evaluation22 import evaluation

CONDITIONS=tuple(f'V23-{c}' for c in 'ABCD')
BASE=read(OLD/'runs/gpu/V22-D/config.json')
SPEC=read(OLD/'runs/optuna/selected_reward.json')['spec']
assert SPEC==BASE['spec'] and W2==BASE['weights']
DEFAULT_CRITIC=dict(lr=.0003,epochs=5,mode='popart',clip=.5)
DEFAULT_NORMALIZER=dict(floor=[.10,.50,.50,.25],clip=[5.,3.,3.,5.],alpha=[1.]*4,gate='both')
DEFAULT_SURGERY=dict(mode='pcgrad',strength=.5)

def make(condition,env,seed,device,steps,critic,normalizer,surgery):
    baseline=model_for('V22-D',env,seed,device,steps,BASE['mixing'])
    if condition=='V23-A':
        return baseline
    model=StablePPO(StablePolicy,env,learning_rate=BASE['lr'],n_steps=steps,batch_size=64,n_epochs=3,
                    gamma=.995,gae_lambda=.95,clip_range=.2,policy_kwargs=dict(net_arch=dict(pi=[64,64],vf=[64,64])),
                    seed=seed,device=device,use_sde=True,sde_sample_freq=4)
    model.policy.load_state_dict(baseline.policy.state_dict(),strict=False)
    model.mixing=BASE['mixing']
    model.critic_config=critic
    model.normalizer=normalizer if condition in ('V23-C','V23-D') else None
    model.event_history=np.zeros(2)
    model.surgery=surgery['mode'] if condition=='V23-D' else 'sum'
    model.projection_strength=surgery['strength']
    return model

def train(condition, folder, device='cpu', n=64, steps=64, budget=65536, seed=42,
          critic=None, normalizer=None, surgery=None, seeds=SEEDS, points=POINTS, resume=False, progress=print):
    _,config,region,sensors,_=load()
    from single_pickplace.training import rng_restore
    from core import flatten
    from evaluation22 import write as save
    critic=critic or DEFAULT_CRITIC
    normalizer=normalizer or DEFAULT_NORMALIZER
    surgery=surgery or DEFAULT_SURGERY
    if condition not in CONDITIONS or budget<=0 or budget%(n*steps):
        raise ValueError('Invalid condition or rollout budget')
    settings=dict(BASE,condition=condition,n=n,steps=steps,seed=seed,critic=critic,normalizer=normalizer,surgery=surgery,
                  evaluation_seeds=list(seeds),evaluation_points=list(points),device=device,duration=45.)
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=resume)
    started=time.monotonic()
    env=env_for('V22-D',config,region,sensors,n,device,True,SPEC)
    try:
        if resume:
            previous=read(folder/'config.json')
            for key in ('evaluation_points','evaluation_seeds','device'):
                previous.pop(key)
            assert previous=={k:v for k,v in settings.items() if k not in ('evaluation_points','evaluation_seeds','device')}
            last=read(folder/'latest.json')
            model=(MultiPPO if condition=='V23-A' else StablePPO).load(folder/last['checkpoint'],env=env,device=device)
            rng_restore(torch.load(folder/last['rng'],map_location='cpu',weights_only=False))
            model.last_event_states={}
            initial=read(folder/'initial.json')['actor_sha256']
        else:
            model=make(condition,env,seed,device,steps,critic,normalizer,surgery)
            model.episode_offsets=np.zeros(n,dtype=int)
            initial=actor_hash(model.policy)
            write(folder/'initial.json',dict(actor_sha256=initial))
            write(folder/'config.json',settings)
            atomic_save(model,folder)
        callback=Capture23()
        def evaluate():
            if seeds:
                results={'deterministic':evaluation(model,'V22-D',config,region,sensors,device,seeds,False,SPEC,
                                                     output=folder/'evaluation_traces'/str(model.num_timesteps))}
                if model.num_timesteps==budget:
                    results['stochastic']=evaluation(model,'V22-D',config,region,sensors,device,seeds,True,SPEC)
                save(folder/f'evaluation_{model.num_timesteps}.json',results)
        if not resume and 0 in points:
            evaluate()
        while model.num_timesteps<budget:
            model.learn(n*steps,reset_num_timesteps=False,callback=callback)
            if condition=='V23-A':
                d=callback.data
                with torch.no_grad():
                    pred=model.policy.component_values(torch.as_tensor(flatten(d['observations']),device=model.device)).cpu().numpy()
                d['ppo'].update(critic_before=metrics(flatten(d['head_returns']),flatten(d['head_values'])),
                                critic_after=metrics(flatten(d['head_returns']),pred))
                d['head_post_values']=pred.reshape(n,steps,4).swapaxes(0,1)
            save_rollout(folder,model,callback)
            atomic_save(model,folder)
            if model.num_timesteps in points or model.num_timesteps==budget:
                evaluate()
            elapsed=time.monotonic()-started
            if progress:
                progress(f'{condition}: {model.num_timesteps}/{budget} | elapsed {elapsed:.1f}s | ETA {elapsed*(budget/model.num_timesteps-1):.1f}s')
        result=dict(steps=model.num_timesteps,seconds=time.monotonic()-started,initial_actor=initial,final_actor=actor_hash(model.policy))
        write(folder/'complete.json',result)
        return result
    finally:
        env.close()
