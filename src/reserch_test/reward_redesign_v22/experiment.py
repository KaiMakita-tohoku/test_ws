from pathlib import Path
import json,sys,time
from dataclasses import replace
import numpy as np
import torch
from stable_baselines3 import PPO
from provenance import HERE,OLD
from core import Capture, HeadPolicy, MultiPPO, actor_state, actor_hash
from rewards22 import install,DEFAULT,BASELINE

sys.path.insert(0,str(OLD))
from common import read,write,append
from runtime import load
from reward import environment
from learning import evaluate,atomic_save,hardware

W2=read(OLD/'configs/stage2_initial.json')[2]['weights']
CONDITIONS=('V22-A','V22-B','V22-C','V22-D')
POINTS=(0,16384,32768,49152,65536)
SEEDS=list(range(31000,31020))


def env_for(condition,config,region,sensors,n,device,training,spec):
    return install(environment(config,region,sensors,n,device,W2,training),
                   spec if condition=='V22-D' else BASELINE)


def model_for(condition,env,seed,device,steps,mixing):
    from single_pickplace.training import make_model
    reference=make_model(env,env.c,seed,device,rollout_steps=steps,sde_freq=4)
    if condition=='V22-A':
        return reference
    model=MultiPPO(HeadPolicy,env,learning_rate=1e-4,n_steps=steps,batch_size=64,n_epochs=3,
                   gamma=.995,gae_lambda=.95,clip_range=.2,policy_kwargs=dict(net_arch=dict(pi=[64,64],vf=[64,64])),
                   seed=seed,device=device,use_sde=True,sde_sample_freq=4)
    model.policy.load_state_dict(actor_state(reference.policy),strict=False)
    model.mixing=mixing if condition in ('V22-C','V22-D') else None
    return model


def evaluate22(model,condition,config,region,sensors,device,seeds,stochastic,spec):
    from evaluation22 import evaluation
    return evaluation(model,condition,config,region,sensors,device,seeds,stochastic,spec)


def save_rollout(folder,model,callback):
    data=callback.data
    gradient=data.pop('gradient',None)
    norm=data.pop('normalization',None)
    ppo=data.pop('ppo',None)
    if callback.batches:
        data['minibatch_indices']=np.concatenate([x[0] for x in callback.batches])
        data['minibatch_advantage']=np.concatenate([x[1] for x in callback.batches])
        data['minibatch_offsets']=np.r_[0,np.cumsum([len(x[0]) for x in callback.batches])]
    phase=data['phase']
    dt=data['elapsed']
    distance=data['distance']
    grasp=data['grasp']
    events={'near30':distance<=.30,'near15':distance<=.15,'near10':distance<=.10,
            'entry':data['entry'],'ir':data['ir'],'grasp_reward':grasp,
            'valid_grasp':grasp&(data['safety']==0),'transport':phase==2,
            **{k:data['reason']==k for k in ('body_collision','finger_penetration','out_of_bounds','success','hold_failure')}}
    n,lanes=phase.shape
    counts=np.cumsum(data['episode_starts'].reshape(n,lanes),axis=0).astype(int)+model.episode_offsets
    model.episode_offsets=counts[-1].copy()
    data['episode_id']=counts
    data['transition']=model.num_timesteps-n*lanes+np.arange(1,n*lanes+1).reshape(n,lanes)
    with torch.no_grad():
        obs=torch.as_tensor(data['observations'].reshape(-1,data['observations'].shape[-1]),device=model.device)
        actions=torch.as_tensor(data['actions'].reshape(-1,data['actions'].shape[-1]),device=model.device)
        _,logp,_=model.policy.evaluate_actions(obs,actions)
        data['post_log_prob']=logp.cpu().numpy().reshape(n,lanes)
    events.update({f'pregrasp_{label}':events[label]&(phase<2) for label in ('near30','near15','near10')})
    events.update({f'postgrasp_{label}':events[label]&(phase>=2) for label in ('near30','near15','near10')})
    events['normal_grasp']=data['held']&(data['safety']==0)
    occupancy={label:int(mask.sum()) for label,mask in events.items()}
    previous=getattr(model,'last_event_states',{})
    for label in (*[k for k in events if 'near' in k],'entry','ir','transport','normal_grasp'):
        mask=events[label]
        prior=np.vstack([previous.get(label,np.zeros(lanes,dtype=bool)),mask[:-1]])
        prior &= ~data['episode_starts'].reshape(n,lanes).astype(bool)
        previous[label]=mask[-1].copy()
        events[label]=mask&~prior
    previous_hold=np.vstack([previous.get('held',np.zeros(lanes,dtype=bool)),data['held'][:-1]])
    events['holding_loss']=previous_hold&~data['held']&~data['episode_starts'].reshape(n,lanes).astype(bool)
    previous['held']=data['held'][-1].copy()
    model.last_event_states=previous
    event_rows={}
    for label,mask in events.items():
        positions=np.argwhere(mask)
        event_rows[label]=dict(count=len(positions),episodes=len({(int(l),int(counts[k,l])) for k,l in positions}),
            samples=[[int(data['transition'][k,l]),int(l),int(counts[k,l])] for k,l in positions])
    target=folder/'rollouts'
    target.mkdir(exist_ok=True)
    path=target/f'{model.num_timesteps:09d}.npz'
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as stream:
        np.savez_compressed(stream,**data)
    tmp.replace(path)
    append(folder/'rollouts.jsonl',dict(steps=model.num_timesteps,events=event_rows,gradient=gradient,occupancy=occupancy,
        normalization=norm,ppo=ppo or {k:float(v) if np.isfinite(v) else None for k,v in model.logger.name_to_value.items()
                                     if k.startswith('train/') and np.isscalar(v)},
        reward_components=dict(zip(data['reward_component_names'].tolist(),data['reward_components'].sum(axis=(0,1)).tolist())),
        mean_forward=float(data['actor_mean'][...,0].mean()),raw_forward=float(data['actions'][...,0].mean()),
        forward_std=float(data['actor_std'][...,0].mean()),forward_saturation=float((data['actions'][...,0]<=-1).mean()),
        phase_speed={str(i):float(np.abs(data['speed'][phase==i]).mean()) if (phase==i).any() else None for i in range(4)},
        stopped_fraction=float(dt[np.abs(data['speed'])<.01].sum()/max(dt.sum(),1e-8))))


def train(condition,folder,device='cpu',n=64,steps=64,budget=65536,seed=42,spec=DEFAULT,
          mixing=None,seeds=SEEDS,points=POINTS,smoke=False,resume=False,progress=None):
    _,config,region,sensors,_=load()
    from single_pickplace.training import rng_restore
    if mixing is None:
        mixing=dict(alpha=[1,1,1,1],floor=.25,clip=5.,mode='confidence')
    if smoke:
        config=replace(config,duration=.4)
    chunk=n*steps
    if budget<=0 or budget%chunk:
        raise ValueError('Budget must be a positive multiple of rollout size')
    settings=dict(condition=condition,n=n,steps=steps,seed=seed,spec=spec,mixing=mixing,smoke=smoke,weights=W2,
                  gamma=.995,gae_lambda=.95,lr=1e-4,epochs=3,batch_size=64,sde_frequency=4)
    folder.mkdir(parents=True,exist_ok=resume)
    env=env_for(condition,config,region,sensors,n,device,True,spec)
    started=time.monotonic()
    try:
        if resume:
            assert read(folder/'config.json')==settings
            last=read(folder/'latest.json')
            cls=PPO if condition=='V22-A' else MultiPPO
            model=cls.load(folder/last['checkpoint'],env=env,device=device)
            rng_restore(torch.load(folder/last['rng'],map_location='cpu',weights_only=False))
            # Physical episodes restart. IDs advance for the new episodes.
            model.episode_offsets=np.asarray(model.episode_offsets)
            model.last_event_states={}
            initial=read(folder/'initial.json')['actor_sha256']
        else:
            model=model_for(condition,env,seed,device,steps,mixing)
            initial=actor_hash(model.policy)
            model.episode_offsets=np.zeros(n,dtype=int)
            write(folder/'config.json',settings)
            write(folder/'initial.json',dict(actor_sha256=initial,critic_parameters=sum(p.numel() for p in
                list(model.policy.mlp_extractor.value_net.parameters())+list(model.policy.value_net.parameters()))))
            atomic_save(model,folder)
        cb=Capture()
        if condition=='V22-A':
            original=model.rollout_buffer._get_samples
            def capture(indices,env=None):
                sample=original(indices,env)
                a=sample.advantages
                if len(a)>1:
                    a=(a-a.mean())/(a.std()+1e-8)
                cb.batches.append((np.array(indices,copy=True),a.cpu().numpy().copy()))
                return sample
            model.rollout_buffer._get_samples=capture
        def measure():
            from evaluation22 import evaluation
            trace_path=None if smoke else folder/'evaluation_traces'/str(model.num_timesteps)
            results={'deterministic':evaluation(model,condition,config,region,sensors,device,seeds,False,spec,output=trace_path)}
            if model.num_timesteps==budget:
                results['stochastic']=evaluate22(model,condition,config,region,sensors,device,seeds,True,spec)
            write(folder/f'evaluation_{model.num_timesteps}.json',results)
        if not resume and 0 in points:
            measure()
        while model.num_timesteps<budget:
            actor_before={k:v.detach().clone() for k,v in actor_state(model.policy).items()}
            model.learn(chunk,reset_num_timesteps=False,callback=cb)
            model.logger.record('train/actor_update_norm',float(torch.stack([
                (v-actor_before[k]).norm().square() for k,v in actor_state(model.policy).items()]).sum().sqrt()))
            save_rollout(folder,model,cb)
            atomic_save(model,folder)
            if model.num_timesteps in points or model.num_timesteps==budget:
                measure()
            elapsed=time.monotonic()-started
            if progress:
                progress(condition,model.num_timesteps,budget,elapsed)
        outcome=dict(steps=model.num_timesteps,initial_actor=initial,final_actor=actor_hash(model.policy),
                     seconds=time.monotonic()-started)
        assert outcome['final_actor']!=initial
        write(folder/'complete.json',outcome)
        return outcome
    finally:
        env.close()


def cpu_smoke(root):
    load()
    torch.set_num_threads(1)
    out={}
    selected=HERE/'runs/optuna/selected_reward.json'
    spec=read(selected)['spec'] if selected.exists() else DEFAULT
    for condition in CONDITIONS:
        folder=root/condition
        first=train(condition,folder,n=64,steps=2,budget=128,seeds=SEEDS[:1],points=(0,128),smoke=True,spec=spec)
        second=train(condition,folder,n=64,steps=2,budget=256,seeds=SEEDS[:1],points=(256,),smoke=True,resume=True,spec=spec)
        assert first['final_actor']!=second['final_actor']
        out[condition]=second
    assert len({o['initial_actor'] for o in out.values()})==1
    write(root/'results.json',out)
    return out
