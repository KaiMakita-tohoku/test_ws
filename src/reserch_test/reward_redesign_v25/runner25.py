"""V23-D training/evaluation with optionally augmented sensor observations."""
from pathlib import Path
import sys,time
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'reward_redesign_v24'))
from runner24 import SETTINGS,SPEC,SEEDS,POINTS,load,env_for,read,write,atomic_save,StablePPO
from runner23 import make as make23
from algorithm23 import StablePolicy,Capture23
from core import actor_hash
from experiment import save_rollout
from risk25 import Geometry,PARTS,features
from gymnasium.spaces import Box
from telemetry25 import instrument,sensitivity_at
import numpy as np
import torch

ROOT=HERE/'runs'
CONDITIONS={'V25-A':(False,False),'V25-B':(True,False),'V25-C':(False,True),'V25-D':(True,True)}

def geometry(env):
    g=env.geometry
    polygons=dict(zip(g.names,(p.cpu().numpy() for p in g.polygons)))
    shapes=np.stack([polygons[name] for name in PARTS]).astype(np.float32)
    edge=shapes[:,[1,3]]-shapes[:,0,None]
    length=np.linalg.norm(edge,axis=-1)
    axes=edge/length[...,None]
    assert np.max(abs((axes[:,0]*axes[:,1]).sum(-1)))<1e-5
    bounds=np.stack([shapes.min(1),shapes.max(1)],axis=1)
    s=env.sensor_cfg
    angles=np.arange(s.lidar_beams)*2*np.pi/s.lidar_beams+s.lidar_yaw
    return Geometry(np.array(bounds,np.float32),np.array(s.lidar_offset,np.float32),
                    np.stack((np.cos(angles),np.sin(angles)),-1).astype(np.float32),s.lidar_range,
                    np.array([env.c.max_speed,env.c.max_yaw_rate],np.float32),
                    np.array([env.c.acceleration,env.c.angular_acceleration],np.float32),env.c.dt,shapes,shapes.mean(1),axes,length/2,
                    g.axle.cpu().numpy().astype(np.float32),g.heading)

def proprio(env,g):
    velocity=env.velocity.detach().cpu().numpy()
    previous=env.previous_action[:,:2].detach().cpu().numpy().copy()
    if not env.c.allow_reverse: previous[:,0]=(previous[:,0]+1)/2
    return velocity,previous*g.limits

def augmented(env,condition):
    s,d=CONDITIONS[condition]
    if not (s or d): return env
    g=geometry(env)
    width=147+22*s+28*d
    env.observation_space=Box(-np.inf,np.inf,(width,),dtype=np.float32)
    env.sensor_observation_dimension=width
    old=env.observation
    def observation(state=None):
        base=old(state)
        collect=getattr(env,'v25_sample',None)
        start=time.perf_counter() if collect is not None else None
        velocity,previous=proprio(env,g)
        rays=env.rays.detach().cpu().numpy()
        if collect is not None and len(collect)<16:
            extra,raw=features(rays,velocity,previous,g,s,d,return_distances=True)
            collect.append((raw,extra))
        else:
            extra=features(rays,velocity,previous,g,s,d)
        if start is not None:
            env.v25_observation_seconds+=time.perf_counter()-start
        return torch.cat([base,torch.as_tensor(extra,device=base.device)],dim=-1)
    env.observation=observation
    return env

def setup(condition,cfg,r,s,n,device,seed,steps):
    base=env_for('V22-D',cfg,r,s,n,device,True,SPEC)
    learner=make23('V23-D',base,seed,device,steps,SETTINGS['critic'],SETTINGS['normalizer'],SETTINGS['surgery'])
    if condition=='V25-A': return learner,base
    from single_pickplace.training import rng_snapshot,rng_restore
    state=rng_snapshot()
    env=augmented(env_for('V22-D',cfg,r,s,n,device,True,SPEC),condition)
    model=StablePPO(StablePolicy,env,learning_rate=SETTINGS['lr'],n_steps=steps,batch_size=SETTINGS['batch_size'],
        n_epochs=SETTINGS['epochs'],gamma=SETTINGS['gamma'],gae_lambda=SETTINGS['gae_lambda'],clip_range=.2,
        policy_kwargs=dict(net_arch=dict(pi=[64,64],vf=[64,64])),seed=seed,device=device,use_sde=True,sde_sample_freq=4)
    padded=model.policy.state_dict()
    for k,v in learner.policy.state_dict().items():
        if v.shape!=padded[k].shape:
            assert v.ndim==2 and v.shape[1]==147 and v.shape[0]==padded[k].shape[0]
            padded[k]=torch.nn.functional.pad(v,(0,padded[k].shape[1]-147))
        else:
            padded[k]=v
    model.policy.load_state_dict(padded)
    for k in ('mixing','critic_config','normalizer','event_history','surgery','projection_strength'):
        setattr(model,k,getattr(learner,k))
    base.close()
    rng_restore(state)
    return model,env

def evaluate(model,condition,seeds,stochastic,cfg,r,s,device='cpu',detailed=False):
    from single_pickplace.training import rng_snapshot,rng_restore
    from single_pickplace.experiment_v20 import episode_metrics
    from evaluation24 import safe_windows
    state=rng_snapshot()
    env=augmented(env_for('V22-D',cfg,r,s,len(seeds),device,False,SPEC),condition)
    traces=[[] for _ in seeds]
    live=np.ones(len(seeds),bool)
    try:
        env.reset()
        env._reset_indices(list(range(len(seeds))),list(seeds))
        obs=env.observation().cpu().numpy()
        torch.manual_seed(seeds[0]+100000)
        for step in range(round(cfg.duration/cfg.dt)+1):
            if stochastic and step%4==0: model.policy.reset_noise(len(seeds))
            with torch.no_grad():
                raw=model.policy.get_distribution(model.policy.obs_to_tensor(obs)[0]).get_actions(deterministic=not stochastic).cpu().numpy()
            action=raw.clip(-1,1)
            nxt,reward,done,infos=env.step(action)
            pose=env.pose.detach().cpu().numpy()
            for i in np.flatnonzero(live):
                row=dict(infos[i])
                row.pop('terminal_observation',None)
                row.update(base_pose=pose[i].tolist(),action_vector=action[i].tolist(),done24=bool(done[i]),
                           reward=float(reward[i]))
                if detailed:
                    row['obs25']=obs[i].tolist()
                    row['raw_action']=raw[i].tolist()
                traces[i].append(row)
            live &= ~done
            obs=nxt
            if not live.any(): break
        out=[]
        for seed,t in zip(seeds,traces):
            a=episode_metrics(t,cfg)
            a.update(seed=seed,unsafe=any(x['safety_cost'] for x in t),
                reason=t[-1]['reason'],success=t[-1]['success'],
                collision_parts=t[-1]['collision_parts'],safe_windows=safe_windows(t),
                entry=any(x['current_entry'] for x in t),ir=any(x['ir_break_detected'] for x in t),
                valid_moving_grasp=any(x['sensor_grasp_this_step'] and not x['safety_cost'] for x in t),
                speed=float(np.mean([abs(x['base_speed']) for x in t])),
                yaw=float(np.mean([abs(x['base_angular_velocity']) for x in t])),
                still=float(np.mean([abs(x['base_speed'])<.01 and abs(x['base_angular_velocity'])<.01 for x in t])))
            if detailed: a['trace']=t
            out.append(a)
        return out
    finally:
        env.close()
        rng_restore(state)

def evaluation_modes(timestep,budget):
    return ('deterministic','stochastic') if timestep in (49152,budget) else ('deterministic',)


def train(condition,folder,device='cpu',n=64,steps=64,budget=65536,seed=42,seeds=SEEDS,points=POINTS,resume=False):
    if budget<=0 or budget%(n*steps): raise ValueError('Budget must consist of full rollouts')
    _,cfg,r,s,_=load()
    from single_pickplace.training import rng_restore
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=resume)
    options=dict(SETTINGS,condition=condition,seed=seed,n=n,steps=steps,device=device,
                 features=list(CONDITIONS[condition]),evaluation_seeds=list(seeds),evaluation_points=list(points))
    started=time.monotonic()
    if resume:
        previous=read(folder/'config.json')
        for key in ('condition','n','steps','features','seed'): assert previous[key]==options[key]
        env=augmented(env_for('V22-D',cfg,r,s,n,device,True,SPEC),condition)
        checkpoint=read(folder/'latest.json')
        model=StablePPO.load(folder/checkpoint['checkpoint'],env=env,device=device)
        rng_restore(torch.load(folder/checkpoint['rng'],map_location='cpu',weights_only=False))
        model.last_event_states={}
    else:
        model,env=setup(condition,cfg,r,s,n,device,seed,steps)
        model.episode_offsets=np.zeros(n,dtype=int)
        write(folder/'config.json',options)
        atomic_save(model,folder)
    initial=actor_hash(model.policy)
    cb=Capture23()
    geometry_diagnostics=geometry(env)
    def assess():
        if seeds:
            start=time.monotonic()
            modes={}
            verbose=folder.parent.name=='gpu'
            for label in evaluation_modes(model.num_timesteps,budget):
                stochastic=label=='stochastic'
                episodes=evaluate(model,condition,seeds,stochastic,cfg,r,s,device,detailed=verbose)
                if verbose:
                    from telemetry25 import evaluation_trace
                    traces=[]
                    for episode in episodes:
                        trace=episode.pop('trace')
                        episode.update(evaluation_trace(trace,geometry_diagnostics))
                        traces.append(dict(seed=episode['seed'],trace=trace))
                    write(folder/'traces'/f'{model.num_timesteps}_{label}.json',traces)
                    if model.num_timesteps==0:
                        from telemetry25 import distribution_summary
                        sample=np.array([row['obs25'] for episode in traces for row in episode['trace'][::16]],np.float32)
                        g=geometry_diagnostics
                        prior=sample[:,16:18].copy()
                        prior[:,0]=(prior[:,0]+1)/2
                        encoded,raw=features(sample[:,53:89]*g.range_max,sample[:,:2]*g.limits,
                            prior*g.limits,g,*CONDITIONS[condition],return_distances=True)
                        mlp=model.policy.mlp_extractor
                        norms={key:[float(net[0].weight[:,sl].detach().norm())
                            for sl in (slice(None,147),slice(147,None))]
                            for key,net in [('actor',mlp.policy_net),('critic',mlp.value_net)]}
                        write(folder/'initial_observation_diagnostics.json',dict(
                            input_norms_existing_added=norms,gradient_norms=None,
                            observations=distribution_summary(raw,encoded),
                            sensitivity=sensitivity_at(model.policy,sample)))
                modes[label]=episodes
            write(folder/f'evaluation_{model.num_timesteps}.json',modes)
            write(folder/f'evaluation_timing_{model.num_timesteps}.json',dict(seconds=time.monotonic()-start))
    try:
        current=model.num_timesteps
        expected_eval=folder/f'evaluation_{current}.json'
        if (current in points or current==budget) and not expected_eval.exists():
            assess()
        while model.num_timesteps<budget:
            with instrument(model,env) as runtime:
                model.learn(n*steps,reset_num_timesteps=False,callback=cb)
            runtime['transitions_per_second']=n*steps/runtime['wall_seconds']
            cb.data['ppo']['runtime']=runtime
            if env.observation_space.shape[0]>147:
                a=model.policy.mlp_extractor
                extra=cb.data['observations'][...,147:]
                cb.data['ppo']['additional_observation']=dict(
                    min=extra.min(axis=(0,1)).tolist(),max=extra.max(axis=(0,1)).tolist(),
                    saturation=(abs(extra)>=1).mean(axis=(0,1)).tolist(),
                    actor_input_norm=float(a.policy_net[0].weight[:,147:].detach().norm()),
                    critic_input_norm=float(a.value_net[0].weight[:,147:].detach().norm()))
            for key in ('before','after','before_cosine','after_cosine'):
                field='projection_'+key
                if field in cb.data:
                    cb.data['ppo']['surgery'][key+'_mean']=cb.data[field].mean(axis=0).tolist()
            policy=model.policy
            mlp=policy.mlp_extractor
            norms={k:[float(net[0].weight[:,sl].detach().norm()) for sl in (slice(None,147),slice(147,None))]
                   for k,net in [('actor',mlp.policy_net),('critic',mlp.value_net)]}
            cb.data['ppo']['input_norms_existing_added']=norms
            if env.observation_space.shape[0]>147:
                flat=cb.data['observations'].reshape(-1,env.observation_space.shape[0])[::32]
                cb.data['ppo']['observation_sensitivity']=sensitivity_at(policy,flat)
            save_rollout(folder,model,cb)
            atomic_save(model,folder)
            if model.num_timesteps in points or model.num_timesteps==budget: assess()
            elapsed=time.monotonic()-started
            print(f'{condition}: {model.num_timesteps}/{budget} | {elapsed:.1f}s | ETA {elapsed*(budget/model.num_timesteps-1):.1f}s',flush=True)
        out=dict(steps=model.num_timesteps,seconds=time.monotonic()-started,initial_actor=initial,final_actor=actor_hash(model.policy))
        write(folder/'complete.json',out)
        return out
    finally:
        env.close()
