from dataclasses import asdict
from pathlib import Path
import json
import sys
import time
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'reward_redesign_v26'))
from runner26 import v25, environment, Settings, metrics
from diagnostics26 import aggregate
from colored27 import Profile, History, ColoredPolicy
from algorithm23 import Capture23, StablePPO

OUT=HERE/'results'
PROFILES={
    'E0':Profile('E0'),
    **{f'E1-{tau}':Profile('E1',slow=tau) for tau in (.2,.5,1.,2.)},
    **{f'E2-{beta}':Profile('E2',slow_weight=beta) for beta in (.25,.5,.75)},
    'E3':Profile('E3',slow=1.5,arm_slow=.5),
}


def save(name,data):
    p=OUT/name
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    return data


def build(profile,n,backend='numba',device='cpu',training=False):
    _,cfg,r,s,_=v25.load()
    env=environment('V25-A',cfg,r,s,n,device,Settings(mode='F0'),training,backend)
    from runner23 import make
    config=v25.SETTINGS
    base=make('V23-D',env,42,device,64,config['critic'],config['normalizer'],config['surgery'])
    if profile.name=='E0':
        return base,env,cfg
    model=StablePPO(ColoredPolicy,env,learning_rate=config['lr'],n_steps=64,batch_size=config['batch_size'],
        n_epochs=config['epochs'],gamma=config['gamma'],gae_lambda=config['gae_lambda'],clip_range=.2,
        policy_kwargs=dict(net_arch=dict(pi=[64,64],vf=[64,64])),seed=42,device=device,use_sde=True,sde_sample_freq=-1)
    model.policy.load_state_dict(base.policy.state_dict(),strict=False)
    model.policy.freeze_initial_coordinates()
    for key in ('mixing','critic_config','normalizer','event_history','surgery','projection_strength'):
        setattr(model,key,getattr(base,key))
    wire(model,env,profile,cfg.dt)
    return model,env,cfg


def wire(model,env,profile,dt):
    model.policy.history=History(env.num_envs,profile,dt)
    if not hasattr(env,'exploration_hooks'):
        env.exploration_hooks=(env.reset,env.step_wait)
    reset,finish=env.exploration_hooks

    def reset_history():
        result=reset()
        model.policy.history.reset(slice(None))
        return result

    def step_history():
        output=finish()
        model.policy.history.reset(np.flatnonzero(output[2]))
        return output

    env.reset,env.step_wait=reset_history,step_history
    model.exploration_profile=asdict(profile)


class Capture(Capture23):
    def _on_step(self):
        result=super()._on_step()
        policy=self.model.policy
        row=self.rows[-1]
        if isinstance(policy,ColoredPolicy):
            row['context']=policy.latest_context.cpu().numpy()
        row['fallback']=[bool(i['reference_diagnostics'].get('continuing_safe_plan',False)) for i in self.locals['infos']]
        return result

    def _on_rollout_end(self):
        super()._on_rollout_end()
        d=self.data
        policy=self.model.policy
        if isinstance(policy,ColoredPolicy):
            extended=np.concatenate((d['observations'],d['context']),axis=-1)
            t=torch.as_tensor(extended.reshape(-1,extended.shape[-1]),device=self.model.device)
            a=torch.as_tensor(d['actions'].reshape(-1,5),device=self.model.device)
            with torch.no_grad():
                _,scores,entropy=policy.evaluate_actions(t,a)
            delta=scores.cpu().numpy().reshape(d['log_probs'].shape)-d['log_probs']
            if float(abs(delta).max())>5e-4:
                raise AssertionError('Conditional rollout log-prob mismatch')
            self.consistency=dict(log_prob_max_abs=float(abs(delta).max()),ratio_max_abs=float(abs(np.exp(delta)-1).max()),
                                  conditional_entropy=float(entropy.mean()))
            self.model.component_data=dict(d,observations=extended)
        else:
            self.consistency=dict(log_prob_max_abs=None,ratio_max_abs=None)


def physical(profile,seeds,horizon,backend='numba', *, checkpoint=None, stochastic=True, device='cpu'):
    model,env,cfg=build(profile,len(seeds),backend,device)
    if checkpoint is not None:
        model=StablePPO.load(checkpoint,env=env,device=device)
        if model.exploration_profile!=asdict(profile):
            raise ValueError('Checkpoint profile differs from evaluation profile')
        if profile.name!='E0':
            wire(model,env,profile,cfg.dt)
    policy=model.policy
    env.reset()
    env._reset_indices(list(range(len(seeds))),list(seeds))
    obs=env.observation().cpu().numpy()
    traces=[[] for _ in seeds]
    live=np.ones(len(seeds),bool)
    previous=None
    start=time.perf_counter()
    torch.manual_seed(int(seeds[0])+100000)
    try:
        for t in range(round(horizon/cfg.dt)):
            if stochastic and profile.name=='E0' and t%4==0:
                policy.reset_noise(len(seeds))
            with torch.no_grad():
                tensor=policy.obs_to_tensor(obs)[0]
                normal=policy.get_distribution(tensor)
                if profile.name=='E0':
                    action=normal.get_actions(deterministic=not stochastic).cpu().numpy()
                    innovation=action-normal.distribution.mean.cpu().numpy()
                else:
                    action=policy(tensor,deterministic=not stochastic)[0].cpu().numpy()
                    innovation=action-normal.distribution.mean.cpu().numpy()
            nxt,reward,done,info=env.step(action)
            poses=env.pose.cpu().numpy()
            joints=env.q.cpu().numpy()
            for j in np.flatnonzero(live):
                row={k:v for k,v in info[j].items() if k!='terminal_observation'}
                row.update(done24=bool(done[j]),base_pose=poses[j].tolist(),action_vector=action[j].clip(-1,1).tolist(),
                           noise=innovation[j].tolist(),joint=joints[j].tolist(),reward=float(reward[j]))
                traces[j].append(row)
            live &= ~done
            obs=nxt
            if not live.any():
                break
        episodes=[]
        for seed,trace in zip(seeds,traces):
            d=metrics(trace,cfg,seed)
            near=np.asarray([x['ee_distance_m']<=.3 for x in trace])
            speeds=np.asarray([x['base_speed'] for x in trace])
            actions=np.asarray([x['action_vector'] for x in trace])
            joints=np.asarray([x['joint'] for x in trace])
            d.update(near_steps=int(near.sum()),near_speed=float(speeds[near].mean()) if near.any() else None,
                action_change=float(np.linalg.norm(np.diff(actions,axis=0),axis=1).sum()),
                joint_motion=float(np.linalg.norm(np.diff(joints,axis=0),axis=1).sum()),
                fallback=sum(bool(x['reference_diagnostics'].get('continuing_safe_plan',False)) for x in trace),
                near_precedes_violation=bool(d['safe_windows']['0.3']['reached_before_violation'] and d['unsafe']))
            episodes.append(d)
        summary=aggregate(episodes)
        signals=[np.asarray([r['noise'] for r in trace]) for trace in traces]
        acf={}
        for lag in (1,4,8,16):
            centered=[x-x.mean(axis=0) for x in signals if len(x)>lag]
            if centered:
                leading=np.concatenate([x[:-lag] for x in centered])
                trailing=np.concatenate([x[lag:] for x in centered])
                denominator=np.sqrt((leading**2).sum(0)*(trailing**2).sum(0)).clip(1e-12)
                acf[str(lag)]=((leading*trailing).sum(0)/denominator).tolist()
        summary['physical_trace_noise_acf']=acf
        near=summary['safe_windows']['0.3']
        m=near['windows']['0.5'].get('safe',0)
        steps=summary['steps']
        summary.update(safe_half_per_1000=1000*m/steps,entry_per_1000=1000*summary['entry']/steps,
                       grasp_per_1000=1000*summary['grasp']/steps,
                       mean_near_seconds=sum(x['near_steps'] for x in episodes)*cfg.dt/len(episodes),
                       approach_to_entry=(sum(x['entry'] and x['safe_windows']['0.3']['reached_before_violation'] for x in episodes)/near['reached']
                                          if near['reached'] else None),
                       approach_to_violation=(sum(x['near_precedes_violation'] for x in episodes)/near['reached']
                                              if near['reached'] else None),
                       near_mean_speed=float(np.mean([x['near_speed'] for x in episodes if x['near_speed'] is not None]))
                                       if any(x['near_speed'] is not None for x in episodes) else None,
                       mean_joint_motion=float(np.mean([x['joint_motion'] for x in episodes])),
                       mean_action_change=float(np.mean([x['action_change'] for x in episodes])),
                       c2_fallback=sum(x['fallback'] for x in episodes),
                       mean_duration=float(np.mean([x['duration'] for x in episodes])))
        return dict(profile=asdict(profile),summary=summary,episodes=episodes,wall_seconds=time.perf_counter()-start)
    finally:
        env.close()


def diagnostic(keys,seeds,horizon,name,backend='numba'):
    results={}
    for key in keys:
        print(name,key,flush=True)
        results[key]=physical(PROFILES[key],seeds,horizon,backend)
        save(f'{name}.json',dict(horizon=horizon,seeds=list(seeds),backend=backend,results=results))
    return results


def checkpoint_history_test(path,env,model,profile,cfg):
    if profile.name=='E0':
        return dict(uses_v23_checkpoint=True)
    from single_pickplace.training import rng_snapshot,rng_restore
    restored=StablePPO.load(path,env=env,device=model.device)
    if restored.exploration_profile!=asdict(profile):
        raise ValueError('Checkpoint exploration profile mismatch')
    other=restored.policy
    other.history=History(env.num_envs,profile,cfg.dt)
    other.history.restore(restored.exploration_snapshot)
    policy=model.policy
    obs=policy.obs_to_tensor(model._last_obs)[0]
    rng=rng_snapshot()
    snapshot=policy.history.snapshot()
    try:
        with torch.no_grad():
            a,v,l=policy(obs)
            rng_restore(rng)
            aa,vv,ll=other(obs)
            errors={key:float((x-y).abs().max()) for key,x,y in
                    [('action',a,aa),('value',v,vv),('log_prob',l,ll)]}
            if max(errors.values())!=0:
                raise AssertionError(errors)
            before=other.history.mean.copy()
            other(obs,deterministic=True)
            np.testing.assert_array_equal(before,other.history.mean)
        return dict(errors=errors,conditional_state_exact=True,deterministic_retains_state=True,
                    environment_state_restoration=False)
    finally:
        policy.history.restore(snapshot)
        rng_restore(rng)


def smoke(key,backend='numba',device='cpu',budget=4096,tag='cpu',evaluate_gpu=False):
    profile=PROFILES[key]
    if tag=='gpu' and (not device.startswith('cuda') or not torch.cuda.is_available()):
        raise RuntimeError('GPU comparison requires CUDA')
    model,env,cfg=build(profile,64,backend,device,True)
    env.seed(42)
    folder=OUT/tag/key
    folder.mkdir(parents=True,exist_ok=False)
    c2=env.c2_backend
    cb=Capture()
    from runner23 import actor_hash
    initial=actor_hash(model.policy)
    model.exploration_profile=asdict(profile)
    model.c2_backend=c2
    try:
        v25.atomic_save(model,folder)
        if evaluate_gpu:
            result=physical(profile,v25.SEEDS,45.,backend,checkpoint=folder/'checkpoint_0.zip',
                            stochastic=False,device=device)
            save(f'{tag}/{key}/evaluation_0.json',dict(deterministic=result))
        for step in range(4096,budget+1,4096):
            print(tag,key,step,flush=True)
            start=time.perf_counter()
            model.learn(4096,reset_num_timesteps=False,callback=cb)
            elapsed=time.perf_counter()-start
            data=model.component_data
            training=data['ppo']
            profile_record=dict(key=key,profile=asdict(profile),backend=c2,initial_actor_hash=initial,
                 transitions=step,rows=4096,seconds=elapsed,transitions_per_second=4096/elapsed,
                 cpu_arm_seconds=env.profile.get('cpu_arm_s'),consistency=cb.consistency,
                 actor_update=training['actor_update_norm'],critic_update=training['critic_update_norm'],
                 popart=training['critic_fit']['popart_updates'],pcgrad=training['surgery'],
                 mixing=cb.data['normalization'])
            if isinstance(model.policy,ColoredPolicy):
                model.exploration_snapshot=model.policy.history.snapshot()
            v25.atomic_save(model,folder)
            if step==budget:
                profile_record['checkpoint']=checkpoint_history_test(folder/f'checkpoint_{step}.zip',env,model,profile,cfg)
            np.savez_compressed(folder/f'rollout_{step}.npz',**{k:v for k,v in data.items() if isinstance(v,np.ndarray)})
            save(f'{tag}/{key}/summary_{step}.json',profile_record)
            if evaluate_gpu and step in (16384,32768,49152,65536):
                ckpt=folder/f'checkpoint_{step}.zip'
                result={'deterministic':physical(profile,v25.SEEDS,45.,backend,checkpoint=ckpt,
                           stochastic=False,device=device)}
                if step>=49152:
                    result['stochastic']=physical(profile,v25.SEEDS,45.,backend,checkpoint=ckpt,
                         stochastic=True,device=device)
                save(f'{tag}/{key}/evaluation_{step}.json',result)
        return profile_record
    finally:
        env.close()
