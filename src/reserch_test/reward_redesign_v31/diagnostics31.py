"""Read-only rollout diagnostics."""
import csv
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from runner31 import base, OUT, SEEDS, INDEPENDENT, write

HEADS=('Approach','Grasp','Transport','Safety/Time')


def table(path,rows,fields=None):
    fields=fields or list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def stats(values):
    return [float(x) for x in np.quantile(values,[.05,.5,.95])] if len(values) else None


def probes(model,d,folder,prior_checkpoint=None):
    count=len(d['actions'].reshape(-1,5))
    cohort={'all':np.ones(count,dtype=bool), '30cm':d['distance'].ravel()<=.3,
            '15cm':d['distance'].ravel()<=.15,'10cm':d['distance'].ravel()<=.10,'held':d['held'].ravel()}
    rows=[]
    t=model.num_timesteps
    for label,mask in cohort.items():
        y=d['head_returns'].reshape(-1,4)[mask]
        pre=d['head_values'].reshape(-1,4)[mask]
        post=d['head_post_values'].reshape(-1,4)[mask]
        for i,h in enumerate(HEADS):
            residual=y[:,i]-post[:,i]
            var=float(y[:,i].var()) if len(y) else 0.
            pref_var=float(np.var(y[:,i]-pre[:,i])) if len(y) else 0.
            rows.append(dict(timestep=t,cohort=label,head=h,n=len(y),target_variance=var if len(y) else None,
                ev_pre=1-pref_var/var if var>1e-12 else None,ev_post=1-float(residual.var())/var if var>1e-12 else None,
                value_mse=float(np.mean(residual**2)) if len(y) else None,
                td_quantiles=stats(d['td'].reshape(-1,4)[mask,i]),return_quantiles=stats(y[:,i]),
                advantage_quantiles=stats(d['advantages'].reshape(-1,4)[mask,i]),
                mixed_advantage_quantiles=stats(d['mixed_heads'].reshape(-1,4)[mask,i]),
                value_loss_last_epoch=d['ppo']['critic_fit']['epoch_loss'][-1][i],popart_mean=d['ppo']['critic_fit']['mean'][i],popart_std=d['ppo']['critic_fit']['scale'][i],
                effective_mix=float(d['normalization']['alpha'][i]*d['normalization']['reliability'][i]),
                reliability=d['normalization']['reliability'][i],
                independent_positive_episodes=(d['normalization']['independent_event_episodes'][i-1] if i in (1,2) else None),
                moving_grasp=int(d['moving_grasp'].ravel()[mask].sum()),success=int(d['success'].ravel()[mask].sum())))
    table(folder/f'critic_{t}.csv',rows)
    grad=[]
    for i,h in enumerate(HEADS):
        for j,g in enumerate(HEADS):
            grad.append(dict(timestep=t,head=h,other=g,normal_entry_steps=int(d['entry'].sum()),
               raw_probe_norm=d['gradient']['norm'][i],raw_probe_cos=d['gradient']['cosine'][i][j],mixed_norm=float(d['projection_before'][:,i].mean()),projected_norm=float(d['projection_after'][:,i].mean()),
               before_cos=float(d['projection_before_cosine'][:,i,j].mean()),after_cos=float(d['projection_after_cosine'][:,i,j].mean()),
               projected_batches=d['ppo']['surgery']['batches_changed'],merged_norm=float(d['projection_merged'].mean()),
               adam_update_norm=float(d['projection_adam_update_norm'].mean()),actor_update_norm=d['ppo']['actor_update_norm']))
    table(folder/f'gradient_{t}.csv',grad)
    idx=np.argwhere(d['entry'] | d['moving_grasp'] | d['success'])
    events=[]
    for k,lane in idx:
        window=[]
        for s in range(max(0,k-2),min(len(d['actions']),k+3)):
            if s<k and np.any(d['done'][s:k,lane]) or s>k and np.any(d['done'][k:s,lane]):
                continue
            row={key:np.asarray(d[key][s,lane]).tolist() for key in ('observations','actions','clipped_actions','actor_mean',
                 'actor_std','log_probs','head_rewards','head_values','head_post_values','advantages','normalized_heads',
                 'mixed_heads','c2','c2_plan','q','qd','qdd','c2_remaining','entry','moving_grasp','success','speed','held','reason')}
            position=int(lane)*len(d['actions'])+int(s)
            membership=d['minibatch_indices']==position
            row['minibatch_ratios']=d['minibatch_ratio'][membership].tolist()
            row['minibatch_clip_active']=d['minibatch_clip_active'][membership].tolist()
            window.append(dict(step=int(s),**row))
        events.append(dict(transition=t-count+int(k)*model.n_envs+int(lane)+1,step=int(k),lane=int(lane),window=window))
    write(folder/f'events_{t}.json',dict(events=events,window_scope='rollout-local, does not cross done'))
    old=d['log_probs'].ravel()
    obs=model.policy.obs_to_tensor(d['observations'].reshape(-1,147))[0]
    actions=torch.as_tensor(d['actions'].reshape(-1,5),device=model.device)
    with torch.no_grad():
        post=model.policy.get_distribution(obs).log_prob(actions).cpu().numpy()
    ratio=np.exp(post-old)
    keep=folder/f'event_likelihood_{t}.csv'
    ret=[]
    for event,(k,lane) in zip(events,idx):
        pos=int(k)*model.n_envs+int(lane)
        ret.append(dict(event_transition=event['transition'],checkpoint=t,old_log_prob=float(old[pos]),
                        checkpoint_log_prob=float(post[pos]),ratio=float(ratio[pos]),outside_clip=bool(abs(ratio[pos]-1)>.2),
                        distribution='state-dependent marginal Gaussian; rollout exploration matrix not conditioned'))
    table(keep,ret,('event_transition','checkpoint','old_log_prob','checkpoint_log_prob','ratio','outside_clip','distribution'))
    if prior_checkpoint:
        from single_pickplace.training import rng_snapshot,rng_restore
        state=rng_snapshot()
        try:
            reference=base.StablePPO.load(prior_checkpoint,device=model.device)
        finally:
            rng_restore(state)
        with torch.no_grad():
            pre=reference.policy.get_distribution(obs).log_prob(actions).cpu().numpy()
        delta=float(np.max(np.abs(pre-old)))
        assert delta<3e-5,delta
    else:
        delta=None
    return write(folder/f'validation_{t}.json',dict(pre_update_log_prob_max_error=delta,
        pre_update_ratio_max_error=float(np.max(abs(np.expm1(pre-old)))) if prior_checkpoint else None,
        events=len(events),finite_ppo=bool(np.isfinite(ratio).all()),n=count,
        fallback=float(d['fallback'].mean()),base_saturation=float((abs(d['actions'][...,:2])>=1).mean()),
        forward_mean=float(d['actor_mean'][...,0].mean()),forward_variance=float(np.square(d['actor_std'][...,0]).mean()),
        average_speed=float(d['speed'].mean()),stopped=float((abs(d['speed'])<.01).mean()),
        reasons=dict(Counter(d['reason'][d['done']].tolist()))))


def evaluate(model,env,cfg,r,s,folder,independent=False,stochastic=False):
    from single_pickplace.training import rng_snapshot,rng_restore
    t=model.num_timesteps
    state=rng_snapshot()
    dist=model.policy.action_dist
    mats={k:getattr(dist,k).clone() for k in ('exploration_mat','exploration_matrices') if hasattr(dist,k)}
    training=model.policy.training
    seeds=INDEPENDENT if independent else SEEDS
    try:
        episodes=base.evaluate(model,'V25-A',list(seeds),stochastic,cfg,r,s,device=str(model.device),detailed=True)
    finally:
        for k,v in mats.items():
            setattr(dist,k,v)
        model.policy.set_training_mode(training)
        rng_restore(state)
    mode=('independent' if independent else 'common')+('_stochastic' if stochastic else '_deterministic')
    for episode in episodes:
        trace=episode.pop('trace')
        episode['steps']=len(trace)
        held=[x for x in trace if x['sensor_grasp']]
        first_near=next((i for i,x in enumerate(trace) if x['ee_distance_m']<=.3 and not x['safety_cost']),len(trace))
        retreat=any(x['ee_distance_m']>.3 for x in trace[first_near+1:])
        grasp=next((x for x in trace if x['sensor_grasp_this_step'] and not x['safety_cost']),None)
        episode.update(held_seconds=sum(x['step_elapsed'] for x in held),
                       held_distance_m=sum(abs(x['base_speed'])*x['step_elapsed'] for x in held),
                       held_mean_speed=float(np.mean([x['base_speed'] for x in held])) if held else None,
                       grasp_speed=grasp['base_speed'] if grasp else None,
                       safe_departure=bool(retreat and not episode['unsafe']),
                       saturation=float(np.mean([np.any(np.abs(x['raw_action'][:2])>=1) for x in trace])),
                       fallback=float(np.mean([x['reference_diagnostics'].get('continuing_safe_plan',False) for x in trace])))
    return write(folder/f'evaluation_{t}_{mode}.json',episodes)


def retention(model,folder,all_events=False):
    t=model.num_timesteps
    rows=[]
    paths=sorted(folder.glob('events_*.json')) if all_events else [
        folder/f'events_{t-model.n_envs*model.n_steps}.json',folder/f'events_{t}.json']
    for file in paths:
        if not file.exists():
            continue
        events=base.read(file)['events']
        if not events:
            continue
        data=[next(row for row in event['window'] if row['step']==event['step']) for event in events]
        obs=model.policy.obs_to_tensor(np.array([r['observations'] for r in data],np.float32))[0]
        action=torch.as_tensor([r['actions'] for r in data],device=model.device)
        with torch.no_grad():
            logp=model.policy.get_distribution(obs).log_prob(action).cpu().numpy()
        for event,row,new in zip(events,data,logp):
            rows.append(dict(event_transition=event['transition'],checkpoint=t,old_log_prob=row['log_probs'],
                             checkpoint_log_prob=float(new),change=float(new-row['log_probs']),
                             entry=row['entry'],moving_grasp=row['moving_grasp'],success=row['success'],
                             likelihood='state-dependent Gaussian marginal'))
    table(folder/f'retention_{t}.csv',rows,('event_transition','checkpoint','old_log_prob','checkpoint_log_prob',
                                           'change','entry','moving_grasp','success','likelihood'))
    return rows


def artificial_event():
    from runner31 import setup, Capture
    m,e,c,*_=setup(n=1,steps=64)
    try:
        e.reset()
        e._reset_indices([0],[4242])
        _,_,_,ee,yaw,_=e.state()
        g=e.geometry
        e.object_xy[:]=ee+g.rotate(g.tensor([[c.finger_length/2+.5*c.object_size[0]+.003,0.]]),yaw)
        e.object_yaw[:]=yaw
        e.velocity[0,0]=max(.3,c.minimum_grasp_speed+.05)
        m._last_obs=e.observation().cpu().numpy()
        action=np.zeros((1,5),np.float32)
        action[:,2:]=(2*(e.u-e.lower)/(e.upper-e.lower)-1).numpy()
        cb=Capture()
        cb.init_callback(m)
        cb._on_rollout_start()
        with torch.no_grad():
            dist=m.policy.get_distribution(m.policy.obs_to_tensor(m._last_obs)[0])
            logp=dist.log_prob(torch.as_tensor(action))[0].item()
        nxt,reward,done,infos=e.step(action)
        cb.locals=dict(infos=infos,new_obs=nxt,rewards=reward,dones=done)
        cb._on_step()
        row=cb.rows[0]
        assert row['moving_grasp'][0] and row['entry'][0]
        return write(OUT/'success_event_diagnostics.json',dict(
            source='artificial event fixture; no training or replay',entry=True,moving_grasp=True,
            observation=m._last_obs[0].tolist(),raw_action=action[0].tolist(),executed_action=action[0].tolist(),log_prob=logp,
            **{k:np.asarray(row[k][0]).tolist() for k in ('actor_mean','actor_std','head_rewards','head_values',
                  'c2','q','qd','qdd','speed','held','reason')},
            advantage=None,minibatch_ratio=None,retention='not estimated for artificial fixture'))
    finally:
        e.close()


def summarize_evaluation(path):
    episodes=base.read(path)
    n=len(episodes)
    windows=[r['safe_windows'] for r in episodes]
    counts={key:sum(bool(r[key]) for r in episodes) for key in ('entry','ir','valid_moving_grasp','success','unsafe','safe_departure')}
    reaches={f'reach_{k}':sum(bool(w[k]['reached_before_violation']) for w in windows) for k in ('0.3','0.15','0.1')}
    safe={f'safe_{duration}':sum(w['0.3'].get('windows',{}).get(duration)=='safe' for w in windows) for duration in ('0.5','1.0','2.0')}
    reason=Counter(r['reason'] for r in episodes)
    results=dict(file=path.name,n=n,mean_min_ee_m=float(np.mean([r['ee_min'] for r in episodes])),
                 mean_speed=float(np.mean([r['speed'] for r in episodes])),stop_fraction=float(np.mean([r['stop_fraction'] for r in episodes])),
                 fallback=float(np.mean([r['fallback'] for r in episodes])),reasons=dict(reason),**counts,**reaches,**safe)
    stages=[('reach30','entry',lambda e:e['safe_windows']['0.3']['reached_before_violation'],lambda e:e['entry']),
            ('entry','moving_grasp',lambda e:e['entry'],lambda e:e['valid_moving_grasp']),
            ('moving_grasp','transport',lambda e:e['valid_moving_grasp'],lambda e:e['success'])]
    funnel=[]
    for a,b,p,q in stages:
        denom=sum(p(r) for r in episodes)
        num=sum(p(r) and q(r) for r in episodes)
        funnel.append(dict(file=path.name,unit='episode',given=a,outcome=b,numerator=num,denominator=denom,
                           rate=num/denom if denom else None))
    return results,funnel
