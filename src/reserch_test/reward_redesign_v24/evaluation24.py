"""Batched common-seed exploration. Physical episodes are cut at their first end."""
import numpy as np
import torch
from runner24 import HERE,V23,SPEC,env_for,load,autocorrelation,write

def safe_windows(trace):
    time=np.asarray([r['duration_s'] for r in trace])
    distance=np.asarray([r['ee_distance_m'] for r in trace])
    unsafe=np.asarray([bool(r['safety_cost']) for r in trace])
    violation=np.flatnonzero(unsafe)
    first=violation[0] if len(violation) else len(trace)
    out={}
    for threshold in (.30,.15,.10):
        indices=np.flatnonzero(distance[:first]<=threshold)
        if not len(indices):
            out[str(threshold)]=dict(reached_before_violation=False)
            continue
        t=time[indices[0]]
        duration=float((time[first] if first<len(trace) else time[-1])-t)
        out[str(threshold)]=dict(reached_before_violation=True,entry_time=float(t),safe_seconds=duration,
            to_violation=duration if len(violation) else None,until_episode_end=not len(violation) and trace[-1]['done24'],
            windows={str(w):('safe' if duration+1e-9>=w and not (len(violation) and duration<=w)
                     else 'violation' if len(violation) else 'censored') for w in (.5,1.,2.)})
    return out

def evaluate_policy(model, exp, seeds, stochastic, cfg=None,region=None,sensors=None,device='cpu',
                    horizon=None, details=False):
    if cfg is None:
        _,cfg,region,sensors,_=load()
    from single_pickplace.experiment_v20 import episode_metrics
    from single_pickplace.training import rng_snapshot,rng_restore
    prev=rng_snapshot()
    env=env_for('V22-D',cfg,region,sensors,len(seeds),device,False,SPEC)
    traces=[[] for _ in seeds]
    live=np.ones(len(seeds),dtype=bool)
    try:
        env.reset()
        env._reset_indices(list(range(len(seeds))),list(seeds))
        # Paired batched seeds. This is a policy rerun, not the old evaluation RNG stream.
        torch.manual_seed(int(seeds[0])+100000)
        obs=env.observation().cpu().numpy()
        for tick in range(int(np.ceil((horizon or cfg.duration)/cfg.dt))):
            if stochastic and tick%exp['period']==0:
                model.policy.reset_noise(len(seeds))
            with torch.no_grad():
                tensor=model.policy.obs_to_tensor(obs)[0]
                distribution=model.policy.get_distribution(tensor)
                mu=distribution.distribution.mean.cpu().numpy()
                std=distribution.distribution.stddev.cpu().numpy()
                raw=distribution.get_actions(deterministic=not stochastic).cpu().numpy()
            action=np.tanh(raw) if exp['bounded'] else raw.clip(-1,1)
            prior_pose=env.pose.cpu().tolist() if details else None
            next_obs,reward,done,infos=env.step(action)
            for lane in np.flatnonzero(live):
                info=infos[lane]
                row={k:v for k,v in info.items() if k!='terminal_observation'}
                pose=info.get('base_pose',env.pose[lane].cpu().tolist())
                row.update(reward=float(reward[lane]),action_vector=action[lane].tolist(),
                    drive_command=float(action[lane,0]),latent=raw[lane].tolist(),latent_mean=mu[lane].tolist(),
                    latent_std=std[lane].tolist(),base_pose=pose,done24=bool(done[lane]),
                    forward_mps_command=float(cfg.max_speed*(action[lane,0]+1)/2))
                if details:
                    row['observation24']=obs[lane].tolist()
                    row['pre_step_base_pose']=prior_pose[lane]
                traces[lane].append(row)
            live &= ~done
            obs=next_obs
            if not live.any(): break
    finally:
        env.close()
        rng_restore(prev)
    rows=[]
    for seed,trace in zip(seeds,traces):
        last=trace[-1]
        base=episode_metrics(trace,cfg)
        speed=np.asarray([r['base_speed'] for r in trace])
        yaw=np.asarray([r['base_angular_velocity'] for r in trace])
        actions=np.asarray([r['action_vector'] for r in trace])
        latent=np.asarray([r['latent'] for r in trace])
        noise=latent-np.asarray([r['latent_mean'] for r in trace])
        dt=np.diff([0.,*[r['duration_s'] for r in trace]])
        base.update(seed=seed,reason=last['reason'] if last['done24'] else 'horizon',
             unsafe=any(r['safety_cost'] for r in trace),success=bool(last['success']),
             valid_moving_grasp=any(r['sensor_grasp_this_step'] and not r['safety_cost'] for r in trace),
             entry=any(r['current_entry'] for r in trace),ir=any(r['ir_break_detected'] for r in trace),
             mean_base_speed=float(np.abs(speed)@dt/dt.sum()),mean_yaw=float(np.abs(yaw)@dt/dt.sum()),
             completely_still=float(dt[(np.abs(speed)<.01)&(np.abs(yaw)<.01)].sum()/dt.sum()),
             zero_command=float((actions[:,0]==-1).mean()),latent_stop=float((latent[:,0]<=-1).mean()),
             tails=float((abs(actions)>=.99).mean()),applied_mean=actions.mean(0).tolist(),
             fallback=float(np.mean([r['reference_diagnostics'].get('continuing_safe_plan',False) for r in trace])),
             applied_std=actions.std(0).tolist(),action_change=float(np.abs(np.diff(actions,axis=0)).mean()) if len(actions)>1 else None,
             safe_windows=safe_windows(trace),
             autocorrelation={k:{str(l):autocorrelation(v[:,None],np.zeros((len(v),1)),l)
                                      for l in (1,4,8,16) if l<len(v)}
                              for k,v in [('latent_noise',noise),('applied',actions)]})
        if details:
            base['trace']=trace
        rows.append(base)
    return rows
