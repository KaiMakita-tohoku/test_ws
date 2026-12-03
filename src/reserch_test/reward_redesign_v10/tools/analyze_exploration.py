"""Compare saved rollout summaries with deterministic replay diagnostics."""
import gzip
import json
from pathlib import Path
import sys
import numpy as np
from check import ROOT

run=Path(sys.argv[1])
def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]
def average(values):
    return np.asarray(values,dtype=float).mean(0).tolist()
def describe(values):
    x=np.asarray(values,dtype=float)
    return dict(n=len(x),mean=float(x.mean()),std=float(x.std()),
                quantiles=np.quantile(x,[.05,.25,.5,.75,.95]).tolist()) if len(x) else dict(n=0)

result={}
for mode in ('R9a','R9b_entry_07','R9c_entry_07'):
    root=run/mode
    updates=jsonl(root/'ppo_updates.jsonl')
    adv=jsonl(root/'value_advantage.jsonl')
    stability=jsonl(root/'stability_updates.jsonl')
    training=jsonl(root/'transport_rollouts.jsonl')
    with gzip.open(ROOT/f'v9_replay_{mode}.json.gz','rt') as stream:
        replay=json.load(stream)['traces']
    keys=('entropy_loss','approx_kl','clip_fraction','explained_variance','value_loss','std')
    def lag(trace):
        commands=np.asarray([r['action'] for r in trace])
        return [float(np.corrcoef(x[:-1],x[1:])[0,1])
                if len(x)>2 and x[:-1].std()>1e-7 and x[1:].std()>1e-7 else None for x in commands.T]
    lags=np.asarray([[np.nan if a is None else a for a in lag(t)] for t in replay])
    collision_window=[r['replay_gae'] for t in replay if t[-1]['reason']=='body_collision' for r in t[-20:]]
    safe=[r['replay_gae'] for t in replay for i,r in enumerate(t)
          if i and r['lidar_clearance_m']>=.07 and r['ee_distance_m']<t[i-1]['ee_distance_m']
          and r['reason']=='running']
    flat=[r for t in replay for r in t]
    result[mode]=dict(training_updates=len(updates),training_last={k:updates[-1]['metrics']['train/'+k] for k in keys},
        training_means={k:average([u['metrics']['train/'+k] for u in updates]) for k in keys},
        optimizer_steps=sum(x['optimizer_steps'] for x in stability),
        training_positive_advantage_fraction=describe([a['positive_advantage_fraction'] for a in adv]),
        training_advantage_quantile_means=average([a['advantage_quantiles'] for a in adv]),
        training_action_mean_by_advantage_sign={
            k:average([a[k] for a in adv if a[k] is not None])
            for k in ('positive_advantage_action_mean','nonpositive_advantage_action_mean')},
        training_last8_ee_positive=sum(a['reward_sign_totals']['ee']['positive'] for a in training[-8:]),
        training_last8_ee_negative=sum(a['reward_sign_totals']['ee']['negative'] for a in training[-8:]),
        replay_policy_mean=average([r['policy_mean'] for r in flat]),
        replay_gaussian_std=average([r['policy_std'] for r in flat]),
        replay_mean_std=np.asarray([r['policy_mean'] for r in flat]).std(0).tolist(),
        replay_action_saturation=(np.abs([r['action'] for r in flat])>=.999).mean(0).tolist(),
        replay_action_lag1=[float(np.nanmean(lags[:,i])) if np.isfinite(lags[:,i]).any() else None for i in range(5)],
        replay_joint_speed_abs=average(np.abs([r['qd'] for r in flat])),
        replay_arm_action_delta_abs=average(np.concatenate([np.abs(np.diff([r['action'][2:] for r in t],axis=0)) for t in replay])),
        replay_base_speed_abs=average([abs(r['base_speed']) for r in flat]),
        replay_yaw_rate_abs=average([abs(r['base_angular_velocity']) for r in flat]),
        replay_collision_pre2s_gae=describe(collision_window),
        replay_clear_approach_gae=describe(safe),
        replay_gae=describe([r['replay_gae'] for r in flat]))
(ROOT/'exploration_metrics.json').write_text(json.dumps(result,indent=2))
