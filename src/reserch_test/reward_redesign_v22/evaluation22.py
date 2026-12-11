"""Seed-isolated common physical evaluation and explicit representative selection."""
from pathlib import Path
import numpy as np
import torch
from experiment import env_for, write


def evaluation(model,condition,config,region,sensors,device,seeds,stochastic,spec,output=None,videos=False):
    from single_pickplace.experiment_v20 import episode_metrics
    from single_pickplace.training import rng_snapshot,rng_restore
    from single_pickplace.workflow import rollout
    from learning import score
    previous=rng_snapshot()
    records=[]
    representatives={}
    try:
        for seed in seeds:
            env=env_for(condition,config,region,sensors,1,device,False,spec)
            try:
                env.reset()
                env._reset_indices([0],[seed])
                torch.manual_seed(seed+100000)
                def act(obs,k,_):
                    if stochastic and k%4==0:
                        model.policy.reset_noise(1)
                    return model.predict(obs,deterministic=not stochastic)[0]
                trace=rollout(env,act,env.c.gamma)
                last=trace[-1]
                unsafe=any(bool(r['safety_cost']) for r in trace)
                grasp=any(r['sensor_grasp_ever'] for r in trace)
                safe_grasp=any(r['sensor_grasp_this_step'] and not r['safety_cost'] for r in trace)
                row=dict(seed=seed,reason=last['reason'],unsafe=unsafe,
                    grasp=grasp,valid_moving_grasp=safe_grasp,normal_grasp=any(r['sensor_grasp'] for r in trace),
                    grasp_and_violation=any(r['sensor_grasp_this_step'] and r['safety_cost'] for r in trace),
                    success=last['success'],entry=any(r['current_entry'] for r in trace),
                    ir=any(r['ir_break_detected'] for r in trace),**episode_metrics(trace,env.c))
                speeds=np.asarray([r['base_speed'] for r in trace])
                phases=np.asarray([r['task_phase'] for r in trace])
                row.update(mean_base_speed=float(np.abs(speeds).mean()),
                            yaw_speed=float(np.abs([r['base_angular_velocity'] for r in trace]).mean()),
                            speed_pregrasp=float(np.abs(speeds[phases<2]).mean()) if (phases<2).any() else None,
                            speed_after_grasp=float(np.abs(speeds[phases>=2]).mean()) if (phases>=2).any() else None,
                            speed_before_violation=float(abs(speeds[-2])) if unsafe and len(trace)>1 else None,
                            reward_components={k:float(sum(r['reward_components'][k] for r in trace))
                                               for k in trace[0]['reward_components']})
                row['score']=float(score(row))
                records.append(row)
                eligible=dict(closest=-row['ee_min'],entry=float(row['entry']) if row['entry'] else None,
                    moving_grasp=float(safe_grasp) if safe_grasp else None,
                    transport=float(row['success']) if row['success'] else None,
                    violation=float(unsafe) if unsafe else None,stopped=row['stop_fraction'] if row['stop_fraction']>=.5 else None)
                if output:
                    for label,value in eligible.items():
                        if value is not None and (label not in representatives or value>representatives[label][0]):
                            representatives[label]=value,seed,trace
            finally:
                env.close()
    finally:
        rng_restore(previous)
    if output:
        output.mkdir(parents=True,exist_ok=True)
        labels=('closest','entry','moving_grasp','transport','violation','stopped')
        write(output/'manifest.json',{k:dict(seed=representatives[k][1],status='recorded') if k in representatives
                                      else dict(status='not_observed') for k in labels})
        for label,(_,seed,trace) in representatives.items():
            write(output/f'{label}.json',dict(seed=seed,steps=model.num_timesteps,trace=trace))
        if videos:
            from notebook_workflow import video_settings
            from single_pickplace.diagnostics_v20 import video
            with video_settings():
                video({'traces':{k:v[2] for k,v in representatives.items()}},config,output,
                      label=f'{condition} at {model.num_timesteps} transitions')
    return records
