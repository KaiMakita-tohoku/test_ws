"""Four independently initialized learners and isolated paired evaluation."""
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from .experiment_logs import append_jsonl
from .integration_v15 import settings, SEEDS
from .reward_v20 import BroadPhaseEnv
from .state import dump
from .training import make_model, model_hash, rng_restore, rng_snapshot
from .workflow import rollout

CONDITIONS={'V20-A':(False,'velocity'),'V20-B':(True,'velocity'),
            'V20-C':(False,'angle'),'V20-D':(True,'angle')}
KAPPA=30
GAMMA=.995


def environment(config,region,sensors,n,device,broad=False,arm_mode='velocity',training=False,
                gamma=GAMMA,kappa=KAPPA):
    _,reward,_,_,_=settings('V15-B')
    config=replace(config,gamma=gamma,learning_rate=1e-4,n_epochs=3,batch_size=64,clip_range=.2)
    return BroadPhaseEnv(config,n,device,region,reward,sensors,broad=broad,arm_mode=arm_mode,kappa=kappa,
        cost_options=None,capture_trace=True,settle_failure_time=True,auto_reset=training,
        evaluation=not training,seed=42)


def episode_metrics(trace,config):
    distances=np.array([t['ee_distance_m'] for t in trace])
    closest=int(distances.argmin())
    position=np.array([t['base_pose'][:2] for t in trace])
    obj=np.array(trace[0]['object_sensor_xy'])
    world=np.array([t['ee_xyz'][:2] for t in trace])
    t=np.array([r['duration_s'] for r in trace])
    ee_speed=np.linalg.norm(np.diff(world,axis=0),axis=1)/np.diff(t) if len(t)>1 else np.array([])
    phases=[r['task_phase'] for r in trace]
    closing=next((i for i,r in enumerate(trace) if r['sensor_grasp_this_step']),None)
    held=np.array([bool(r['sensor_grasp']) for r in trace])
    dt=np.diff(t,prepend=0.)
    base=np.array([abs(r['base_speed']) for r in trace])
    headings=np.unwrap(np.arctan2(position[:,1]-obj[1],position[:,0]-obj[0]))
    local=np.array([r['action_adapter']['actual_ee'][:2] for r in trace])
    return dict(duration=float(t[-1]),ee_min=float(distances[closest]),
        grasp_min=min(r['grasp_distance_m'] for r in trace),departed=float(distances[-1]-distances[closest]),
        near={str(x):bool(distances[closest]<=x) for x in (.3,.15,.1)},
        closest_relative_xy=trace[closest]['grasp_relative_xy'],
        closest_front=trace[closest]['object_in_front'],
        speed_max=float(base.max()),stop_fraction=float(dt[base<.01].sum()/dt.sum()),
        base_distance=trace[-1]['path_length_m'],ee_relative_distance=float(np.linalg.norm(local,axis=1)@dt),
        orbit_turns=float(abs(headings[-1]-headings[0])/(2*np.pi)),
        orbit_absolute_turns=float(np.abs(np.diff(headings)).sum()/(2*np.pi)),
        ik_saturation=float(np.mean([r['action_adapter'].get('speed_saturated',False) for r in trace])),
        min_lidar_m=min(r['lidar_clearance_m'] for r in trace),
        collision_parts=trace[-1]['collision_parts'],
        hold_seconds=float(dt[held].sum()),
        grasp_speed=None if closing is None else trace[closing]['grasp_speed_m_s'],
        grasp_yaw_rate=None if closing is None else trace[closing]['base_angular_velocity'],
        grasp_world_ee_speed=None if closing is None or closing==0 else float(ee_speed[closing-1]),
        post_grasp_distance=None if closing is None else trace[-1]['path_length_m']-trace[closing]['path_length_m'],
        post_grasp_goal_progress=None if closing is None else
            trace[closing]['transport_distance_m']-trace[-1]['transport_distance_m'],
        phase_transitions=int(np.count_nonzero(np.diff(phases))),
        max_arm_projection=float(np.mean([r['reference_diagnostics'].get('goal_projection_scale',1.)<.999
                                          for r in trace])))

def evaluation(model,config,region,sensors,name,device,stochastic=False,*,seeds=SEEDS,representative=None):
    saved=rng_snapshot()
    records=[]
    best=None
    try:
        for seed in seeds:
            env=environment(config,region,sensors,1,device,*CONDITIONS[name])
            try:
                env._reset_indices([0],[seed])
                torch.manual_seed(seed+100000)
                def action(obs,k,_):
                    if stochastic and k%4==0:
                        model.policy.reset_noise(1)
                    return model.predict(obs,deterministic=not stochastic)[0]
                trace=rollout(env,action,env.c.gamma)
                row=trace[-1]
                records.append(dict(seed=seed,reason=row['reason'],success=row['success'],
                    grasp=any(t['sensor_grasp_ever'] for t in trace),
                    entry=any(t['current_entry'] for t in trace),ir=any(t['ir_break_detected'] for t in trace),
                    **episode_metrics(trace,config),
                    base_speed=float(np.mean([abs(t['base_speed']) for t in trace])),
                    fallback=float(np.mean([t['reference_diagnostics'].get('reference_fallback',t['reference_diagnostics'].get('continuing_safe_plan',False)) for t in trace])),
                    phase_seconds=np.sum([t['phase_seconds'] for t in trace],axis=0).tolist(),
                    discounted_return=trace[0]['discounted_return_to_go'],
                    components={k:sum(t['reward_components'][k] for t in trace) for k in env.reward_names}))
                if representative is not None:
                    score=(int(row['success']),int(row['sensor_grasp_ever']),-records[-1]['ee_min'])
                    if best is None or score>best[0]:
                        best=(score,trace,seed)

            finally:
                env.close()
    finally:
        rng_restore(saved)
    if best is not None:
        dump(representative,dict(seed=best[2],trace=best[1],stochastic=stochastic))
    return records


def export_evaluation_artifacts(directory,config):
    import json
    from matplotlib import pyplot as plt
    from .diagnostics_v20 import video
    checkpoints=[]
    for path in directory.glob('evaluation_*.json'):
        if path.stem.split('_')[-1].isdigit():
            data=json.loads(path.read_text())
            checkpoints.append((int(path.stem.split('_')[-1]),
                np.mean([row['success'] for row in data]),np.mean([row['ee_min'] for row in data])))
    if checkpoints:
        x,success,distance=zip(*sorted(checkpoints))
        fig,ax=plt.subplots(2,1,sharex=True)
        ax[0].plot(x,success,'.-')
        ax[0].set_ylabel('Success rate')
        ax[1].plot(x,distance,'.-')
        ax[1].set(xlabel='Environment transitions',ylabel='EE minimum (m)')
        fig.tight_layout()
        fig.savefig(directory/'evaluation_progress.png')
        plt.close(fig)
    path=directory/'final_representative.json'
    if path.is_file():
        trace=json.loads(path.read_text())['trace']
        video(dict(traces={'trained_policy':trace}),config,directory,label='Trained policy')


class Diagnostics(BaseCallback):
    def _on_rollout_start(self):
        self.rows=[]
        self.raw_actions=[]

    def _on_step(self):
        self.raw_actions.append(np.array(self.locals['actions'],copy=True))
        self.rows.append([dict(phase=i['task_phase'],ee=i['ee_distance_m'],
            entry=i['current_entry'],ir=i['ir_break_detected'],grasp=i['sensor_grasp_this_step'],
            reason=i['reason'],cost=i['safety_cost']) for i in self.locals['infos']])
        return True

    def receipt(self):
        model=self.model
        shape=(len(self.rows),len(self.rows[0]))
        def rollout_order(array):
            array=np.asarray(array)
            return array if array.shape==shape else array.reshape(shape[::-1]).T
        saved=np.asarray(model.rollout_buffer.actions)
        reconstructed=saved if saved.ndim==3 else saved.reshape(shape[1],shape[0],-1).transpose(1,0,2)
        np.testing.assert_array_equal(reconstructed, np.asarray(self.raw_actions))
        with torch.no_grad():
            obs=model.policy.obs_to_tensor(model.rollout_buffer.observations)[0]
            actions=torch.as_tensor(saved,device=model.device)
            _,lp,_=model.policy.evaluate_actions(obs,actions)
            old_lp=torch.as_tensor(model.rollout_buffer.log_probs.reshape(-1),device=model.device)
            ratio=(lp-old_lp).exp()
            assert ratio.isfinite().all()
            ratios=dict(mean=float(ratio.mean()),min=float(ratio.min()),max=float(ratio.max()))
        reward=rollout_order(model.rollout_buffer.advantages)
        values=rollout_order(model.rollout_buffer.values)
        data=getattr(model,'rollout_cost',None)
        cost=data['advantages'] if data is not None else np.zeros_like(reward)
        combined=data['combined'] if data is not None else reward
        multiplier=model.constraint_update['multiplier_used'] if data is not None else 0.
        # This is a rollout-normalized diagnostic; actual PPO uses minibatch normalization.
        normalized=(combined-combined.mean())/(combined.std()+1e-8)
        events=[]
        for k,lanes in enumerate(self.rows):
            for lane,row in enumerate(lanes):
                if row['ee']<=.30 or row['entry'] or row['ir'] or row['grasp'] or row['cost']:
                    events.append(dict(step=k,lane=lane,**row,reward=float(reward[k,lane]),
                        cost_advantage=float(cost[k,lane]),weighted_cost=float(multiplier*cost[k,lane]),
                        combined=float(combined[k,lane]),rollout_normalized=float(normalized[k,lane]),
                        reward_value=float(values[k,lane]),
                        cost_value=float(data['values'][k,lane]) if data is not None else None))
        phases=np.asarray([[row['phase'] for row in t] for t in self.rows])
        return dict(steps=model.num_timesteps,events=events,raw_actor_buffer_match=True,post_update_ppo_ratio=ratios,
            phase_means={str(k):dict(count=int(np.sum(phases==k)),
                reward=float(reward[phases==k].mean()),cost=float(cost[phases==k].mean()))
                for k in range(4) if (phases==k).any()},
            optimizer={k:float(v) if np.isfinite(v) else None for k,v in model.logger.name_to_value.items()
                if k.startswith('train/') and np.isscalar(v)},
            constraint=getattr(model,'constraint_update',None))


def train(config,region,sensors,out,names,device,smoke=False,resume=None,target=65536):
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    receipts={}
    config=replace(config,duration=.4) if smoke else config
    steps=4 if smoke else 64
    for name in names:
        directory=out/name
        directory.mkdir(exist_ok=False)
        env=environment(config,region,sensors,64,device,*CONDITIONS[name],training=True)
        try:
            learner=PPO
            model=(learner.load(resume,env=env,device=device) if resume else
                   make_model(env,env.c,42,device,rollout_steps=steps,sde_freq=4))
            if resume and getattr(model,'v20_condition',None)!=name:
                raise ValueError('Checkpoint must belong to the same v20 condition')
            model.v20_condition=name
            initial=model_hash(model)
            callback=Diagnostics()
            if not smoke and not resume:
                dump(directory/'evaluation_0.json',evaluation(model,config,region,sensors,name,device))
            goal=512 if smoke else target
            if goal<=model.num_timesteps or (goal-model.num_timesteps)%(steps*64):
                raise ValueError('Target must advance an integer number of rollouts')
            while model.num_timesteps<goal:
                model.learn(steps*64,callback=callback,reset_num_timesteps=False)
                append_jsonl(directory/'updates.jsonl',callback.receipt())
                position=model.num_timesteps
                if not smoke and position in (16384,32768,65536,262144,1048576):
                    representative=directory/'final_representative.json' if position==goal else None
                    dump(directory/f'evaluation_{position}.json',
                         evaluation(model,config,region,sensors,name,device,representative=representative))
            checkpoint=directory/'model.zip'
            model.save(checkpoint)
            receipt=dict(initial=initial,steps=model.num_timesteps,epochs=model._n_updates,
                         dims=model.observation_space.shape[0],kappa=KAPPA,gamma=GAMMA,multiplier=getattr(model,'multiplier',None))
            if smoke:
                model=learner.load(checkpoint,env=env,device=device)
                before=model_hash(model)
                model.learn(steps*64,callback=callback,reset_num_timesteps=False)
                assert model.num_timesteps==768 and before!=model_hash(model)
                receipt['restored_steps']=model.num_timesteps
            else:
                dump(directory/'evaluation_final_stochastic.json',
                     evaluation(model,config,region,sensors,name,device,True))
                export_evaluation_artifacts(directory,config)
            receipts[name]=receipt
            dump(out/'cpu_smoke.json' if smoke else out/'receipts.json',receipts)
        finally:
            env.close()
    if not resume:
        assert len({v['initial'] for v in receipts.values()})==1,receipts
    return receipts
