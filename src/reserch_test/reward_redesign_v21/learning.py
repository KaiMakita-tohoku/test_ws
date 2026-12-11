"""PPO objective and trial-local checkpointing."""
import os
import time
from pathlib import Path

import numpy as np
import optuna
import torch

from common import BASE, HERE, append, digest, read, write
from offline import propose, seeded
from reward import environment
from runtime import load


DEFAULT_SCORE = {'success':1.,'grasp':.70,'normal_grasp':.50,'entry':.30,
                 'near_10cm':.15,'near_30cm':.05,'distance_bonus':.02}


def score(row,spec=None):
    spec=DEFAULT_SCORE if spec is None else spec
    if row['reason'] in ('body_collision','finger_penetration','out_of_bounds') or row.get('unsafe'):
        return 0.
    distance=row['ee_min']
    stage=(spec['success'] if row['success'] else spec['grasp'] if row['grasp']
           else spec['normal_grasp'] if row.get('normal_grasp') else spec['entry'] if row['entry']
           else spec['near_10cm'] if distance<=.10 else spec['near_30cm'] if distance<=.30 else 0.)
    return min(spec['success'],stage+spec['distance_bonus']*np.exp(-2*distance))


def evaluate(model, config,region,sensors,weights,device,seeds,stochastic=False,video_path=None,score_spec=None):
    from single_pickplace.experiment_v20 import episode_metrics
    from single_pickplace.training import rng_snapshot,rng_restore
    from single_pickplace.workflow import rollout
    saved=rng_snapshot()
    results=[]
    best=None
    try:
        for seed in seeds:
            env=environment(config,region,sensors,1,device,weights)
            try:
                env.reset()
                env._reset_indices([0],[seed])
                torch.manual_seed(seed+100000)
                def action(obs,k,_):
                    if stochastic and k%4==0:
                        model.policy.reset_noise(1)
                    return model.predict(obs,deterministic=not stochastic)[0]
                trace=rollout(env,action,env.c.gamma)
                end=trace[-1]
                row=dict(seed=seed,reason=end['reason'],success=end['success'],
                    grasp=any(x['sensor_grasp_ever'] for x in trace),
                    normal_grasp=any(x['sensor_grasp'] for x in trace),
                    entry=any(x['current_entry'] for x in trace),
                    ir=any(x['ir_break_detected'] for x in trace),
                    unsafe=any(bool(x['safety_cost']) for x in trace),
                    mean_base_speed=float(np.mean([abs(x['base_speed']) for x in trace])),
                    fallback=float(np.mean([x['reference_diagnostics'].get('continuing_safe_plan',
                        x['reference_diagnostics'].get('reference_fallback',False)) for x in trace])),
                    **episode_metrics(trace,config))
                row['score']=float(score(row,score_spec))
                if best is None or row['score']>best[0]:
                    best=row['score'],trace
                results.append(row)
            finally:
                env.close()
    finally:
        rng_restore(saved)
    if video_path is not None and best is not None:
        from single_pickplace.diagnostics_v20 import video
        video(dict(traces={'trained_policy':best[1]}),config,video_path,label='Trained policy')
    return results


def hardware():
    import shutil
    import subprocess
    import psutil
    output=dict(cpu_count=os.cpu_count(), cpu_percent=psutil.cpu_percent(),
        ram_bytes=psutil.virtual_memory().total,ram_used_bytes=psutil.virtual_memory().used,
        process_bytes=psutil.Process().memory_info().rss, torch=torch.__version__,
        cuda=torch.cuda.is_available(),gpus=[])
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            property=torch.cuda.get_device_properties(i)
            output['gpus'].append(dict(index=i,name=property.name,vram=property.total_memory,
                                        torch_allocated=torch.cuda.memory_allocated(i)))
    if shutil.which('nvidia-smi'):
        result=subprocess.run(['nvidia-smi','--query-gpu=index,utilization.gpu,memory.used,memory.total',
             '--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5)
        output['nvidia_smi']=(result.stdout if result.returncode==0 else result.stderr or result.stdout).strip()
    return output


def atomic_save(model, folder):
    from single_pickplace.training import rng_snapshot
    checkpoint=folder/f'checkpoint_{model.num_timesteps}.zip'
    temp=folder/f'.{checkpoint.name}'
    model.save(temp)
    os.replace(temp,checkpoint)
    state=checkpoint.with_suffix('.rng')
    torch.save(rng_snapshot(),state.with_suffix('.tmp'))
    os.replace(state.with_suffix('.tmp'),state)
    write(folder/'latest.json',dict(steps=model.num_timesteps,checkpoint=checkpoint.name,rng=state.name))
    return checkpoint


def run(folder,weights,settings,device,seed,trial=None,resume=False,stage3=False,progress=None):
    from dataclasses import replace
    from stable_baselines3 import PPO
    _, config, region, sensors, _=load()
    from single_pickplace.experiment_v20 import Diagnostics
    from single_pickplace.training import make_model,model_hash,rng_restore
    smoke=settings.get('smoke',False)
    if smoke:
        config=replace(config,duration=.4)
    n,length=settings['envs'],settings['rollout']
    chunk=n*length
    goal=settings['budget']
    if not goal or goal%chunk or any(settings[key]<chunk or settings[key]%chunk for key in ('evaluation_every','checkpoint_every')):
        raise ValueError('Budget and intervals must be positive multiples of envs × rollout')
    seeds=settings['stage3_seeds' if stage3 else 'stage2_seeds']
    folder.mkdir(parents=True,exist_ok=resume)
    signature=dict(weights=weights,device=device,settings=settings,seed=seed,
                   code={p.name:digest(p) for p in HERE.glob('*.py')},
                   runtime_bundle=digest(HERE/'vendor/v20_runtime.json.gz'))
    if resume:
        previous=read(folder/'provenance.json')
        critical = ('runtime.py','reward.py','common.py')
        changes = any(previous['code'][key]!=signature['code'][key] for key in critical)
        if changes or any(previous[k]!=signature[k] for k in ('weights','device','seed','runtime_bundle')):
            raise ValueError('Checkpoint provenance disagrees with current settings')
        if any(previous['settings'][k]!=settings[k] for k in ('envs','rollout','smoke') if k in settings):
            raise ValueError('Checkpoint rollout configuration disagrees')
    else:
        write(folder/'provenance.json',signature)
    env=environment(config,region,sensors,n,device,weights,True)
    now=time.monotonic()
    try:
        if resume:
            state=read(folder/'latest.json')
            model=PPO.load(folder/state['checkpoint'],env=env,device=device)
            rng_restore(torch.load(folder/state['rng'],map_location='cpu',weights_only=False))
            initial=read(folder/'initial.json')
        else:
            model=make_model(env,env.c,seed,device,rollout_steps=length,sde_freq=4)
            initial=dict(hash=model_hash(model),optimizer_entries=len(model.policy.optimizer.state))
            write(folder/'initial.json',initial)
            if trial is not None and trial.user_attrs.get('initial_label'):
                trial.set_user_attr('initial',initial)
                hashes={t.user_attrs['initial']['hash']
                        for t in trial.study.get_trials(deepcopy=False)
                        if t.user_attrs.get('initial_label') and 'initial' in t.user_attrs}
                if hashes!={initial['hash']}:
                    raise RuntimeError('Fixed Stage 2 conditions have different initial model weights')
        log_rollouts=settings.get('log_rollouts',False)
        if log_rollouts and not resume:
            atomic_save(model,folder)
        if goal<=model.num_timesteps:
            raise ValueError('Target must be greater than checkpoint transitions')
        class ComponentDiagnostics(Diagnostics):
            def _on_rollout_start(self):
                super()._on_rollout_start()
                self.components = []
                self.feature_steps = []
                self.last_visible = time.monotonic()
                if log_rollouts:
                    from rollout_log import RolloutCapture
                    self.capture=RolloutCapture()

            def _on_step(self):
                if log_rollouts:
                    self.capture.record(self.locals)
                self.components.append([info['reward_components'] for info in self.locals['infos']])
                self.feature_steps.append([info['v21_features'] for info in self.locals['infos']])
                observed=time.monotonic()
                if progress and observed-self.last_visible>=15.:
                    progress(trial,weights,self.num_timesteps,goal,final,hardware(),observed-now)
                    self.last_visible=observed
                return super()._on_step()

            def receipt(self):
                from reward import FEATURES
                result = super().receipt()
                keys = tuple(self.components[0][0])
                values = np.asarray([[[row[k] for k in keys] for row in lanes] for lanes in self.components])
                discounts = .995 ** np.arange(len(values))
                discounted = np.einsum('t,tlf->lf', discounts, values)
                result['components'] = {
                    key: dict(mean=float(values[:,:,i].mean()), std=float(values[:,:,i].std()),
                              rollout_lane_discounted_mean=float(discounted[:,i].mean()))
                    for i,key in enumerate(keys)
                }
                for item in result['events']:
                    t,lane=item['step'],item['lane']
                    item['components']=self.components[t][lane]
                    item['features']=dict(zip(FEATURES,self.feature_steps[t][lane]))
                return result

        callback=ComponentDiagnostics()
        if log_rollouts:
            original_get_samples=model.rollout_buffer._get_samples
            def record_samples(indices, env=None):
                samples=original_get_samples(indices,env)
                callback.capture.record_batch(indices,samples,model.normalize_advantage)
                return samples
            model.rollout_buffer._get_samples=record_samples
        final=None
        if not resume and 0 in settings.get('eval_points',[]):
            begin=time.monotonic()
            rows=evaluate(model,config,region,sensors,weights,device,seeds,score_spec=settings.get('score_spec'))
            final=float(np.mean([row['score'] for row in rows]))
            write(folder/'evaluation_0.json',dict(score=final,rows=rows,stochastic=None,
                                                 seconds=time.monotonic()-begin))
            if trial is not None:
                trial.set_user_attr('initial',initial)
                trial.set_user_attr('evaluation_0',final)
        while model.num_timesteps<goal:
            begin=time.monotonic()
            model.learn(chunk,callback=callback,reset_num_timesteps=False)
            used=time.monotonic()-begin
            steps=model.num_timesteps
            receipt=dict(**callback.receipt(),seconds=used,transitions_per_second=chunk/used,hardware=hardware())
            append(folder/'learning.jsonl',receipt)
            if log_rollouts:
                callback.capture.save(folder/'rollouts',model)
            if progress:
                progress(trial,weights,steps,goal,final,receipt['hardware'],time.monotonic()-now)
            if steps%settings['checkpoint_every']==0 or steps==goal:
                atomic_save(model,folder)
            if (steps in settings['eval_points'] if 'eval_points' in settings else steps%settings['evaluation_every']==0) or steps==goal:
                begin=time.monotonic()
                rows=evaluate(model,config,region,sensors,weights,device,seeds,score_spec=settings.get('score_spec'))
                final=float(np.mean([row['score'] for row in rows]))
                stochastic=(evaluate(model,config,region,sensors,weights,device,seeds,True,score_spec=settings.get('score_spec'))
                            if steps==goal else None)
                write(folder/f'evaluation_{steps}.json',dict(score=final,rows=rows,
                      stochastic=stochastic,seconds=time.monotonic()-begin))
                if progress:
                    progress(trial,weights,steps,goal,final,receipt['hardware'],time.monotonic()-now)
                if trial is not None:
                    trial.set_user_attr('initial',initial)
                    trial.set_user_attr('checkpoint',str(folder/'latest.json'))
                    trial.set_user_attr('progress',steps)
                    trial.set_user_attr('evaluation',dict(score=final,success=float(np.mean([r['success'] for r in rows])),
                        collision=float(np.mean([r['unsafe'] for r in rows])),stop=float(np.mean([r['stop_fraction'] for r in rows])),
                        ee_min=float(np.mean([r['ee_min'] for r in rows]))))
                    if steps>=settings.get('min_steps',16384):
                        trial.report(final,steps)
                        if weights!=BASE and trial.should_prune():
                            atomic_save(model,folder)
                            raise optuna.TrialPruned()
        write(folder/'completed.json',dict(steps=goal,score=final,seconds=time.monotonic()-now,
              optimizer_entries=len(model.policy.optimizer.state),final_hash=model_hash(model)))
        return final
    except BaseException as error:
        write(folder/'interrupted.json',dict(type=type(error).__name__,error=str(error),elapsed=time.monotonic()-now))
        raise
    finally:
        env.close()


def register_initial(experiment,queue,space):
    from optuna.trial import TrialState
    states=(TrialState.WAITING,TrialState.RUNNING,TrialState.COMPLETE)
    seen={t.user_attrs.get('initial_label'):t for t in experiment.get_trials(deepcopy=False,states=states)}
    for entry in queue:
        label=entry['label']
        params={key:entry['weights'][key] for key in space}
        if label not in seen:
            experiment.enqueue_trial(params,user_attrs={'initial_label':label,'role':entry['role']})
        else:
            trial=seen[label]
            existing=trial.params if trial.state==TrialState.COMPLETE else trial.system_attrs.get('fixed_params',{})
            if existing!=params:
                raise ValueError(f'Initial condition {label} differs from the registered parameters')


def ppo_study(directory,db,name,space,settings,device,trials,offline,progress=None,on_trial=None):
    if settings.get('search_phase')=='initial':
        pruner=optuna.pruners.NopPruner()
    elif settings['pruner']=='halving':
        pruner=optuna.pruners.SuccessiveHalvingPruner(min_resource=settings.get('min_steps',16384),reduction_factor=2)
    elif settings['pruner']=='median':
        pruner=optuna.pruners.MedianPruner(n_warmup_steps=settings.get('min_steps',16384))
    else:
        pruner=optuna.pruners.NopPruner()
    sampler_seed=settings['sampler_seed']+int(settings.get('worker_id',0))
    sampler=(optuna.samplers.RandomSampler(seed=sampler_seed) if settings.get('ppo_sampler')=='random' else
             optuna.samplers.TPESampler(seed=sampler_seed,n_startup_trials=settings['startup_trials']))
    storage=optuna.storages.RDBStorage(db,heartbeat_interval=60,grace_period=240)
    experiment=optuna.create_study(study_name=name,storage=storage,load_if_exists=True,direction='maximize',
                                   sampler=sampler,pruner=pruner)
    protocol={k:v for k,v in settings.items() if k not in ('workers','worker_id','device','storage','output','ppo_trials','retry_trial','search_phase')}
    protocol['search_space']=space
    if experiment.user_attrs.get('protocol',protocol)!=protocol:
        raise ValueError('Study protocol differs. Use a new study name.')
    experiment.set_user_attr('protocol',protocol)
    queue=settings.get('initial_queue')
    if queue is not None and not settings.get('worker_id'):
        register_initial(experiment,queue,space)
    if queue is None and not settings.get('worker_id'):
        for params in seeded(space)[:3]:
            experiment.enqueue_trial(params,skip_if_exists=True)
        if offline:
            for item in read(offline)['candidates']:
                experiment.enqueue_trial({key:item['weights'][key] for key in space},skip_if_exists=True)
    def objective(trial):
        weights=propose(trial,space)
        folder=directory/name/f'trial_{trial.number:05d}'
        trial.set_user_attr('directory',str(folder))
        trial.set_user_attr('seed',settings['seed'])
        phase=settings.get('search_phase')
        label=trial.user_attrs.get('initial_label')
        if phase=='initial' and label is None:
            raise RuntimeError('Initial phase may only consume the fixed queue')
        if phase=='additional' and label is not None:
            raise RuntimeError('Initial trials must finish in the initial phase')
        return run(folder,weights,settings,device,settings['seed'],trial,progress=progress)
    retry=settings.get('retry_trial')
    if retry is not None:
        record=next((t for t in experiment.trials if t.number==retry),None)
        if record is None or record.state!=optuna.trial.TrialState.FAIL:
            raise ValueError('Only a failed trial can be re-enqueued')
        experiment.enqueue_trial(record.params,user_attrs={'retried_from':retry},skip_if_exists=False)
    experiment.optimize(objective,n_trials=trials,catch=(RuntimeError,),callbacks=[on_trial] if on_trial else None)
    return experiment
