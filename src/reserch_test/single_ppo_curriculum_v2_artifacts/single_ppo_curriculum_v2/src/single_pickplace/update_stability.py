"""Matched-budget PPO update ablations; no reward or environment changes."""
from dataclasses import replace
from pathlib import Path
import json,math
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback
from .state import dump
from .validation import seeds_valid

class UpdateDiagnostics(BaseCallback):
    def __init__(self,directory):
        super().__init__();self.path=Path(directory)/'ppo_updates.jsonl';self.rows=[];self.last_update=-1
        self.counts={};self.transitions={};self.episode_offset=0
    def _on_step(self):return True
    def _on_rollout_start(self):
        import copy
        self.capture()
        env=self.training_env
        self.counts=copy.deepcopy(env.reset_counts);self.transitions=env.transition_counts.copy();self.episode_offset=len(env.completed)
    def _on_rollout_end(self):
        env=self.training_env
        row={'training_timesteps':int(self.model.num_timesteps),
             'phase':env.phase.name,'mixture_accounting':env.accounting(self.counts,self.transitions,env.completed[self.episode_offset:])}
        with self.path.with_name('rollout_mixture.jsonl').open('a') as stream:stream.write(json.dumps(row)+'\n')
    def capture(self):
        update=int(self.model._n_updates)
        if update==self.last_update or update==0:return
        metrics={k:float(v) for k,v in self.model.logger.name_to_value.items()
                 if k.startswith('train/') and np.isscalar(v)}
        if not metrics:return
        row={'training_timesteps':int(self.model.num_timesteps),'ppo_epoch_counter':update,
             'metrics':{k:(v if math.isfinite(v) else None) for k,v in metrics.items()}}
        self.rows.append(row);self.last_update=update
        with self.path.open('a') as stream:stream.write(json.dumps(row)+'\n')

def stability_summary(curve):
    scores=[r['independent_evaluation']['pickup_probe']['metrics']['normal_pickup_rate'] for r in curve]
    peak_index=int(np.argmax(scores));peak=scores[peak_index]
    return {'best_pickup_rate':peak,'final_pickup_rate':scores[-1],
      'peak_to_final_drop':peak-scores[-1],
      'best_timestep':curve[peak_index]['training_timesteps'],
      'post_peak_mean_pickup_rate':float(np.mean(scores[peak_index:])),
      'selection_curve':scores}

def run_update_stability(config,train_bank,validation_bank,phase,directory,
                         training_seeds=(42,142),selection_seeds=tuple(range(80000,80020)),
                         holdout_seeds=tuple(range(90000,90020)),steps=397312,
                         device='cpu',rollout_steps=64,eval_updates=8,show_progress=True):
    from .training import train,evaluate
    from .best_checkpoint import evaluate_best_checkpoint
    seeds_valid(training_seeds,'training_seeds');seeds_valid(selection_seeds,'selection_seeds');seeds_valid(holdout_seeds,'holdout_seeds')
    if set(training_seeds)&(set(selection_seeds)|set(holdout_seeds)|set(range(100000,100100))):raise ValueError('Stability training/evaluation seeds overlap')
    if not selection_seeds or not holdout_seeds or set(selection_seeds)&set(holdout_seeds):raise ValueError('Separate nonempty selection/holdout seeds required')
    rollout=64*rollout_steps
    if steps<rollout or steps%rollout:raise ValueError('Use an exact multiple of the 64-robot rollout budget')
    if config.learning_rate!=3e-4 or config.n_epochs!=10:raise ValueError('Baseline requires learning_rate=0.0003 and n_epochs=10')
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
    variants=[('baseline',3e-4,10,None),('gentle',1e-4,3,None),('gentle_kl',1e-4,3,.01)]
    task=replace(phase,weights=(1.,0.,0.),pickup_only=True,min_steps=0,max_steps=steps,advance_rule='steps')
    protocol={'variants':variants,'training_seeds':list(training_seeds),'selection_seeds':list(selection_seeds),
      'holdout_seeds':list(holdout_seeds),'steps':steps,'robots':64,'reward_coefficients_fixed':True,
      'holdout_used_for_selection':False,'new_model_per_independent_run':True}
    dump(directory/'protocol.json',protocol);runs=[]
    for name,lr,epochs,kl in variants:
        for seed in training_seeds:
            cfg=replace(config,learning_rate=lr,n_epochs=epochs)
            run=directory/name/f'seed_{seed}'
            model,report=train(cfg,train_bank,validation_bank,[task],run,seed=seed,device=device,
                robots=64,rollout_steps=rollout_steps,eval_updates=eval_updates,
                selection_seeds=selection_seeds,evaluation_mode='pickup_only',show_progress=show_progress,target_kl=kl)
            final=evaluate(model,cfg,(),list(holdout_seeds),device,components=False,pickup_probe=True,include_original_start=False)
            dump(run/'final_heldout_evaluation.json',final)
            best=evaluate_best_checkpoint(run,holdout_seeds,device=device,output_directory=run/'best_heldout')
            summary=stability_summary(json.loads((run/'learning_curve.json').read_text()))
            row={'variant':name,'seed':seed,**summary,'initial_weight_hash':report['initial_weight_hash'],
                 'final_holdout_pickup_rate':final['pickup_probe']['metrics']['normal_pickup_rate'],
                 'best_holdout_pickup_rate':best['metrics']['normal_pickup_rate'],'directory':str(run.resolve())}
            runs.append(row);dump(directory/'comparison.json',{'protocol':protocol,'runs':runs})
            print('[PPO更新比較]',row,flush=True)
            del model
    for seed in training_seeds:
        if len({r['initial_weight_hash'] for r in runs if r['seed']==seed})!=1:raise AssertionError('Initial weights differ between variants')
    result={'protocol':protocol,'runs':runs,'summary':{
        name:{key:float(np.mean([r[key] for r in runs if r['variant']==name]))
              for key in ('best_pickup_rate','final_pickup_rate','peak_to_final_drop','post_peak_mean_pickup_rate',
                          'final_holdout_pickup_rate','best_holdout_pickup_rate')} for name,*_ in variants}}
    dump(directory/'comparison.json',result);return result
