"""Matched-budget PPO update ablations; no reward or environment changes."""
from dataclasses import replace
from pathlib import Path
import json,math,time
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
        self.capture();self.rollout_started=time.perf_counter()
        env=self.training_env
        self.counts=copy.deepcopy(env.reset_counts);self.transitions=env.transition_counts.copy();self.episode_offset=len(env.completed)
    def _on_rollout_end(self):
        env=self.training_env
        row={'training_timesteps':int(self.model.num_timesteps),
             'rollout_collection_host_wall_seconds':time.perf_counter()-self.rollout_started,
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
    steps=[r['training_timesteps'] for r in curve];peak_index=int(np.argmax(scores));peak=scores[peak_index]
    late=[score for score,step in zip(scores,steps) if step>=.5*steps[-1]]
    positive=next((step for score,step in zip(scores,steps) if score>0),None)
    return {'best_pickup_rate':peak,'final_pickup_rate':scores[-1],
      'peak_to_final_drop':peak-scores[-1],'best_timestep':steps[peak_index],
      'first_positive_timestep':positive,'late_half_mean_pickup_rate':float(np.mean(late)),
      'late_half_definition':'selection points at or after 50% of final training transitions',
      'post_peak_mean_pickup_rate':float(np.mean(scores[peak_index:])),
      'selection_curve':scores}

def run_update_stability(config,train_bank,validation_bank,phase,directory,
                         training_seeds=(42,142),selection_seeds=tuple(range(80000,80020)),
                         holdout_seeds=tuple(range(90000,90020)),steps=397312,
                         device='cpu',rollout_steps=64,eval_updates=8,show_progress=True,
                         resume=True,environment_options=None):
    from .stability_study import run_study
    return run_study(config,train_bank,validation_bank,phase,directory,training_seeds=training_seeds,
        selection_seeds=selection_seeds,holdout_seeds=holdout_seeds,steps=steps,device=device,
        rollout_steps=rollout_steps,eval_updates=eval_updates,show_progress=show_progress,
        resume=resume,environment_options=environment_options)
