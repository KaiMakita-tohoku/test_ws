"""Observe SB3's unmodified PPO.train, including partial epochs and KL breaks."""
import copy,time
from pathlib import Path
import numpy as np
import torch
from .update_stability import UpdateDiagnostics
from .experiment_logs import append_jsonl,save_json,memory_snapshot

class StabilityDiagnostics(UpdateDiagnostics):
    def __init__(self,directory):
        super().__init__(directory);self.directory=Path(directory);self.update_records=[]
        self.episode_components=None;self.started=time.perf_counter();self.peak_reset=False
    def _sync(self):
        if self.model.device.type=='cuda':torch.cuda.synchronize(self.model.device)
    def _on_rollout_start(self):
        super()._on_rollout_start()
        if not self.peak_reset and self.model.device.type=='cuda':torch.cuda.reset_peak_memory_stats(self.model.device)
        self.peak_reset=True
        if self.episode_components is None:self.episode_components=[{} for _ in range(self.training_env.n)]
        self.component_sums={};self.transition_count=0
        self._sync();self.collection_started=time.perf_counter()
    def _on_step(self):
        infos=self.locals['infos'];dones=self.locals['dones']
        for i,info in enumerate(infos):
            for name,value in info['reward_components'].items():
                self.component_sums[name]=self.component_sums.get(name,0.)+float(value)
                self.episode_components[i][name]=self.episode_components[i].get(name,0.)+float(value)
            self.transition_count+=1
        done_indices=np.flatnonzero(dones)
        # The simulator appends terminal rows in robot-index order before reset.
        completed=self.training_env.completed[-len(done_indices):] if len(done_indices) else []
        for i,row in zip(done_indices,completed):
            if row['robot_index']!=int(i):raise AssertionError('Terminal episode accounting order changed')
            row['episode_reward_components']=dict(self.episode_components[i]);self.episode_components[i]={}
        return True
    def _on_rollout_end(self):
        self._sync();self.collection_seconds=time.perf_counter()-self.collection_started
        super()._on_rollout_end()
        model=self.model;buffer=model.rollout_buffer;optimizer=model.policy.optimizer
        original_train=model.train;original_get=buffer.get
        had_train='train' in model.__dict__;old_train=model.__dict__.get('train')
        had_get='get' in buffer.__dict__;old_get=buffer.__dict__.get('get')
        counts={'epochs_entered':0,'epochs_completed':0,'minibatches_attempted':0,'optimizer_steps':0,'epoch_optimizer_steps':[]}
        def get_batches(batch_size=None):
            counts['epochs_entered']+=1;counts['epoch_optimizer_steps'].append(0)
            for data in original_get(batch_size):
                counts['minibatches_attempted']+=1;yield data
            counts['epochs_completed']+=1
        def optimizer_stepped(*args,**kwargs):
            counts['optimizer_steps']+=1;counts['epoch_optimizer_steps'][-1]+=1
        def measured_train():
            buffer.get=get_batches;handle=optimizer.register_step_post_hook(optimizer_stepped)
            self._sync();began=time.perf_counter();success=False
            try:
                value=original_train();success=True;return value
            finally:
                self._sync();seconds=time.perf_counter()-began;handle.remove()
                if had_get:buffer.get=old_get
                else:buffer.__dict__.pop('get',None)
                if had_train:model.train=old_train
                else:model.__dict__.pop('train',None)
                skipped=counts['minibatches_attempted']-counts['optimizer_steps']
                evidence_valid=success and (skipped==0 or (model.target_kl is not None and skipped==1))
                self.pending={'training_timesteps':int(model.num_timesteps),'collection_seconds':self.collection_seconds,
                  'ppo_update_seconds':seconds,'transitions_per_second':self.transition_count/self.collection_seconds,
                  'configured_epochs':model.n_epochs,**counts,
                  'epochs_with_optimizer_steps':sum(n>0 for n in counts['epoch_optimizer_steps']),
                  'target_kl':model.target_kl,'target_kl_early_stop':bool(success and model.target_kl is not None and skipped==1),
                  'early_stop_evidence_valid':evidence_valid,'update_completed':success,
                  'reward_component_mean_per_transition':{k:v/max(1,self.transition_count) for k,v in self.component_sums.items()},
                  'elapsed_training_wall_seconds':time.perf_counter()-self.started,'memory':memory_snapshot()}
                save_json(self.directory/'update_progress.json',self.pending)
                if success and not evidence_valid:raise RuntimeError('Unsupported PPO update control flow; epoch/early-stop evidence saved')
        model.train=measured_train
    def capture(self):
        before=len(self.rows);super().capture()
        if len(self.rows)==before or not hasattr(self,'pending'):return
        from .training import optimizer_steps
        row={**self.rows[-1],**self.pending,'optimizer_steps_cumulative':optimizer_steps(self.model)}
        self.update_records.append(row);append_jsonl(self.directory/'stability_updates.jsonl',row)
        del self.pending
