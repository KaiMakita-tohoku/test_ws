"""Opt-in integration evidence. Production curriculum/config are never mutated."""
from collections import Counter
from dataclasses import asdict,replace
from pathlib import Path
import copy,json,time
import numpy as np
import torch
from .env import MixedTaskEnv,Phase,DEFAULT_PHASES
from .state import snapshot,validate_hold,validate_remaining_time,ResetGenerationError
from .training import train,model_hash,optimizer_steps,assert_trainable
from .update_stability import UpdateDiagnostics
from .validation import seeds_valid
from .experiment_logs import append_jsonl,save_json,emit,scope,recorded,memory_snapshot,continuity_snapshot,capture_events

INITIAL_SEEDS=tuple(range(110000,110100))
MIXTURES=((1.,0.,0.),(.4,.6,0.),(.3,.4,.3),(.7,.1,.2))
PPO_FIELDS=('approx_kl','clip_fraction','entropy_loss','policy_gradient_loss','value_loss','explained_variance')

def smoke_phases(phases=DEFAULT_PHASES):
    if len(phases)!=4:raise ValueError('Four source curriculum phases required')
    return [replace(p,name=f'Test {i+1}',weights=MIXTURES[i],min_steps=0,max_steps=8192,advance_rule='steps') for i,p in enumerate(phases)]

def _initial_summary(rows,seeds):
    result={}
    for kind in 'ABC':
        selected=[r for r in rows if r['kind']==kind];ok=[r for r in selected if r['status']=='passed']
        result[kind]={'requested':len(seeds),'completed':len(selected),'succeeded':len(ok),
            'success_rate':len(ok)/len(selected) if selected else None,
            'failure_reasons':dict(Counter(r.get('reason') for r in selected if r['status']!='passed')),
            'template_selection':dict(Counter(str(r['initial_state']['template_id']) for r in ok)),
            'all_attempted_template_selection':dict(Counter(str(e['template_id']) for r in selected for e in r.get('generation_attempts',[]) if e['event']=='reset_attempt' and e.get('template_id') is not None)),
            'generation_event_count':sum(len(r.get('generation_attempts',[])) for r in selected),
            'template_attempt_count':sum(e['event']=='reset_attempt' for r in selected for e in r.get('generation_attempts',[])),
            'relocation_candidate_count':sum(e['event']=='relocate_candidate' for r in selected for e in r.get('generation_attempts',[])),
            'fallbacks':sum(bool(r.get('fallback')) for r in selected),
            'remaining_seconds':[r['initial_state']['remaining_time_s'] for r in ok],
            'time_slack_seconds':[r.get('time_slack_s') for r in ok if r.get('time_slack_s') is not None]}
    return result

@recorded('initial_state_validation')
def validate_initial_states(config,bank,phases,directory,device='cuda',seeds=INITIAL_SEEDS):
    """100 seeds/type by default. No learning or fallback. Fixed evaluation bank."""
    seeds_valid(seeds,'initial validation seeds')
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=False);rows=[];started=time.perf_counter()
    report={'status':'running','device':str(device),'config':asdict(config),'seeds':list(seeds),'source_phases':[asdict(p) for p in phases],'by_kind':{}}
    def flush():
        report['by_kind']=_initial_summary(rows,seeds);report['wall_seconds']=time.perf_counter()-started
        save_json(directory/'initial_state_validation.json',report)
    flush()
    try:
        for kind,index in zip('ABC',(0,1,2)):
            p=replace(phases[index],name='initial_validation_'+kind,weights=tuple(float(k==kind) for k in 'ABC'),
                      pickup_only=phases[0].pickup_only if kind=='A' else False)
            env=MixedTaskEnv(config,1,device,p,copy.deepcopy(list(bank)),collect=False,evaluation=True,auto_reset=False)
            try:
                for seed in seeds:
                    started_reset=time.perf_counter();before=copy.deepcopy(env.reset_counts)
                    row={'kind':kind,'evaluation_seed':int(seed),'fallback':False,'status':'running'};attempt_events=[]
                    try:
                        with capture_events() as attempt_events,scope(validation_kind=kind,evaluation_seed=int(seed)):
                            env._reset_indices([0],[int(seed)])
                        m=copy.deepcopy(env.initial_metadata[0]);row['initial_state']=m
                        obs=env.observation().detach().cpu().numpy()
                        if obs.shape!=(1,97) or not np.isfinite(obs).all():raise AssertionError('Nonfinite/wrong observation')
                        if m['initial_kind']!=kind or m['fallback']:raise AssertionError('Evaluation fallback forbidden')
                        row.update(observation=obs[0].tolist(),observation_finite=True)
                        if kind!='A':
                            env.sync_to_reference([0]);ref=env.references[0]
                            state=snapshot(ref,'initial_validation',m['template_id'])
                            validate_hold(ref,state,sweep=config.dt)
                            bound=validate_remaining_time(ref)
                            certificate=(True,0) if ref.arm.plan is None else ref.arm.certify(ref.arm.plan)
                            certified=bool(certificate[0])
                            if not certified:raise AssertionError('Restored trajectory failed whole-interval certification')
                            if not bool(env.picked_up[0] and env.carrying[0] and env.normal[0] and env.gripper_state[0]==2):raise AssertionError('Held flags inconsistent')
                            raw=ref.observation()
                            # CPU scalar carries the full-task clock, same as B/C.
                            obs_error=float(np.max(np.abs(raw-obs[0,:96])))
                            if obs_error>2e-6:raise AssertionError('CPU reference / tensor initial observation mismatch')
                            row.update(hold_valid=True,trajectory_valid=certified,certification_segments=int(certificate[1]),
                                trajectory_state={'plan':state['plan'],'elapsed':state['elapsed'],'reference':state['reference']},
                                holding_state=state['gripper'],minimum_required_seconds=bound['minimum_seconds'],
                                time_slack_s=m['remaining_time_s']-bound['minimum_seconds'],time_bound=bound,
                                initial_cpu_tensor_observation_max_error=obs_error)
                        else:
                            ref=env.references[0]
                            if bool(env.picked_up[0]) or bool(env.carrying[0]) or ref.gripper.state!='OPEN' or ref.gripper.attached_relative is not None:
                                raise AssertionError('A initial state must be unheld/open')
                            lower=0. if p.pickup_only else config.placement_hold_seconds
                            row.update(hold_valid=True,holding_state={'state':ref.gripper.state,'normal_entry':ref.gripper.normal_entry,'object_attached':False},
                                trajectory_valid=True,minimum_required_seconds=lower,time_slack_s=m['remaining_time_s']-lower,
                                bound_note='A: optimistic zero approach/grasp lower bound; placement hold lower bound only for full-task A, not a reachability guarantee')
                        row['status']='passed'
                    except ResetGenerationError as error:row.update(status='generation_failed',reason=str(error))
                    except BaseException as error:
                        row.update(status='error',reason=str(error),error_type=type(error).__name__);raise
                    finally:
                        row['generation_attempts']=[e for e in attempt_events if e['event'] in ('reset_attempt','reset_failure','relocate_candidate','base_reset_candidate')]
                        row['generation_seconds']=time.perf_counter()-started_reset
                        row['attempt_counts']={k:{field:env.reset_counts[k][field]-before[k][field] for field in env.reset_counts[k]} for k in 'ABC'}
                        rows.append(row);append_jsonl(directory/'initial_state_samples.jsonl',row);flush()
            finally:env.close()
        report['status']='completed';report['all_generated']=all(r['status']=='passed' for r in rows);flush();return report
    except BaseException as error:
        report.update(status='failed',error_type=type(error).__name__,reason=str(error));flush();raise

class IntegrationEnv(MixedTaskEnv):
    """Observe existing simulator outputs. Never replaces physical updates."""
    def __init__(self,*args,**kwargs):
        self.integration_initials=[];self.generation_seconds=0.;self.integration_tracker=None
        super().__init__(*args,**kwargs)
    def _reset_indices(self,indices,seeds=None):
        started=time.perf_counter()
        try:
            with capture_events() as reset_events:super()._reset_indices(indices,seeds)
            for i in indices:
                m=copy.deepcopy(self.initial_metadata[i])
                m['phase']=self.phase.name
                events=[e for e in reset_events if e.get('evaluation_seed')==m['evaluation_seed']]
                m['generation_failure_reasons']=dict(Counter(e.get('reason','unknown') for e in events if e.get('status')=='failed'))
                m['attempted_templates']=[e['template_id'] for e in events if e['event']=='reset_attempt' and e.get('template_id') is not None]
                # Audit held starts before any learner transition consumes them.
                if m['initial_kind']!='A':
                    ref=self.references[i];validate_hold(ref,sweep=self.c.dt)
                    bound=validate_remaining_time(ref)
                    if ref.arm.plan is not None and not ref.arm.certify(ref.arm.plan)[0]:raise AssertionError('Held start trajectory uncertified')
                    m['integration_hold_and_trajectory_valid']=True;m['minimum_required_seconds']=bound['minimum_seconds']
                self.integration_initials.append(m)
        finally:self.generation_seconds+=time.perf_counter()-started
    def step_wait(self):
        values=super().step_wait()
        if self.integration_tracker is not None:self.integration_tracker.observe_step(*values)
        return values

class MixedDiagnostics(UpdateDiagnostics):
    def __init__(self,directory):
        super().__init__(directory);self.directory=Path(directory);self.integration_rows=[]
        self.flags=None;self.running_returns=None;self.running_abs_returns=None;self.phase_counts=None
    def phase_begin(self,env):
        self.phase_counts=copy.deepcopy(env.reset_counts)
        self.initial_offset=len(env.integration_initials);self.generation_start=env.generation_seconds
        self.flags={k:np.zeros(env.n,bool) for k in ('normal_pickup_new','arrived','placed')}
        self.running_returns=np.zeros(env.n);self.running_abs_returns=np.zeros(env.n)
    def _sync(self):
        if self.model.device.type=='cuda':torch.cuda.synchronize(self.model.device)
    def _on_rollout_start(self):
        super()._on_rollout_start();self._sync();self.collection_start=time.perf_counter()
        env=self.training_env;env.integration_tracker=self;self.bank_seen_start=env.bank.seen
        self.baseline_counts=copy.deepcopy(self.phase_counts if self.phase_counts is not None else env.reset_counts)
        self.phase_counts=None;self.tasks=Counter();self.rewards={};self.max_step_error=0.;self.max_episode_error=0.
        self.episode_counts=Counter();self.numerical_errors=[]
        if not all(info.get('phase')==env.phase.name for info in env.reset_infos):raise AssertionError('Phase reset distribution not refreshed')
        self.weight_before=model_hash(self.model);self.before=continuity_snapshot(self.model)
    def observe_step(self,obs,reward,done,infos):
        if not np.isfinite(obs).all() or not np.isfinite(reward).all():raise FloatingPointError('Nonfinite observation/reward')
        self.running_returns+=reward.astype(float);self.running_abs_returns+=np.abs(reward.astype(float))
        eps=np.finfo(np.float32).eps
        for i,info in enumerate(infos):
            components=info['reward_components'];error=abs(sum(components.values())-float(reward[i]))
            self.max_step_error=max(self.max_step_error,error)
            if error>4*eps*max(1.,sum(abs(x) for x in components.values())):raise AssertionError('Step reward sum mismatch')
            for key,value in components.items():
                if not np.isfinite(value):raise FloatingPointError('Nonfinite reward component')
                stats=self.rewards.setdefault(key,{'count':0,'sum':0.,'sum_squares':0.,'min':float(value),'max':float(value)})
                stats['count']+=1;stats['sum']+=value;stats['sum_squares']+=value*value
                stats['min']=min(stats['min'],value);stats['max']=max(stats['max'],value)
            for key in self.flags:
                flag=bool(info.get(key));self.tasks[key]+=int(flag and not self.flags[key][i]);self.flags[key][i]=flag
            if done[i]:
                if not np.isfinite(info['terminal_observation']).all():raise FloatingPointError('Nonfinite terminal observation')
                error=abs(self.running_returns[i]-info['episode_return']);self.max_episode_error=max(self.max_episode_error,error)
                if error>8*eps*max(1.,self.running_abs_returns[i]):raise AssertionError('Episode return mismatch')
                self.episode_counts[info['reason']]+=1
                self.tasks['holding_failure']+=int(info.get('holding_failure',False))
                for reason in ('finger_penetration','body_collision','timeout'):self.tasks[reason]+=int(info['reason']==reason)
                self.running_returns[i]=0.;self.running_abs_returns[i]=0.
                for key in self.flags:self.flags[key][i]=False
    def _on_rollout_end(self):
        self._sync();self.collection_seconds=time.perf_counter()-self.collection_start
        super()._on_rollout_end()
        self.pending={'phase':self.training_env.phase.name,'training_timesteps':self.model.num_timesteps,
          'requested_mixture':list(self.training_env.phase.weights),'rollout_collection_seconds':self.collection_seconds,
          'transitions_per_second':self.model.n_steps*self.training_env.n/self.collection_seconds,
          'weight_hash_before':self.weight_before,'before_update':self.before}
        save_json(self.directory/'performance.json',{'updates':self.integration_rows,'pending_rollout':self.pending})
        original=self.model.train
        def timed_update():
            self._sync();started=time.perf_counter()
            try:return original()
            finally:
                self._sync();self.update_seconds=time.perf_counter()-started
                # Never serialize the measurement closure in a PPO checkpoint.
                self.model.__dict__.pop('train',None)
        self.model.train=timed_update
    def capture(self):
        previous=len(self.rows);super().capture()
        if len(self.rows)==previous or not hasattr(self,'pending'):return
        env=self.training_env;assert_trainable(self.model)
        raw=self.model.logger.name_to_value
        ppo={key:float(raw.get('train/'+key,np.nan)) for key in PPO_FIELDS}
        buffer=self.model.rollout_buffer
        finite_buffer=all(np.isfinite(getattr(buffer,key)).all() for key in ('observations','actions','rewards','values','returns','advantages','log_probs'))
        finite_weights=all(bool(torch.isfinite(p).all()) for p in self.model.policy.parameters())
        finite_metrics=all(np.isfinite(value) for value in ppo.values()) and all(np.isfinite(value) for key,value in raw.items() if key.startswith('train/') and np.isscalar(value))
        starts=env.integration_initials[self.initial_offset:];self.initial_offset=len(env.integration_initials)
        generation=env.generation_seconds-self.generation_start;self.generation_start=env.generation_seconds
        for stats in self.rewards.values():
            stats['mean']=stats['sum']/stats['count'];stats['std']=float(np.sqrt(max(0.,stats['sum_squares']/stats['count']-stats['mean']**2)))
        mixture=json.loads(self.path.with_name('rollout_mixture.jsonl').read_text().splitlines()[-1])['mixture_accounting']
        row={**self.pending,'ppo_update_seconds':self.update_seconds,'generation_seconds':generation,
          'model_initializations':1,'optimizer_initializations':1,'optimizer_replacements':0,'after_update':continuity_snapshot(self.model),
          'trainable_parameters':sum(p.numel() for p in self.model.policy.parameters() if p.requires_grad),
          'finite_buffer':bool(finite_buffer),'finite_weights':bool(finite_weights),'finite_ppo_metrics':bool(finite_metrics),
          'mixture_accounting':mixture,'requested_initial_counts':{k:env.reset_counts[k]['reset_requests']-self.baseline_counts[k]['reset_requests'] for k in 'ABC'},
          'generation_failure_reasons':dict(Counter({reason:sum(m.get('generation_failure_reasons',{}).get(reason,0) for m in starts) for reason in {reason for m in starts for reason in m.get('generation_failure_reasons',{})}})),
          'reset_count_deltas':{k:{field:env.reset_counts[k][field]-self.baseline_counts[k][field] for field in env.reset_counts[k]} for k in 'ABC'},
          'remaining_seconds':{k:[m['remaining_time_s'] for m in starts if m['initial_kind']==k] for k in 'BC'},
          'initial_selection_counts':dict(Counter(m['initial_kind'] for m in starts)),
          'bank':{'capacity':env.bank.max_bank,'size':len(env.bank),'history_seen':env.bank.seen,'snapshots_seen':env.snapshots_seen,'updates_this_rollout':env.bank.seen-self.bank_seen_start,
                  'fixed_size':len(env.bank.fixed),'history_size':len(env.bank.history),'recent_size':len(env.bank.recent)},
          'task_event_counts':{key:int(self.tasks[key]) for key in ('normal_pickup_new','holding_failure','arrived','placed','finger_penetration','body_collision','timeout')},'termination_counts':dict(self.episode_counts),'reward_components':self.rewards,
          'max_step_reward_sum_error':self.max_step_error,'max_episode_return_error':self.max_episode_error,
          'ppo':ppo,'memory':memory_snapshot()}
        self.integration_rows.append(row);append_jsonl(self.directory/'mixed_updates.jsonl',row)
        save_json(self.directory/'performance.json',{'updates':[{key:r[key] for key in ('phase','training_timesteps','rollout_collection_seconds','ppo_update_seconds','generation_seconds','transitions_per_second','memory')} for r in self.integration_rows]})
        if not finite_buffer or not finite_weights or not finite_metrics:raise FloatingPointError('Nonfinite integration diagnostics; partial logs saved')
        del self.pending

def summarize_phases(rows):
    """Pool already-recorded sufficient statistics; no simulator recomputation."""
    result={}
    for name in dict.fromkeys(r['phase'] for r in rows):
        selected=[r for r in rows if r['phase']==name];components={}
        for key in {k for r in selected for k in r['reward_components']}:
            parts=[r['reward_components'][key] for r in selected if key in r['reward_components']]
            n=sum(p['count'] for p in parts);total=sum(p['sum'] for p in parts);sq=sum(p['sum_squares'] for p in parts)
            components[key]={'count':n,'sum':total,'mean':total/n,'std':float(np.sqrt(max(0.,sq/n-(total/n)**2))),
                             'min':min(p['min'] for p in parts),'max':max(p['max'] for p in parts)}
        collection=sum(r['rollout_collection_seconds'] for r in selected)
        transitions={k:sum(r['mixture_accounting']['by_initial_state'][k]['transitions'] for r in selected) for k in 'ABC'}
        result[name]={'rollouts':len(selected),'requested_mixture':selected[0]['requested_mixture'],
          'transitions_by_kind':transitions,'transitions_per_second':sum(transitions.values())/collection,
          'requested_initial_counts':{k:sum(r['requested_initial_counts'][k] for r in selected) for k in 'ABC'},
          'initial_selection_counts':{k:sum(r['initial_selection_counts'].get(k,0) for r in selected) for k in 'ABC'},
          'reset_count_deltas':{k:{f:sum(r['reset_count_deltas'][k][f] for r in selected) for f in selected[0]['reset_count_deltas'][k]} for k in 'ABC'},
          'remaining_seconds':{k:[v for r in selected for v in r['remaining_seconds'][k]] for k in 'BC'},
          'task_event_counts':{key:sum(r['task_event_counts'].get(key,0) for r in selected) for key in ('normal_pickup_new','holding_failure','arrived','placed','finger_penetration','body_collision','timeout')},
          'termination_counts':dict(sum((Counter(r['termination_counts']) for r in selected),Counter())),
          'reward_components':components,'ppo':{k:[r['ppo'][k] for r in selected] for k in PPO_FIELDS},
          'collection_seconds':collection,'update_seconds':sum(r['ppo_update_seconds'] for r in selected),
          'generation_seconds':sum(r['generation_seconds'] for r in selected),
          'before':selected[0]['before_update'],'after':selected[-1]['after_update'],'bank_end':selected[-1]['bank']}
    return result

def _execute_mixed(config,bank,phases,directory,device,rollout_steps=64,environment_options=None):
    """Shared test plumbing; private CPU micro tests supply smaller copied phases."""
    directory=Path(directory);expected_steps=sum(p.max_steps for p in phases)
    expected_updates=expected_steps//(64*rollout_steps)
    report={'status':'running','device':str(device),'seed':42,'robots':64,'rollout_steps_per_robot':rollout_steps,'cuda_verified':False,'config':asdict(config),
      'phases':[asdict(p) for p in phases],'expected_transitions':expected_steps,'expected_rollouts':expected_updates}
    directory.mkdir(parents=True,exist_ok=False)
    save_json(directory/'mixed_curriculum_smoke_report.json',report)
    # Exclude all integration-test checkpoints from ordinary best-model selection.
    save_json(directory/'test_only.json',{'test_only':True,'integration_smoke':True})
    diagnostics=None
    def factory(path):
        nonlocal diagnostics
        diagnostics=MixedDiagnostics(path);return diagnostics
    try:
        model,training_report=train(config,bank,[],phases,directory/'training',seed=42,device=device,robots=64,
            rollout_steps=rollout_steps,eval_updates=1,selection_seeds=[120000],evaluation_mode='integration_smoke',
            environment_factory=IntegrationEnv,diagnostics_factory=factory,environment_options=environment_options,show_progress=True)
        rows=diagnostics.integration_rows
        totals={k:sum(r['mixture_accounting']['by_initial_state'][k]['transitions'] for r in rows) for k in 'ABC'}
        boundary=[json.loads(line) for line in (directory/'training/phase_continuity.jsonl').read_text().splitlines()]
        enter=[r for r in boundary if r['event']=='phase_enter'];exit_rows=[r for r in boundary if r['event']=='phase_exit']
        same_between=all(enter[i]['before']==exit_rows[i-1]['state'] for i in range(1,len(enter)))
        checks={'completed_rollouts':len(rows)==expected_updates,'transitions_match':sum(totals.values())==expected_steps==model.num_timesteps,
          'all_initial_kinds_used':all(v>0 for v in totals.values()),'model_initialized_once':training_report['model_initializations']==1,
          'optimizer_never_replaced':training_report['optimizer_replacements']==0,
          'phase_boundaries_unchanged':all(r['unchanged_across_boundary'] for r in enter) and same_between,
          'all_parameters_trainable':all(r['after_update']['all_parameters_trainable'] for r in rows),
          'finite_values':all(r['finite_buffer'] and r['finite_weights'] and r['finite_ppo_metrics'] for r in rows)}
        failures=sum(sum(v['generation_failures'] for v in r['reset_count_deltas'].values()) for r in rows)
        fallbacks=sum(sum(v['fallbacks'] for v in r['reset_count_deltas'].values()) for r in rows)
        requests=sum(sum(v['reset_requests'] for v in r['reset_count_deltas'].values()) for r in rows)
        report.update(status='completed',checks=checks,passed=all(checks.values()),cuda_verified=str(device).startswith('cuda') and all(checks.values()),
          model_initializations=training_report['model_initializations'],optimizer_initializations=1,optimizer_replacements=training_report['optimizer_replacements'],
          training=training_report,updates=rows,phase_summary=summarize_phases(rows),transitions_by_kind=totals,phase_continuity=boundary,
          reset_generation_failures=failures,reset_requests=requests,fallbacks=fallbacks,
          fallback_rate=fallbacks/requests if requests else None,
          generation_failure_attempt_rate=failures/(requests+failures) if requests+failures else None,
          note='Success rates are diagnostics, not pass criteria. CPU micro-test completion is not CUDA verification.')
        if not all(checks.values()):report['status']='checks_failed'
        return report
    except BaseException as error:
        report.update(status='failed',passed=False,error_type=type(error).__name__,reason=str(error),
                      updates=diagnostics.integration_rows if diagnostics is not None else [])
        raise
    finally:
        # Existing per-update files are authoritative; expose requested names at
        # the integration directory without recomputing their statistics.
        for name in ('rollout_mixture.jsonl','ppo_updates.jsonl','performance.json'):
            source=directory/'training'/name
            if source.exists():
                import shutil
                shutil.copyfile(source,directory/name)
        save_json(directory/'mixed_curriculum_smoke_report.json',report)

@recorded('mixed_curriculum_smoke')
def run_mixed_curriculum_smoke(config,train_bank,validation_bank,phases,directory,device='cuda',environment_options=None):
    if torch.device(device).type!='cuda' or not torch.cuda.is_available():raise RuntimeError('Mixed CUDA integration must run on an available CUDA device; not silently downgraded to CPU')
    test_phases=smoke_phases(phases)
    if sum(p.max_steps for p in test_phases)!=32768:raise AssertionError('Fixed integration budget changed')
    report=_execute_mixed(config,train_bank,test_phases,directory,device,rollout_steps=64,environment_options=environment_options)
    cuda_file=Path(directory).parent/'cuda_test_results.json'
    report['cuda_unit_test_status']=json.loads(cuda_file.read_text()).get('status','not_run') if cuda_file.exists() else 'not_run'
    report['cuda_unit_skip_is_pass']=False
    report['integration_passed']=report['passed']
    report['validation_bundle_passed']=bool(report['passed'] and report['cuda_unit_test_status']=='passed')
    save_json(Path(directory)/'mixed_curriculum_smoke_report.json',report)
    if not report['passed']:raise AssertionError('Mixed integration checks failed; report saved')
    return report
