"""One newly initialized, fully trainable PPO carried across every phase."""
from dataclasses import asdict,replace
from pathlib import Path
import copy,hashlib,random,time
import numpy as np
import torch
from stable_baselines3 import PPO
from .env import MixedTaskEnv,Phase,DEFAULT_PHASES
from .state import dump
from .progress import TrainingProgress
from .best_checkpoint import BestCheckpoints
from .update_stability import UpdateDiagnostics
from .experiment_logs import recorded,continuity_snapshot,append_jsonl,memory_snapshot
from .validation import validate_training,seeds_valid,evaluation_counts

def assert_trainable(model):
    parameters=list(model.policy.parameters())
    if not parameters or not all(p.requires_grad for p in parameters):raise AssertionError('Every PPO parameter must stay trainable')
    owned={id(p) for group in model.policy.optimizer.param_groups for p in group['params']}
    if owned!={id(p) for p in parameters}:raise AssertionError('Optimizer must own the complete Actor-Critic')

def model_hash(model):
    digest=hashlib.sha256()
    for key,value in sorted(model.policy.state_dict().items()):digest.update(key.encode());digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()

def make_model(env,config,seed=42,device='cpu',rollout_steps=64,verbose=0,target_kl=None,sde_freq=0):
    if abs(env.c.gamma-config.gamma)>1e-12:raise ValueError('PPO/PBRS gamma mismatch')
    if env.observation_space.shape!=(getattr(env,'sensor_observation_dimension',97),) or env.action_space.shape!=(5,):raise ValueError('Shared observation/action interface required')
    # Exactly one constructor per independent seed. No checkpoint or old layer
    # enters this path; both actor and critic start from random initialization.
    model=PPO('MlpPolicy',env,learning_rate=config.learning_rate,n_steps=rollout_steps,
      batch_size=config.batch_size,n_epochs=config.n_epochs,gamma=config.gamma,
      clip_range=config.clip_range,policy_kwargs={'net_arch':dict(pi=[64,64],vf=[64,64])},
      seed=seed,device=device,verbose=verbose,target_kl=target_kl,
      use_sde=bool(sde_freq),sde_sample_freq=sde_freq or -1)
    # Distribution construction consumes different random draws. Reapply SB3's
    # orthogonal gains to shared modules using a private, device-local seed.
    from functools import partial
    policy=model.policy
    devices=[model.device.index or torch.cuda.current_device()] if model.device.type=='cuda' else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        for module,gain in ((policy.features_extractor,2**.5),(policy.mlp_extractor,2**.5),
                            (policy.action_net,.01),(policy.value_net,1.)):
            module.apply(partial(policy.init_weights,gain=gain))
    with torch.no_grad():
        obs=model.policy.obs_to_tensor(env.reset())[0]
        if sde_freq:
            distribution=model.policy.get_distribution(obs).distribution
            scale=distribution.variance.mean(0).sqrt().clamp_min(1e-6)
            model.policy.log_std.sub_(scale.log())
        distribution=model.policy.get_distribution(obs).distribution
        model.initial_exploration=dict(use_sde=bool(sde_freq),sde_sample_freq=sde_freq,
            observation_seed=seed, action_std_rms=distribution.variance.mean(0).sqrt().cpu().tolist(),
            log_std=model.policy.log_std.detach().cpu().tolist(),
            policy_kwargs=model.policy_kwargs)
    import hashlib
    digest=hashlib.sha256()
    for name,param in sorted(model.policy.state_dict().items()):
        if name!='log_std':
            digest.update(name.encode());digest.update(param.detach().cpu().numpy().tobytes())
    model.initial_exploration['common_weight_sha256']=digest.hexdigest()
    assert_trainable(model);return model

def summarize(rows):
    n=len(rows)
    def rate(key):return float(np.mean([bool(row.get(key,False)) for row in rows])) if n else None
    original=[row for row in rows if not row.get('initially_held')]
    new=[row for row in original if row.get('normal_pickup_new')]
    def average(key,subset=rows):
        values=[row[key] for row in subset if row.get(key) is not None]
        return float(np.mean(values)) if values else None
    return {'episodes':n,'normal_pickup_rate':float(np.mean([bool(row.get('normal_pickup_new')) for row in original])) if original else None,
      'original_start_episodes':len(original),'initially_held_episodes':n-len(original),
      'normal_pickup_count':len(new),'body_collision_rate':rate('collision'),
      'finger_penetration_rate':float(np.mean([bool(r.get('left_finger_penetration') or r.get('right_finger_penetration') or r.get('root_penetration')) for r in rows])) if n else None,
      'grasp_time_mean_s':average('grasp_time_s',new),'episode_return_mean':average('episode_return'),
      'episode_reward_component_mean':{key:float(np.mean([r['episode_reward_components'].get(key,0.) for r in rows if 'episode_reward_components' in r]))
          for key in {k for r in rows for k in r.get('episode_reward_components',{})}},
      'left_finger_penetration_rate':rate('left_finger_penetration'),
      'right_finger_penetration_rate':rate('right_finger_penetration'),'root_penetration_rate':rate('root_penetration'),
      'grasp_speed_mean_m_s':average('grasp_speed_m_s',new),'pre_grasp_lateral_mean_m':average('pre_grasp_lateral_m',new),
      'pre_grasp_lateral_abs_mean_m':float(np.mean([abs(row['pre_grasp_lateral_m']) for row in new if row.get('pre_grasp_lateral_m') is not None])) if any(row.get('pre_grasp_lateral_m') is not None for row in new) else None,
      'transport_arrival_rate':rate('arrived'),'placement_success_rate':rate('placed'),
      'training_objective_success_rate':rate('training_success'),
      'minimum_destination_distance_mean_m':average('minimum_destination_distance_m'),
      'pre_contact_heading_abs_mean_deg':float(np.mean([abs(np.rad2deg(r['pre_contact_heading_error_rad'])) for r in rows if r.get('pre_contact_heading_error_rad') is not None])) if any(r.get('pre_contact_heading_error_rad') is not None for r in rows) else None,
      'terminal_heading_abs_mean_deg':float(np.mean([abs(np.rad2deg(r['gripper_target_angle_error_rad'])) for r in rows if r.get('gripper_target_angle_error_rad') is not None])) if any(r.get('gripper_target_angle_error_rad') is not None for r in rows) else None,
      'holding_failure_rate':rate('holding_failure'),
      'timeout_rate':float(np.mean([row['reason']=='timeout' for row in rows])) if n else None,
      'out_of_bounds_rate':float(np.mean([row['reason']=='out_of_bounds' for row in rows])) if n else None,
      'termination_counts':{reason:sum(row['reason']==reason for row in rows) for reason in sorted({r['reason'] for r in rows})}}

def grouped(rows):
    return {'all':summarize(rows),'by_initial_state':{kind:summarize([r for r in rows if r['initial_kind']==kind]) for kind in ('A','B','C')}}

def rng_snapshot():return (random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
def rng_restore(saved):
    random.setstate(saved[0]);np.random.set_state(saved[1]);torch.set_rng_state(saved[2])
    if saved[3] is not None:torch.cuda.set_rng_state_all(saved[3])

def evaluate_component(model,config,bank,seeds,kind='A',pickup_only=False,device='cpu',robots=64,progress=None):
    from .validation import positive_int
    positive_int(robots,'evaluation robots');seeds_valid(seeds,'evaluation seeds')
    if model.gamma!=config.gamma:raise ValueError('Evaluation gamma must match PPO')
    weights=tuple(float(label==kind) for label in ('A','B','C'))
    phase=Phase('independent_'+kind,weights,pickup_only=pickup_only)
    rows=[];started=time.monotonic();label='A（把持のみ）' if pickup_only else kind
    if progress is not None:progress.evaluation_tick(label,0,len(seeds),0.)
    for offset in range(0,len(seeds),min(64,robots)):
        selected=list(seeds[offset:offset+min(64,robots)])
        # No duplicate robot simulations for padding a partial batch.
        env=MixedTaskEnv(config,len(selected),device,phase,copy.deepcopy(list(bank)),seed=int(selected[0]),
                         collect=False,auto_reset=False,evaluation=True)
        try:
            env._reset_indices(list(range(len(selected))),selected)
            obs=env.observation().cpu().numpy();finished=np.zeros(len(selected),bool)
            episode_components=[{} for _ in selected]
            while not finished.all():
                action=model.predict(obs,deterministic=True)[0];obs,_,dones,infos=env.step(action)
                for i in np.flatnonzero(~finished):
                    for key,value in infos[i]['reward_components'].items():episode_components[i][key]=episode_components[i].get(key,0.)+float(value)
                for i in np.flatnonzero(dones&~finished):
                    row={k:copy.deepcopy(v) for k,v in infos[i].items() if k!='terminal_observation'}
                    row.update(evaluation_seed=int(selected[i]),evaluation_kind=kind,evaluation_pickup_only=pickup_only,episode_reward_components=dict(episode_components[i]))
                    rows.append(row);finished[i]=True
                if progress is not None:progress.evaluation_tick(label,len(rows),len(seeds),time.monotonic()-started)
        finally:env.close()
    return {'metrics':summarize(rows),'episodes':rows,'pickup_only':pickup_only,
            'evaluation_robots':min(64,robots,len(seeds)),'counts':evaluation_counts({'task':{'episodes':rows}})['task']}

def evaluate(model,config,bank,seeds,device='cpu',components=True,pickup_probe=False,component_episodes=None,progress=None,include_original_start=True):
    saved=rng_snapshot();before=model_hash(model);training_mode=model.policy.training
    try:
        result={}
        if include_original_start:result['original_start']=evaluate_component(model,config,(),seeds,'A',False,device,progress=progress)
        if pickup_probe:result['pickup_probe']=evaluate_component(model,config,(),seeds,'A',True,device,progress=progress)
        if components:
            component_seeds=list(seeds[:component_episodes]) if component_episodes else list(seeds)
            for kind in ('B','C'):result[kind]=evaluate_component(model,config,bank,component_seeds,kind,False,device,progress=progress)
        if before!=model_hash(model):raise AssertionError('Evaluation mutated PPO weights')
        return result
    finally:model.policy.set_training_mode(training_mode);rng_restore(saved)

def phase_passed(index,phase,evaluation):
    if phase.pickup_only:
        return evaluation['pickup_probe']['metrics']['normal_pickup_rate']>=phase.pickup_threshold
    original=evaluation['original_start']['metrics']
    if (original['normal_pickup_rate'] or 0)<phase.pickup_threshold:return False
    if phase.weights[1] and evaluation['B']['metrics']['placement_success_rate']<phase.short_placement_threshold:return False
    if phase.weights[2] and evaluation['C']['metrics']['placement_success_rate']<phase.long_placement_threshold:return False
    if index>=2 or index==0:
        return original['placement_success_rate']>=phase.full_placement_threshold
    return True

def optimizer_steps(model):
    values=[int(v['step'].item() if hasattr(v['step'],'item') else v['step']) for v in model.policy.optimizer.state.values() if 'step' in v]
    return max(values,default=0)

@recorded('training')
def train(config,train_bank,validation_bank,phases,directory,seed=42,device='cpu',robots=64,
          rollout_steps=64,eval_updates=8,selection_seeds=tuple(range(20000,20020)),eval_episodes=20,
          show_progress=True,progress_interval_seconds=10.,evaluation_hook=None,evaluation_mode='curriculum',target_kl=None,
          confirmation_seeds=tuple(range(100000,100100)),environment_options=None,
          environment_factory=None,diagnostics_factory=None,evaluation_factory=None,sde_freq=0):
    budgets=validate_training(config,phases,robots,rollout_steps,eval_updates,selection_seeds,seed,confirmation_seeds)
    if show_progress:
        for budget in budgets:print('[学習予算]',budget,flush=True)
    if target_kl is not None and (not np.isfinite(target_kl) or target_kl<=0):raise ValueError('target_kl must be positive')
    if robots!=64:raise ValueError('Production training requires 64 parallel robots')
    if not phases:raise ValueError('At least one phase required')
    if not selection_seeds or len(set(selection_seeds))!=len(selection_seeds):raise ValueError('Distinct nonempty model-selection seeds required')
    if evaluation_mode not in ('curriculum','pickup_only','integration_smoke'):raise ValueError('Unknown evaluation mode')
    if evaluation_mode=='pickup_only' and any(not p.pickup_only for p in phases):raise ValueError('Pickup-only evaluation requires pickup-only training phases')
    if {s['seed'] for s in train_bank}&{s['seed'] for s in validation_bank}:raise ValueError('State-template train/validation split overlaps')
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
    config=replace(config,seed=int(seed));rollout=robots*rollout_steps
    if show_progress:print(f'[学習準備] seed={seed}・{robots}台の環境と単一PPOを準備しています。',flush=True)
    environment_options=dict(environment_options or {})
    allowed={'max_bank','reset_attempts','relocate_attempts','bank_config','reset_warning_rate','reset_stop_rate','reset_stop_windows'}
    if not set(environment_options)<=allowed:raise ValueError('Unsupported training environment option')
    env=(environment_factory or MixedTaskEnv)(config,robots,device,phases[0],train_bank,seed=seed,collect=True,**environment_options)
    progress=TrainingProgress(directory,env,progress_interval_seconds,show_progress)
    best=BestCheckpoints(directory,selection_seeds,show_progress)
    records=[];phase_results=[];started=time.perf_counter()
    try:
        model=make_model(env,config,seed,device,rollout_steps,target_kl=target_kl,sde_freq=sde_freq)
        diagnostics=(diagnostics_factory or UpdateDiagnostics)(directory)
        identity=(id(model),id(model.policy),id(model.policy.optimizer))
        initial_hash=model_hash(model)
        dump(directory/'protocol.json',{'config':asdict(config),'phases':[asdict(p) for p in phases],
          'robots':robots,'rollout_steps_per_robot':rollout_steps,'seed':seed,'target_kl':target_kl,
          'budgets':budgets,'confirmation_seeds':list(confirmation_seeds),
          'observation_semantics':{'revision':3 if getattr(env,'sensor_observations',False) else 2,'dimension':env.observation_space.shape[0],'action_dimension':5,'remaining_time':'(episode_limit-time)/config.duration'},
          'environment_options':environment_options,'bank_configuration':{k:v for k,v in env.bank.export().items() if k not in ('fixed','history','recent')},
          'selection_seeds':list(selection_seeds),'pretrained_weights_used':False,
          'initial_exploration':model.initial_exploration,'initial_weight_hash':initial_hash,'model_initializations':1,'all_parameters_trainable':True,
          'train_reference_seeds':[s['seed'] for s in train_bank],
          'validation_reference_seeds':[s['seed'] for s in validation_bank]})
        for index,phase in enumerate(phases):
            if hasattr(diagnostics,'phase_begin'):diagnostics.phase_begin(env)
            boundary_before=continuity_snapshot(model)
            env.configure_phase(phase)
            # Force a fresh rollout from the new reset mixture, retaining every
            # PPO/Adam state object, update count and cumulative time step.
            model.set_env(env,force_reset=True)
            boundary_after=continuity_snapshot(model)
            append_jsonl(directory/'phase_continuity.jsonl',{'event':'phase_enter','phase':phase.name,
                'before':boundary_before,'after':boundary_after,'unchanged_across_boundary':boundary_before==boundary_after,
                'memory':memory_snapshot()})
            phase_begin=model.num_timesteps;passed=False;last_evaluation=None;phase_training=[]
            budget=budgets[index]['actual_max_steps']
            phase_counter_start=copy.deepcopy(env.reset_counts);phase_transition_start=env.transition_counts.copy()
            last_confirmation=None;transition_reason='budget_exhausted'
            progress.set_phase(phase,index,len(phases),phase_begin,budget)
            while model.num_timesteps-phase_begin<budget:
                chunk=min(eval_updates*rollout,budget-(model.num_timesteps-phase_begin))
                old_optimizer_step=optimizer_steps(model)
                model.learn(total_timesteps=chunk,reset_num_timesteps=False,callback=[progress,diagnostics])
                diagnostics.capture()
                if identity!=(id(model),id(model.policy),id(model.policy.optimizer)):raise AssertionError('Actor-Critic or optimizer replaced')
                assert_trainable(model)
                if optimizer_steps(model)<=old_optimizer_step:raise AssertionError('Optimizer did not continue')
                episodes=env.completed[:];env.completed.clear();phase_training.extend(episodes)
                evaluation_started=time.perf_counter()
                if evaluation_mode=='integration_smoke':last_evaluation={}
                else:
                    last_evaluation=(evaluation_factory or evaluate)(model,config,validation_bank,list(selection_seeds),device,
                        components=not phase.pickup_only,pickup_probe=phase.pickup_only,component_episodes=eval_episodes,progress=progress,
                        include_original_start=evaluation_mode!='pickup_only')
                if evaluation_mode=='integration_smoke':progress.status('統合テスト更新')
                else:progress.evaluation_result(last_evaluation)
                record={'phase':phase.name,'training_timesteps':model.num_timesteps,
                  'selection_evaluation_seconds':time.perf_counter()-evaluation_started,
                  'elapsed_training_wall_seconds':time.perf_counter()-started,
                  'phase_timesteps':model.num_timesteps-phase_begin,'optimizer_step':optimizer_steps(model),
                  'training_mixture':grouped(episodes),'independent_evaluation':last_evaluation,
                  'held_bank_size':len(env.bank),'all_parameters_trainable':True,
                  'ppo_update_metrics':diagnostics.rows[-1] if diagnostics.rows else None}
                record['best_checkpoint_updates']=best.update(model,last_evaluation,phase.name,optimizer_steps(model))
                records.append(record);dump(directory/'learning_curve.json',records)
                model.save(directory/'latest_single_ppo')
                dump(directory/'training_held_bank.json',env.bank.export())
                if evaluation_hook is not None:evaluation_hook(record,model)
                enough=model.num_timesteps-phase_begin>=phase.min_steps
                candidate=enough and phase.advance_rule=='evaluation' and phase_passed(index,phase,last_evaluation)
                record['normal_evaluation_counts']=evaluation_counts(last_evaluation)
                if candidate:
                    last_confirmation=(evaluation_factory or evaluate)(model,config,validation_bank,list(confirmation_seeds),device,
                        components=not phase.pickup_only,pickup_probe=phase.pickup_only,progress=progress,
                        include_original_start=evaluation_mode!='pickup_only')
                    passed=phase_passed(index,phase,last_confirmation)
                    record['confirmation_evaluation']=last_confirmation
                    record['confirmation_counts']=evaluation_counts(last_confirmation)
                    record['transition_reason']='normal_and_confirmation_passed' if passed else 'confirmation_failed'
                    if passed:transition_reason='normal_and_confirmation_passed'
                dump(directory/'learning_curve.json',records)
                health=env.reset_health()
                if health['stop_requested']:
                    model.save(directory/'reset_generation_failure_checkpoint')
                    dump(directory/'reset_generation_stop.json',{'health':health,'counts':env.reset_counts})
                    raise RuntimeError('Persistent held-reset failure; checkpoint saved')
                if passed:break
            if phase.advance_rule=='steps':passed=True;transition_reason='explicit_step_budget_completed'
            phase_result={'phase':phase.name,'passed':passed,'advance_rule':phase.advance_rule,
              'steps':model.num_timesteps-phase_begin,'training_mixture':grouped(phase_training),
              'independent_evaluation':last_evaluation,'confirmation_evaluation':last_confirmation,
              'transition_reason':transition_reason,'transition_training_timesteps':model.num_timesteps,
              'mixture_accounting':env.accounting(phase_counter_start,phase_transition_start,phase_training)}
            phase_results.append(phase_result);dump(directory/'phase_results.json',phase_results)
            progress.status('Phase達成' if passed else 'Phase上限・閾値未達')
            model.save(directory/f'{index+1}_{phase.name}_single_ppo')
            append_jsonl(directory/'phase_continuity.jsonl',{'event':'phase_exit','phase':phase.name,'state':continuity_snapshot(model),'memory':memory_snapshot()})
            if not passed:break
        report={'seed':seed,'phases':phase_results,'all_phases_passed':len(phase_results)==len(phases) and all(r['passed'] for r in phase_results),
          'training_timesteps':model.num_timesteps,'wall_seconds':time.perf_counter()-started,
          'model_initializations':1,'optimizer_replacements':0,'all_parameters_trainable':True,
          'trainable_parameters':sum(p.numel() for p in model.policy.parameters()),
          'initial_weight_hash':initial_hash,'final_weight_hash':model_hash(model),
          'normal_capture_snapshots_added':env.snapshots_seen,'rejected_snapshots':env.rejected_snapshots,
          'pretrained_weights_used':False,'final_original_start_evaluation_run':False}
        report['directory']=str(directory.resolve());report['best_checkpoints']=best.entries
        dump(directory/'training_report.json',report);progress.status('学習終了',all_phases_passed=report['all_phases_passed']);return model,report
    finally:env.close()

def smoke(config,bank,device='cpu'):
    """Two tiny updates and mixture resets; never runs the curriculum budget."""
    cfg=replace(config,n_epochs=1,batch_size=64)
    env=MixedTaskEnv(cfg,64,device,DEFAULT_PHASES[0],bank,seed=81)
    try:
        model=make_model(env,cfg,81,device,rollout_steps=2)
        identity=(id(model),id(model.policy.optimizer));model.learn(128)
        first_steps=optimizer_steps(model);hash1=model_hash(model)
        env.configure_phase(DEFAULT_PHASES[2]);model.set_env(env,force_reset=True)
        model.learn(128,reset_num_timesteps=False)
        assert_trainable(model)
        assert identity==(id(model),id(model.policy.optimizer)) and optimizer_steps(model)>first_steps
        assert model_hash(model)!=hash1
        return {'passed':True,'robots':64,'observation_dim':97,'action_dim':5,
          'training_transitions':model.num_timesteps,'model_initializations':1,
          'optimizer_continued':True,'all_parameters_trainable':True,
          'reset_kind_counts':{k:int(np.sum(env.reset_kinds==k)) for k in ('A','B','C')}}
    finally:env.close()

def multi_seed(config,train_bank,validation_bank,phases,directory,training_seeds=(42,142,242),
               selection_seeds=tuple(range(20000,20020)),final_seeds=tuple(range(30000,30020)),**kwargs):
    seeds_valid(training_seeds,'training_seeds');seeds_valid(selection_seeds,'selection_seeds');seeds_valid(final_seeds,'final_seeds')
    confirmations=kwargs.get('confirmation_seeds',tuple(range(100000,100100)))
    seeds_valid(confirmations,'confirmation_seeds')
    groups=[set(training_seeds),set(selection_seeds),set(final_seeds),set(confirmations)]
    if any(groups[i]&groups[j] for i in range(len(groups)) for j in range(i+1,len(groups))):raise ValueError('Training/selection/final/confirmation seeds overlap')
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
    records=[]
    for seed in training_seeds:
        model,report=train(config,train_bank,validation_bank,phases,directory/f'seed_{seed}',
            seed=seed,selection_seeds=selection_seeds,**kwargs)
        final=evaluate(model,config,validation_bank,list(final_seeds),kwargs.get('device','cpu'),components=False)
        dump(directory/f'seed_{seed}'/'final_original_start.json',final)
        records.append({'seed':seed,'training':report,'final_original_start':final['original_start']['metrics']})
        del model
    rates=[r['final_original_start']['placement_success_rate'] for r in records]
    result={'runs':records,'summary':{'training_seeds':list(training_seeds),'placement_rate_mean':float(np.mean(rates)),
        'placement_rate_std':float(np.std(rates)),'final_evaluation_seeds':list(final_seeds)}}
    dump(directory/'replicates.json',result);return result
