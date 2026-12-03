"""Opt-in reward-coefficient search; every trial learns a fresh single PPO."""
from dataclasses import asdict,replace
from pathlib import Path
import csv,hashlib,json,sys
import numpy as np
from .env import Phase,DEFAULT_PHASES
from .state import dump
from .training import train
from .validation import positive_int,seeds_valid
from .best_checkpoint import evaluate_best_checkpoint

PENALTIES={'reward_collision','reward_penetration','reward_timeout','reward_failure'}
PICKUP_SPACE={
 'reward_reach':(1.,16.,True),'reward_insertion':(.1,12.,True),
 'reward_heading':(0.,6.,False),'reward_distance':(.05,2.,True),
 'reward_time':(.01,.6,True),'reward_collision':(5.,40.,True),
 'reward_penetration':(3.,30.,True),'reward_timeout':(.5,12.,True),
 'reward_failure':(1.,15.,True)}
PLACEMENT_SPACE={**PICKUP_SPACE,'reward_transport':(1.,30.,True)}

def _optuna():
    try:import optuna
    except ImportError as error:
        raise ImportError('Optuna is optional. Run the notebook Optuna installation cell first.') from error
    return optuna

def _runtime_fingerprint():
    from .best_checkpoint import runtime_fingerprint
    return runtime_fingerprint()

def apply_params(config,params):
    if not set(params)<=set(PLACEMENT_SPACE):raise ValueError('Only reward coefficients may be applied')
    return replace(config,**{name:-float(value) if name in PENALTIES else float(value) for name,value in params.items()})

def _validate(config,objective,space,robots,steps,rollout_steps,training_seeds,evaluation_seeds,excluded_seeds):
    if robots!=64:raise ValueError('Optuna trials must keep 64 parallel robots')
    positive_int(rollout_steps,'rollout_steps');positive_int(steps,'trial_steps')
    seeds_valid(training_seeds,'training_seeds');seeds_valid(evaluation_seeds,'evaluation_seeds')
    if set(training_seeds)&(set(evaluation_seeds)|set(excluded_seeds)|set(range(100000,100100))):raise ValueError('Training seeds overlap evaluation/reserved seeds')
    if steps%(64*rollout_steps*(4 if objective=='placement' else 1)):raise ValueError('Trial budget must be an exact multiple of rollout units for every phase')
    if config.minimum_grasp_speed!=.2:raise ValueError('Baseline minimum_grasp_speed=.2 is fixed during search')
    if objective not in ('pickup','placement'):raise ValueError('Objective must be pickup or placement')
    allowed=PICKUP_SPACE if objective=='pickup' else PLACEMENT_SPACE
    if not space or not set(space)<=set(allowed):raise ValueError('Search only task-relevant reward coefficients; geometry/PPO/bonuses stay fixed')
    if not training_seeds or not evaluation_seeds or len(set(training_seeds))!=len(training_seeds) or len(set(evaluation_seeds))!=len(evaluation_seeds):raise ValueError('Distinct nonempty training and evaluation seeds required')
    if set(evaluation_seeds)&set(excluded_seeds):raise ValueError('Search evaluation seeds overlap confirmation/final/selection seeds')
    if steps<64*rollout_steps*(4 if objective=='placement' else 1):raise ValueError('Trial budget is too short')
    for name,(lo,hi,log) in space.items():
        if not np.isfinite([lo,hi]).all() or lo<0 or lo>=hi or log and lo<=0:raise ValueError('Invalid reward search range: '+name)
        value=abs(getattr(config,name)) if name in PENALTIES else getattr(config,name)
        if not lo<=value<=hi:raise ValueError('Range must include the unchanged baseline: '+name)
        if name in PENALTIES and getattr(config,name)>0:raise ValueError('Penalty signs must be negative')

def _phases(objective,steps,rollout_steps,phases):
    rollout=64*rollout_steps
    if objective=='pickup':
        budget=steps//rollout*rollout
        return [Phase('OptunaPickup',(1.,0.,0.),pickup_only=True,min_steps=budget,max_steps=budget,advance_rule='steps')]
    budget=steps//len(phases)//rollout*rollout
    return [replace(p,max_steps=budget,min_steps=min(p.min_steps,budget)) for p in phases]

def _score(report,objective,checkpoint_selection='best'):
    if checkpoint_selection=='best':
        return float(report['best_checkpoints']['pickup_probe' if objective=='pickup' else 'original_start']['score'])
    evaluation=report['phases'][-1]['independent_evaluation']
    metric=evaluation['pickup_probe' if objective=='pickup' else 'original_start']['metrics']
    return float(metric['normal_pickup_rate' if objective=='pickup' else 'placement_success_rate'])

def _run_seed(config,objective,steps,rollout_steps,phases,directory,seed,evaluation_seeds,
              train_bank,validation_bank,device,eval_updates,show_progress,hook=None,
              checkpoint_selection='best',holdout_seeds=None):
    model,report=train(config,[] if objective=='pickup' else train_bank,[] if objective=='pickup' else validation_bank,
        _phases(objective,steps,rollout_steps,phases),directory,seed=seed,device=device,robots=64,
        rollout_steps=rollout_steps,eval_updates=eval_updates,selection_seeds=evaluation_seeds,
        eval_episodes=len(evaluation_seeds),show_progress=show_progress,evaluation_hook=hook,
        evaluation_mode='pickup_only' if objective=='pickup' else 'curriculum')
    value=_score(report,objective,checkpoint_selection)
    if holdout_seeds is not None:
        if checkpoint_selection=='best':
            result=evaluate_best_checkpoint(directory,holdout_seeds,
                'pickup_probe' if objective=='pickup' else 'original_start',device,
                output_directory=Path(directory)/'heldout_best_evaluation',validation_bank=validation_bank)
            metrics=result['metrics']
        else:
            from .training import evaluate
            result=evaluate(model,config,validation_bank,holdout_seeds,device,components=False,
                pickup_probe=objective=='pickup',include_original_start=objective!='pickup')
            dump(Path(directory)/'heldout_final_evaluation.json',result)
            metrics=result['pickup_probe' if objective=='pickup' else 'original_start']['metrics']
        value=float(metrics['normal_pickup_rate' if objective=='pickup' else 'placement_success_rate'])
    del model
    return value,report

def _snapshot(study,protocol,directory,config):
    optuna=_optuna();completed=[t for t in study.trials if t.state==optuna.trial.TrialState.COMPLETE]
    baseline=[t for t in completed if t.user_attrs.get('baseline')]
    best=max(completed,key=lambda t:t.value) if completed else None
    base=max((t.value for t in baseline),default=None)
    improved=best is not None and base is not None and best.value>base
    rows=[{'number':t.number,'state':t.state.name,'value':t.value,'params':t.params,
           'baseline':bool(t.user_attrs.get('baseline')),'seed_rates':t.user_attrs.get('seed_rates',[])} for t in study.trials]
    report={'protocol':protocol,'trials':rows,'baseline_score':base,'best_score':best.value if best else None,
        'best_trial':best.number if best else None,'best_params':best.params if best else None,
        'best_config':asdict(apply_params(config,best.params)) if best else None,
        'improved_over_baseline':improved,'all_completed_zero':bool(completed) and all(t.value==0 for t in completed),
        'statistically_confirmed':False,'study_database':str(directory/'study.sqlite3'),
        'objective_is_independent_success_rate':True,'pretrained_policy_weights_used':False}
    report['score_checkpoint']=protocol['checkpoint_selection']
    dump(directory/'search_report.json',report)
    with (directory/'trials.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=('number','state','value','baseline','params','seed_rates'));writer.writeheader()
        for row in rows:writer.writerow({**row,'params':json.dumps(row['params']),'seed_rates':json.dumps(row['seed_rates'])})
    if best is not None:dump(directory/'best_reward_config.json',report['best_config'])
    return report

def run_search(config,directory,train_bank=(),validation_bank=(),*,objective='pickup',n_trials=8,
               trial_steps=262144,training_seeds=(42,),evaluation_seeds=tuple(range(40000,40020)),
               excluded_evaluation_seeds=tuple(range(20000,20020))+tuple(range(50000,50020))+tuple(range(60000,60020)),
               phases=DEFAULT_PHASES,space=None,robots=64,device='cpu',rollout_steps=64,eval_updates=8,
               sampler_seed=2026,pruning=False,pruning_min_steps=131072,show_progress=True,timeout_seconds=None,
               checkpoint_selection='best'):
    """n_trials means additional trials on resume. No existing policy is loaded."""
    optuna=_optuna();space=dict(space if space is not None else (PICKUP_SPACE if objective=='pickup' else PLACEMENT_SPACE))
    _validate(config,objective,space,robots,trial_steps,rollout_steps,training_seeds,evaluation_seeds,excluded_evaluation_seeds)
    if checkpoint_selection not in ('best','final'):raise ValueError('Checkpoint selection must be best or final')
    positive_int(n_trials,'n_trials');positive_int(eval_updates,'eval_updates')
    directory=Path(directory).expanduser().resolve();directory.mkdir(parents=True,exist_ok=True)
    fingerprint=_runtime_fingerprint()
    protocol={'base_config':asdict(config),'objective':objective,'space':space,'trial_steps_per_training_seed':trial_steps,
        'training_seeds':list(training_seeds),'evaluation_seeds':list(evaluation_seeds),'excluded_evaluation_seeds':list(excluded_evaluation_seeds),
        'phases':[asdict(p) for p in phases],'robots':64,'rollout_steps':rollout_steps,'eval_updates':eval_updates,
        'sampler_seed':sampler_seed,'sampler_startup_trials':3,'optuna_version':optuna.__version__,'pruning':pruning,'pruning_min_steps':pruning_min_steps,'runtime_sha256':fingerprint,
        'checkpoint_selection':checkpoint_selection,
        'pruning_metric':'first training seed at matched timesteps; final objective averages all training seeds',
        'fixed_conditions':['minimum_grasp_speed=.2','certification','geometry','single_actor_critic','PPO hyperparameters','reward_pickup','reward_success']}
    # JSON round-trip makes list/tuple representations stable in SQLite attrs.
    protocol=json.loads(json.dumps(protocol))
    pruner=optuna.pruners.MedianPruner(n_startup_trials=3,n_warmup_steps=pruning_min_steps,n_min_trials=3) if pruning else optuna.pruners.NopPruner()
    study=optuna.create_study(study_name='single_ppo_reward_'+objective,direction='maximize',
        storage='sqlite:///'+str(directory/'study.sqlite3'),load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=sampler_seed,n_startup_trials=3),pruner=pruner)
    previous=study.user_attrs.get('protocol')
    if previous is None and study.trials:raise ValueError('Existing study lacks this search protocol; use a new Optuna directory')
    if previous is not None and previous!=protocol:raise ValueError('Study protocol/source changed; use a new Optuna directory')
    # A fresh TPE sampler with the original startup seed would repeat its
    # initial random suggestions after resume. Use a recorded segment seed.
    starting_trials=len(study.trials)
    effective_seed=(int(sampler_seed)+1000003*starting_trials)%(2**32)
    if starting_trials:
        study=optuna.load_study(study_name=study.study_name,storage='sqlite:///'+str(directory/'study.sqlite3'),
            sampler=optuna.samplers.TPESampler(seed=effective_seed,n_startup_trials=3),pruner=pruner)
    sessions=study.user_attrs.get('sampler_sessions',[])
    study.set_user_attr('sampler_sessions',sessions+[{'starting_trials':starting_trials,'effective_seed':effective_seed}])
    study.set_user_attr('protocol',protocol);dump(directory/'search_protocol.json',protocol)
    active_or_complete={optuna.trial.TrialState.WAITING,optuna.trial.TrialState.RUNNING,optuna.trial.TrialState.COMPLETE}
    if not any(t.user_attrs.get('baseline') and t.state in active_or_complete for t in study.trials):
        baseline={name:abs(getattr(config,name)) if name in PENALTIES else getattr(config,name) for name in space}
        study.enqueue_trial(baseline,user_attrs={'baseline':True})

    def objective_function(trial):
        params={name:trial.suggest_float(name,float(lo),float(hi),log=bool(log)) for name,(lo,hi,log) in space.items()}
        candidate=apply_params(config,params);folder=directory/f'trial_{trial.number:04d}';folder.mkdir(exist_ok=False)
        dump(folder/'reward_config.json',asdict(candidate));rates=[];costs=[]
        print(f'[Optuna trial {trial.number}] {objective}・報酬係数={params}',flush=True)
        try:
            for index,seed in enumerate(training_seeds):
                def hook(record,model):
                    if index!=0:return
                    e=record['independent_evaluation']
                    rate=float(e['pickup_probe' if objective=='pickup' else 'original_start']['metrics']['normal_pickup_rate' if objective=='pickup' else 'placement_success_rate'])
                    step=int(record['training_timesteps']);trial.report(rate,step)
                    print(f'[Optuna trial {trial.number}] seed={seed}・{step:,}遷移・独立成功率={rate:.1%}',flush=True)
                    # Do not prune the baseline or collapse an all-zero search.
                    positive_reference=any(t.state==optuna.trial.TrialState.COMPLETE and t.intermediate_values.get(step,0)>0 for t in study.trials)
                    if pruning and not trial.user_attrs.get('baseline') and step>=pruning_min_steps and positive_reference and trial.should_prune():
                        raise optuna.TrialPruned('Independent success below matched-budget reference')
                value,report=_run_seed(candidate,objective,trial_steps,rollout_steps,phases,folder/f'seed_{seed}',
                    seed,list(evaluation_seeds),train_bank,validation_bank,device,eval_updates,show_progress,hook,
                    checkpoint_selection=checkpoint_selection)
                rates.append(value);costs.append(report['training_timesteps']);trial.set_user_attr('seed_rates',rates)
                trial.set_user_attr('training_timesteps_per_seed',costs)
            score=float(np.mean(rates));dump(folder/'objective.json',{'value':score,'seed_rates':rates,'training_steps':costs})
            return score
        except optuna.TrialPruned:
            dump(folder/'pruned.json',{'seed_rates_completed':rates,'training_steps_completed':costs});raise

    try:study.optimize(objective_function,n_trials=n_trials,timeout=timeout_seconds,n_jobs=1,gc_after_trial=True,
                       callbacks=[lambda study,trial:_snapshot(study,protocol,directory,config)])
    finally:report=_snapshot(study,protocol,directory,config)
    if report['all_completed_zero']:print('[Optuna] 全候補0%です。係数改善が確認できないため自動採用しません。',flush=True)
    return report

def confirm_candidates(config,search_report,directory,train_bank=(),validation_bank=(),*,
                       training_seeds=(142,242),evaluation_seeds=tuple(range(50000,50020)),top_k=2,
                       excluded_evaluation_seeds=tuple(range(20000,20020))+tuple(range(60000,60020)),
                       phases=DEFAULT_PHASES,device='cpu',show_progress=True):
    """Fresh fits of top candidates and baseline on separate confirmation data."""
    protocol=search_report['protocol']
    if protocol['runtime_sha256']!=_runtime_fingerprint():raise ValueError('Confirmation source differs from search; start a compatible new study')
    if json.loads(json.dumps(asdict(config)))!=protocol['base_config']:raise ValueError('Confirmation must use the original search base config')
    if json.loads(json.dumps([asdict(p) for p in phases]))!=protocol['phases']:raise ValueError('Confirmation phase settings differ from search')
    if not evaluation_seeds or len(set(evaluation_seeds))!=len(evaluation_seeds):raise ValueError('Distinct nonempty confirmation evaluation seeds required')
    if set(evaluation_seeds)&(set(protocol['evaluation_seeds'])|set(excluded_evaluation_seeds)):raise ValueError('Confirmation evaluation overlaps search/final/selection seeds')
    if not training_seeds or len(set(training_seeds))!=len(training_seeds) or set(training_seeds)&set(protocol['training_seeds']):raise ValueError('Use separate distinct training seeds for confirmation')
    seeds_valid(training_seeds,'confirmation training_seeds');seeds_valid(evaluation_seeds,'confirmation evaluation_seeds')
    if set(training_seeds)&(set(evaluation_seeds)|set(protocol['evaluation_seeds'])|set(excluded_evaluation_seeds)|set(range(100000,100100))):raise ValueError('Confirmation training/evaluation/reserved seeds overlap')
    positive_int(top_k,'top_k')
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
    if not search_report['improved_over_baseline']:
        result={'improved_over_baseline':False,'skipped':'No screening improvement; confirmation not run','runs':[]}
        dump(directory/'confirmation.json',result);return result
    trials=sorted([t for t in search_report['trials'] if t['state']=='COMPLETE' and not t['baseline']],key=lambda t:t['value'],reverse=True)[:top_k]
    candidates=[{'number':'baseline','params':{}}]+trials;records=[]
    for candidate in candidates:
        cfg=apply_params(config,candidate['params']);rates=[]
        for seed in training_seeds:
            value,report=_run_seed(cfg,protocol['objective'],protocol['trial_steps_per_training_seed'],protocol['rollout_steps'],
                phases,directory/f'candidate_{candidate["number"]}'/f'seed_{seed}',seed,list(protocol['evaluation_seeds']),
                train_bank,validation_bank,device,protocol['eval_updates'],show_progress,
                checkpoint_selection=protocol['checkpoint_selection'],holdout_seeds=list(evaluation_seeds))
            rates.append(value)
        records.append({'trial':candidate['number'],'params':candidate['params'],'seed_rates':rates,
            'mean':float(np.mean(rates)),'std':float(np.std(rates))})
        dump(directory/'confirmation_runs.json',records)
    baseline=records[0]['mean'];best=max(records[1:],key=lambda row:row['mean'])
    result={'runs':records,'training_seeds':list(training_seeds),'evaluation_seeds':list(evaluation_seeds),
        'baseline_score':baseline,'best_score':best['mean'],'best_params':best['params'],
        'improved_over_baseline':best['mean']>baseline,'multiple_seed_validation':True,
        'statistical_significance_tested':False,'checkpoint_selection':protocol['checkpoint_selection'],
        'checkpoint_selection_seeds':protocol['evaluation_seeds'],'holdout_used_for_checkpoint_selection':False}
    dump(directory/'confirmation.json',result);return result

def select_config(config,search_report,confirmation=None):
    decision=confirmation if confirmation is not None else search_report
    if not decision.get('improved_over_baseline'):return config,False
    return apply_params(config,decision['best_params']),True
