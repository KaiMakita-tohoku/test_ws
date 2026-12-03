"""Matched six-run study, verified completed-run reuse, no partial training resume."""
from dataclasses import asdict,replace
from pathlib import Path
import copy,gc,hashlib,json,time,uuid
import numpy as np
import torch
from .state import numeric,dump
from .validation import seeds_valid,positive_int
from .best_checkpoint import runtime_fingerprint
from .experiment_logs import recorded,save_json,append_jsonl,emit,runtime_info
from .stability_diagnostics import StabilityDiagnostics

VARIANTS=(('baseline',3e-4,10,None),('gentle',1e-4,3,None),('gentle_kl',1e-4,3,.01))

def digest(value):return hashlib.sha256(json.dumps(numeric(value),sort_keys=True,allow_nan=False).encode()).hexdigest()
def file_hash(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def study_protocol(config,train_bank,validation_bank,phase,*,training_seeds=(42,142),selection_seeds=tuple(range(80000,80020)),
                   holdout_seeds=tuple(range(90000,90020)),steps=397312,device='cpu',rollout_steps=64,eval_updates=8,environment_options=None):
    import stable_baselines3
    for name,values in [('training_seeds',training_seeds),('selection_seeds',selection_seeds),('holdout_seeds',holdout_seeds)]:seeds_valid(values,name)
    groups=[set(training_seeds),set(selection_seeds),set(holdout_seeds),set(range(100000,100100))]
    if any(groups[i]&groups[j] for i in range(len(groups)) for j in range(i+1,len(groups))):raise ValueError('Stability training/evaluation seeds overlap')
    positive_int(rollout_steps,'rollout_steps');positive_int(eval_updates,'eval_updates');positive_int(steps,'steps')
    if steps%(64*rollout_steps):raise ValueError('Use exact rollout-unit stability budget')
    if config.learning_rate!=3e-4 or config.n_epochs!=10:raise ValueError('Baseline requires learning_rate=0.0003 and n_epochs=10')
    if {s['seed'] for s in train_bank}&{s['seed'] for s in validation_bank}:raise ValueError('State bank train/validation overlap')
    return json.loads(json.dumps(numeric({'study_kind':'v2_ppo_stability_v2','variants':VARIANTS,'base_config':asdict(config),
       'source_phase':asdict(phase),'training_seeds':list(training_seeds),'selection_seeds':list(selection_seeds),
       'holdout_seeds':list(holdout_seeds),'steps':steps,'robots':64,'rollout_steps':rollout_steps,'eval_updates':eval_updates,
       'environment_options':environment_options or {},'train_bank_sha256':digest(list(train_bank)),
       'validation_bank_sha256':digest(list(validation_bank)),'runtime_sha256':runtime_fingerprint(),
       'torch_version':str(torch.__version__),'numpy_version':np.__version__,'sb3_version':stable_baselines3.__version__,'device_type':torch.device(device).type,
       'reward_coefficients_fixed':True,'holdout_used_for_selection':False,'new_model_per_independent_run':True,
       'partial_training_resume_supported':False,'incomplete_fit_action':'preserve directory and restart from random initialization with same seed'})))

def select_stability_directory(protocol,output,explicit=None,search_roots=()):
    if explicit is not None:return Path(explicit).expanduser().resolve()
    output=Path(output).resolve();preferred=output/'ppo_update_stability'
    if (preferred/'protocol.json').exists():return preferred
    matches=[];incompatible=[]
    for root in {Path(r).expanduser().resolve() for r in search_roots}:
        if not root.is_dir():continue
        for run in root.glob('single_ppo_curriculum_v2_*'):
            p=run/'ppo_update_stability/protocol.json'
            if not p.is_file():continue
            data=json.loads(p.read_text())
            if data.get('study_kind')!='v2_ppo_stability_v2':continue
            (matches if data==protocol else incompatible).append(p)
    if matches:return max(matches,key=lambda p:p.stat().st_mtime_ns).parent
    if incompatible:raise ValueError('既存のv2安定性実験と設定/ソース/依存版が一致しません。分析だけなら解析セルを使い、新規比較なら新しいPPO_STABILITY_DIRECTORYを明示してください。')
    return preferred

def _verify_files(directory,manifest):
    for name,expected in manifest.items():
        p=directory/name
        if not p.is_file() or file_hash(p)!=expected:raise ValueError('Saved completed-fit/run artifact missing or changed: '+str(p))

def _manifest(directory,names):
    result={}
    for name in names:
        p=directory/name
        if not p.is_file():raise FileNotFoundError('Missing stability artifact: '+str(p))
        result[name]=file_hash(p)
    return result

def _validate_report(report,seed,steps):
    if report.get('seed')!=seed or report.get('training_timesteps')!=steps or report.get('model_initializations')!=1 or report.get('optimizer_replacements')!=0 or not report.get('all_parameters_trainable'):
        raise ValueError('Completed-fit report does not satisfy independent fresh-PPO protocol')

def _completed_fit_model(directory,cfg,seed,steps,kl,device):
    from .video import load_video_model
    from .training import model_hash,optimizer_steps
    report=json.loads((directory/'training_report.json').read_text());_validate_report(report,seed,steps)
    model,loaded=load_video_model(directory/'latest_single_ppo.zip',device)
    if model.num_timesteps!=steps or model_hash(model)!=report['final_weight_hash'] or model.target_kl!=kl or model.n_epochs!=cfg.n_epochs or loaded.gamma!=cfg.gamma:
        raise ValueError('Completed-fit checkpoint mismatch; no training continuation attempted')
    curve=json.loads((directory/'learning_curve.json').read_text())
    if optimizer_steps(model)!=curve[-1]['optimizer_step']:raise ValueError('Saved optimizer step mismatch')
    return model,report

def _fit_receipt(case,report,protocol_hash,seed,steps):
    _validate_report(report,seed,steps)
    names=['latest_single_ppo.zip','training_report.json','protocol.json','learning_curve.json','ppo_updates.jsonl',
           'rollout_mixture.jsonl','stability_updates.jsonl','fit_runtime.json','best_checkpoints.json','best_pickup_probe_single_ppo.zip']
    value={'protocol_sha256':protocol_hash,'seed':seed,'steps':steps,'files':_manifest(case,names)}
    save_json(case/'fit_complete.json',value);return value

def _export_if_active():
    from . import experiment_logs
    if experiment_logs._ACTIVE is not None:
        try:experiment_logs.export_results()
        except Exception as error:print('ZIP更新に失敗（既存ログは保持）:',error,flush=True)

@recorded('ppo_stability')
def run_study(config,train_bank,validation_bank,phase,directory,*,training_seeds=(42,142),selection_seeds=tuple(range(80000,80020)),
              holdout_seeds=tuple(range(90000,90020)),steps=397312,device='cpu',rollout_steps=64,eval_updates=8,
              show_progress=True,resume=True,environment_options=None):
    from .training import train,evaluate
    from .best_checkpoint import evaluate_best_checkpoint
    from .update_stability import stability_summary
    from .stability_analysis import generate_stability_analysis
    protocol=study_protocol(config,train_bank,validation_bank,phase,training_seeds=training_seeds,
        selection_seeds=selection_seeds,holdout_seeds=holdout_seeds,steps=steps,device=device,
        rollout_steps=rollout_steps,eval_updates=eval_updates,environment_options=environment_options)
    directory=Path(directory).expanduser().resolve()
    if directory.exists():
        p=directory/'protocol.json'
        if not resume or not p.exists() or json.loads(p.read_text())!=protocol:raise ValueError('Stability protocol/source mismatch or resume disabled; use a new directory')
    else:
        directory.mkdir(parents=True,exist_ok=False);save_json(directory/'protocol.json',protocol)
        save_json(directory/'fixed_state_banks.json',{'training':list(train_bank),'validation':list(validation_bank)})
    protocol_hash=digest(protocol);task=replace(phase,weights=(1.,0.,0.),pickup_only=True,min_steps=0,max_steps=steps,advance_rule='steps')
    runs=[];result={'protocol':protocol,'runs':runs,'status':'running','directory':str(directory)}
    save_json(directory/'comparison.json',result)
    try:
        for name,lr,epochs,kl in VARIANTS:
            for seed in training_seeds:
                case=directory/name/f'seed_{seed}';cfg=replace(config,learning_rate=lr,n_epochs=epochs)
                completed=case/'run_complete.json';fit=case/'fit_complete.json';began=time.perf_counter()
                if completed.exists():
                    receipt=json.loads(completed.read_text())
                    if receipt['protocol_sha256']!=protocol_hash:raise ValueError('Completed run protocol mismatch')
                    _verify_files(case,receipt['files']);runs.append(receipt['result'])
                    append_jsonl(directory/'run_journal.jsonl',{'variant':name,'seed':seed,'action':'skip_completed','timestamp':time.time()})
                    save_json(directory/'comparison.json',result)
                    print('[PPO更新比較 完了済みを再利用]',name,seed,flush=True)
                    continue
                if case.exists() and not fit.exists():
                    target=directory/'incomplete_preserved'/f'{name}_seed_{seed}_{time.time_ns()}_{uuid.uuid4().hex[:6]}'
                    target.parent.mkdir(parents=True,exist_ok=True);case.replace(target)
                    append_jsonl(directory/'run_journal.jsonl',{'variant':name,'seed':seed,'action':'restart_incomplete_fit_from_scratch','preserved':str(target)})
                model=None
                try:
                    if fit.exists():
                        receipt=json.loads(fit.read_text())
                        if receipt['protocol_sha256']!=protocol_hash:raise ValueError('Completed fit protocol mismatch')
                        _verify_files(case,receipt['files'])
                        model,report=_completed_fit_model(case,cfg,seed,steps,kl,device)
                        fit_runtime=json.loads((case/'fit_runtime.json').read_text())
                        action='evaluation_only_from_completed_fit'
                    else:
                        action='fresh_fit';fit_runtime=runtime_info()
                        append_jsonl(directory/'run_journal.jsonl',{'variant':name,'seed':seed,'action':action,'status':'started','runtime':fit_runtime})
                        model,report=train(cfg,copy.deepcopy(list(train_bank)),copy.deepcopy(list(validation_bank)),[task],case,
                            seed=seed,device=device,robots=64,rollout_steps=rollout_steps,eval_updates=eval_updates,
                            selection_seeds=selection_seeds,evaluation_mode='pickup_only',show_progress=show_progress,target_kl=kl,
                            diagnostics_factory=StabilityDiagnostics,environment_options=environment_options)
                        save_json(case/'fit_runtime.json',fit_runtime)
                        _fit_receipt(case,report,protocol_hash,seed,steps)
                    evaluation_started=time.perf_counter()
                    final=evaluate(model,cfg,(),list(holdout_seeds),device,components=False,pickup_probe=True,include_original_start=False)
                    previous_final=case/'final_heldout_evaluation.json'
                    if previous_final.exists():
                        preserved=case/'evaluation_attempts'/('final_'+str(time.time_ns())+'.json')
                        preserved.parent.mkdir(exist_ok=True);previous_final.replace(preserved)
                    save_json(previous_final,final)
                    # Evaluation output is disposable, immutable checkpoint/fit is not.
                    heldout=case/('best_heldout_'+uuid.uuid4().hex[:8])
                    best=evaluate_best_checkpoint(case,holdout_seeds,device=device,output_directory=heldout)
                    curve=json.loads((case/'learning_curve.json').read_text());summary=stability_summary(curve)
                    row={'variant':name,'seed':seed,**summary,'initial_weight_hash':report['initial_weight_hash'],
                         'final_holdout_pickup_rate':final['pickup_probe']['metrics']['normal_pickup_rate'],
                         'best_holdout_pickup_rate':best['metrics']['normal_pickup_rate'],
                         'training_wall_seconds':report['wall_seconds'],'postfit_evaluation_seconds':time.perf_counter()-evaluation_started,
                         'case_attempt_wall_seconds':time.perf_counter()-began,'training_runtime':fit_runtime,'evaluation_runtime':runtime_info(),'resume_action':action,'directory':str(case)}
                    row['best_vs_final_holdout_delta']=row['best_holdout_pickup_rate']-row['final_holdout_pickup_rate']
                    matched=[r for r in runs if r['seed']==seed]
                    if matched and any(r['initial_weight_hash']!=row['initial_weight_hash'] for r in matched):raise AssertionError('Initial network weights differ between same-seed variants')
                    save_json(case/'run_result.json',row)
                    files=_manifest(case,['run_result.json','fit_complete.json','final_heldout_evaluation.json',str(heldout.relative_to(case)/'best_checkpoint_evaluation.json')])
                    files.update(json.loads((case/'fit_complete.json').read_text())['files'])
                    save_json(completed,{'protocol_sha256':protocol_hash,'result':row,'files':files})
                    runs.append(row);save_json(directory/'comparison.json',result)
                    append_jsonl(directory/'run_journal.jsonl',{'variant':name,'seed':seed,'status':'completed','action':action})
                    generate_stability_analysis(directory);_export_if_active()
                    print('[PPO更新比較 完了]',name,seed,'best=',row['best_pickup_rate'],'final=',row['final_pickup_rate'],flush=True)
                except BaseException as error:
                    append_jsonl(directory/'run_journal.jsonl',{'variant':name,'seed':seed,'status':'interrupted','reason':str(error),'error_type':type(error).__name__})
                    raise
                finally:
                    del model;gc.collect()
        for seed in training_seeds:
            if len({r['initial_weight_hash'] for r in runs if r['seed']==seed})!=1:raise AssertionError('Cached/fresh initial network weights differ between same-seed variants')
        result['status']='completed';save_json(directory/'comparison.json',result)
        analysis=generate_stability_analysis(directory);result['summary']=analysis['summary'];save_json(directory/'comparison.json',result)
        return result
    except BaseException as error:
        result.update(status='interrupted',error_type=type(error).__name__,reason=str(error));save_json(directory/'comparison.json',result)
        try:generate_stability_analysis(directory)
        except Exception as analysis_error:append_jsonl(directory/'run_journal.jsonl',{'status':'analysis_failed','reason':str(analysis_error)})
        raise
    finally:_export_if_active()
