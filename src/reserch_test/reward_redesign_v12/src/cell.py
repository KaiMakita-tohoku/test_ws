RUN_REWARD_VALIDATION = False
RUN_REWARD_SMOKE = False
RUN_FACTORIAL_GPU_COMPARISON = False
RUN_LONG_TRAINING = False
APPROVE_GPU_COMPARISON = False
LONG_CONDITION = 'V12-D'
LONG_TRANSITIONS = 262144  # Optional: 1003520.

import json
from pathlib import Path
from datetime import datetime
from dataclasses import asdict,replace
from uuid import uuid4
import torch
from single_pickplace.experiment_logs import start_experiment,export_results
from single_pickplace.rl.planar_grasp.config import TwistConfig
from single_pickplace.sensors import Sensors
from single_pickplace.state import dump
from single_pickplace.factorial import CONDITIONS,EDGES,condition
from single_pickplace.progress_v11 import CANDIDATES,LABELS
from single_pickplace.workflow import fit
from single_pickplace.validation_v11 import validate

CONFIG=TwistConfig(**ARCHIVE['config'])
REGION=ARCHIVE['region']
SENSORS=Sensors()

def run_experiment():
    gpu=RUN_FACTORIAL_GPU_COMPARISON or RUN_LONG_TRAINING
    if RUN_FACTORIAL_GPU_COMPARISON and RUN_LONG_TRAINING:
        raise ValueError('Run one GPU training experiment at a time.')
    if gpu and not (APPROVE_GPU_COMPARISON and torch.cuda.is_available()):
        raise RuntimeError('Enable the GPU runtime and APPROVE_GPU_COMPARISON.')
    if RUN_LONG_TRAINING and (LONG_CONDITION not in CONDITIONS or LONG_TRANSITIONS not in (262144,1003520)):
        raise ValueError('Select a condition and one supported long budget.')
    root=Path.cwd()/f'reward_redesign_v12_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:8]}'
    root.mkdir()
    start_experiment(root)

    def group(directory, names, *, steps, rollouts, device, smoke=False):
        directory.mkdir()
        plan={}
        for name in names:
            gamma,reward,freq=condition(name)
            metric,rule,tolerance,weight=CANDIDATES[LABELS.index(reward.study_v11)]
            plan[name]=dict(reward=asdict(reward),distance_metric=metric,deviation_enabled=rule=='b',
                            deviation_tolerance_m=tolerance,deviation_weight=weight,gamma=gamma,gsde_freq=freq,seed=42,
                            learning_rate=1e-4,n_epochs=3,batch_size=CONFIG.batch_size,
                            net_arch={'pi':[64,64],'vf':[64,64]},target_kl=None,
                            robots=64,rollout_steps=steps,rollouts=rollouts,transitions=64*steps*rollouts,
                            evaluation_seeds=list(range(20000,20020)) if not smoke else [])
        print(json.dumps(plan,ensure_ascii=False,indent=2),flush=True)
        dump(directory/'factorial_plan.json',plan)
        receipts={}
        for name in names:
            gamma,reward,freq=condition(name)
            _,report=fit(replace(CONFIG,gamma=gamma),REGION,reward,SENSORS,directory/name,device,
                         seed=42,rollouts=rollouts,_steps=steps,smoke=smoke,sde_freq=freq)
            proto=json.loads((directory/name/'protocol.json').read_text())
            receipts[name]=dict(full=report['initial_weight_hash'],**proto['initial_exploration'])
            peers=[r for k,r in receipts.items() if plan[k]['gsde_freq']==freq]
            if len({r['full'] for r in peers})!=1:
                raise AssertionError('Initial weights differ within one exploration method')
            if len({r['common_weight_sha256'] for r in receipts.values()})!=1:
                raise AssertionError('Shared network initial weights differ')
            dump(directory/'initialization_receipts.json',receipts)
        if not smoke and len(names)>1:
            excluded={'episode_return_mean','discounted_return_mean','discounted_return_by_reason',
                      'episode_reward_component_mean','ee_reward_sign_mean','value_error_mae_mean',
                      'progress_cancel_mean','success_time_mean','grasp_time_mean'}
            measurements={}
            for name in names:
                curve=json.loads((directory/name/'learning_curve.json').read_text())
                measurements[name]={r['training_timesteps']:r['independent_evaluation']['original_start']['metrics']
                                    for r in curve}
            effects={}
            for left,right in EDGES:
                effects[f'{left}_to_{right}']={}
                for n in measurements[left].keys()&measurements[right].keys():
                    a,b=measurements[left][n],measurements[right][n]
                    effects[f'{left}_to_{right}'][n]={k:b[k]-a[k] for k in a.keys()&b.keys()
                        if k not in excluded and type(a[k]) in (float,int) and type(b[k]) in (float,int)}
            dump(directory/'paired_factorial_effects.json',effects)
    try:
        if RUN_REWARD_VALIDATION:
            validate(CONFIG,REGION,SENSORS,ARCHIVE['witnesses'],progress=lambda rows:dump(root/'reward_validation.json',rows))
        if RUN_REWARD_SMOKE:
            group(root/'smoke',CONDITIONS,steps=8,rollouts=1,device='cpu',smoke=True)
        if RUN_FACTORIAL_GPU_COMPARISON:
            group(root/'factorial',CONDITIONS,steps=64,rollouts=16,device='cuda')
        if RUN_LONG_TRAINING:
            group(root/'long',(LONG_CONDITION,),steps=64,rollouts=LONG_TRANSITIONS//4096,device='cuda')
    finally:
        export_results()

if any((RUN_REWARD_VALIDATION,RUN_REWARD_SMOKE,RUN_FACTORIAL_GPU_COMPARISON,RUN_LONG_TRAINING)):
    run_experiment()
