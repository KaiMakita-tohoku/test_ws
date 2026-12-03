RUN_REWARD_VALIDATION = False
RUN_REWARD_SMOKE = False
RUN_REWARD_GPU_COMPARISON = False
RUN_REWARD_FINAL_EVALUATION = False
APPROVE_GPU_COMPARISON = False
REWARD_VARIANTS = tuple(ARCHIVE['qualified'])
REWARD_SEED = 42
FINAL_CHECKPOINTS = {}  # e.g. {'R8c': '/content/.../R8c/latest_single_ppo.zip'}

import json
from datetime import datetime
from pathlib import Path
from dataclasses import asdict, replace
import uuid
import torch
from single_pickplace.design import settings
from single_pickplace.experiment_logs import start_experiment, export_results
from single_pickplace.rl.planar_grasp.config import TwistConfig
from single_pickplace.sensors import Sensors
from single_pickplace.state import dump, numeric
from single_pickplace.validation_v8 import validate
from single_pickplace.workflow import fit, evaluate

CONFIG=TwistConfig(**ARCHIVE['config'])
SENSORS=Sensors()
REGION=ARCHIVE['region']
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'

def run_experiment():
    output=Path.cwd()/f'reward_redesign_v8_{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:8]}'
    output.mkdir()
    start_experiment(output)
    try:
        if RUN_REWARD_VALIDATION:
            validate(CONFIG,REGION,SENSORS,ARCHIVE['witnesses'],
                     progress=lambda rows:dump(output/'reward_validation.json',rows))
        if RUN_REWARD_SMOKE:
            gamma,reward=settings('R8c',*ARCHIVE['entry_settings'])
            fit(replace(CONFIG,gamma=gamma),REGION,reward,SENSORS,output/'smoke','cpu',
                seed=REWARD_SEED,rollouts=1,_steps=2,smoke=True)
        if RUN_REWARD_GPU_COMPARISON:
            if not APPROVE_GPU_COMPARISON or DEVICE!='cuda':
                raise ValueError('Use CUDA and explicitly approve the experimental GPU runs after reviewing CPU validation.')
            if (not 2<=len(REWARD_VARIANTS)<=3 or len(set(REWARD_VARIANTS))!=len(REWARD_VARIANTS)
                    or not set(REWARD_VARIANTS)<=set(ARCHIVE['qualified'])):
                raise ValueError('Select 2–3 distinct CPU-qualified reward conditions.')
            hashes={}
            for variant in REWARD_VARIANTS:
                gamma,reward=settings(variant,*ARCHIVE['entry_settings'])
                _,report=fit(replace(CONFIG,gamma=gamma),REGION,reward,SENSORS,output/variant,DEVICE,
                             seed=REWARD_SEED,rollouts=16)
                hashes[variant]=report['initial_weight_hash']
                dump(output/'comparison_initial_weights.json',hashes)
                if len(set(hashes.values()))!=1:
                    raise AssertionError('Comparison initial weight hashes differ')
        if RUN_REWARD_FINAL_EVALUATION:
            from stable_baselines3 import PPO
            if not FINAL_CHECKPOINTS:
                raise ValueError('Set FINAL_CHECKPOINTS.')
            for variant,path in FINAL_CHECKPOINTS.items():
                gamma,reward=settings(variant,*ARCHIVE['entry_settings'])
                checkpoint=Path(path)
                task=json.loads(checkpoint.parent.with_name(checkpoint.parent.name+'_task.json').read_text())
                if task['reward']!=numeric(asdict(reward)) or task['sensors']!=numeric(asdict(SENSORS)):
                    raise ValueError('Checkpoint reward or sensor configuration differs.')
                model=PPO.load(path,device=DEVICE)
                if model.observation_space.shape!=(90,) or model.gamma!=gamma:
                    raise ValueError('Checkpoint observation layout or gamma differs.')
                dump(output/f'{variant}_final_evaluation.json',evaluate(model,replace(CONFIG,gamma=gamma),
                      REGION,reward,SENSORS,range(100000,100100),DEVICE))
    finally:
        export_results()

if any((RUN_REWARD_VALIDATION,RUN_REWARD_SMOKE,RUN_REWARD_GPU_COMPARISON,RUN_REWARD_FINAL_EVALUATION)):
    run_experiment()
