RUN_ARCHIVE_ANALYSIS = False
RUN_EXPLORATION_VALIDATION = False
RUN_CONSTRAINED_PPO_VALIDATION = False
RUN_ACTION_SPACE_VALIDATION = False
RUN_REWARD_SMOKE = False
RUN_GPU_COMPARISON = False
RUN_FINAL_EVALUATION = False
APPROVE_GPU_COMPARISON = False

GPU_CONDITIONS = ('V15-B','V15-C','V15-D')
COST_LIMIT = .3
ARCHIVE_ZIP = ''
CHECKPOINT = ''
CHECKPOINT_CONDITION = 'V15-D'
EVALUATE_STOCHASTIC = False

from datetime import datetime
from pathlib import Path
from uuid import uuid4

import torch
from single_pickplace.experiment_logs import start_experiment, export_results
from single_pickplace.rl.planar_grasp.config import TwistConfig
from single_pickplace.sensors import Sensors
from single_pickplace.integration_v15 import CONDITIONS, evaluate_checkpoint, run
from single_pickplace.validation_v15 import constrained_checks, validate_action
from single_pickplace.exploration_v15 import validate_exploration
from single_pickplace.state import dump

CONFIG=TwistConfig(**ARCHIVE['config'])
REGION=ARCHIVE['region']
SENSORS=Sensors()
if any((RUN_ARCHIVE_ANALYSIS,RUN_EXPLORATION_VALIDATION,RUN_CONSTRAINED_PPO_VALIDATION,
        RUN_ACTION_SPACE_VALIDATION,RUN_REWARD_SMOKE,RUN_GPU_COMPARISON,RUN_FINAL_EVALUATION)):
    if RUN_GPU_COMPARISON and not (APPROVE_GPU_COMPARISON and torch.cuda.is_available()):
        raise RuntimeError('Enable a GPU runtime and APPROVE_GPU_COMPARISON.')
    if not GPU_CONDITIONS or set(GPU_CONDITIONS)-set(CONDITIONS) or len(set(GPU_CONDITIONS))!=len(GPU_CONDITIONS):
        raise ValueError('Select distinct V15 conditions.')
    output=Path.cwd()/f'reward_redesign_v15_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:8]}'
    output.mkdir()
    start_experiment(output)
    try:
        if RUN_REWARD_SMOKE:
            run(CONFIG,REGION,SENSORS,output/'smoke','cpu',smoke=True,cost_limit=COST_LIMIT)
        if RUN_CONSTRAINED_PPO_VALIDATION:
            constrained_checks(output)
        if RUN_ACTION_SPACE_VALIDATION:
            validate_action(CONFIG,REGION,SENSORS,output)
        if RUN_EXPLORATION_VALIDATION:
            validate_exploration(CONFIG,REGION,SENSORS,output)
        if RUN_ARCHIVE_ANALYSIS:
            if not ARCHIVE_ZIP:
                raise ValueError('Set ARCHIVE_ZIP to the v13 archived GPU results.')
            from single_pickplace.baseline import verify
            dump(output/'archive_baseline.json',verify(ARCHIVE_ZIP,CONFIG,REGION,SENSORS))
        if RUN_GPU_COMPARISON:
            run(CONFIG,REGION,SENSORS,output/'comparison','cuda',GPU_CONDITIONS,cost_limit=COST_LIMIT)
        if RUN_FINAL_EVALUATION:
            if not CHECKPOINT:
                raise ValueError('Set CHECKPOINT to a trusted SB3 model.')
            device='cuda' if torch.cuda.is_available() else 'cpu'
            dump(output/'final_evaluation.json',evaluate_checkpoint(CONFIG,REGION,SENSORS,CHECKPOINT,
                 CHECKPOINT_CONDITION,device,stochastic=EVALUATE_STOCHASTIC))
    finally:
        export_results()
