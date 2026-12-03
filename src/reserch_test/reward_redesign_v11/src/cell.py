RUN_REWARD_VALIDATION = False
RUN_REWARD_SMOKE = False
RUN_REWARD_GPU_COMPARISON = False
RUN_EXPLORATION_GPU_COMPARISON = False
RUN_LONG_TRAINING = False
REWARD_FOR_EXPLORATION = None  # Set after analyzing stage 1.
REWARD_FOR_LONG_TRAINING = None
EXPLORATION_FREQ = 0
LONG_ROLLOUTS = 245  # 1,003,520 transitions.

from pathlib import Path
from dataclasses import replace
from datetime import datetime
from uuid import uuid4
import torch
from single_pickplace.experiment_logs import start_experiment,export_results
from single_pickplace.rl.planar_grasp.config import TwistConfig
from single_pickplace.sensors import Sensors
from single_pickplace.state import dump
from single_pickplace.design import settings
from single_pickplace.progress_v11 import LABELS
from single_pickplace.workflow import fit
from single_pickplace.validation_v11 import validate

CONFIG=TwistConfig(**ARCHIVE['config'])
REGION=ARCHIVE['region']
SENSORS=Sensors()
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'


def run_experiment():
    gpu_flags=(RUN_REWARD_GPU_COMPARISON,RUN_EXPLORATION_GPU_COMPARISON,RUN_LONG_TRAINING)
    if sum(gpu_flags)>1:
        raise ValueError('Select one GPU experiment per run')
    if any(gpu_flags) and DEVICE!='cuda':
        raise RuntimeError('Use a Colab GPU runtime for the selected training')
    output=Path.cwd()/f'reward_redesign_v11_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:8]}'
    output.mkdir()
    start_experiment(output)
    def train(label,name,freq=0,rollouts=16,short=False):
        gamma,reward=settings(label)
        _,report=fit(replace(CONFIG,gamma=gamma),REGION,reward,SENSORS,output/name,
                     'cpu' if short else DEVICE,rollouts=rollouts,_steps=2 if short else 64,
                     smoke=short,sde_freq=freq)
        return report['initial_weight_hash']
    try:
        if RUN_REWARD_VALIDATION:
            validate(CONFIG,REGION,SENSORS,ARCHIVE['witnesses'],
                     progress=lambda rows:dump(output/'reward_validation.json',rows))
        if RUN_REWARD_SMOKE:
            train('R11_ee_b_0.1_1','smoke',rollouts=1,short=True)
        if RUN_REWARD_GPU_COMPARISON:
            treatments=ARCHIVE['qualified']
            if not treatments:
                raise ValueError('No treatment passed CPU selection; see the validation report.')
            controls=['R11_'+label.split('_')[1]+'_control_0_0' for label in treatments]
            conditions=tuple(dict.fromkeys(controls+treatments))
            hashes={label:train(label,label) for label in conditions}
            dump(output/'initial_weights.json',hashes)
            if len(set(hashes.values()))!=1:
                raise AssertionError('Stage 1 initial weights differ')
        if RUN_EXPLORATION_GPU_COMPARISON:
            if REWARD_FOR_EXPLORATION not in LABELS:
                raise ValueError('Specify the reward selected after stage 1')
            train(REWARD_FOR_EXPLORATION,'gaussian')
            train(REWARD_FOR_EXPLORATION,'gsde',freq=ARCHIVE['exploration_freq'])
        if RUN_LONG_TRAINING:
            if REWARD_FOR_LONG_TRAINING not in LABELS or EXPLORATION_FREQ not in (0,4,8,16):
                raise ValueError('Specify the reward and exploration mode after the short comparisons')
            train(REWARD_FOR_LONG_TRAINING,'long_training',freq=EXPLORATION_FREQ,rollouts=LONG_ROLLOUTS)
    finally:
        export_results()


if any((RUN_REWARD_VALIDATION,RUN_REWARD_SMOKE,RUN_REWARD_GPU_COMPARISON,
        RUN_EXPLORATION_GPU_COMPARISON,RUN_LONG_TRAINING)):
    run_experiment()
