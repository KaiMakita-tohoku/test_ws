RUN_ARCHIVE_ANALYSIS = False
RUN_GRASP_EVENT_ANALYSIS = False
RUN_LEGACY_CONTROLLER_ANALYSIS = False
RUN_KINEMATICS_VALIDATION = False
RUN_CONTROLLER_VALIDATION = False
RUN_VELOCITY_TRACKING_VALIDATION = False
RUN_FEASIBILITY_VALIDATION = False
RUN_ACTION_SENSITIVITY_VALIDATION = False
RUN_MARKOV_STATE_VALIDATION = False
RUN_CONTROLLER_BENCHMARK = False
RUN_EXPLORATION_VALIDATION = False
RUN_REWARD_SMOKE = False
RUN_GPU_COMPARISON = False
RUN_FINAL_EVALUATION = False
APPROVE_GPU_COMPARISON = False
EVALUATE_STOCHASTIC = False

GPU_CONDITIONS=('V18-B','V18-C','V18-D')
ARCHIVE_ZIP=''
CHECKPOINT=''
CHECKPOINT_CONDITION='V18-D'
EXPLORATION_STEP_CAP=50  # None runs to each episode’s actual termination

from datetime import datetime
from pathlib import Path
import torch
from single_pickplace.archive_analysis_v18 import analyze
from single_pickplace.experiment_v18 import MODES, run, final
from single_pickplace.experiment_logs import start_experiment, export_results
from single_pickplace.state import dump
from single_pickplace.rl.planar_grasp.config import TwistConfig
from single_pickplace.sensors import Sensors
from single_pickplace.validation_v18 import tracking, markov, sensitivity, benchmark, explore, kinematics

CONFIG=TwistConfig(**ARCHIVE['config'])
REGION=ARCHIVE['region']
SENSORS=Sensors()
if any(value for key,value in list(globals().items()) if key.startswith('RUN_') and value is True):
    if RUN_GPU_COMPARISON:
        if not (APPROVE_GPU_COMPARISON and torch.cuda.is_available()):
            raise RuntimeError('Enable the GPU runtime and approve the experiment.')
        if not GPU_CONDITIONS or set(GPU_CONDITIONS)-set(MODES) or len(GPU_CONDITIONS)!=len(set(GPU_CONDITIONS)):
            raise ValueError('Choose distinct V18 conditions.')
    else:
        torch.set_num_threads(1)
    out=Path.cwd()/f'reward_redesign_v18_{datetime.now():%Y%m%d_%H%M%S_%f}'
    out.mkdir()
    start_experiment(out)
    try:
        if RUN_ARCHIVE_ANALYSIS or RUN_GRASP_EVENT_ANALYSIS:
            analyze(ARCHIVE_ZIP,out)
        if (RUN_CONTROLLER_VALIDATION or RUN_VELOCITY_TRACKING_VALIDATION
                or RUN_LEGACY_CONTROLLER_ANALYSIS or RUN_FEASIBILITY_VALIDATION):
            tracking(CONFIG,REGION,SENSORS,out)
        for enabled,procedure in ((RUN_MARKOV_STATE_VALIDATION,markov),(RUN_ACTION_SENSITIVITY_VALIDATION,sensitivity),
            (RUN_CONTROLLER_BENCHMARK,benchmark),
            (RUN_KINEMATICS_VALIDATION,kinematics)):
            if enabled:
                procedure(CONFIG,REGION,SENSORS,out)
        if RUN_EXPLORATION_VALIDATION:
            explore(CONFIG,REGION,SENSORS,out,cap=EXPLORATION_STEP_CAP)
        if RUN_REWARD_SMOKE:
            run(CONFIG,REGION,SENSORS,out/'cpu_smoke','cpu',smoke=True)
        if RUN_GPU_COMPARISON:
            if any(name in ('V18-C','V18-D') for name in GPU_CONDITIONS):
                print('CPU validation did not support recommending V18-C/D; see validation_report.md.')
            print('Conditions:',GPU_CONDITIONS,'| 65,536 transitions | 20 evaluation seeds')
            run(CONFIG,REGION,SENSORS,out/'comparison','cuda',GPU_CONDITIONS)
        if RUN_FINAL_EVALUATION:
            dump(out/'final_evaluation.json',final(CONFIG,REGION,SENSORS,CHECKPOINT,CHECKPOINT_CONDITION,
                 'cuda' if torch.cuda.is_available() else 'cpu',EVALUATE_STOCHASTIC))
    finally:
        export_results()
