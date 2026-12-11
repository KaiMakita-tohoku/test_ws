RUN_CPU_VALIDATION = False
RUN_REWARD_DIAGNOSTICS = False
RUN_CONTROLLER_COMPARISON = False
RUN_EXPLORATION_DIAGNOSTICS = False
RUN_GPU_COMPARISON = False
APPROVE_GPU_COMPARISON = False
RUN_EXTENDED_TRAINING = False
APPROVE_EXTENDED_TRAINING = False
RUN_FINAL_EVALUATION = False
RUN_VIDEO_EXPORT = False

GPU_CONDITIONS=('V20-B', 'V20-D')
CHECKPOINT=''
CHECKPOINT_CONDITION='V20-A'
EXTENDED_TARGET=262144

from datetime import datetime
from pathlib import Path
import torch
from stable_baselines3 import PPO
from single_pickplace.experiment_logs import start_experiment, export_results
from single_pickplace.experiment_v20 import train,evaluation,CONDITIONS
from single_pickplace.diagnostics_v20 import diagnostics, checks, video, exploration, controller
from single_pickplace.rl.planar_grasp.config import TwistConfig
from single_pickplace.sensors import Sensors
from single_pickplace.state import dump

CONFIG=TwistConfig(**ARCHIVE['config'])
REGION=ARCHIVE['region']
SENSORS=Sensors()
if any(value for key,value in list(globals().items()) if key.startswith('RUN_') and value is True):
    out=Path.cwd()/f'reward_redesign_v20_{datetime.now():%Y%m%d_%H%M%S_%f}'
    out.mkdir()
    start_experiment(out)
    torch.set_num_threads(1)
    try:
        if RUN_CPU_VALIDATION:
            checks(CONFIG,REGION,SENSORS)
            train(CONFIG,REGION,SENSORS,out/'smoke',tuple(CONDITIONS),'cpu',smoke=True)
        if RUN_REWARD_DIAGNOSTICS:
            from single_pickplace.diagnostics_v20 import branch_diagnostics
            diagnostics(CONFIG,REGION,SENSORS,ARCHIVE['witnesses'],out)
            branch_diagnostics(CONFIG,REGION,SENSORS,ARCHIVE['witnesses'],out)
        if RUN_CONTROLLER_COMPARISON:
            from single_pickplace.diagnostics_v20 import matched_motion,sensitivity
            controller(CONFIG,REGION,SENSORS,out)
            matched_motion(CONFIG,REGION,SENSORS,out)
            sensitivity(CONFIG,REGION,SENSORS,out)
        if RUN_EXPLORATION_DIAGNOSTICS:
            exploration(CONFIG,REGION,SENSORS,out)
        if RUN_VIDEO_EXPORT:
            from single_pickplace.diagnostics_v20 import witness_diagnostics
            rows=witness_diagnostics(CONFIG,REGION,SENSORS,ARCHIVE['witnesses'])
            video({'transport_angle':rows['fast_success']['rows']},CONFIG,out)
        if RUN_GPU_COMPARISON:
            if not (APPROVE_GPU_COMPARISON and torch.cuda.is_available()):
                raise RuntimeError('GPU approval and a CUDA runtime are required')
            if not GPU_CONDITIONS or any(name not in CONDITIONS for name in GPU_CONDITIONS):
                raise ValueError('Select an explicit set of v20 conditions after checking CPU evidence')
            train(CONFIG,REGION,SENSORS,out/'comparison',GPU_CONDITIONS,'cuda')
        if RUN_EXTENDED_TRAINING:
            if not (APPROVE_EXTENDED_TRAINING and torch.cuda.is_available() and CHECKPOINT):
                raise RuntimeError('GPU approval, CUDA and a checkpoint are required')
            if EXTENDED_TARGET not in (262144,1048576):
                raise ValueError(EXTENDED_TARGET)
            train(CONFIG,REGION,SENSORS,out/'extension',(CHECKPOINT_CONDITION,),'cuda',
                  resume=CHECKPOINT,target=EXTENDED_TARGET)
        if RUN_FINAL_EVALUATION:
            learner=PPO
            model=learner.load(CHECKPOINT,device='cpu')
            for stochastic in (False,True):
                dump(out/f'evaluation_{stochastic}.json',evaluation(model,CONFIG,REGION,SENSORS,
                     CHECKPOINT_CONDITION,'cpu',stochastic))
    finally:
        export_results()
