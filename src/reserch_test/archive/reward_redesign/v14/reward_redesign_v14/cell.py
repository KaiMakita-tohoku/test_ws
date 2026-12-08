RUN_REWARD_VALIDATION = False
RUN_REWARD_SMOKE = False
RUN_GPU_COMPARISON = False
GPU_CONDITIONS = ('V14-A',)

from datetime import datetime
from pathlib import Path
from uuid import uuid4

import torch
from single_pickplace.experiment_logs import start_experiment, export_results
from single_pickplace.integration_v14 import comparison
from single_pickplace.rl.planar_grasp.config import TwistConfig
from single_pickplace.sensors import Sensors
from single_pickplace.terminal import MODES
from single_pickplace.validation_v14 import probes

CONFIG=TwistConfig(**ARCHIVE['config'])
REGION=ARCHIVE['region']
SENSORS=Sensors()
if RUN_REWARD_VALIDATION or RUN_REWARD_SMOKE or RUN_GPU_COMPARISON:
    if RUN_GPU_COMPARISON and not torch.cuda.is_available():
        raise RuntimeError('GPU runtime required.')
    if not GPU_CONDITIONS or not set(GPU_CONDITIONS)<=set(MODES) or len(set(GPU_CONDITIONS))!=len(GPU_CONDITIONS):
        raise ValueError('Select distinct V14 conditions.')
    output=Path.cwd()/f'reward_redesign_v14_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:8]}'
    output.mkdir()
    start_experiment(output)
    try:
        if RUN_REWARD_VALIDATION:
            probes(CONFIG,REGION,SENSORS,output)
        if RUN_REWARD_SMOKE:
            (output/'smoke').mkdir()
            comparison(CONFIG,REGION,SENSORS,output/'smoke','cpu',MODES,smoke=True)
        if RUN_GPU_COMPARISON:
            (output/'comparison').mkdir()
            comparison(CONFIG,REGION,SENSORS,output/'comparison','cuda',GPU_CONDITIONS)
    finally:
        export_results()
