RUN_V12_D_EXTENSION = False
RUN_V12_D_REPLAY = False
RUN_V12_D_CPU_SMOKE = False
CHECKPOINT_PATH = ''  # Trusted V12-D results ZIP or final SB3 checkpoint. Empty starts fresh.
REPLAY_MEMBER = 'factorial/V12-D/1_transport_single_ppo.zip'

from datetime import datetime
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import torch
from single_pickplace.experiment_logs import start_experiment, export_results
from single_pickplace.factorial import condition
from single_pickplace.rl.planar_grasp.config import TwistConfig
from single_pickplace.sensors import Sensors
from single_pickplace.extension import continue_training, replay

gamma, reward, frequency = condition('V12-D')
CONFIG = replace(TwistConfig(**ARCHIVE['config']), gamma=gamma)
REGION = ARCHIVE['region']
SENSORS = Sensors()
if RUN_V12_D_EXTENSION or RUN_V12_D_REPLAY or RUN_V12_D_CPU_SMOKE:
    if RUN_V12_D_EXTENSION and not torch.cuda.is_available():
        raise RuntimeError('Select a Colab GPU runtime for the full extension.')
    if RUN_V12_D_REPLAY and not CHECKPOINT_PATH:
        raise ValueError('Set CHECKPOINT_PATH for replay.')
    output = Path.cwd()/f'v12_d_extension_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:8]}'
    output.mkdir()
    start_experiment(output)
    try:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        if RUN_V12_D_REPLAY:
            replay(CONFIG, REGION, reward, SENSORS, output/'replay.jsonl.gz',
                   device, CHECKPOINT_PATH, REPLAY_MEMBER)
        if RUN_V12_D_CPU_SMOKE:
            continue_training(CONFIG, REGION, reward, SENSORS, output/'smoke', 'cpu', smoke=True)
        if RUN_V12_D_EXTENSION:
            continue_training(CONFIG, REGION, reward, SENSORS, output/'training',
                              device, CHECKPOINT_PATH or None)
    finally:
        export_results()
