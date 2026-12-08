RUN_REWARD_VALIDATION = False
RUN_REWARD_SMOKE = False
RUN_GPU_COMPARISON = False
RUN_ARCHIVE_ANALYSIS = False
RESULTS_ZIP = ""

from datetime import datetime
from pathlib import Path
from uuid import uuid4

import torch
from single_pickplace.experiment_logs import start_experiment, export_results
from single_pickplace.integration import run_comparison
from single_pickplace.rl.planar_grasp.config import TwistConfig
from single_pickplace.sensors import Sensors
from single_pickplace.validation_v13 import geometry_checks, matched_probes

CONFIG = TwistConfig(**ARCHIVE['config'])
REGION = ARCHIVE['region']
SENSORS = Sensors()

if RUN_REWARD_VALIDATION or RUN_REWARD_SMOKE or RUN_GPU_COMPARISON or RUN_ARCHIVE_ANALYSIS:
    if RUN_GPU_COMPARISON and not torch.cuda.is_available():
        raise RuntimeError('GPU runtime required for the comparison.')
    output = Path.cwd()/f'reward_redesign_v13_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:8]}'
    output.mkdir()
    start_experiment(output)
    try:
        if RUN_REWARD_VALIDATION:
            geometry_checks(CONFIG,SENSORS,output)
            witness=next(w for w in ARCHIVE['witnesses'] if w['seed']==90016)
            matched_probes(CONFIG,REGION,SENSORS,output,[witness],seeds=(20000,))
        if RUN_ARCHIVE_ANALYSIS:
            from single_pickplace.archive_analysis import analyze
            if not RESULTS_ZIP:
                raise ValueError('Set RESULTS_ZIP to the V12-D extension results ZIP.')
            analyze(RESULTS_ZIP,output,CONFIG)
        if RUN_REWARD_SMOKE:
            (output/'smoke').mkdir()
            run_comparison(CONFIG,REGION,SENSORS,output/'smoke','cpu',smoke=True)
        if RUN_GPU_COMPARISON:
            (output/'comparison').mkdir()
            run_comparison(CONFIG,REGION,SENSORS,output/'comparison','cuda')
    finally:
        export_results()
