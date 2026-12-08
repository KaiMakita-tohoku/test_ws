RUN_ARCHIVE_ANALYSIS = False
RUN_GRASP_EVENT_ANALYSIS = False
RUN_KINEMATICS_VALIDATION = False
RUN_VELOCITY_CONTROL_VALIDATION = False
RUN_ACTION_SPACE_VALIDATION = False
RUN_EXPLORATION_VALIDATION = False
RUN_SOLVER_BENCHMARK = False
RUN_REWARD_SMOKE = False
RUN_GPU_COMPARISON = False
RUN_FINAL_EVALUATION = False
APPROVE_GPU_COMPARISON = False
GPU_CONDITIONS = ('V16-B','V16-D')
ARCHIVE_ZIP = ''
CHECKPOINT = ''
CHECKPOINT_CONDITION = 'V16-D'
EVALUATE_STOCHASTIC = False
RENDER_REPRESENTATIVE = False

from datetime import datetime
from pathlib import Path
from uuid import uuid4

import torch
from single_pickplace.experiment_logs import start_experiment, export_results
from single_pickplace.rl.planar_grasp.config import TwistConfig
from single_pickplace.sensors import Sensors
from single_pickplace.integration_v16 import MODES,run,final
from single_pickplace.archive_analysis import analyze
from single_pickplace.validation_v16 import kinematics, control, benchmark
from single_pickplace.exploration_v16 import exploration
from single_pickplace.state import dump

CONFIG=TwistConfig(**ARCHIVE['config'])
REGION=ARCHIVE['region']
SENSORS=Sensors()
if any((RUN_ARCHIVE_ANALYSIS,RUN_GRASP_EVENT_ANALYSIS,RUN_KINEMATICS_VALIDATION,
        RUN_VELOCITY_CONTROL_VALIDATION,RUN_ACTION_SPACE_VALIDATION,RUN_EXPLORATION_VALIDATION,
        RUN_SOLVER_BENCHMARK,RUN_REWARD_SMOKE,RUN_GPU_COMPARISON,RUN_FINAL_EVALUATION)):
    if RUN_GPU_COMPARISON and not (APPROVE_GPU_COMPARISON and torch.cuda.is_available()):
        raise RuntimeError('Enable GPU runtime and APPROVE_GPU_COMPARISON.')
    if not GPU_CONDITIONS or set(GPU_CONDITIONS)-set(MODES) or len(set(GPU_CONDITIONS))!=len(GPU_CONDITIONS):
        raise ValueError('Choose distinct V16 conditions.')
    output=Path.cwd()/f'reward_redesign_v16_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:8]}'
    output.mkdir()
    start_experiment(output)
    try:
        if RUN_ARCHIVE_ANALYSIS or RUN_GRASP_EVENT_ANALYSIS:
            analyze(ARCHIVE_ZIP,output)
        if RUN_KINEMATICS_VALIDATION:
            kinematics(CONFIG,REGION,SENSORS,output)
        if RUN_VELOCITY_CONTROL_VALIDATION or RUN_ACTION_SPACE_VALIDATION:
            control(CONFIG,REGION,SENSORS,output)
        if RUN_EXPLORATION_VALIDATION:
            exploration(CONFIG,REGION,SENSORS,output)
            if RENDER_REPRESENTATIVE:
                import json
                from single_pickplace.exploration_v16 import render_movie
                rows=json.loads((output/'explore_qp_0.json').read_text())['representative']
                render_movie(rows,CONFIG,output/'representative_cpu.mp4')
        if RUN_SOLVER_BENCHMARK:
            benchmark(CONFIG,REGION,SENSORS,output)
        if RUN_REWARD_SMOKE:
            run(CONFIG,REGION,SENSORS,output/'smoke','cpu',rollouts=1,steps=2,smoke=True)
        if RUN_GPU_COMPARISON:
            run(CONFIG,REGION,SENSORS,output/'comparison','cuda',GPU_CONDITIONS)
        if RUN_FINAL_EVALUATION:
            if not CHECKPOINT:
                raise ValueError('Set CHECKPOINT to a trusted SB3 model.')
            device='cuda' if torch.cuda.is_available() else 'cpu'
            dump(output/'final_evaluation.json',final(CONFIG,REGION,SENSORS,CHECKPOINT,
                 CHECKPOINT_CONDITION,device,EVALUATE_STOCHASTIC))
    finally:
        export_results()
