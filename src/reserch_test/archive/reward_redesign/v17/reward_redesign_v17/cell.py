RUN_ARCHIVE_ANALYSIS = False
RUN_GRASP_EVENT_ANALYSIS = False
RUN_V16_CHECKPOINT_REPLAY = False
RUN_MARKOV_STATE_VALIDATION = False
RUN_SAC_VALIDATION = False
RUN_CONSTRAINED_SAC_VALIDATION = False
RUN_REPLAY_BUFFER_VALIDATION = False
RUN_PER_VALIDATION = False
RUN_RARE_EVENT_BENCHMARK = False
RUN_EXPLORATION_VALIDATION = False
RUN_UTD_BENCHMARK = False
RUN_REWARD_SMOKE = False
RUN_GPU_COMPARISON = False
RUN_FINAL_EVALUATION = False
APPROVE_GPU_COMPARISON = False
EVALUATE_STOCHASTIC = False
RENDER_REPRESENTATIVE = False
GPU_CONDITIONS = ('V17-B','V17-C','V17-D')
ARCHIVE_ZIP = ''
CHECKPOINT = ''
CHECKPOINT_CONDITION = 'V17-D'

from datetime import datetime
from pathlib import Path
from uuid import uuid4

import torch
from single_pickplace.experiment_logs import start_experiment, export_results
from single_pickplace.rl.planar_grasp.config import TwistConfig
from single_pickplace.sensors import Sensors
from single_pickplace.integration_v16 import run as run_ppo, final as final_ppo
from single_pickplace.off_policy_v17 import CONDITIONS, evaluate, load, train
from single_pickplace.archive_v16_v17 import analyze, replay_checkpoint
from single_pickplace.diagnostics_v17 import markov, units, smoke, rare, exploration, benchmark
from single_pickplace.state import dump

CONFIG=TwistConfig(**ARCHIVE['config'])
REGION=ARCHIVE['region']
SENSORS=Sensors()
if any((RUN_ARCHIVE_ANALYSIS,RUN_GRASP_EVENT_ANALYSIS,RUN_V16_CHECKPOINT_REPLAY,RUN_MARKOV_STATE_VALIDATION,
        RUN_SAC_VALIDATION,RUN_CONSTRAINED_SAC_VALIDATION,RUN_REPLAY_BUFFER_VALIDATION,
        RUN_PER_VALIDATION,RUN_RARE_EVENT_BENCHMARK,RUN_EXPLORATION_VALIDATION,
        RUN_UTD_BENCHMARK,RUN_REWARD_SMOKE,RUN_GPU_COMPARISON,RUN_FINAL_EVALUATION)):
    if RUN_GPU_COMPARISON and not (APPROVE_GPU_COMPARISON and torch.cuda.is_available()):
        raise RuntimeError('Enable GPU runtime and APPROVE_GPU_COMPARISON.')
    if RUN_GPU_COMPARISON and (not GPU_CONDITIONS or set(GPU_CONDITIONS)-set(CONDITIONS)
                               or len(set(GPU_CONDITIONS))!=len(GPU_CONDITIONS)):
        raise ValueError('Choose distinct V17 conditions.')
    out=Path.cwd()/f'reward_redesign_v17_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:8]}'
    out.mkdir()
    start_experiment(out)
    if not RUN_GPU_COMPARISON:
        torch.set_num_threads(1)
    try:
        if RUN_ARCHIVE_ANALYSIS or RUN_GRASP_EVENT_ANALYSIS:
            analyze(ARCHIVE_ZIP,out)
        if RUN_V16_CHECKPOINT_REPLAY:
            for checkpoint in ('best_original_start_single_ppo','1_transport_single_ppo'):
                for deterministic in (True,False):
                    replay_checkpoint(CONFIG,REGION,SENSORS,ARCHIVE_ZIP,checkpoint,deterministic,out)
        if RUN_MARKOV_STATE_VALIDATION:
            markov(CONFIG,REGION,SENSORS,out)
        if RUN_SAC_VALIDATION or RUN_CONSTRAINED_SAC_VALIDATION or RUN_REPLAY_BUFFER_VALIDATION or RUN_PER_VALIDATION:
            units(out)
        if RUN_RARE_EVENT_BENCHMARK:
            rare(out)
        if RUN_EXPLORATION_VALIDATION:
            exploration(CONFIG,REGION,SENSORS,out)
            if RENDER_REPRESENTATIVE:
                import json
                from single_pickplace.exploration_v16 import render_movie
                trial=json.loads((out/'exploration_validation.json').read_text())[0]
                render_movie(trial['trace'],CONFIG,out/'representative_cpu.mp4')
        if RUN_UTD_BENCHMARK:
            benchmark(CONFIG,REGION,SENSORS,out)
        if RUN_REWARD_SMOKE:
            smoke(CONFIG,REGION,SENSORS,out)
        if RUN_GPU_COMPARISON:
            print('V17',GPU_CONDITIONS,'65536 transitions, 64 lanes, SAC UTD=.25, lambda interval=4096')
            for name in GPU_CONDITIONS:
                if name=='V17-A':
                    run_ppo(CONFIG,REGION,SENSORS,out/name,'cuda',('V16-D',))
                else:
                    train(name,CONFIG,REGION,SENSORS,out/name,'cuda')
        if RUN_FINAL_EVALUATION:
            device='cuda' if torch.cuda.is_available() else 'cpu'
            if CHECKPOINT_CONDITION=='V17-A':
                data=final_ppo(CONFIG,REGION,SENSORS,CHECKPOINT,'V16-D',device,EVALUATE_STOCHASTIC)
            else:
                model,_,_=load(CHECKPOINT,device)
                data=evaluate(model,CONFIG,REGION,SENSORS,device,stochastic=EVALUATE_STOCHASTIC)
            dump(out/'final_evaluation.json',data)
    finally:
        export_results()
