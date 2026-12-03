RUN_REWARD_VALIDATION = False
RUN_PAIRED_VALIDATION = False
RUN_IR_COMPARISON = False
RUN_EXPLORATION_VALIDATION = False
RUN_REWARD_SMOKE = False
RUN_REWARD_SHORT_COMPARISON = False
RUN_REWARD_FULL_COMPARISON = False
RUN_REWARD_FINAL_EVALUATION = False
APPROVE_GPU_COMPARISON = False
REWARD_VARIANTS = ('R4a','R5a','R5b','R5c')
REWARD_SEED = 42
REWARD_SETTINGS = {}
SENSOR_SETTINGS = {}
VALIDATION_REPORT_PATH = None
FINAL_CHECKPOINTS = {}  # {'R1': '/.../best_original_start_single_ppo.zip'}

from datetime import datetime
from pathlib import Path
import uuid
from dataclasses import asdict
import torch
from single_pickplace.experiment_logs import start_experiment, export_results
from single_pickplace.rl.planar_grasp.config import TwistConfig
from single_pickplace.region import generate_region
from single_pickplace.sensors import Sensors
from single_pickplace.transport import Reward
from single_pickplace.state import dump
from single_pickplace.workflow import validate,fit,evaluate,validation_fingerprint,estimator_metrics,paired_validation,detector_validation,require_matching_validation

CONFIG=TwistConfig(**ARCHIVE['config'])
SENSORS=Sensors(**SENSOR_SETTINGS)
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
OUTPUT=Path.cwd()/f'reward_redesign_v5_{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:8]}'
OUTPUT.mkdir()
LOGS=start_experiment(OUTPUT)
REGION=ARCHIVE['region']
flags=(RUN_EXPLORATION_VALIDATION,RUN_REWARD_VALIDATION,RUN_PAIRED_VALIDATION,RUN_IR_COMPARISON,RUN_REWARD_SMOKE,RUN_REWARD_SHORT_COMPARISON,
       RUN_REWARD_FULL_COMPARISON,RUN_REWARD_FINAL_EVALUATION)

def reward_config(variant):
    coefficients={'R4a':5.,'R5a':2.5,'R5b':0.,'R5c':0.}
    options={**REWARD_SETTINGS,'linear_base':coefficients.get(variant,5.),'relative_velocity_weight':0.}
    return Reward(variant=variant,**options)

try:
    if any(flags) and REGION is None:
        REGION=generate_region(CONFIG)
    validation={}
    if RUN_REWARD_VALIDATION:
        for variant in REWARD_VARIANTS:
            validation[variant]=validate(CONFIG,REGION,ARCHIVE['witnesses'],DEVICE,reward_config(variant),SENSORS)
            dump(OUTPUT/'reward_validation.json',validation)
            dump(OUTPUT/'grasp_estimator_validation.json',{k:estimator_metrics(v) for k,v in validation.items()})
    if RUN_EXPLORATION_VALIDATION:
        from single_pickplace.exploration import compare,high_speed_controller
        behaviors=('stop','reach','object','ee_only','fast','fast_brake','low_tangent','high_tangent','turn',
                   'spin_collision','low_ee','high_ee','away','random')
        dump(OUTPUT/'exploration.json',compare(CONFIG,REGION,DEVICE,modes=REWARD_VARIANTS,
             behaviors=behaviors,driver=high_speed_controller,
             reward_overrides={v:{k:x for k,x in asdict(reward_config(v)).items() if k!='variant'}
                               for v in REWARD_VARIANTS}))
    if RUN_PAIRED_VALIDATION:
        for variant in REWARD_VARIANTS:
            dump(OUTPUT/f'paired_{variant}.json',paired_validation(
                CONFIG,REGION,ARCHIVE['witnesses'],reward_config(variant),SENSORS,DEVICE))
    if RUN_IR_COMPARISON:
        dump(OUTPUT/'estimator_comparison.json',detector_validation(CONFIG,REGION,ARCHIVE['witnesses'],DEVICE))
    if RUN_REWARD_SMOKE:
        fit(CONFIG,REGION,reward_config('R5c'),SENSORS,OUTPUT/'smoke',DEVICE,rollouts=1,smoke=True)
    if RUN_REWARD_SHORT_COMPARISON or RUN_REWARD_FULL_COMPARISON:
        if not APPROVE_GPU_COMPARISON or DEVICE!='cuda':
            raise ValueError('Review reward validation before explicitly enabling the GPU comparison')
        if RUN_REWARD_SHORT_COMPARISON and RUN_REWARD_FULL_COMPARISON:
            raise ValueError('Select exactly one comparison budget')
        if VALIDATION_REPORT_PATH:
            validation=json.loads(Path(VALIDATION_REPORT_PATH).read_text())
        elif not RUN_REWARD_VALIDATION:
            validation=ARCHIVE['default_validation']
        require_matching_validation(validation,CONFIG,REGION,[reward_config(v) for v in REWARD_VARIANTS],SENSORS)
        dump(OUTPUT/'comparison_validation_used.json',validation)
        hashes={}
        for variant in REWARD_VARIANTS:
            _,report=fit(CONFIG,REGION,reward_config(variant),SENSORS,OUTPUT/variant,DEVICE,seed=REWARD_SEED,
                         rollouts=16 if RUN_REWARD_SHORT_COMPARISON else 97)
            hashes[variant]=report['initial_weight_hash']
        if len(set(hashes.values()))!=1:
            raise AssertionError('Comparison initial weight hashes differ')
        dump(OUTPUT/'comparison_initial_weights.json',hashes)
    if RUN_REWARD_FINAL_EVALUATION:
        from stable_baselines3 import PPO
        if not FINAL_CHECKPOINTS:
            raise ValueError('Set FINAL_CHECKPOINTS')
        for variant,path in FINAL_CHECKPOINTS.items():
            checkpoint=Path(path)
            task=json.loads(checkpoint.parent.with_name(checkpoint.parent.name+'_task.json').read_text())
            from dataclasses import asdict
            from single_pickplace.state import numeric
            if task['reward']!=numeric(asdict(reward_config(variant))) or task['sensors']!=numeric(asdict(SENSORS)):
                raise ValueError('Checkpoint reward or sensor configuration differs')
            model=PPO.load(path,device=DEVICE)
            if model.observation_space.shape!=(53+SENSORS.lidar_beams+int(variant.startswith(("R3","R4","R5"))),) or model.gamma!=CONFIG.gamma:
                raise ValueError('Checkpoint observation layout or gamma differs')
            dump(OUTPUT/f'{variant}_final_evaluation.json',evaluate(model,CONFIG,REGION,reward_config(variant),
                  SENSORS,range(100000,100100),DEVICE))
finally:
    export_results()
