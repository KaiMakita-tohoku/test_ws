RUN_PICKUP_BANK_GENERATION = False
RUN_PICKUP_BANK_VALIDATION = False
RUN_PICKUP_CURRICULUM_SMOKE = False
RUN_PICKUP_CURRICULUM_COMPARISON = False
RUN_PICKUP_CURRICULUM_TRAINING = False
PICKUP_STUDY = None  # Directory containing v2 comparison protocol.json
PICKUP_BANK_PATH = None  # Generated bank JSON or use embedded data
PICKUP_TRAIN_SEED = 42

from pathlib import Path
import json
from single_pickplace.pickup_curriculum import MIXES, generate, split_bank, validate_bank, run
from single_pickplace.video import load_video_model
from single_pickplace.state import dump

PICKUP_MIXTURES = dict(MIXES)
PICKUP_BANK = ARCHIVE.get('pickup_bank') if PICKUP_BANK_PATH is None else json.loads(Path(PICKUP_BANK_PATH).read_text())

if RUN_PICKUP_BANK_GENERATION:
    study=Path(PICKUP_STUDY)
    def candidates():
        # Replay seeds with documented success. No weights enter the training runner.
        for case in sorted(study.glob('*/seed_*')):
            reports=sorted(case.glob('best_heldout*/best_checkpoint_evaluation.json'))
            if len(reports)!=1:
                raise ValueError(f'Select a single best holdout report in {case}')
            model,_=load_video_model(case/'best_pickup_probe_single_ppo.zip',DEVICE)
            for episode in json.loads(reports[0].read_text())['episodes']:
                if episode['reason']=='pickup_complete':
                    seed=int(episode['evaluation_seed'])
                    yield model,seed,f'{case.parent.name}/{case.name}/{seed}'
    PICKUP_BANK=split_bank(generate(CONFIG,PHASES[0],candidates(),DEVICE))
    dump(Path(OUTPUT)/'pickup_bank.json',PICKUP_BANK)

if RUN_PICKUP_BANK_VALIDATION:
    cpu=validate_bank(CONFIG,PHASES[0],PICKUP_BANK,'cpu')
    dump(Path(OUTPUT)/'pickup_bank_validation_cpu.json',cpu)
    if DEVICE!='cpu':
        gpu=validate_bank(CONFIG,PHASES[0],PICKUP_BANK,DEVICE)
        dump(Path(OUTPUT)/'pickup_bank_validation_cuda.json',gpu)

if RUN_PICKUP_CURRICULUM_SMOKE:
    run(CONFIG,PHASES,TRAIN_BANK,VALIDATION_BANK,PICKUP_BANK,Path(OUTPUT)/'pickup_smoke',
        device=DEVICE,seed=PICKUP_TRAIN_SEED,mixtures=PICKUP_MIXTURES,smoke=True)

if RUN_PICKUP_CURRICULUM_COMPARISON:
    for control in (True,False):
        run(CONFIG,PHASES,TRAIN_BANK,VALIDATION_BANK,PICKUP_BANK,Path(OUTPUT)/('control' if control else 'curriculum'),
            device=DEVICE,seed=PICKUP_TRAIN_SEED,mixtures=PICKUP_MIXTURES,comparison=True,control=control)

if RUN_PICKUP_CURRICULUM_TRAINING:
    if TRAIN_BANK is None or VALIDATION_BANK is None:
        TRAIN_BANK, VALIDATION_BANK = prepare_banks()
    run(CONFIG,PHASES,TRAIN_BANK,VALIDATION_BANK,PICKUP_BANK,Path(OUTPUT)/'pickup_training',
        device=DEVICE,seed=PICKUP_TRAIN_SEED,mixtures=PICKUP_MIXTURES)
