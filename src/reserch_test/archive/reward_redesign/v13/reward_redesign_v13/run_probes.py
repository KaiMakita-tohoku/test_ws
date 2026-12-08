"""Run normal-A trajectories in the bundled CPU environment."""
import json
import sys
from pathlib import Path
import torch

here=Path(__file__).resolve().parent
nb=json.loads((here.parent/'planar_grasp_colab_single_ppo_reward_redesign_v13.ipynb').read_text())
scope={}
for cell in nb['cells'][1:]:
    exec(''.join(cell['source']),scope)
from single_pickplace.validation_v13 import matched_probes

torch.set_num_threads(1)
witness=next(w for w in scope['ARCHIVE']['witnesses'] if w['seed']==90016)
if '--full-stop' in sys.argv:
    matched_probes(scope['CONFIG'],scope['REGION'],scope['SENSORS'],here,seeds=(20000,),limit=450,
                   behaviors=('stop',),filename='matched_full_stop.json')
else:
    matched_probes(scope['CONFIG'],scope['REGION'],scope['SENSORS'],here,[witness],seeds=(20000,),limit=50)
