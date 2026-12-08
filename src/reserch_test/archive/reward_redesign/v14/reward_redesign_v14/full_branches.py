"""Run full episodes from the same normal-A seeds used by the prefix probes."""
import json
from pathlib import Path
import sys

import torch

here=Path(__file__).resolve().parent
nb=json.loads((here.parent/'planar_grasp_colab_single_ppo_reward_redesign_v14.ipynb').read_text())
scope={}
for cell in nb['cells'][1:]:
    exec(''.join(cell['source']),scope)
from single_pickplace.validation_v14 import probes

torch.set_num_threads(1)
family=sys.argv[1]
directory=here/'validation'/f'full_{family}'
directory.mkdir(parents=True,exist_ok=True)
probes(scope['CONFIG'],scope['REGION'],scope['SENSORS'],directory,only=(family,),limit=450)
