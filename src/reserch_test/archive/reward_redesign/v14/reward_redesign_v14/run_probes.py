import json
from pathlib import Path
import sys

import torch

here=Path(__file__).resolve().parent
nb=json.loads((here.parent/'planar_grasp_colab_single_ppo_reward_redesign_v14.ipynb').read_text())
scope={}
for cell in nb['cells'][1:]: exec(''.join(cell['source']),scope)
from single_pickplace.validation_v14 import probes

torch.set_num_threads(1)
group=int(sys.argv[1])
families=[('stop','branch_stop','ee_only'),('reach','fast','away'),('retreat','high_tangent','cycle'),
          ('draw_0','draw_1'),('draw_2','draw_3')][group]
target=here/'validation'/str(group)
target.mkdir(parents=True,exist_ok=True)
probes(scope['CONFIG'],scope['REGION'],scope['SENSORS'],target,only=families)
