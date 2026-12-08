import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

root = Path(__file__).resolve().parent.parent
nb = json.loads((root/'planar_grasp_colab_single_ppo_reward_redesign_v12_d_extension.ipynb').read_text())
torch.set_num_threads(1)
with TemporaryDirectory() as tmp:
    os.chdir(tmp)
    scope = {}
    for cell in nb['cells']:
        source = ''.join(cell['source']).replace('RUN_V12_D_CPU_SMOKE = False','RUN_V12_D_CPU_SMOKE = True')
        exec(source,scope)
    smoke = next(Path(tmp).glob('*/smoke'))
    result = {label:json.loads((smoke/f'{label}.json').read_text()) for label in ('start','finish')}
    assert result['finish']['transitions']==128 and result['finish']['optimizer_step']>0
    assert result['start']['weight_hash']!=result['finish']['weight_hash']
    (root/'v12_d_extension/cpu_smoke.json').write_text(json.dumps(result,indent=2))
