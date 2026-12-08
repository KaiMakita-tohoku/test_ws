import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

here=Path(__file__).resolve().parent
nb=json.loads((here.parent/'planar_grasp_colab_single_ppo_reward_redesign_v13.ipynb').read_text())
torch.set_num_threads(1)
with TemporaryDirectory() as tmp:
    os.chdir(tmp)
    scope={}
    for cell in nb['cells']:
        source=''.join(cell['source']).replace('RUN_REWARD_SMOKE = False','RUN_REWARD_SMOKE = True').replace(
            'RUN_REWARD_VALIDATION = False','RUN_REWARD_VALIDATION = True')
        source='\n'.join(line for line in source.splitlines() if not line.startswith('            witness=') and not line.startswith('            matched_probes('))
        exec(source,scope)
    output=next(p for p in Path(tmp).glob('reward_redesign_v13_*') if p.is_dir())
    receipt=json.loads((output/'smoke/comparison_receipts.json').read_text())
    assert len(receipt)==3
    assert all(run['transitions']==128 and run['optimizer_epochs']==3 for run in receipt.values())
    for filename in ('reward_validation.json','smoke/comparison_receipts.json'):
        (here/Path(filename).name).write_bytes((output/filename).read_bytes())
