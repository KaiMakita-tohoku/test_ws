"""Replay saved policies separately from the original training event."""
from io import BytesIO
from pathlib import Path
import json
import sys
from zipfile import ZipFile

import torch

root = Path(__file__).resolve().parents[1]
notebook = root / 'planar_grasp_colab_single_ppo_reward_redesign_v16.ipynb'
if not notebook.exists():
    notebook = root / 'archive/reward_redesign/v16' / notebook.name
scope = {}
for cell in json.loads(notebook.read_text())['cells'][1:]:
    exec(''.join(cell['source']).split('if any((RUN_ARCHIVE_ANALYSIS',1)[0], scope)
from single_pickplace.constrained import LagrangianPPO
from single_pickplace.exploration_v16 import simulate, SEEDS
from single_pickplace.state import dump

torch.set_num_threads(1)
checkpoint, mode = sys.argv[1:]
source = next(root.rglob('reward_redesign_v16_20261207_195807_42cc35a0_results.zip'))
with ZipFile(source) as archive:
    model = LagrangianPPO.load(BytesIO(archive.read(f'comparison/V16-D/{checkpoint}.zip')), device='cpu')
result = simulate(scope['CONFIG'], scope['REGION'], scope['SENSORS'], 'qp', True, SEEDS, 0,
                  model=model, deterministic=mode=='deterministic')
result['checkpoint_steps'] = model.num_timesteps
dump(root/'reward_redesign_v17'/f'replay_{checkpoint}_{mode}.json',result)
