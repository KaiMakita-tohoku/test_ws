"""Verify the distribution notebook and embedded research record in isolation."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import torch

root=Path(__file__).resolve().parents[1]
torch.set_num_threads(1)
with TemporaryDirectory() as tmp:
    os.chdir(tmp)
    scope={}
    book=json.loads((root/'planar_grasp_colab_single_ppo_reward_redesign_v19.ipynb').read_text())
    for cell in book['cells']:
        exec(''.join(cell['source']),scope)
    assert all(v is False for k,v in scope.items() if k.startswith(('RUN_','APPROVE_')))
    scope['checks'](scope['CONFIG'],scope['REGION'],scope['SENSORS'])
    history=json.loads((root/'planar_grasp_research_history.ipynb').read_text())
    scope={}
    for cell in history['cells']:
        if cell['cell_type']=='code':
            exec(''.join(cell['source']),scope)
print('Standalone v19 and history passed')
