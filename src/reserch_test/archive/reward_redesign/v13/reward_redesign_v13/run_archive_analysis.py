import json
from pathlib import Path
import torch

here=Path(__file__).resolve().parent
root=here.parent
nb=json.loads((root/'planar_grasp_colab_single_ppo_reward_redesign_v13.ipynb').read_text())
scope={}
for cell in nb['cells'][1:]:
    exec(''.join(cell['source']),scope)
from single_pickplace.archive_analysis import analyze

torch.set_num_threads(1)
run='v12_d_extension_20261204_165933_e75d9cdb_results.zip'
source=root/run
if not source.is_file():
    source=root/'archive/experiment_results'/run
v12=root/'v12_d_extension'
if not v12.is_dir():
    v12=root/'archive/reward_redesign/v12'/v12.name
analyze(source,here,scope['CONFIG'],sorted(v12.glob('batched_*.jsonl.gz')))
