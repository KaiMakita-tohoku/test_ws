import json
from dataclasses import replace
from pathlib import Path
import zipfile
import sys

import torch

here = Path(__file__).resolve().parent
root = here.parent
source = root/'reward_redesign_v12_20261203_195349_77e202cd_results.zip'
notebook = root/'planar_grasp_colab_single_ppo_reward_redesign_v12_d_extension.ipynb'
scope = {}
exec(''.join(json.loads(notebook.read_text())['cells'][1]['source']),scope)
exec((here/'cell.py').read_text(),scope)
from single_pickplace.extension import replay, load_model, FINAL
from single_pickplace.training import optimizer_steps, model_hash

torch.set_num_threads(1)
with zipfile.ZipFile(source) as archive:
    members = [x for x in archive.namelist() if x.startswith('factorial/V12-D/') and x.endswith('.zip')]
seen = set()
inventory = {}
jobs = []
for member in [FINAL,*sorted(set(members)-{FINAL})]:
    model = load_model(source,'cpu',member)
    identity = model_hash(model), model.num_timesteps
    inventory[member] = dict(steps=model.num_timesteps,optimizer_steps=optimizer_steps(model),hash=identity[0])
    if identity in seen:
        continue
    seen.add(identity)
    jobs.append((member,model.num_timesteps))
(here/'checkpoints.json').write_text(json.dumps(inventory,indent=2))
for member, step in jobs:
    if len(sys.argv)>1 and step!=int(sys.argv[1]):
        continue
    replay(scope['CONFIG'],scope['REGION'],scope['reward'],scope['SENSORS'],
           here/f'batched_{step}_{Path(member).stem}.jsonl.gz','cpu',source,member)
