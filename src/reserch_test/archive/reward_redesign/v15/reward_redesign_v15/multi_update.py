import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

here=Path(__file__).resolve().parent
nb=json.loads((here.parent/'planar_grasp_colab_single_ppo_reward_redesign_v15.ipynb').read_text())
scope={}
for cell in nb['cells'][1:]:exec(''.join(cell['source']),scope)
from single_pickplace.integration_v15 import Diagnostics, settings
from single_pickplace.workflow import fit

torch.set_num_threads(1)
gamma,reward,freq,_,workspace=settings('V15-D')
with TemporaryDirectory() as tmp:
    path=Path(tmp)/'robot'
    model,receipt=fit(replace(scope['CONFIG'],gamma=gamma,duration=.4),scope['REGION'],reward,scope['SENSORS'],
        path,'cpu',rollouts=4,_steps=4,smoke=True,sde_freq=freq,workspace=workspace,
        settle_failure_time=True,cost_options={'cost_limit':.3},diagnostics_factory=Diagnostics)
    rows=[json.loads(line) for line in (path/'constraint_updates.jsonl').read_text().splitlines()]
    assert len(rows)==4
    assert sum(row['violation'] is not None for row in rows)>=3
    assert any(row['multiplier_next']!=row['multiplier_used'] for row in rows)
    assert all(torch.isfinite(torch.tensor(row['cost_value_loss'])) for row in rows)
    assert any(len(state)>0 for state in model.cost_optimizer.state.values())
    (here/'robot_constraint_updates.json').write_text(json.dumps(dict(steps=model.num_timesteps,cost_updates=rows,
         duration=.4,seed=42,initial_weight_hash=receipt['initial_weight_hash']),indent=2))
