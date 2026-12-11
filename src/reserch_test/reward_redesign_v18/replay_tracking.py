"""Diagnostic only: drive both controllers from normal A with the same archived actions."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

here=Path(__file__).resolve().parent
book=json.loads((here.parent/'planar_grasp_colab_single_ppo_reward_redesign_v18.ipynb').read_text())
source=json.loads((here/'v17_grasp_event.json').read_text())
actions=np.asarray([r['action'] for r in source['window']['rows']],np.float32)
torch.set_num_threads(1)
with TemporaryDirectory() as tmp:
    os.chdir(tmp)
    scope={}
    for cell in book['cells']:
        exec(''.join(cell['source']),scope)
    from single_pickplace.validation_v18 import rig, measure, summarize
    cfg,region,sensors=[scope[k] for k in ('CONFIG','REGION','SENSORS')]
    results={}
    for mode in ('qp','jerk','projected'):
        env=rig(cfg,region,sensors,mode,[20000,20001,20002])
        try:
            traces,_,_=measure(env,np.repeat(actions[:,None,:],3,axis=1))
            results[mode]=[summarize(t,cfg.dt) for t in traces]
        finally:
            env.close()
    scope['dump'](here/'archived_command_tracking.json',
                  dict(source='original grasp event action windows',start='normal A, not restored',
                       archived_transition=source['transition'],results=results))
