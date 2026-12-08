"""Probe the actual finite-difference Jacobian at near-singular feasible poses."""
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

here=Path(__file__).resolve().parent
n=json.loads((here.parent/'planar_grasp_colab_single_ppo_reward_redesign_v15.ipynb').read_text())
scope={}
for cell in n['cells'][1:]:exec(''.join(cell['source']),scope)
from single_pickplace.action_space import command
from single_pickplace.factorial import condition
from single_pickplace.transport import TransportEnv

torch.set_num_threads(1)
gamma,reward,_=condition('V12-D')
cfg=replace(scope['CONFIG'],gamma=gamma)
env=TransportEnv(cfg,1,'cpu',scope['REGION'],reward,scope['SENSORS'])
try:
    kin=env.references[0].arm.kin
    rng=np.random.default_rng(543)
    qs=[]
    for angles in rng.uniform(kin.lower,kin.upper,(400,3)):
        try:
            qs.append(kin.full(angles))
        except ValueError:
            pass
    q=env.geometry.tensor(np.asarray(qs))
    proxy=SimpleNamespace(geometry=env.geometry,q=q,u=q[:,[0,1,3]],c=cfg,lower=env.lower,upper=env.upper)
    targets,stats=command(proxy,torch.ones_like(proxy.u))
    i=int(stats['condition'].argmax())
    assert torch.isfinite(targets).all() and torch.isfinite(stats['predicted']).all()
    assert (targets>=proxy.lower).all() and (targets<=proxy.upper).all()
    result=dict(feasible_poses=len(q),condition=stats['condition'][i].item(),
        initial_joint_positions=q[i].tolist(),requested=stats['requested'][i].tolist(),
        raw=stats['raw_joint'][i].tolist(),executed_request=stats['planned'][i].tolist(),
        local_prediction=stats['predicted'][i].tolist(),
        finite=True)
    (here/'singular_probe.json').write_text(json.dumps(result,indent=2))
finally:
    env.close()
