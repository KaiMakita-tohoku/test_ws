"""Recreate a certified diagnostic witness prefix from its normal-A seed."""
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch

here=Path(__file__).resolve().parent
nb=json.loads((here.parent/'planar_grasp_colab_single_ppo_reward_redesign_v15.ipynb').read_text())
scope={}
for cell in nb['cells'][1:]:
    exec(''.join(cell['source']),scope)
from single_pickplace.exploration_v15 import simulate
from single_pickplace.factorial import condition
from single_pickplace.transport import TransportEnv
from single_pickplace.state import dump

torch.set_num_threads(1)
gamma,reward,_=condition('V12-D')
config=replace(scope['CONFIG'],gamma=gamma)
region,sensors=scope['REGION'],scope['SENSORS']
conditions=dict(far=lambda d,x,y,r:d>=.50, reach=lambda d,x,y,r:r,
                ee030=lambda d,x,y,r:d<=.30,ee015=lambda d,x,y,r:d<=.15,
                ee010=lambda d,x,y,r:d<=.10, front=lambda d,x,y,r:d<=.30 and x>=abs(y),
                side=lambda d,x,y,r:d<=.30 and abs(x)<abs(y))
selected={}
for witness in scope['ARCHIVE']['witnesses']:
    env=TransportEnv(config,1,'cpu',region,reward,sensors,auto_reset=False,evaluation=True,capture_trace=True)
    try:
        env._reset_indices([0],[witness['seed']])
        actions=[]
        for a in witness['replay_actions']:
            _,_,done,infos=env.step(np.asarray(a)[None,:])
            actions.append(a)
            row=infos[0]
            if done[0] or row['pickup_success']:
                break
            d=row['ee_distance_m']
            x,y=row['grasp_relative_xy']
            for tag,match in conditions.items():
                if tag not in selected and match(d,x,y,row['region_reached']):
                    selected[tag]=dict(seed=witness['seed'],actions=actions.copy(),distance=d,relative=[x,y])
    finally:
        env.close()
cache={}
output=dict(missing=[k for k in conditions if k not in selected],
            unavailable_historical_windows='Bounded v12/v13 windows lack a replayable full C2 and sensor history.',
            cases={})
for tag,witness in selected.items():
    key=json.dumps([witness['seed'],witness['actions']])
    if key in cache:
        output['cases'][tag]=dict(witness=witness,results=cache[key])
        continue
    grouped=[]
    for workspace in (False,True):
        result=simulate(config,region,sensors,workspace,True,[witness['seed']]*8,
                        2,cap=40,witness=witness)
        grouped.append(result)
    assert grouped[0]['prefix_hash']==grouped[1]['prefix_hash']
    output['cases'][tag]=dict(witness=witness,results=grouped)
    cache[key]=grouped
    dump(here/'branch_exploration_selected.json',output)
dump(here/'branch_exploration_selected.json',output)
