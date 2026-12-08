"""Matched diagnostic forks rebuilt from saved normal-A action histories."""
from pathlib import Path
import json
import sys

import numpy as np

here=Path(__file__).resolve().parent
sys.argv=[sys.argv[0],'branches']
import run_cpu as runtime
from single_pickplace.exploration_v16 import simulate
from single_pickplace.validation_v16 import env_for
from single_pickplace.state import dump
from single_pickplace.workflow import action_controller

source=here.parent/'reward_redesign_v15/branch_exploration_selected.json'
if not source.exists():
    source=here.parent/'archive/reward_redesign/v15/reward_redesign_v15/branch_exploration_selected.json'
cases={k:{**v['witness'],'starts_held':False} for k,v in json.loads(source.read_text())['cases'].items()}
witness=next(w for w in runtime.scope['ARCHIVE']['witnesses'] if w['seed']==90016)
env=env_for(runtime.cfg,runtime.reg,runtime.sensors,1,'angle')
try:
    env._reset_indices([0],[witness['seed']])
    actions=[]
    driver=action_controller('goal',witness)
    for step in range(100):
        action=np.asarray(driver(None,step,env))
        _,_,done,infos=env.step(action[None])
        actions.append(action.tolist())
        if infos[0]['pickup_success'] and not done[0]:
            cases['pre_entry']=dict(seed=witness['seed'],actions=actions[:-1],starts_held=False)
            cases['post_grasp']=dict(seed=witness['seed'],actions=actions.copy(),starts_held=True)
            break
        if done[0]:
            break
finally:
    env.close()
previous=here/'branch_exploration.json'
results=json.loads(previous.read_text()) if previous.is_file() else {}
cache={}
for tag,start in cases.items():
    if tag in results:
        continue
    key=json.dumps([start['seed'],start['actions']])
    if key not in cache:
        rows=[]
        hashes=set()
        for mode in ('angle','joint_rate','dls','qp'):
            batch=simulate(runtime.cfg,runtime.reg,runtime.sensors,mode,True,[start['seed']]*6,3,cap=25,witness=start)
            rows.append(batch)
            if 'prefix_hash' in batch:
                hashes.add(batch['prefix_hash'])
        assert len(hashes)<=1
        cache[key]=rows
    results[tag]=dict(witness=start,modes=cache[key])
    dump(here/'branch_exploration.json',results)
