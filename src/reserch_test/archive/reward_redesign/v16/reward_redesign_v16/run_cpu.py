import json
import os
from dataclasses import replace
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import torch

here=Path(__file__).resolve().parent
nb=json.loads((here.parent/'planar_grasp_colab_single_ppo_reward_redesign_v16.ipynb').read_text())
torch.set_num_threads(1)
name=sys.argv[1]
if name=='standalone':
    with TemporaryDirectory() as tmp:
        os.chdir(tmp);scope={}
        for c in nb['cells']:
            exec(''.join(c['source']).replace('RUN_REWARD_SMOKE = False','RUN_REWARD_SMOKE = True'),scope)
        output=next(Path(tmp).glob('*/smoke/comparison_receipts.json'))
        (here/'cpu_smoke.json').write_bytes(output.read_bytes())
else:
    scope={}
    for c in nb['cells'][1:]:
        exec(''.join(c['source']),scope)
    cfg,reg,sensors=[scope[key] for key in ('CONFIG','REGION','SENSORS')]
    if name in ('control','kinematics','benchmark'):
        scope[name](cfg,reg,sensors,here)
    elif name.startswith('explore-'):
        from single_pickplace.exploration_v16 import simulate,SEEDS
        from single_pickplace.state import dump
        _,mode,trial=name.split('-')
        result=simulate(cfg,reg,sensors,mode,True,SEEDS,int(trial))
        dump(here/f'explore_{mode}_{trial}.json',result)
    elif name=='multi':
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)/'multi'
            receipt=scope['run'](replace(cfg,duration=.4),reg,sensors,folder,'cpu',('V16-B','V16-D'),
                                  rollouts=4,steps=4,smoke=True)
            evidence={}
            for key,result in receipt.items():
                updates=[json.loads(s) for s in (folder/key/'constraint_updates.jsonl').read_text().splitlines()]
                assert len(updates)==4 and all(x['cost_value_loss'] is not None for x in updates)
                evidence[key]=dict(receipt=result,updates=updates)
            (here/'multi_update.json').write_text(json.dumps(evidence,indent=2))
    elif name=='regression':
        import unittest
        tests=here.parent/'archive/reward_redesign/v12/reward_redesign_v12/tests'
        result=unittest.TextTestRunner().run(unittest.defaultTestLoader.discover(str(tests)))
        raise SystemExit(not result.wasSuccessful())
