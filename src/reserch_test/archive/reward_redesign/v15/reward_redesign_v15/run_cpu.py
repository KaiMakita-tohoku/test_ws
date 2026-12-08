"""Run individual standalone validation stages."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import torch

here=Path(__file__).resolve().parent
nb=json.loads((here.parent/'planar_grasp_colab_single_ppo_reward_redesign_v15.ipynb').read_text())
torch.set_num_threads(1)
stage=sys.argv[1]
if stage=='standalone':
    with TemporaryDirectory() as tmp:
        os.chdir(tmp)
        scope={}
        for c in nb['cells']:
            exec(''.join(c['source']).replace('RUN_REWARD_SMOKE = False','RUN_REWARD_SMOKE = True'),scope)
        output=next(Path(tmp).glob('*/smoke/comparison_receipts.json'))
        (here/'cpu_smoke.json').write_bytes(output.read_bytes())
else:
    scope={}
    for c in nb['cells'][1:]:
        exec(''.join(c['source']),scope)
    cfg,reg,sensors=[scope[key] for key in ('CONFIG','REGION','SENSORS')]
    if stage=='toy':
        scope['constrained_checks'](here)
    elif stage=='action':
        scope['validate_action'](cfg,reg,sensors,here)
    elif stage.startswith('explore'):
        from single_pickplace.exploration_v15 import simulate,SEEDS
        from single_pickplace.state import dump
        _,a,b,k=stage.split('-')
        result=simulate(cfg,reg,sensors,bool(int(a)),bool(int(b)),SEEDS,int(k))
        dump(here/(stage+('_'+sys.argv[2] if len(sys.argv)>2 else '')+'.json'),result)
    elif stage=='regression':
        import unittest
        tests=here.parent/'archive/reward_redesign/v12/reward_redesign_v12/tests'
        result=unittest.TextTestRunner().run(unittest.defaultTestLoader.discover(str(tests)))
        raise SystemExit(not result.wasSuccessful())
