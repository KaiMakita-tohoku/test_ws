from pathlib import Path
import json
import os
import sys
from tempfile import TemporaryDirectory
import torch

here=Path(__file__).resolve().parent
nb=json.loads((here.parent/'planar_grasp_colab_single_ppo_reward_redesign_v17.ipynb').read_text())
args=sys.argv[1:]
torch.set_num_threads(1)
with TemporaryDirectory() as directory:
    os.chdir(directory)
    scope={}
    for cell in nb['cells']:
        exec(''.join(cell['source']),scope)
    from single_pickplace.diagnostics_v17 import units,smoke,markov,rare,exploration,benchmark
    cfg,region,sensors=[scope[k] for k in ('CONFIG','REGION','SENSORS')]
    if args[0]=='explore':
        exploration(cfg,region,sensors,here,int(args[2]),args[1])
    elif args[0]=='archive':
        path=next(here.parent.rglob('reward_redesign_v16_20261207_195807_42cc35a0_results.zip'))
        scope['analyze'](path,here)
    elif args[0]=='regression':
        import unittest
        tests=here.parent/'archive/reward_redesign/v12/reward_redesign_v12/tests'
        result=unittest.TextTestRunner().run(unittest.defaultTestLoader.discover(str(tests)))
        raise SystemExit(not result.wasSuccessful())
    else:
        for name in args:
            method=globals()[name]
            method(here) if name in ('units','rare') else method(cfg,region,sensors,here)
