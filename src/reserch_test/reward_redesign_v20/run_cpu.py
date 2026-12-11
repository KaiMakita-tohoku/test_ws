import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
notebook=json.loads((ROOT/'planar_grasp_colab_single_ppo_reward_redesign_v20.ipynb').read_text())
torch.set_num_threads(1)
with TemporaryDirectory() as temp:
    os.chdir(temp)
    scope={}
    for cell in notebook['cells']:
        exec(''.join(cell['source']),scope)
    from single_pickplace.diagnostics_v20 import collect, discount_table, geometry, witness_diagnostics
    config,region,sensors=[scope[k] for k in ('CONFIG','REGION','SENSORS')]
    job=sys.argv[1]
    if job=='smoke':
        scope['checks'](config,region,sensors)
        result=scope['train'](config,region,sensors,Path(temp)/'smoke',tuple(scope['CONDITIONS']),'cpu',smoke=True)
        scope['dump'](HERE/'cpu_smoke.json',result)
        scope['dump'](HERE/'updates.json',{name:[json.loads(line) for line in
            (Path(temp)/'smoke'/name/'updates.jsonl').read_text().splitlines()] for name in result})
    elif job=='evaluation':
        from single_pickplace.experiment_v20 import CONDITIONS, environment, evaluation
        from single_pickplace.training import make_model
        output={}
        for name in ('V20-B','V20-D'):
            env=environment(config,region,sensors,2,'cpu',*CONDITIONS[name],training=True)
            try:
                model=make_model(env,env.c,42,'cpu',rollout_steps=4,sde_freq=4)
                output[name]={str(stochastic):evaluation(model,config,region,sensors,name,'cpu',
                    stochastic,seeds=[90016]) for stochastic in (False,True)}
            finally:
                env.close()
        scope['dump'](HERE/'evaluation_smoke.json',output)
    elif job=='regression':
        import unittest
        tests=ROOT/'archive/reward_redesign/v12/reward_redesign_v12/tests'
        receipt=unittest.TextTestRunner().run(unittest.defaultTestLoader.discover(str(tests)))
        raise SystemExit(not receipt.wasSuccessful())
    elif job=='geometry':
        scope['dump'](HERE/'geometry.json',geometry(config))
        scope['dump'](HERE/'discount.json',discount_table())
    elif job=='witness':
        scope['dump'](HERE/'witness.json',witness_diagnostics(config,region,sensors,scope['ARCHIVE']['witnesses']))
    elif job=='branch':
        from single_pickplace.diagnostics_v20 import branch_diagnostics
        branch_diagnostics(config,region,sensors,scope['ARCHIVE']['witnesses'],HERE)
    elif job=='matched_motion':
        from single_pickplace.diagnostics_v20 import matched_motion
        matched_motion(config,region,sensors,HERE)
    elif job=='sensitivity':
        from single_pickplace.diagnostics_v20 import sensitivity
        sensitivity(config,region,sensors,HERE)
    elif job=='controller':
        scope['controller'](config,region,sensors,HERE)
    elif job=='video':
        witness=json.loads((HERE/'witness.json').read_text())
        paths={f'explore_{mode}':json.loads((HERE/f'explore_{mode}.json').read_text())['histories'][0]
               for mode in ('velocity','angle')}
        scope['video']({**paths,'transport_angle':witness['fast_success']['rows']},config,HERE)
    elif job=='explore':
        mode=sys.argv[2]
        scope['dump'](HERE/f'explore_{mode}.json',collect(config,region,sensors,mode,'initial_actor',50))
    else:
        scope['dump'](HERE/f'physical_{job}.json',collect(config,region,sensors,'velocity',job))
