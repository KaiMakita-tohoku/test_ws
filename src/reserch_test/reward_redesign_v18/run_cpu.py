import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import torch

here=Path(__file__).resolve().parent
root=here.parent
book=json.loads((root/'planar_grasp_colab_single_ppo_reward_redesign_v18.ipynb').read_text())
torch.set_num_threads(1)
args=sys.argv[1:]
with TemporaryDirectory() as temp:
    os.chdir(temp)
    scope={}
    for cell in book['cells']:
        exec(''.join(cell['source']),scope)
    config,region,sensors=[scope[k] for k in ('CONFIG','REGION','SENSORS')]
    job=args[0]
    if job=='archive':
        archive=next(root.rglob('reward_redesign_v17_20261208_170243_3c5b01ff_results.zip'))
        scope['analyze'](archive,here)
    elif job=='smoke':
        options=dict(names=tuple(args[1:])) if len(args)>1 else {}
        result=scope['run'](config,region,sensors,Path(temp)/'smoke','cpu',smoke=True,**options)
        path=here/'cpu_smoke.json'
        if options and path.exists():
            result=json.loads(path.read_text())|result
        scope['dump'](path,result)
    elif job=='temporal':
        from single_pickplace.validation_v18 import temporal_metrics
        source=json.loads((here/'velocity_tracking_validation.json').read_text())
        results={mode:dict(zip(source['profiles'],[temporal_metrics(rows,config.dt) for rows in d['rows']]))
                 for mode,d in source['modes'].items()}
        scope['dump'](here/'temporal_validation.json',results)
    elif job=='regression':
        import unittest
        tests=root/'archive/reward_redesign/v12/reward_redesign_v12/tests'
        receipt=unittest.TextTestRunner().run(unittest.defaultTestLoader.discover(str(tests)))
        raise SystemExit(not receipt.wasSuccessful())
    elif job=='explore':
        scope['explore'](config,region,sensors,here,args[1],args[2],int(args[3]),
                         cap=None if len(args)>4 and args[4]=='full' else 50)
    else:
        from single_pickplace.validation_v18 import feasibility,jerk_sweep,average_probe
        procedure=scope.get(job,globals().get(job))
        procedure(config,region,sensors,here)
