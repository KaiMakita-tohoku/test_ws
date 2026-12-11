"""Exercise both final evaluation branches under a shortened CPU deadline."""
from dataclasses import replace
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import torch

here=Path(__file__).resolve().parent
book=json.loads((here.parent/'planar_grasp_colab_single_ppo_reward_redesign_v18.ipynb').read_text())
torch.set_num_threads(1)
with TemporaryDirectory() as tmp:
    os.chdir(tmp)
    scope={}
    for cell in book['cells']:
        exec(''.join(cell['source']),scope)
    from single_pickplace.off_policy_v17 import evaluate, make_env
    from single_pickplace.sac_v17 import SAC
    from single_pickplace.integration_v15 import settings
    from single_pickplace.training import make_model
    from single_pickplace.workflow import evaluate as evaluate_ppo
    config=replace(scope['CONFIG'],duration=.4,gamma=settings('V15-B')[0])
    region,sensors=scope['REGION'],scope['SENSORS']
    _,reward,_,_,_=settings('V15-B')
    env=make_env(config,region,sensors,2,'cpu',True,'jerk')
    try:
        ppo=make_model(env,config,42,'cpu',rollout_steps=2,sde_freq=4)
        ppo_result=evaluate_ppo(ppo,config,region,reward,sensors,[20000,20001],'cpu',
                               settle_failure_time=True,velocity_mode='jerk')
        sac_result=evaluate(SAC(141,True),config,region,sensors,'cpu',seeds=[20000,20001],
                            velocity_mode='jerk')
        assert all('velocity_tracking' in row for row in ppo_result['episodes'])
        assert all('velocity_tracking' in row['full'] for row in sac_result['episodes'])
        scope['dump'](here/'evaluation_smoke.json',dict(ppo=ppo_result,sac=sac_result))
    finally:
        env.close()
