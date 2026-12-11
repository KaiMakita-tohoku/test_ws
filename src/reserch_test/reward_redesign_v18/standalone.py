"""Check the shipped v18 notebook and all research-history code cells in isolation."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

root=Path(__file__).resolve().parents[1]
book=json.loads((root/'planar_grasp_colab_single_ppo_reward_redesign_v18.ipynb').read_text())
torch.set_num_threads(1)
with TemporaryDirectory() as tmp:
    os.chdir(tmp)
    scope={}
    for cell in book['cells']:
        exec(''.join(cell['source']),scope)
    assert all(value is False for key,value in scope.items() if key.startswith(('RUN_','APPROVE_')))
    from single_pickplace.off_policy_v17 import make_env
    for mode,dim in (('qp',90),('qp_observed',141),('jerk',141)):
        env=make_env(scope['CONFIG'],scope['REGION'],scope['SENSORS'],2,'cpu',True,mode)
        try:
            obs=env.reset()
            assert obs.shape==(2,dim)
            after=env.step(np.zeros((2,5),np.float32))[0]
            assert after.shape==obs.shape and np.isfinite(after).all()
        finally:
            env.close()

    a=make_env(scope['CONFIG'],scope['REGION'],scope['SENSORS'],2,'cpu',False,'qp')
    b=make_env(scope['CONFIG'],scope['REGION'],scope['SENSORS'],2,'cpu',False,'qp_observed')
    try:
        a._reset_indices([0,1],[20000,20001])
        b._reset_indices([0,1],[20000,20001])
        np.testing.assert_array_equal(a.observation().cpu().numpy(),b.observation().cpu().numpy()[:,:90])
        rng=np.random.default_rng(42)
        for _ in range(5):
            action=rng.uniform(-.4,.4,(2,5)).astype(np.float32)
            left,l_reward,l_done,l_info=a.step(action)
            right,r_reward,r_done,r_info=b.step(action)
            np.testing.assert_array_equal(left,right[:,:90])
            np.testing.assert_array_equal(l_reward,r_reward)
            np.testing.assert_array_equal(l_done,r_done)
            assert [r['safety_cost'] for r in l_info]==[r['safety_cost'] for r in r_info]
    finally:
        a.close()
        b.close()

history=json.loads((root/'planar_grasp_research_history.ipynb').read_text())
with TemporaryDirectory() as tmp:
    os.chdir(tmp)
    scope={}
    for cell in history['cells']:
        if cell['cell_type']=='code':
            exec(''.join(cell['source']),scope)
print('Standalone v18 and history passed')
