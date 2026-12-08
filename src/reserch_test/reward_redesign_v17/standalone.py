"""Exercise the actual notebook flag and scheduled evaluation from an empty directory."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from dataclasses import replace

import torch

here=Path(__file__).resolve().parent
book=json.loads((here.parent/'planar_grasp_colab_single_ppo_reward_redesign_v17.ipynb').read_text())
with TemporaryDirectory() as tmp:
    os.chdir(tmp)
    scope={}
    for i,cell in enumerate(book['cells']):
        code=''.join(cell['source'])
        if i==2:
            assert all(line.endswith('= False') for line in code.splitlines() if line.startswith(('RUN_','APPROVE_')))
            code=code.replace('RUN_REWARD_SMOKE = False','RUN_REWARD_SMOKE = True')
        exec(code,scope)
    from single_pickplace.off_policy_v17 import evaluate, train, load
    cfg=replace(scope['CONFIG'],duration=.4)
    region,sensors=scope['REGION'],scope['SENSORS']
    out=Path(tmp)/'scheduled_evaluation'
    receipt=train('V17-D',cfg,region,sensors,out,steps=128,lanes=16,warmup=32,capacity=256,
                  batch_size=32,dual_interval=32,checkpoints=(64,128))
    assert receipt['evaluations']==[64,128]
    model,buffer,_=load(out/'checkpoint_128.pt','cpu')
    before=model.rng.get_state().clone()
    size=buffer.size
    stochastic=evaluate(model,cfg,region,sensors,'cpu',True)
    assert len(stochastic['episodes'])==20 and buffer.size==size and torch.equal(before,model.rng.get_state())
    lanes64=train('V17-D',cfg,region,sensors,Path(tmp)/'lanes64',steps=128,lanes=64,
                  warmup=64,capacity=256,batch_size=64,dual_interval=64,checkpoints=())
    assert lanes64['replay_size']==128 and lanes64['updates']==16
    (here/'standalone_validation.json').write_text(json.dumps(dict(empty_directory=True,
        cpu_smoke=True,all_flags_false=True,checkpoints=receipt['evaluations'],
        lanes64_updates=lanes64['updates'],stochastic_eval_episodes=len(stochastic['episodes']),training_rng_unchanged=True),indent=2))
