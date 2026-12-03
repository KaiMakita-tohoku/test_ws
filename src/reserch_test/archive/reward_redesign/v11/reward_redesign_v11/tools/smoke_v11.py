import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from dataclasses import replace
from check import activate, ROOT
a=activate()
from single_pickplace.design import settings
from single_pickplace.rl.planar_grasp.config import TwistConfig
from single_pickplace.workflow import fit
from single_pickplace.sensors import Sensors

freq=int(sys.argv[1])
g,reward=settings('R11_ee_b_0.1_1')
with TemporaryDirectory() as tmp:
    path=Path(tmp)/'smoke'
    m,r=fit(replace(TwistConfig(**a['config']),gamma=g),a['region'],reward,Sensors(),path,
            'cpu',rollouts=1,_steps=20,smoke=True,sde_freq=freq)
    assert r['training_timesteps']==1280 and m.use_sde==bool(freq)
    destination=ROOT/'validation'/f'exploration_{freq}'
    destination.mkdir(parents=True,exist_ok=True)
    for name in ('protocol.json','training_report.json','action_sequences.jsonl','value_advantage.jsonl','ppo_updates.jsonl'):
        (destination/name).write_bytes((path/name).read_bytes())
