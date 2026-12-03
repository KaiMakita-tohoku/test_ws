from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from check import activate

archive=activate()
from single_pickplace.rl.planar_grasp.config import TwistConfig
from single_pickplace.workflow import fit
from single_pickplace.design import settings
from single_pickplace.state import dump
from check import ROOT
from single_pickplace.sensors import Sensors

summary=ROOT/'cpu_comparison_summary.json'
selection=json.loads(summary.read_text())['selected'] if summary.exists() else None
gamma,reward=settings('R8c',*(selection or [.12,5.]))
with TemporaryDirectory() as temporary:
    _,report=fit(replace(TwistConfig(**archive['config']),gamma=gamma),archive['region'],reward,Sensors(),
                 Path(temporary)/'short','cpu',rollouts=1,_steps=2,smoke=True)
    assert report['training_timesteps']==128
    assert report['model_initializations']==1 and report['optimizer_replacements']==0
    dump(ROOT/'cpu_smoke.json',report)
    for name in ('value_advantage.jsonl','ppo_updates.jsonl'):
        (ROOT/f'cpu_smoke_{name}').write_bytes((Path(temporary)/'short'/name).read_bytes())
    print('CPU PPO short check passed')
