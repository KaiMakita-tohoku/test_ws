import json,sys
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from check import ROOT,activate
a=activate()
from single_pickplace.factorial import condition
from single_pickplace.rl.planar_grasp.config import TwistConfig
from single_pickplace.workflow import fit
from single_pickplace.sensors import Sensors
name=sys.argv[1]
gamma,reward,freq=condition(name)
with TemporaryDirectory() as tmp:
    path=Path(tmp)/name
    model,report=fit(replace(TwistConfig(**a['config']),gamma=gamma),a['region'],reward,Sensors(),
                     path,'cpu',rollouts=1,_steps=8,smoke=True,sde_freq=freq)
    assert report['training_timesteps']==512 and model.sde_sample_freq==(4 if freq else -1)
    target=ROOT/'validation'/name
    target.mkdir(parents=True,exist_ok=True)
    for f in path.glob('*.json*'):
        if f.name in ('protocol.json','training_report.json','action_sequences.jsonl','value_advantage.jsonl',
                      'ppo_updates.jsonl','approach_events.jsonl','transport_rollouts.jsonl','representative_rollout.jsonl'):
            (target/f.name).write_bytes(f.read_bytes())
    events=json.loads((target/'approach_events.jsonl').read_text().splitlines()[0])
    assert events['noise_resampled_steps']==([0,4] if freq else [])
