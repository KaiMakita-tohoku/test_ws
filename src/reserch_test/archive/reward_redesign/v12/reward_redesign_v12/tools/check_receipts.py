"""Audit initialization and actual sampling from all four short runs."""
import json
from pathlib import Path
import numpy as np
from check import ROOT

data={}
for mode in ('V12-A','V12-B','V12-C','V12-D'):
    path=ROOT/'validation'/mode
    proto=json.loads((path/'protocol.json').read_text())
    report=json.loads((path/'training_report.json').read_text())
    seq=json.loads((path/'action_sequences.jsonl').read_text().splitlines()[0])
    ev=json.loads((path/'approach_events.jsonl').read_text().splitlines()[0])
    values=json.loads((path/'value_advantage.jsonl').read_text().splitlines()[0])
    policy=json.loads((path/'ppo_updates.jsonl').read_text().splitlines()[0])
    init=proto['initial_exploration']
    assert report['training_timesteps']==512 and report['model_initializations']==1
    assert report['optimizer_replacements']==0 and policy['ppo_epoch_counter']==3
    assert np.allclose(init['action_std_rms'],1,rtol=0.,atol=1e-6)
    assert ev['noise_resampled_steps']==([0,4] if init['use_sde'] else [])
    assert 'truth_transport_success' in ev['labels']
    data[mode]=dict(initialization=init,full_hash=proto['initial_weight_hash'],
                    action_statistics=values,events=ev,motion=seq)
assert data['V12-A']['full_hash']==data['V12-C']['full_hash']
assert data['V12-B']['full_hash']==data['V12-D']['full_hash']
assert len({v['initialization']['common_weight_sha256'] for v in data.values()})==1
assert data['V12-A']['motion']['applied_lane0']==data['V12-C']['motion']['applied_lane0']
assert data['V12-B']['motion']['applied_lane0']==data['V12-D']['motion']['applied_lane0']
(ROOT/'validation'/'initialization_and_exploration.json').write_text(json.dumps(data,indent=2))
for mode,d in data.items():
    print(mode,d['events']['measured_speed_m_s'],d['motion']['physical_delta_abs_mean'],
          d['action_statistics']['action_sign_flip_fraction'])
