"""Check the saved transition gets reward, cost and combined GAE from one cell."""
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

here=Path(__file__).resolve().parent
n=json.loads((here.parent/'planar_grasp_colab_single_ppo_reward_redesign_v15.ipynb').read_text())
exec(''.join(n['cells'][1]['source']),{})
from single_pickplace.extension import EventWindows, TransportDiagnostics

with TemporaryDirectory() as work, patch.object(TransportDiagnostics,'_on_step',return_value=True), \
        patch.object(TransportDiagnostics,'_on_rollout_end'):
    c=EventWindows(work,radius=1)
    c.model=SimpleNamespace(num_timesteps=2,get_env=lambda:SimpleNamespace(num_envs=2),
                            _last_obs=np.zeros((2,90)),
                            rollout_buffer=SimpleNamespace(advantages=np.array([[3.,-1.]])),
                            rollout_cost={'advantages':np.array([[.8,-.1]]),
                                          'combined':np.array([[-1.,-.5]])})
    info=dict(ee_distance_m=.09,current_entry=False,ir_break_detected=False,pickup_success=False,
              sensor_grasp_this_step=False,reason='body_collision',finger_penetration=None,
              collision=True,safety_cost=1.)
    c.locals=dict(infos=[info,{**info,'ee_distance_m':1.,'collision':False,'reason':'running','safety_cost':0.}],
                  dones=[True,False],new_obs=np.ones((2,90)),rewards=[-.2,0.],
                  actions=np.zeros((2,5)),clipped_actions=np.zeros((2,5)))
    assert c._on_step()
    c._on_rollout_end()
    with gzip.open(Path(work)/'event_windows.jsonl.gz','rt') as handle:
        event=json.loads(next(handle))
    row=event['rows'][0]
    assert row['transition']==1 and row['info']['safety_cost']==1.
    assert [row[k] for k in ('actual_gae','actual_cost_gae','actual_combined_gae')]==[3.,.8,-1.]
    assert 'collision' in event['events'] and 'ee_010' in event['events']
print('event cost alignment passed')
