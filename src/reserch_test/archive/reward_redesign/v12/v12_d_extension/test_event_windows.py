"""Exercise lane pairing, cross-rollout windows and recurrent-event identity."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import gzip
import json
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parent
nb = json.loads(next(ROOT.parent.glob('*v12_d_extension.ipynb')).read_text())
exec(''.join(nb['cells'][1]['source']),{})
from single_pickplace.extension import EventWindows, TransportDiagnostics


class EventTest(unittest.TestCase):
    def test_repeated_cross_rollout_event(self):
        with TemporaryDirectory() as directory, patch.object(TransportDiagnostics,'_on_step',return_value=True), \
                patch.object(TransportDiagnostics,'_on_rollout_end'):
            callback=EventWindows(directory,radius=1)
            callback.model=SimpleNamespace(_last_obs=np.zeros((2,90)),
                get_env=lambda:SimpleNamespace(num_envs=2), rollout_buffer=SimpleNamespace(advantages=np.zeros((2,2))))
            for step in range(4):
                callback.model.num_timesteps=(step+1)*2
                callback.model._last_obs[:,0]=step
                distances=(.4,.08,.5,.07)
                infos=[dict(ee_distance_m=d,current_entry=False,ir_break_detected=False,
                            pickup_success=False,sensor_grasp_this_step=False,reason='none')
                       for d in (distances[step],1.)]
                callback.locals=dict(infos=infos,dones=[False,False],new_obs=np.ones((2,90)),
                                     actions=np.zeros((2,5)),clipped_actions=np.zeros((2,5)),
                                     rewards=np.zeros(2))
                self.assertTrue(callback._on_step())
                if step==1 or step==3:
                    callback.model.rollout_buffer.advantages=np.arange(step*2-2.,step*2+2.).reshape(2,2)
                    callback._on_rollout_end()
            callback.flush(final=True)
            with gzip.open(Path(directory)/'event_windows.jsonl.gz','rt') as handle:
                windows=[json.loads(line) for line in handle]
            self.assertEqual([x['center'] for x in windows],[1,3])
            self.assertEqual([r['transition'] for r in windows[0]['rows']],[1,3,5])
            self.assertEqual([r['actual_gae'] for r in windows[0]['rows']],[0.,2.,4.])
            self.assertEqual([r['observation'][0] for r in windows[0]['rows']],[0.,1.,2.])
            self.assertEqual(windows[0]['events'],['ee_010','ee_015','ee_030'])
            self.assertTrue(windows[1]['truncated_after_event'])


if __name__=='__main__':
    unittest.main()
