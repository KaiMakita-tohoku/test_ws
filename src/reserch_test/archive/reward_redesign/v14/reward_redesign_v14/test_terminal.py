"""Check discount and native terminal accounting, independently of PPO."""
from pathlib import Path
from types import SimpleNamespace
import json
import unittest

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
nb=json.loads((HERE.parent/'planar_grasp_colab_single_ppo_reward_redesign_v14.ipynb').read_text())
exec(''.join(nb['cells'][1]['source']),{})
from single_pickplace.factorial import condition
from single_pickplace.terminal import MODES, runtime_settlement, settlement_from_time, time_settlement, variant


class TerminalTests(unittest.TestCase):
    def test_discount_clock(self):
        for gamma in (1.,.995,.999999999):
            for elapsed_step,part in ((1,.2),(16,.2),(20,1.),(449,.4),(450,1.)):
                future=np.arange(elapsed_step,450)
                completed=sum(-.02*gamma**k for k in range(elapsed_step-1))
                current=-.02*part*gamma**(elapsed_step-1)
                balance=float(settlement_from_time(.02,gamma,(elapsed_step-1+part)*.1,
                                                    45.,elapsed_step,.1))*gamma**(elapsed_step-1)
                self.assertAlmostEqual(completed+current+balance,
                    completed-.02*gamma**(elapsed_step-1)-.02*sum(gamma**future),places=11)

    def test_fractional_deadline(self):
        self.assertAlmostEqual(float(time_settlement(.02,.995,.6,2.5)),
                               -.02*(.6+.995+.995**2+.5*.995**3))

    def test_reason_mask_and_terminal_pay(self):
        g=.995
        _,base,_=condition('V12-D')
        for mode in MODES:
            reward=variant(base,mode)
            expected = ((base.collision,base.penetration,base.outside) if mode==MODES[0] else (-5.,)*3)
            self.assertEqual((reward.collision,reward.penetration,reward.outside),expected)
            self.assertEqual(reward.timeout,-5.)
            self.assertEqual(reward.holding_failure,-5. if mode==MODES[-1] else base.holding_failure)
        h=torch.full((8,),.02,dtype=torch.float64)
        left=torch.full_like(h,.10)
        env=SimpleNamespace(settle_failure_time=True,episode_limit=torch.full_like(h,45.),
                            time=torch.full_like(h,1.02),c=SimpleNamespace(gamma=g,dt=.1),reward_cfg=base)
        env.time[6]=45.
        payments=runtime_settlement(env,torch.arange(8),left,h).tolist()
        for code in range(8):
            if code in (2,3,5,7):
                self.assertAlmostEqual(payments[code],float(settlement_from_time(.02,g,1.02,45.,11,.1)),places=12)
            else:
                self.assertEqual(payments[code],0.)


if __name__=='__main__':
    unittest.main()
