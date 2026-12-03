from dataclasses import replace
import unittest
import numpy as np
import torch

from test_sensors import ARCHIVE
from single_pickplace.rl.planar_grasp.config import TwistConfig
from single_pickplace.transport import TransportEnv,Reward,record_progress


class R3Tests(unittest.TestCase):
    def construct(self,c,variant='R3',goal=(1.5,-2.)):
        return TransportEnv(c,1,'cpu',None,Reward(variant=variant,goal=goal),auto_reset=False)

    def test_layout_variation_and_no_pose_library(self):
        c=TwistConfig(**ARCHIVE['config'])
        changed=replace(c,table_pose=(.23,.08,.22),object_xy=(.23+.24*np.sin(.22),.08-.24*np.cos(.22)),
                        destination_table_pose=(3.2,-2.1,-.14))
        env=self.construct(c)
        varied=self.construct(changed,goal=(1.6,-2.1))
        try:
            self.assertEqual(env.arm_max_reach,varied.arm_max_reach)
            self.assertEqual(env.observation().shape,(1,90))
            self.assertEqual(varied.observation().shape,(1,90))
            self.assertTrue(np.isfinite(varied.step(np.array([[-1.,0,0,0,0]]))[0]).all())
            for e in (env,varied):
                root=e.arm_root
                # Induce identical sensed relative geometry, with different absolute maps.
                e.pose[0,:2]=e.known-root-e.geometry.tensor((1.5,0))
                e.pose[0,2]=0.
                e._sense(e.reason==0,e.time*0)
            torch.testing.assert_close(env.region_error,varied.region_error,rtol=0,atol=1e-12)
        finally:
            env.close()
            varied.close()

    def test_far_gradient_and_repeat(self):
        score=torch.tensor([-6.,-5.94,-6.,-5.94],dtype=torch.float64)
        best=score[0]
        payments=[]
        for before,current in zip(score,score[1:]):
            payments.append(record_progress(before,best,current).item())
            best=torch.maximum(best,current)
        np.testing.assert_allclose(payments,[.06,-.06,0])

    def test_stall_is_not_paid_for_short_stops(self):
        c=TwistConfig(**ARCHIVE['config'])
        env=self.construct(c,'R3-stop')
        try:
            action=np.array([[-1.,0,0,0,0]])
            for _ in range(24):
                _,_,_,info=env.step(action)
            self.assertAlmostEqual(info[0]['reward_components']['stall'],-.08,places=6)
            self.assertGreaterEqual(info[0]['idle_seconds'],2.)
        finally:
            env.close()
