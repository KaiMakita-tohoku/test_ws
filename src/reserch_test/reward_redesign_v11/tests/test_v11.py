from dataclasses import replace
import unittest
import torch
import numpy as np
from test_sensors import ARCHIVE
from single_pickplace.design import settings
from single_pickplace.progress_v11 import adjustments,LABELS
from single_pickplace.rl.planar_grasp.config import TwistConfig
from single_pickplace.transport import TransportEnv
from single_pickplace.exploration import high_speed_controller


class V11Tests(unittest.TestCase):
    def test_time_integration_and_weak_negative(self):
        d,p,b=torch.tensor(.3),torch.tensor(.2),torch.tensor(.1)
        f=lambda r,a,w,h:adjustments(d,p,b,torch.tensor(h),torch.tensor(r),torch.tensor(a),torch.tensor(w))
        self.assertAlmostEqual(float(f(1,1.5,0,.02)),-.15,places=6)
        self.assertAlmostEqual(float(f(2,.05,2,.1)),5*float(f(2,.05,2,.02)),places=7)
        self.assertAlmostEqual(float(f(3,.25,.1,.1)),10*float(f(3,.25,.1,.01)),places=7)

    def test_online_audit_and_observation(self):
        config=replace(TwistConfig(**ARCHIVE['config']),gamma=.995)
        for label in ('R11_ee_a_1.5_0','R11_grasp_b_0.1_1','R11_ee_c_0.25_0.1'):
            env=TransportEnv(config,1,'cpu',ARCHIVE['region'],settings(label)[1],
                             auto_reset=False,evaluation=True,capture_trace=True)
            try:
                env._reset_indices([0],[20000])
                rng=np.random.default_rng(42)
                for _ in range(5):
                    obs,reward,_,infos=env.step(high_speed_controller(env,'reach',rng))
                    self.assertEqual(obs.shape,(1,90))
                    row=infos[0]
                    r=row['reward_components']
                    self.assertAlmostEqual(float(reward[0]),sum(r.values()),places=5)
                    self.assertAlmostEqual(r['ee']+r['velocity'],row['v11_audit'][LABELS.index(label)],places=6)
            finally:
                env.close()
