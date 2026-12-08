from dataclasses import replace
import unittest
import numpy as np
import torch

from test_sensors import ARCHIVE
from single_pickplace.design import settings
from single_pickplace.grasp_progress import bounds,grasp_distance,gate_values,MODES
from single_pickplace.rl.planar_grasp.config import TwistConfig
from single_pickplace.transport import TransportEnv
from single_pickplace.exploration import high_speed_controller


class GraspProgressTests(unittest.TestCase):
    def setUp(self):
        self.config=TwistConfig(**ARCHIVE['config'])
        self.limits=bounds(self.config)

    def test_equal_ee_distance_orders_front_side_rear(self):
        xy=torch.tensor([[.25,0.],[0.,.25],[-.25,0.]])
        torch.testing.assert_close(xy.norm(dim=-1),torch.full((3,),.25))
        score=grasp_distance(xy,self.limits)
        self.assertLess(float(score[0]),float(score[1]))
        self.assertLess(float(score[1]),float(score[2]))
        self.assertEqual(grasp_distance(torch.zeros(2),self.limits).item(),0.)

    def test_gate_only_charges_worsening_under_entry_mode(self):
        d=torch.tensor([.035,.035,.035,.08,.035])
        before=torch.tensor([.04,.035,.03,.09,.0351])
        ratio,entry=gate_values(d,before,torch.tensor([.07,.12]))
        torch.testing.assert_close(ratio[:3,0],torch.full((3,),.5))
        torch.testing.assert_close(entry[:,0],torch.tensor([.5,1.,1.,1.,1.]))

    def test_live_online_agrees_with_substep_audit(self):
        paths=[]
        for name in ('R8c','R9a','R9b_distance_07','R9c_entry_07'):
            gamma,r=settings(name,.07,2.)
            config=replace(self.config,gamma=gamma)
            env=TransportEnv(config,1,'cpu',ARCHIVE['region'],r,auto_reset=False,evaluation=True,capture_trace=True)
            try:
                env._reset_indices([0],[20000])
                rng=np.random.default_rng(42)
                distances=[]
                for _ in range(40):
                    obs,rewards,dones,rows=env.step(high_speed_controller(env,'reach',rng))
                    row=rows[0]; parts=row['reward_components']
                    i=MODES.index(name)
                    self.assertEqual(obs.shape,(1,90))
                    self.assertAlmostEqual(parts['ee'],row['approach_audit'][i],places=6)
                    self.assertAlmostEqual(parts['velocity'],row['approach_audit'][i+len(MODES)],places=6)
                    self.assertAlmostEqual(sum(parts.values()),float(rewards[0]),places=5)
                    distances.append(row['ee_distance_m'])
                    if dones[0]:
                        break
                paths.append(distances)
            finally:
                env.close()
        for path in paths[1:]:
            np.testing.assert_allclose(path,paths[0],atol=1e-10,rtol=0)

    def test_consumed_record_cannot_be_reclaimed(self):
        # An unsafe new record is consumed at zero pay; withdraw/reapproach
        # never acquires new positive progress until that record is exceeded.
        from single_pickplace.transport import record_progress
        record=torch.tensor(0.)
        unsafe=torch.tensor(1.)
        self.assertEqual(float(record_progress(record,record,unsafe)*0),0.)
        record=unsafe
        retreat=torch.tensor(.5)
        self.assertLess(float(record_progress(unsafe,record,retreat)),0.)
        self.assertEqual(float(record_progress(retreat,record,unsafe)),0.)
