"""Bounded heading/PBRS tests, including real batched substeps and terminals."""
from dataclasses import replace
from pathlib import Path
import sys,unittest
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from single_ppo_curriculum.build_notebook import prepare,audit
from transport_reuse.bundle import BundleLoader

class HeadingRewardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads=torch.get_num_threads();torch.set_num_threads(1)
        sources,packages,g,t=prepare();cls.loader=BundleLoader(sources,packages).install()
        from single_pickplace import angle_reward
        from single_pickplace.env import MixedTaskEnv,Phase
        from single_pickplace.rl.planar_grasp.config import TwistConfig
        cls.a=angle_reward;cls.Env=MixedTaskEnv;cls.Phase=Phase
        cls.config=TwistConfig(**audit(g,t)['default_config'])

    @classmethod
    def tearDownClass(cls):cls.loader.uninstall();torch.set_num_threads(cls.threads)

    def test_heading_front_side_back_and_degenerate_match_numpy_torch(self):
        relative=np.array([[1.,0.],[0.,1.],[0.,-1.],[-1.,0.],[0.,0.]])
        expected=np.array([1.,.5,.5,0.,0.])
        np.testing.assert_allclose(self.a.heading_potential(relative),expected)
        np.testing.assert_allclose(self.a.heading_potential(torch.tensor(relative)).numpy(),expected)
        np.testing.assert_allclose(self.a.heading_error(relative),[0.,np.pi/2,-np.pi/2,np.pi,0.])
        self.assertTrue(np.isfinite(self.a.heading_potential(relative)).all())

    def test_toward_target_improves_potential_without_closed_loop_profit(self):
        for gamma in (.99,.995,.997):
            angle=np.array([np.pi/2,np.pi/4,0.])
            potential=self.a.heading_potential(np.stack((np.cos(angle),np.sin(angle)),-1))
            self.assertTrue(np.all(np.diff(potential)>0))
            self.assertTrue(np.all(gamma*potential[1:]-potential[:-1]>0))
            loop=np.r_[potential,potential[-2::-1]]
            rewards=gamma*loop[1:]-loop[:-1]
            self.assertLessEqual(float(np.dot(gamma**np.arange(len(rewards)),rewards)),1e-12)
            self.assertLessEqual(float((gamma-1)*potential[-1]),0.)

    def test_actual_substep_discount_terminal_closure_and_disable_match(self):
        for gamma in (.99,.995,.997):
            cfg=replace(self.config,duration=.2,gamma=gamma)
            phase=self.Phase('heading_test',(1.,0.,0.))
            enabled=self.Env(cfg,1,'cpu',phase,(),auto_reset=False)
            disabled=self.Env(replace(cfg,reward_heading=0.),1,'cpu',phase,(),auto_reset=False)
            try:
                for env in (enabled,disabled):env._reset_indices([0],[1003])
                for step in range(2):
                    old_phi=float(self.a.heading_potential(enabled.state()[-1])[0])
                    arm=enabled.references[0].arm
                    action=np.r_[-1.,1.,2*(arm.reference.q-arm.lower)/(arm.upper-arm.lower)-1][None,:].astype(np.float32)
                    obs,rewards,done,infos=enabled.step(action)
                    baseline,base_rewards,base_done,base_infos=disabled.step(action)
                    new_phi=0. if done[0] else float(self.a.heading_potential(enabled.state()[-1])[0])
                    expected=cfg.reward_heading*(gamma*new_phi-old_phi)
                    self.assertAlmostEqual(infos[0]['reward_components']['heading'],expected,places=7)
                    self.assertAlmostEqual(float(rewards[0]-base_rewards[0]),expected,places=5)
                    self.assertEqual(base_infos[0]['reward_components']['heading'],0.)
                    np.testing.assert_array_equal(obs,baseline);np.testing.assert_array_equal(done,base_done)
                    self.assertEqual(bool(done[0]),step==1)
                    self.assertEqual(obs.shape,(1,97))
            finally:enabled.close();disabled.close()

    def test_invalid_weight_rejected(self):
        for weight in (-1.,float('nan'),float('inf')):
            with self.assertRaises(ValueError):replace(self.config,reward_heading=weight)

if __name__=='__main__':unittest.main()
