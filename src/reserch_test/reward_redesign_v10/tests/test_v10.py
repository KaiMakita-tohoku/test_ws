from dataclasses import replace
import unittest
import numpy as np
import torch

from test_sensors import ARCHIVE
from single_pickplace.design import settings
from single_pickplace.grasp_progress import progress_parts,V10_MODES
from single_pickplace.rl.planar_grasp.config import TwistConfig
from single_pickplace.transport import TransportEnv
from single_pickplace.exploration import high_speed_controller


class ProgressRuleTests(unittest.TestCase):
    def test_closed_cycle_and_recovery(self):
        p=best=torch.tensor(1.,dtype=torch.float64)
        cycle=[]
        for d in (.8,1.,.8,1.):
            d=torch.tensor(d,dtype=p.dtype)
            new,loss,recovery=progress_parts(p,best,d)
            cycle.append([float(new+loss),float(new+loss+recovery),float(new)])
            torch.testing.assert_close(new+loss+recovery,p-d)
            self.assertGreaterEqual(float(recovery),-1e-10)
            p,best=d,torch.minimum(best,d)
        np.testing.assert_allclose(np.sum(cycle,axis=0),[-.2,0.,.2],atol=1e-10)
        np.testing.assert_allclose(cycle[2],[0.,.2,0.],atol=1e-10)

    def test_online_six_modes_share_geometry_and_match_audit(self):
        previous=None
        for i,mode in enumerate(V10_MODES):
            gamma,r=settings(mode)
            config=replace(TwistConfig(**ARCHIVE['config']),gamma=gamma)
            env=TransportEnv(config,1,'cpu',ARCHIVE['region'],r,
                             auto_reset=False,evaluation=True,capture_trace=True)
            try:
                env._reset_indices([0],[20000])
                rng=np.random.default_rng(42)
                distances=[]
                for k in range(25):
                    behavior='reach' if k<12 else 'away' if k<18 else 'reach'
                    obs,reward,done,infos=env.step(high_speed_controller(env,behavior,rng))
                    row=infos[0]
                    parts=row['reward_components']
                    self.assertEqual(obs.shape,(1,90))
                    self.assertAlmostEqual(sum(parts.values()),float(reward[0]),places=5)
                    self.assertAlmostEqual(parts['ee']+parts['velocity'],row['progress_audit'][i],places=5)
                    distances.append(row['ee_distance_m'])
                    if done[0]:
                        break
                self.assertEqual(r.progress_gate,'none')
                if previous is not None:
                    np.testing.assert_allclose(distances,previous,atol=1e-10,rtol=0.)
                previous=distances
            finally:
                env.close()
