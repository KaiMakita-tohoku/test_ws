"""Clearance geometry and matched reward conditions."""
from dataclasses import replace
import unittest

import numpy as np
import torch

from test_sensors import ARCHIVE
from single_pickplace.design import MODES, settings
from single_pickplace.rl.planar_grasp.config import TwistConfig
from single_pickplace.safety import directional_risk
from single_pickplace.sensors import Sensors, lidar
from single_pickplace.transport import TransportEnv


class MotionRiskTests(unittest.TestCase):
    def setUp(self):
        self.dtype=torch.float64
        self.sensor=Sensors(lidar_offset=(0.,0.),lidar_yaw=0.)
        self.lo=self.tensor([-.2,-.15])
        self.hi=self.tensor([.2,.15])
        self.axle=self.tensor([-.1,0.])

    def tensor(self,items):
        return torch.tensor(items,dtype=self.dtype)

    def test_parallel_side_wall_and_stationary(self):
        poses=self.tensor([[0.,0.,0.]]*4)
        # Long side wall, aligned with chassis heading, with its near face at y=.19.
        rays,_=lidar(poses,self.tensor([[0.,.24]]),self.tensor([0.]),self.tensor([[2.,.05]]),
                     self.sensor,self.lo,self.hi)
        args=(self.lo,self.hi,self.axle,0.,self.sensor,1.,.12)
        values=directional_risk(rays,self.tensor([[0.,0.],[.2,0.],[.8,0.],[.8,1.]]),
                                *args,signed_inside=True,components=True)
        np.testing.assert_allclose(values[0][:3],0.,atol=1e-12)
        self.assertGreater(float(values[0][3]),0.)
        torch.testing.assert_close(values[0],values[3]+values[4])
        # Ray-space perturbations are bounded away from the edge/inside switch.
        noisy=torch.where(rays<5.,rays+1e-4,rays)
        perturbed=directional_risk(noisy,self.tensor([[0.,0.],[.2,0.],[.8,0.],[.8,1.]]),
                                   *args,signed_inside=True)[0]
        self.assertLess(float((perturbed-values[0]).abs().max()),.001)

    def test_obstacle_ahead_and_receding(self):
        rays=self.tensor([[.24]+[5.]*35]*2)
        result=directional_risk(rays,self.tensor([[.5,0.],[-.5,0.]]),self.lo,self.hi,self.axle,
                                0.,self.sensor,1.,.12,signed_inside=True)
        self.assertGreater(float(result[0][0]),0.)
        self.assertEqual(float(result[0][1]),0.)

    def test_runtime_cost_scaling_and_matched_terminal(self):
        traces={}
        for mode in MODES:
            gamma,reward=settings(mode)
            config=replace(TwistConfig(**ARCHIVE['config']),gamma=gamma)
            env=TransportEnv(config,1,'cpu',ARCHIVE['region'],reward,Sensors(),
                             auto_reset=False,evaluation=True,capture_trace=True)
            try:
                env._reset_indices([0],[20002])
                env.episode_limit[:]=.5
                for _ in range(5):
                    obs,returned,_,infos=env.step(np.array([[1.,0.,0.,0.,0.]]))
                    self.assertEqual(obs.shape,(1,90))
                    row=infos[0]
                    parts=row['reward_components']
                    static,linear,angular,new_linear,new_angular=row['clearance_audit']
                    expected=dict(R6a=static+linear+angular,R7a=0.,
                                  R7b=.25*(static+linear+angular),R7c=new_linear+new_angular,
                                  R7d=new_linear+new_angular)
                    self.assertAlmostEqual(sum(parts[k] for k in ('clearance_static','clearance_linear','clearance_angular')),
                                           expected[mode],places=6)
                    self.assertAlmostEqual(float(returned[0]),sum(parts.values()),places=5)
                    self.assertEqual(parts['progress_cancel'],0.)
                traces[mode]=row['reason']
            finally:
                env.close()
        self.assertEqual(set(traces.values()),{'timeout'})
