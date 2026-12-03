import unittest
from dataclasses import replace

import numpy as np
import torch
from test_sensors import tensor,ARCHIVE
from single_pickplace.safety import directional_risk,entry_velocity
from single_pickplace.sensors import Sensors
from single_pickplace.transport import Reward,TransportEnv
from single_pickplace.rl.planar_grasp.config import TwistConfig


class RiskTests(unittest.TestCase):
    def test_tangent_approach_rotation_and_missing_ray(self):
        settings=Sensors(lidar_beams=4)
        def risk(rays,v,omega):
            return directional_risk(tensor([rays]),tensor([[v,omega]]),tensor([-.4,-.3]),tensor([.2,.3]),
                                    tensor([-.1,0]),0.,settings,1.,.12)[0].item()
        self.assertGreater(risk([.3,5,5,5],.8,0),risk([.3,5,5,5],.2,0))
        self.assertEqual(risk([5,.4,5,5],.8,0),0.)
        self.assertEqual(risk([.3,5,5,5],-.8,0),0.)
        # Axle lateral/longitudinal lever and an off-centre returning beam
        self.assertGreater(risk([5,.4,5,5],0,1),0.)
        self.assertEqual(risk([5,5,5,5],1,1),0.)

    def test_nonzero_entry_speed_interval(self):
        costs=entry_velocity(tensor([[.3,0],[0,0],[.7,0],[.3,.1]]))
        self.assertEqual(float(costs[0]),0.)
        self.assertTrue(bool((costs[1:]>0).all()))

    def test_observation_and_goal_consistency_many_modes(self):
        c=TwistConfig(**ARCHIVE['config'])
        c=replace(c,table_pose=(.23,.08,.22),object_xy=(.23+.24*np.sin(.22),.08-.24*np.cos(.22)),
                  destination_table_pose=(3.2,-2.1,-.14))
        envs=[TransportEnv(c,1,'cpu',None,Reward(variant=v),auto_reset=False,capture_trace=True)
              for v in ('R3-stop','R4a','R4b')]
        try:
            for _ in range(3):
                rows=[e.step(np.array([[0.,0.,0.,0.,0.]])) for e in envs]
                for row in rows[1:]:
                    np.testing.assert_array_equal(row[0],rows[0][0])
                for row in rows:
                    self.assertEqual(row[0].shape,(1,90))
                    self.assertEqual(row[3][0]['initial_state']['destination'],[1.5,-2.])
                self.assertEqual(rows[0][3][0]['transport_goal_xy'],[1.5,-2.])
        finally:
            for e in envs:e.close()

    def test_grasp_award_has_explicit_safety_override(self):
        c=TwistConfig(**ARCHIVE['config'])
        e=TransportEnv(c,1,'cpu',None,Reward(variant='R4a'),auto_reset=False)
        try:
            f=e.flags
            f['grasp_now'][0]=True
            f['ever_grasp'][0]=True
            h=tensor([c.arm_dt]);z=tensor([0.])
            for code,expected in ((0,30.),(2,0.),(3,0.)):
                args=[None]*8
                values=e._compute_rewards(*args,z,z,h,h,torch.tensor([code]),torch.tensor([True]))
                self.assertEqual(float(values[0,e.reward_names.index('grasp')]),expected)
        finally:
            e.close()
