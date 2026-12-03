from dataclasses import replace
import unittest

import numpy as np
import torch
from test_sensors import ARCHIVE,tensor
from single_pickplace.rl.planar_grasp.config import TwistConfig
from single_pickplace.safety import predicted_clearance,trajectory_risk
from single_pickplace.sensors import Sensors
from single_pickplace.transport import Reward,TransportEnv


class ForecastTests(unittest.TestCase):
    def setUp(self):
        self.config=TwistConfig(**ARCHIVE['config'])
        self.e=TransportEnv(self.config,1,'cpu',None,Reward(variant='R5c',linear_base=0),Sensors(lidar_beams=4))

    def tearDown(self):
        self.e.close()

    def check(self,rays,v,horizon=.5,command=None):
        e=self.e
        d,initial=predicted_clearance(tensor([rays]),tensor([v]),e.foot_min,e.foot_max,e.geometry,
                                      e.sensor_cfg,e.c,horizon,tensor([command]) if command else None)
        return float(d[0]),float(trajectory_risk(d,initial,.12)[0])

    def test_default_variant_coefficients(self):
        self.assertEqual([Reward(variant=v).linear_base for v in ('R4a','R5a','R5b','R5c')],[5.,2.5,0.,0.])

    def test_worsening_risk_is_continuous(self):
        initial=tensor([.06])
        self.assertEqual(float(trajectory_risk(initial,initial,.12)[0]),0.)
        value=float(trajectory_risk(tensor([.06-1e-7]),initial,.12)[0])
        self.assertGreater(value,0.)
        self.assertLess(value,1e-6)

    def test_no_hits_and_stopping(self):
        self.assertEqual(self.check([5,5,5,5],[1.,.5]),(5.,0.))
        self.assertEqual(self.check([.2,5,5,5],[0.,0.])[1],0.)

    def test_closing_and_rotation(self):
        self.assertGreater(self.check([.5,5,5,5],[1.,0.])[1],0.)
        self.assertEqual(self.check([.5,5,5,5],[-1.,0.])[1],0.)
        ray=float(self.e.foot_max[1])+.05
        self.assertGreater(self.check([5,ray,5,5],[0.,1.])[1],0.)

    def test_command_acceleration_and_tangential_motion(self):
        self.assertLess(self.check([.5,5,5,5],[0.,0.],1.,[1.,0.])[0],
                        self.check([.5,5,5,5],[0.,0.],1.)[0])
        self.e.geometry.heading=0.  # exact tangent to the synthetic y-facing surface
        ray=float(self.e.foot_max[1])+.08
        self.assertEqual(self.check([5,ray,5,5],[.2,0.])[1],0.)
        self.assertEqual(self.check([5,ray,5,5],[1.,0.])[1],0.)

    def test_matching_observation_and_zero_base_only_when_paid(self):
        e=self.e
        ref=TransportEnv(self.config,1,'cpu',None,Reward(variant='R4a',linear_base=5),e.sensor_cfg)
        try:
            for _ in range(4):
                a=np.array([[.3,0,0,0,0]])
                x=e.step(a)
                y=ref.step(a)
                np.testing.assert_array_equal(x[0],y[0])
                self.assertEqual(x[3][0]['reward_components']['base'],0.)
                self.assertEqual(x[3][0]['idle_seconds'],y[3][0]['idle_seconds'])
        finally:
            ref.close()

    def test_forecast_works_with_changed_map(self):
        c=replace(self.config,table_pose=(.25,.06,.22),object_xy=(.25+.24*np.sin(.22),.06-.24*np.cos(.22)),
                  destination_table_pose=(3.2,-2.1,-.14))
        e=TransportEnv(c,1,'cpu',None,Reward(variant='R5c',linear_base=0,goal=(1.7,-1.8)),capture_trace=True)
        try:
            _,_,_,infos=e.step(np.zeros((1,5)))
            self.assertEqual(infos[0]['transport_goal_xy'],[1.7,-1.8])
            self.assertTrue(np.isfinite(infos[0]['predicted_clearance_m']))
        finally:
            e.close()
