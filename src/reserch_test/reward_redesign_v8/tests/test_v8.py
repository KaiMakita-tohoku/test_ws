from dataclasses import replace
import unittest
import numpy as np
import torch

from test_sensors import ARCHIVE
from single_pickplace.design import V8_MODES,settings
from single_pickplace.safety import entry_hazard,entry_increment
from single_pickplace.rl.planar_grasp.config import TwistConfig
from single_pickplace.transport import TransportEnv
from single_pickplace.exploration import high_speed_controller


class EntryTests(unittest.TestCase):
    def test_excursion_is_sampling_invariant(self):
        def run(count):
            samples=torch.linspace(.25,.01,count,dtype=torch.float64)
            margins=torch.tensor([.07,.12,.2],dtype=samples.dtype)
            state=entry_hazard(samples[:1],margins)
            costs=torch.zeros_like(state)
            for clearance in samples[1:]:
                state,increment=entry_increment(clearance[None],state,margins)
                costs+=increment
            for clearance in (.01,.011,.012,.011,.05,.025):
                state,increment=entry_increment(torch.tensor([clearance],dtype=samples.dtype),state,margins)
                self.assertLess(float(increment.max()),1e-7)
            state,_=entry_increment(samples[:1],state,margins)
            self.assertEqual(float(state.max()),0.)
            return costs
        torch.testing.assert_close(run(15),run(180),rtol=0.,atol=1e-12)

    def test_runtime_routes_match_and_cost_replaces_risk(self):
        traces={}
        for name in V8_MODES:
            gamma,r=settings(name,.07,2.)
            c=replace(TwistConfig(**ARCHIVE['config']),gamma=gamma)
            env=TransportEnv(c,1,'cpu',ARCHIVE['region'],r,auto_reset=False,evaluation=True,capture_trace=True)
            try:
                env._reset_indices([0],[20000])
                rng=np.random.default_rng(42)
                rows=[]
                for _ in range(50):
                    obs,reward,done,infos=env.step(high_speed_controller(env,'reach',rng))
                    row=infos[0]
                    parts=row['reward_components']
                    self.assertEqual(obs.shape,(1,90))
                    self.assertAlmostEqual(sum(parts.values()),float(reward[0]),places=5)
                    if name in ('R8b','R8c'):
                        self.assertEqual(parts['clearance_linear']+parts['clearance_angular'],0.)
                        self.assertAlmostEqual(parts['obstacle_entry'],-2*row['entry_increment'][0],places=6)
                    if name in ('R8a','R8c'):
                        self.assertEqual(parts['base'],0.)
                    rows.append(row)
                    if done[0]:
                        break
                traces[name]=rows
            finally:
                env.close()
        self.assertLess(sum(row['reward_components']['obstacle_entry'] for row in traces['R8c']),0.)
        for name in V8_MODES[1:]:
            np.testing.assert_allclose([r['ee_distance_m'] for r in traces['R7c']],
                                       [r['ee_distance_m'] for r in traces[name]],atol=1e-10,rtol=0.)
