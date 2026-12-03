from dataclasses import replace
import unittest

import numpy as np

from test_sensors import ARCHIVE
from single_pickplace.design import MODES, rescore, settings
from single_pickplace.rl.planar_grasp.config import TwistConfig
from single_pickplace.sensors import Sensors
from single_pickplace.transport import Reward, TransportEnv


def row(reason, seconds, **parts):
    return dict(reason=reason,duration_s=seconds,reward_components=parts)


class DiscountTests(unittest.TestCase):
    def test_correction_by_failure_reason(self):
        for reason in ('body_collision','finger_penetration','out_of_bounds','holding_failure','timeout','success'):
            with self.subTest(reason=reason):
                trace=[row('running',.1,ee=2.),row(reason,.2,time=-.02)]
                original=rescore(trace,.99)['discounted']
                corrected=rescore(trace,.99,rate=.5)['discounted']
                self.assertAlmostEqual(original-corrected,0. if reason in ('timeout','success') else 1.)
                if reason=='timeout':
                    self.assertAlmostEqual(original-rescore(trace,.99,rate=.5,timeout=True)['discounted'],1.)

    def test_cap_and_raw(self):
        trace=[row('running',.1,base=2.),row('body_collision',.2,terminal=-20.)]
        original=rescore(trace,.99)['discounted']
        self.assertAlmostEqual(original-rescore(trace,.99,rate=1.,mode='raw')['discounted'],1.98)
        self.assertAlmostEqual(original-rescore(trace,.99,rate=1.,cap=1.)['discounted'],.99)

    def test_terminal_pbrs(self):
        trace=[row('running',.1,ee=2.),row('timeout',.2,terminal=-5.)]
        trace[0]['v6_pbrs_state']=[3.]
        trace[1]['v6_pbrs_state']=[4.]
        self.assertAlmostEqual(rescore(trace,.99,pbrs_initial=[1.])['discounted'],-1.-.99*5)

    def test_time_bonus_only_on_success(self):
        for reason in ('success','timeout','body_collision'):
            trace=[row(reason,9.,time=-.02)]
            self.assertAlmostEqual(rescore(trace,.995,success_time=20.,remove_time=True)['discounted'],
                                   16. if reason=='success' else 0.)

    def test_online_timeout_correction_matches_offline(self):
        gamma,reward=settings('R6b')
        config=replace(TwistConfig(**ARCHIVE['config']),gamma=gamma)
        traces=[]
        for rate in (0.,.5):
            env=TransportEnv(config,1,'cpu',ARCHIVE['region'],replace(reward,cancel_rate=rate,cancel_timeout=True),
                             Sensors(),capture_trace=True,auto_reset=False,evaluation=True)
            try:
                env._reset_indices([0],[20000])
                env.episode_limit[:]=.5
                env.positive_progress[:]=2.*gamma
                trace=[]
                for _ in range(5):
                    _,_,_,info=env.step(np.array([[1.,0.,0.,0.,0.]],dtype=np.float32))
                    trace.append(info[0])
                self.assertEqual(trace[-1]['reason'],'timeout')
                traces.append(trace)
            finally:
                env.close()
        traces[0][0]['positive_progress_components']['ee']+=2.
        expected=rescore(traces[0],gamma,rate=.5,timeout=True)['discounted']
        actual=rescore(traces[1],gamma)['discounted']
        self.assertLess(traces[1][-1]['reward_components']['progress_cancel'],0.)
        self.assertAlmostEqual(actual,expected,places=5)

    def test_real_environment_receipts(self):
        config=TwistConfig(**ARCHIVE['config'])
        trajectory=[]
        for label in MODES:
            gamma,reward=settings(label)
            settings_config=replace(config,gamma=gamma)
            env=TransportEnv(settings_config,1,'cpu',ARCHIVE['region'],reward,Sensors(),
                             capture_trace=True,auto_reset=False,evaluation=True)
            try:
                env._reset_indices([0],[20000])
                env.episode_limit[:]=.3
                trace=[]
                for _ in range(3):
                    obs, returned, _, info=env.step(np.array([[.1,0.,0.,0.,0.]],dtype=np.float32))
                    self.assertEqual(obs.shape,(1,90))
                    self.assertAlmostEqual(float(returned[0]),sum(info[0]['reward_components'].values()),places=5)
                    trace.append(info[0])
                self.assertEqual(trace[-1]['reason'],'timeout')
                self.assertEqual(trace[-1]['reward_components']['progress_cancel'],0.)
                trajectory.append(trace)
            finally:
                env.close()
        for other in trajectory[1:]:
            np.testing.assert_allclose([r['ee_distance_m'] for r in trajectory[0]],
                                       [r['ee_distance_m'] for r in other],atol=1e-6,rtol=0)
