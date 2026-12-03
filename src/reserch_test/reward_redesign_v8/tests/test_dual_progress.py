import unittest
from test_sensors import tensor, ARCHIVE

import torch
from single_pickplace.rl.planar_grasp.config import TwistConfig
from single_pickplace.sensors import Sensors, beam_positions, dual_estimate, ir_break
from single_pickplace.transport import TransportEnv, Reward, record_progress


class DualTests(unittest.TestCase):
    def test_independent_geometry(self):
        c=TwistConfig(**ARCHIVE['config'])
        settings=Sensors()
        tip,rear=beam_positions(c,settings)
        current=tensor([[.061,.0],[.026,.0],[.04,.16],[.041,0],[.057,.004]])
        yaw=tensor([0,0,0,.6,.55])
        width=tensor([.05,.04,.04,.06,.058])
        size=tensor(c.object_size)
        self.assertEqual(ir_break(current,yaw,width,size,settings,tip).tolist(),[True,True,False,True,True])
        self.assertEqual(ir_break(current,yaw,width,size,settings,rear).tolist(),[False,True,False,True,True])

    def test_sensor_cases(self):
        # State machine driven only by measured signals. Each row is an
        # independent sequence; no physics attachment flag is supplied.
        cfg=Sensors()
        def trial(frames):
            hold=torch.tensor([False]);dwell=tensor([0]);missing=tensor([0])
            states=[]
            for tip,rear,opening,speed,dt in frames:
                hold,dwell,missing,_=dual_estimate(torch.tensor([tip]),torch.tensor([rear]),
                    tensor([opening]),hold,dwell,missing,torch.tensor([True]),tensor([speed]),
                    tensor([dt]),cfg,.09,.2)
                states.append(bool(hold))
            return states
        deep=(True,True,.06,.24,.04)
        shallow=(True,False,.06,.24,.06)
        stop=(True,False,.06,0.,.02)
        glitch=(False,False,.06,0.,.02)
        drop=(False,False,.06,0.,.08)
        opened=(True,True,.09,0.,.02)
        self.assertEqual(trial([deep,stop,glitch,stop,drop]),[True,True,True,True,False])
        self.assertEqual(trial([shallow,opened]),[True,False])
        self.assertEqual(trial([(True,True,.09,.3,.2),(False,False,.04,.3,.2)]),[False,False])
        self.assertEqual(trial([(True,False,.05,.3,.02),(False,False,.05,.3,.08)]),[False,False])
        self.assertEqual(trial([(True,True,.05,.19,.15)]),[False])
        # Persistent non-target opacity plus measured closure is ambiguous.
        self.assertEqual(trial([deep]),[True])

    def test_record_reward_no_cyclic_income(self):
        previous=best=tensor([0.])
        payments=[]
        for current in map(lambda s:tensor([s]),[1,0,1,0,1,0,0]):
            payments.append(float(record_progress(previous,best,current)))
            previous,best=current,torch.maximum(best,current)
        self.assertEqual(payments,[1,-1,0,-1,0,-1,0])
        self.assertLess(sum(p*.99**i for i,p in enumerate(payments)),0)

    def test_reward_variants_share_observations_and_no_hold_required_to_define_goal(self):
        config=TwistConfig(**ARCHIVE['config'])
        envs=[TransportEnv(config,1,'cpu',ARCHIVE['region'],Reward(variant=v),auto_reset=False)
              for v in ('R0','R1','R2')]
        try:
            import numpy as np
            for _ in range(2):
                rows=[e.step(np.array([[0.,0.,0.,0.,0.]]))[0] for e in envs]
                for row in rows[1:]:
                    np.testing.assert_array_equal(row,rows[0])
            e=envs[2]
            e.pose[0,:2]=e.goal
            gap,_,arrive,_=e._update_placement(e.reason==0,e.velocity,e.time*0,e.time*0,e.time*0,e.reason.bool())
            self.assertAlmostEqual(float(gap[0]),0.)
            self.assertFalse(bool(arrive[0]))
            # The detector can retain a hold during grace; goal success
            # additionally requires a live beam reading.
            e.flags['held'][0]=True
            e.flags['ever_grasp'][0]=True
            e.opening[0]=.05
            e.missing[0]=0.
            _,_,arrive,_=e._update_placement(e.reason==0,e.velocity,e.time*0,e.time*0,e.time*0,e.reason.bool())
            self.assertTrue(bool(e.flags['held'][0]))
            self.assertFalse(bool(e.flags['ir'][0]))
            self.assertFalse(bool(arrive[0]))
        finally:
            for env in envs:env.close()
