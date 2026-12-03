"""Minimal numeric witness for the diagnosed existing projection behavior."""
import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from single_ppo_curriculum.build_notebook import prepare,audit
from single_ppo_curriculum.diagnose_projection import point_diagnostics,precision_probes,original_projection_methods
from transport_reuse.bundle import BundleLoader

class ProjectionDiagnosisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        s,p,g,t=prepare();cls.loader=BundleLoader(s,p).install()
        from single_pickplace.rl.planar_grasp.config import TwistConfig
        from single_pickplace.rl.planar_grasp.twist_arm import TwistArm,Quintic
        cls.arm=TwistArm(TwistConfig(**audit(g,t)['default_config']));cls.Quintic=Quintic
        cls.origin=np.array([-1.4560658814305822,1.1994585444448393,.49070388620790417])
        cls.target=np.array([-np.pi,np.pi/2,-.8462227861299865])

    @classmethod
    def tearDownClass(cls):cls.loader.uninstall()

    def setUp(self):self.arm.reset(self.origin)

    def test_finite_binary_search_loses_small_feasible_motion(self):
        arm=self.arm;direction=self.target-self.origin
        self.assertTrue(point_diagnostics(arm,self.origin+2**-18*direction)['valid'])
        self.assertFalse(point_diagnostics(arm,self.origin+2**-16*direction)['valid'])
        legacy_prepare,_=original_projection_methods()
        _,goal,_=legacy_prepare(arm,self.target)
        self.assertEqual(arm.goal_projection_scale,0.)
        np.testing.assert_array_equal(goal,self.origin)
        probes=precision_probes(arm,self.target)
        self.assertEqual(probes[0]['goal_displacement_rad'],0.)
        self.assertGreater(probes[1]['goal_displacement_rad'],0.)
        self.assertLess(probes[1]['goal_displacement_rad'],1e-3)

    def test_swivel_can_move_under_unchanged_interval_certificates(self):
        from single_pickplace.rl.gpu_certificate import DeviceArmCertifier
        target=self.origin.copy();target[0]-=.05
        plan=self.Quintic(self.origin,np.zeros(3),np.zeros(3),target,.6)
        self.assertTrue(point_diagnostics(self.arm,target)['valid'])
        self.assertTrue(self.arm.certify(plan)[0])
        valid,_=DeviceArmCertifier(self.arm,'cpu',compile_checks=False).certify_many([plan])
        self.assertTrue(valid[0])

if __name__=='__main__':unittest.main()
