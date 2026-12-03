"""Regression and safety checks for independent swivel candidate projection."""
from pathlib import Path
from unittest.mock import patch
import ast,sys,unittest
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from single_ppo_curriculum.build_notebook import prepare,audit
from transport_reuse.bundle import BundleLoader

class ArmProjectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads=torch.get_num_threads();torch.set_num_threads(1)
        sources,packages,g,t=prepare();cls.sources=sources;cls.original=t
        cls.loader=BundleLoader(sources,packages).install()
        from single_pickplace.rl.planar_grasp.config import TwistConfig
        from single_pickplace.rl.planar_grasp.twist_arm import TwistArm
        from single_pickplace.rl.gpu_certificate import DeviceArmCertifier
        cls.config=TwistConfig(**audit(g,t)['default_config']);cls.Arm=TwistArm;cls.Device=DeviceArmCertifier
        cls.origin=np.array([-1.4560658814305822,1.1994585444448393,.49070388620790417])
        cls.request=np.array([-np.pi,np.pi/2,-.8462227861299865])

    @classmethod
    def tearDownClass(cls):cls.loader.uninstall();torch.set_num_threads(cls.threads)

    def test_stalled_witness_keeps_swivel_and_actually_advances(self):
        arm=self.Arm(self.config);arm.reset(self.origin)
        old=arm.reference.q.copy();arm.replan(self.request)
        expected=np.clip(self.request[0],max(arm.lower[0],arm.model.lower[0]),min(arm.upper[0],arm.model.upper[0]))
        self.assertTrue(arm.audit['replan_accepted'])
        self.assertAlmostEqual(arm.accepted_target[0],expected)
        self.assertGreater(arm.audit['swivel_projection_scale'],.99)
        self.assertLess(arm.audit['bend_twist_projection_scale'],.001)
        self.assertGreater(arm.goal_projection_scale,.7)
        self.assertFalse(arm.audit['requested_goal_feasible'])
        np.testing.assert_array_equal(arm.reference.q,old)
        self.assertTrue(arm.certify(arm.plan)[0])
        arm.advance(.1)
        self.assertLess(arm.reference.q[0],old[0]-.001)
        self.assertLessEqual(max(abs(arm.qd)),self.config.joint_speed+1e-8)
        self.assertLessEqual(max(abs(arm.qdd)),self.config.joint_acceleration+1e-8)

    def test_same_candidate_is_certified_by_device_batch_algorithm(self):
        arms=[self.Arm(self.config),self.Arm(self.config)]
        for arm in arms:arm.reset(self.origin)
        device=self.Device(arms[0],'cpu',compile_checks=False)
        device.replan_many(arms,[self.request,self.request])
        for arm in arms:
            self.assertTrue(arm.audit['replan_accepted'])
            self.assertGreater(arm.audit['swivel_projection_scale'],.99)
            self.assertTrue(arm.certify(arm.plan)[0])

    def test_feasible_endpoint_and_c2_initial_state_are_preserved(self):
        arm=self.Arm(self.config);goal=np.array([.1,0.,0.]);before=arm.reference
        u,v,a=before.q.copy(),before.velocity.copy(),before.acceleration.copy()
        arm.replan(goal)
        self.assertTrue(arm.audit['requested_goal_feasible']);self.assertEqual(arm.goal_projection_scale,1.)
        np.testing.assert_allclose(arm.accepted_target,goal,rtol=0,atol=0)
        for actual,expected in zip(arm.plan.at(0),(u,v,a)):np.testing.assert_array_equal(actual,expected)

    def test_failed_cpu_and_device_checks_keep_the_previous_moving_plan(self):
        for backend in ('cpu','device'):
            arm=self.Arm(self.config);arm.replan(np.array([.1,0.,0.]));arm.advance(.05)
            previous=arm.plan;u=arm.reference.q.copy();v=arm.reference.velocity.copy();a=arm.reference.acceleration.copy();elapsed=arm.elapsed
            if backend=='cpu':
                with patch.object(arm,'certify',return_value=(False,0)):arm.replan(np.array([-.2,0.,0.]))
            else:
                device=self.Device(arm,'cpu',compile_checks=False)
                with patch.object(device,'certify_many',side_effect=lambda plans:(np.zeros(len(plans),bool),np.zeros(len(plans),np.int64))):
                    device.replan_many([arm],[np.array([-.2,0.,0.])])
            self.assertIs(arm.plan,previous);self.assertEqual(arm.elapsed,elapsed)
            np.testing.assert_array_equal(arm.reference.q,u);np.testing.assert_array_equal(arm.reference.velocity,v)
            np.testing.assert_array_equal(arm.reference.acceleration,a)
            self.assertFalse(arm.audit['replan_accepted']);self.assertTrue(arm.audit['continuing_safe_plan'])
            arm.advance(.02);self.assertGreater(np.linalg.norm(arm.reference.q-u),0.)

    def test_certificate_and_advance_implementations_are_unchanged(self):
        def method(source,cls,name):
            root=ast.parse(source);body=next(n.body for n in root.body if isinstance(n,ast.ClassDef) and n.name==cls)
            return ast.dump(next(n for n in body if isinstance(n,ast.FunctionDef) and n.name==name),include_attributes=False)
        for name in ('certify','advance','replan','step'):
            self.assertEqual(method(self.original['inline_planar.rl.planar_grasp.twist_arm'],'TwistArm',name),
              method(self.sources['single_pickplace.rl.planar_grasp.twist_arm'],'TwistArm',name))
        for name in ('_check','certify_many','replan_many'):
            self.assertEqual(method(self.original['inline_planar.rl.gpu_certificate'],'DeviceArmCertifier',name),
              method(self.sources['single_pickplace.rl.gpu_certificate'],'DeviceArmCertifier',name))

if __name__=='__main__':unittest.main()
