"""Analytic sensor and swept-entry regression tests. No training."""
import unittest
from dataclasses import replace
import numpy as np
from reserch_test.rl.planar_grasp.config import Config
from reserch_test.rl.planar_grasp.camera import observe
from reserch_test.rl.planar_grasp.env import Pinch,PlanarGraspEnv
from reserch_test.manipulator_environment import rotation


class CameraTests(unittest.TestCase):
    def setUp(self):self.c=Config(camera_offset=0.)
    def camera(self,p,yaw=0.,ee=(0.,0.)):
        return observe(self.c,ee,yaw,p,0.)
    def test_front_and_depth(self):
        o=self.camera((1.,0));self.assertTrue(o.camera_detected)
        self.assertAlmostEqual(o.camera_u,0);self.assertAlmostEqual(o.camera_depth,.5)
    def test_edges_sign_and_partial(self):
        for side in (-1,1):
            p=(1.,side*np.tan(np.pi/6));o=self.camera(p)
            self.assertTrue(o.camera_detected);self.assertAlmostEqual(o.camera_u,-side)
            o=self.camera((1.,side*(np.tan(np.pi/6)+.01)))
            self.assertTrue(o.camera_detected);self.assertTrue(o.partial);self.assertAlmostEqual(o.camera_u,-side)
    def test_outside_behind_far_zero(self):
        for p in ((1.,1.),(-1.,0),(3.,0)):
            o=self.camera(p);np.testing.assert_array_equal(o.vector(),[0,0,0])
    def test_camera_moves_rotates(self):
        p=np.array([1.,.2]);ee=np.array([.3,-.4]);angle=1.1
        a=self.camera(p);b=self.camera(ee+rotation(angle)@p,angle,ee)
        np.testing.assert_allclose(a.vector(),b.vector(),atol=1e-6)
    def test_mount(self):
        o=observe(Config(),[1,2],np.pi/2,[1,3],0)
        np.testing.assert_allclose(o.position,[1,1.9],atol=1e-8)
        self.assertTrue(o.camera_detected);self.assertAlmostEqual(o.camera_u,0)
    def test_fov_configurable(self):
        self.assertFalse(self.camera((1.,1.)).camera_detected)
        self.assertTrue(observe(replace(self.c,camera_fov_degrees=120),[0,0],0,[1,1],0).camera_detected)


class FingerTests(unittest.TestCase):
    def setUp(self):self.c=Config();self.g=Pinch(self.c)
    def test_front_entry_and_closure(self):
        self.g.prime([.1,0],0);self.g.update([.05,0],0,.02)
        self.assertTrue(self.g.normal_entry);self.assertEqual(self.g.state,'HOLD')
        self.g.update([0,0],0,.02)
        for _ in range(18):self.g.update([0,0],0,.02)
        self.assertIsNone(self.g.penetration);self.assertTrue(self.g.closed);self.assertTrue(self.g.geometric_grasp)
    def test_left_and_right_entry(self):
        for side in (-1,1):
            g=Pinch(self.c);g.prime([0,side*.15],0);g.update([0,0],0,.02)
            self.assertIsNotNone(g.penetration);self.assertEqual(g.state,'FAILED');self.assertFalse(g.normal_entry)
    def test_rotated_object_can_enter_and_close(self):
        angle=np.pi/4;self.g.prime([.1,0],angle);self.g.update([.04,0],angle,.02)
        self.assertTrue(self.g.normal_entry)
        self.g.update([0,0],angle,.02)
        for _ in range(18):self.g.update([0,0],angle,.02)
        self.assertTrue(self.g.geometric_grasp);self.assertIsNone(self.g.penetration)
    def test_root_entry(self):
        self.g.prime([-.12,0],0);self.g.update([0,0],0,.02)
        self.assertEqual(self.g.penetration['part'],'root')
    def test_fast_sweep_both_endpoints_clear(self):
        self.g.prime([0,.2],0);self.g.update([0,-.2],0,.02)
        self.assertIsNotNone(self.g.penetration)
    def test_no_trigger_without_front_entry(self):
        self.g.prime([0,0],0);self.g.update([0,0],0,.02)
        self.assertTrue(self.g.detected);self.assertEqual(self.g.state,'OPEN')
    def test_rotation_sweep(self):
        self.g.opening=.05;self.g.prime([0,0],0);self.g.update([0,0],np.pi/2,.02)
        self.assertIsNotNone(self.g.penetration)
    def test_environment_penetration_termination_reward(self):
        e=PlanarGraspEnv();e.reset(seed=2)
        # Feed a known invalid relative sweep through the actual transition code.
        e.gripper.prime([0,.2],0)
        original=e.state
        def state():
            tool,ee,yaw,relative,points=original()
            return tool,ee,e.c.object_yaw,np.array([0.,-.2]),points
        e.state=state
        _,reward,te,tr,info=e.step([-1,0,0,0])
        self.assertTrue(te);self.assertFalse(tr);self.assertEqual(info['reason'],'finger_penetration')
        self.assertEqual(info['reward_components']['finger_penetration'],self.c.reward_penetration)
        self.assertAlmostEqual(reward,sum(info['reward_components'].values()))
    def test_observation_75_camera_appended(self):
        e=PlanarGraspEnv();obs,_=e.reset(seed=2)
        self.assertEqual(obs.shape,(75,));self.assertEqual(obs.dtype,np.float32)
        self.assertTrue(np.isfinite(obs).all());self.assertTrue(np.all(abs(obs[-3:])<=1))
        self.assertEqual(e.action_space.shape,(4,))
    def test_camera_detection_does_not_trigger_success(self):
        e=PlanarGraspEnv();_,info=e.reset(seed=1000)
        self.assertTrue(info['camera_detected'])
        q=e.arm.reference.q;action=np.r_[-1,0,2*(q-e.arm.lower)/(e.arm.upper-e.arm.lower)-1]
        _,_,te,tr,info=e.step(action)
        self.assertFalse(te);self.assertFalse(tr);self.assertFalse(info['success']);self.assertEqual(info['gripper'],'OPEN')


if __name__=='__main__':unittest.main()
