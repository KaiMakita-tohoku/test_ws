"""Instant capture, speed threshold and rigid attachment; no PPO learning."""
import unittest
import numpy as np
from reserch_test.rl.planar_grasp.config import TwistConfig
from reserch_test.rl.planar_grasp.env import PlanarGraspEnv,Pinch
from reserch_test.rl.planar_grasp.camera import observe
from reserch_test.manipulator_environment import rotation


def entry_fixture(speed):
    e=PlanarGraspEnv(TwistConfig());e.reset(seed=1000);e.arm.reset([-.82,.65,0])
    tool,yaw,_=e.arm.fk();relative=np.array([.065,0.])
    base_xy=e.object_xy-tool[:2]-rotation(yaw)@relative
    e.drive.reset((*base_xy,0.));e.drive.speed=speed;e.sync()
    _,_,angle,r,_=e.state();e.gripper.reset();e.gripper.prime(r,e.object_yaw-angle)
    q=e.arm.reference.q;action=np.r_[2*speed/e.c.max_speed-1,0,2*(q-e.arm.lower)/(e.arm.upper-e.arm.lower)-1]
    return e,action


class InstantTests(unittest.TestCase):
    def test_fast_front_entry_success_and_reward_now(self):
        e,action=entry_fixture(.3);_,reward,te,tr,info=e.step(action)
        self.assertTrue(te);self.assertFalse(tr);self.assertEqual(info['reason'],'success')
        self.assertLess(info['duration_s'],.1);self.assertTrue(info['object_attached'])
        self.assertEqual(info['reward_components']['success'],e.c.reward_success)
        self.assertAlmostEqual(reward,sum(info['reward_components'].values()));self.assertFalse(info['physical_grasp'])
        with self.assertRaises(RuntimeError):e.step(action)
    def test_slow_entry_is_attached_but_not_task_success(self):
        e,action=entry_fixture(.1);_,_,te,tr,info=e.step(action)
        self.assertTrue(te);self.assertFalse(tr);self.assertEqual(info['reason'],'stopped_grasp')
        self.assertTrue(info['object_attached']);self.assertTrue(info['geometric_grasp']);self.assertFalse(info['success'])
        self.assertEqual(info['reward_components']['success'],0.)
    def test_speed_threshold_is_inclusive(self):
        for speed,reason in ((.2,'success'),(.199,'stopped_grasp')):
            e,action=entry_fixture(speed);_,_,_,_,info=e.step(action)
            self.assertEqual(info['reason'],reason)
    def test_invalid_side_and_root_still_fail(self):
        for start in ([0,.12],[0,-.12],[-.12,0]):
            g=Pinch(TwistConfig());g.prime(start,0);g.update([0,0],0,.02)
            self.assertIsNotNone(g.penetration);self.assertFalse(g.geometric_grasp);self.assertIsNone(g.attached_relative)
    def test_no_section_or_extra_alignment_requirement(self):
        g=Pinch(TwistConfig());g.prime([.1,.015],0);g.update([.05,.015],0,.02)
        self.assertTrue(g.geometric_grasp);self.assertEqual(g.state,'HOLD')
        self.assertGreater(g.attached_relative[0],.04);self.assertGreater(g.attached_relative[1],.008)
    def test_attachment_follows_base_arm_and_preserves_relative_yaw(self):
        e,action=entry_fixture(.3);e.step(action);stored=e.gripper.attached_relative.copy();angle=e.gripper.attached_relative_yaw
        grasp_time=e.grasp_time
        _,ee0,yaw0,_,_=e.state();before=observe(e.c,ee0,yaw0,e.object_xy,e.object_yaw).vector()
        e.drive.step(.2,.4,.1);e.arm.step(e.arm.reference.q+[0,0,.05],.02);e.sync()
        _,ee,yaw,relative,_=e.state()
        np.testing.assert_allclose(relative,stored,atol=1e-10)
        np.testing.assert_allclose(e.object_xy,ee+rotation(yaw)@stored,atol=1e-10)
        self.assertAlmostEqual(np.arctan2(np.sin(e.object_yaw-yaw),np.cos(e.object_yaw-yaw)),angle)
        self.assertAlmostEqual(e.scene.object.z,.795);self.assertEqual(e.info({})['grasp_time_s'],grasp_time)
        after=observe(e.c,ee,yaw,e.object_xy,e.object_yaw).vector()
        np.testing.assert_allclose(before,after,atol=1e-6)
    def test_camera_observation_and_joint_constraints_after_capture(self):
        e,action=entry_fixture(.3);obs,_,_,_,info=e.step(action)
        self.assertEqual(obs.shape,(86,));self.assertTrue(np.isfinite(obs).all())
        _,ee,yaw,_,_=e.state();camera=observe(e.c,ee,yaw,e.object_xy,e.object_yaw)
        self.assertEqual(info['camera_detected'],camera.camera_detected)
        self.assertAlmostEqual(info['camera_u'],camera.camera_u)
        self.assertLessEqual(max(abs(e.arm.qd)),1+1e-8);self.assertLessEqual(max(abs(e.arm.qdd)),2+1e-8)
    def test_capture_requires_real_front_crossing_not_camera_or_inside_seed(self):
        g=Pinch(TwistConfig());g.prime([0,0],0);g.update([0,0],0,.02)
        self.assertTrue(g.detected);self.assertFalse(g.geometric_grasp)
    def test_body_collision_has_priority(self):
        e=PlanarGraspEnv(TwistConfig());e.reset(seed=1000);e.drive.reset((.15,0,0));e.sync()
        q=e.arm.reference.q;action=np.r_[-1,0,2*(q-e.arm.lower)/(e.arm.upper-e.arm.lower)-1]
        _,_,te,tr,info=e.step(action)
        self.assertTrue(te);self.assertFalse(tr);self.assertEqual(info['reason'],'body_collision')
        self.assertFalse(info['success']);self.assertFalse(info['object_attached'])


if __name__=='__main__':unittest.main()
