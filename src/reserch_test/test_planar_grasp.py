"""Short kinematic/API tests, no PPO learning."""
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
import numpy as np
from reserch_test.rl.planar_grasp.config import Config
from reserch_test.rl.planar_grasp.arm import HeightArm
from reserch_test.rl.planar_grasp.env import PlanarGraspEnv,Pinch,OBSERVATION_NAMES
from reserch_test.rl.planar_grasp.evaluate import export,rollout
from reserch_test.trajectory_tools import Trajectory


class PlanarTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.arm=HeightArm(Config())

    def test_height_elbow_and_joint_dependencies(self):
        a=self.arm
        for swivel in (-1.5,0,1.5):
            for bend in np.linspace(.2,1.1,9):
                a.reset([swivel,bend]);tool,_,points=a.fk()
                self.assertAlmostEqual(tool[2],.795,places=7)
                self.assertGreaterEqual(points[4,2],tool[2]-1e-8)
                self.assertLessEqual(abs(a.q[1]),np.pi/2)
                self.assertLessEqual(abs(a.q[2]),np.pi/2)
                np.testing.assert_array_equal(a.q[3:],[0,0])

    def test_independent_and_dependent_rate_limits(self):
        a=self.arm;a.reset([-.55,.65])
        for i in range(120):
            goal=a.upper if (i//30)%2 else a.lower
            a.step(goal,.02)
            self.assertLessEqual(max(abs(a.qd)),1.+1e-6)
            self.assertLessEqual(max(abs(a.qdd)),2.+1e-5)
            self.assertTrue(np.all(a.reference.q>=a.lower));self.assertTrue(np.all(a.reference.q<=a.upper))
            a.fk()

    def test_sensor_and_local_pinch_accept_tall_object(self):
        g=Pinch(Config());self.assertTrue(g.sensor(np.zeros(2),0)[0])
        self.assertFalse(g.sensor(np.array([.3,0]),0)[0])
        g.prime([.1,0],0);g.update(np.array([.05,0]),0,.02)
        self.assertEqual(g.state,'HOLD');self.assertTrue(g.closed)
        for _ in range(18):g.update(np.zeros(2),0,.02)
        self.assertTrue(g.geometric_grasp);self.assertEqual(g.state,'HOLD')

    def test_captured_relative_pose_is_latched(self):
        g=Pinch(Config());g.prime([.1,0],0);g.update(np.array([.05,0]),0,.02)
        for _ in range(18):g.update(np.array([.3,0]),0,.02)
        self.assertEqual(g.state,'HOLD')
        np.testing.assert_allclose(g.attached_relative,[.05,0.])

    def test_api_seed_lidar_and_no_ik(self):
        from stable_baselines3.common.env_checker import check_env
        with patch('reserch_test.rl.whole_body.arm.ArmModel.solve',side_effect=AssertionError('IK forbidden')):
            e=PlanarGraspEnv();obs,_=e.reset(seed=7);second,_=e.reset(seed=7)
            np.testing.assert_array_equal(obs,second)
            self.assertEqual(obs.dtype,np.float32);self.assertEqual(obs.shape,(75,));self.assertEqual(len(OBSERVATION_NAMES),75)
            self.assertEqual(e.action_space.shape,(4,));self.assertTrue(np.any(obs[-39:-3]<1))
            check_env(e,warn=True)

    def test_base_speed_and_acceleration(self):
        e=PlanarGraspEnv();e.reset(seed=7)
        before=np.zeros(2)
        for action in ([1,1,0,0],[1,-1,0,0],[-1,0,0,0]):
            _,_,te,tr,_=e.step(action);now=np.array([e.drive.speed,e.drive.yaw_rate])
            self.assertTrue(np.all(abs(now-before)<=np.array([.8,2])*.1+1e-8));before=now
            if te or tr:break

    def test_success_requires_motion(self):
        for speed,expected in ((0.,'stopped_grasp'),(.3,'success')):
            e=PlanarGraspEnv();e.reset(seed=7);e.drive.speed=speed
            g=e.gripper;g.prime([.1,0],0);g.update([.05,0],0,.02)
            obs,r,te,tr,info=e.step([2*speed/e.c.max_speed-1,0,0,0])
            self.assertTrue(te);self.assertFalse(tr);self.assertEqual(info['reason'],expected)
            self.assertAlmostEqual(r,sum(info['reward_components'].values()))

    def test_collision_terminates(self):
        e=PlanarGraspEnv();e.reset(seed=7);e.drive.reset((.15,0,0));e.sync()
        _,_,te,tr,info=e.step([-1,0,0,0])
        self.assertTrue(te);self.assertFalse(tr);self.assertTrue(info['collision']);self.assertTrue(info['collision_parts'])
        self.assertEqual(info['reward_components']['collision'],-30.)

    def test_sensor_pose_does_not_require_body_collision(self):
        # A static geometry check only: no teacher trajectory or policy input.
        from reserch_test.manipulator_environment import motion_collisions
        e=PlanarGraspEnv();e.reset(seed=7);e.arm.reset([-.82,.65])
        tool,yaw,_=e.arm.fk()
        pose=(* (np.array(e.c.object_xy)-tool[:2]),0.)
        e.drive.reset(pose);e.sync()
        self.assertFalse(motion_collisions(e.robot,e.drive,e.scene,0.,0.,.02)['collision'])
        _,_,angle,relative,_=e.state()
        self.assertTrue(e.gripper.sensor(relative,e.c.object_yaw-angle)[0])

    def test_timeout_and_csv(self):
        e=PlanarGraspEnv(replace(Config(),duration=.1),record=True);e.reset(seed=7)
        _,_,te,tr,info=e.step([-1,0,0,0])
        self.assertFalse(te);self.assertTrue(tr);self.assertEqual(info['reason'],'timeout')
        self.assertEqual(info['reward_components']['timeout'],-5.)
        with tempfile.TemporaryDirectory() as directory:
            export(e,Path(directory),0);t=Trajectory.load(Path(directory)/'episode_000_base.csv')
            t.validate_kinematics();self.assertAlmostEqual(t.duration,.1)
            self.assertTrue((Path(directory)/'episode_000_arm.csv').exists())


if __name__=='__main__':unittest.main()
