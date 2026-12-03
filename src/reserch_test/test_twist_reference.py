"""Short tests for the 3-independent-joint height-constrained reference."""
import unittest
from dataclasses import replace,asdict
from unittest.mock import patch
import numpy as np
from reserch_test.rl.planar_grasp.config import Config,TwistConfig
from reserch_test.rl.planar_grasp.twist_arm import TwistArm,Quintic
from reserch_test.rl.planar_grasp.twist_kinematics import TwistKinematics
from reserch_test.rl.planar_grasp.env import PlanarGraspEnv
from reserch_test.rl.planar_grasp.camera import observe


class TwistTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.kin=TwistKinematics(TwistConfig())
    def test_height_elbow_branches_and_rank(self):
        for bend in (.2,.65,1.1):
            for twist in (-.5,0,.5):
                u=np.array([-.55,bend,twist]);q=self.kin.full(u);t,p=self.kin.model.fk(q,True)
                self.assertAlmostEqual(t[2,3]+t[2,0]*.11,.795,places=9)
                self.assertGreaterEqual(p[4,2],.795);self.assertLessEqual(abs(q[2]),np.pi/2)
        u=np.array([-.55,.65,0.]);h=1e-5
        def xy_yaw(u):
            t=self.kin.model.fk(self.kin.full(u));return np.r_[t[:2,3]+t[:2,0]*.11,np.arctan2(t[1,0],t[0,0])]
        j=np.column_stack([(xy_yaw(u+np.eye(3)[i]*h)-xy_yaw(u-np.eye(3)[i]*h))/(2*h) for i in range(3)])
        self.assertEqual(np.linalg.matrix_rank(j,tol=1e-6),3)
        self.assertGreater(np.linalg.norm(xy_yaw(u+[0,0,.2])-xy_yaw(u)),.05)
    def test_chain_rule_matches_finite_difference(self):
        u=np.array([-.4,.7,.25]);v=np.array([.1,.15,-.2]);a=np.array([-.2,.1,.25]);h=1e-4
        q,qd,qdd=self.kin.motion(u,v,a)
        plus=self.kin.full(u+v*h+a*h*h/2);minus=self.kin.full(u-v*h+a*h*h/2)
        np.testing.assert_allclose(qd,(plus-minus)/(2*h),atol=1e-7)
        np.testing.assert_allclose(qdd,(plus-2*q+minus)/(h*h),atol=1e-6)
    def test_reference_limits_reversal_and_no_branch_jump(self):
        arm=TwistArm(TwistConfig());previous=arm.q.copy();old_v=arm.qd.copy();max_bend_acc=0.
        for i in range(100):
            goal=np.array([-.3,.9,.4]) if i<50 else np.array([-.8,.4,-.35])
            arm.step(goal,.02);arm.fk()
            self.assertLessEqual(max(abs(arm.qd)),1+1e-8);self.assertLessEqual(max(abs(arm.qdd)),2+1e-8)
            self.assertLessEqual(max(abs((arm.q-previous)/.02)),1+1e-6)
            self.assertLessEqual(max(abs((arm.qd-old_v)/.02)),2+1e-5)
            self.assertLess(abs(arm.q[2]-previous[2]),.020001)
            max_bend_acc=max(max_bend_acc,abs(arm.qdd[1]));previous=arm.q.copy();old_v=arm.qd.copy()
        self.assertGreater(max_bend_acc,.3)
    def test_failed_replan_keeps_safe_continuation(self):
        arm=TwistArm(TwistConfig());arm.step([-.3,.9,.3],.02)
        for _ in range(15):arm.step([-.3,.9,.3],.02)
        before=arm.q.copy();old_velocity=arm.qd.copy()
        with patch.object(arm,'certify',return_value=(False,1)):arm.step([-.8,.4,-.4],.02)
        self.assertTrue(arm.audit['continuing_safe_plan']);self.assertGreater(np.linalg.norm(arm.q-before),0.)
        self.assertLessEqual(max(abs(arm.qd-old_velocity)),.04+1e-6)
    def test_invalid_geometry_rejected(self):
        with self.assertRaises(ValueError):self.kin.full([0,1.4,0])
        with self.assertRaises(ValueError):self.kin.full([0,.65,2.])
    def test_unsafe_fast_plan_rejected(self):
        arm=TwistArm(TwistConfig());u=arm.reference.q.copy()
        plan=Quintic(u,np.zeros(3),np.zeros(3),u+[.2,.1,.2],.05)
        self.assertFalse(arm.certify(plan)[0])
    def test_saved_failure_finite_035_seconds(self):
        from pathlib import Path
        import json
        path=Path('runs/planar_grasp_camera_eval2/episode_003_trace.json')
        if not path.exists():self.skipTest('saved diagnostic trajectory not available')
        rows=json.loads(path.read_text());start=next(r for r in rows if r['gripper']=='CLOSING')
        arm=TwistArm(TwistConfig());u=np.array(start['q'])[[0,1,3]]
        arm.reset(u,np.array(start['qd'])[[0,1,3]],np.array(start['qdd'])[[0,1,3]])
        target=np.clip(u+[.03,.05,.05],arm.lower,arm.upper)
        for dt in [.02]*17+[.01]:
            arm.step(target,dt);tool,_,points=arm.fk()
            self.assertLessEqual(max(abs(arm.qd)),1+1e-8);self.assertLessEqual(max(abs(arm.qdd)),2+1e-8)
            self.assertAlmostEqual(tool[2],.795,places=8);self.assertGreaterEqual(points[4,2],tool[2])
    def test_camera_follows_planar_fk_gripper(self):
        arm=TwistArm(TwistConfig());arm.reset([-.5,.65,.3]);tool,yaw,_=arm.fk()
        camera=observe(arm.config,tool,yaw,arm.config.object_xy,arm.config.object_yaw)
        np.testing.assert_allclose(camera.position,tool[:2]-.1*np.array([np.cos(yaw),np.sin(yaw)]))
        self.assertAlmostEqual(camera.yaw,yaw)
    def test_env_and_legacy_spaces(self):
        from stable_baselines3.common.env_checker import check_env
        e=PlanarGraspEnv(TwistConfig());obs,_=e.reset(seed=2)
        self.assertEqual(e.action_space.shape,(5,));self.assertEqual(obs.shape,(86,));self.assertEqual(obs.dtype,np.float32)
        check_env(e,warn=True)
        legacy=PlanarGraspEnv(Config());self.assertEqual(legacy.action_space.shape,(4,));self.assertEqual(legacy.reset(seed=2)[0].shape,(75,))
        for name,value in asdict(Config()).items():
            if name.startswith('reward_') or name in ('close_seconds','minimum_grasp_speed','learning_rate','gamma','n_steps','clip_range'):
                self.assertEqual(value,getattr(e.c,name))


if __name__=='__main__':unittest.main()
