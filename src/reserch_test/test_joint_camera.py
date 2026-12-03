"""Short staged joint/camera tests. Model construction/transfer only, no learn()."""
from dataclasses import replace
from pathlib import Path
import csv
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from reserch_test.rl.configs import load_config,save_config,PPOConfig
from reserch_test.rl.base_trajectory_env import BaseTrajectoryEnv
from reserch_test.rl.whole_body.arm import transform
from reserch_test.rl.whole_body.camera import CameraConfig,PinholeCamera,detection_from_bbox
from reserch_test.rl.whole_body.joint_motion import JointReference
from reserch_test.rl.whole_body.joint_core import COMMON_NAMES,STAGE2_NAMES
from reserch_test.manipulator_environment import Scene


def fixture(stage=1,**kw):
    path=Path(__file__).parent/f'rl/experiments/joint_stage{stage}.json';c,_,d=load_config(path)
    return BaseTrajectoryEnv(replace(c,**kw),Scene.from_dict(d['scene']))


def hold_action(env):
    q=env.core.joints.q;a=2*(q-env.core.arm.lower)/(env.core.arm.upper-env.core.arm.lower)-1
    return a if env.core.config.stage==1 else np.r_[-1.,0.,a]


class CameraTests(unittest.TestCase):
    def test_mount_and_optical_axis(self):
        camera=PinholeCamera(CameraConfig());t=camera.world_transform(np.eye(4))
        np.testing.assert_allclose(t[:3,3],[-.1,0,0])
        np.testing.assert_allclose(t[:3,2],[1,0,0],atol=1e-10)
        obs=camera.observe(np.eye(4),transform((.3,0,0)),(.04,.04,.04))
        self.assertTrue(obs.detected);np.testing.assert_allclose(obs.object_camera_xyz,[0,0,.4],atol=1e-10)
        np.testing.assert_allclose(obs.center_uv,[320,240],atol=1e-9)

    def test_pinhole_bbox_size(self):
        c=CameraConfig(translation=(0,0,0),rpy=(0,0,0),width=200,height=100,fx=100,fy=100)
        obs=PinholeCamera(c).observe(np.eye(4),transform((0,0,1)),(.2,.2,.2))
        self.assertTrue(obs.fully_visible);self.assertAlmostEqual(obs.bbox[2]-obs.bbox[0],200*.1/.9)
        np.testing.assert_allclose(obs.center_uv,[100,50])

    def test_behind_and_outside_fov(self):
        camera=PinholeCamera(CameraConfig())
        back=camera.observe(np.eye(4),transform((-.3,0,0)),(.04,.04,.04))
        self.assertFalse(back.detected);self.assertTrue(back.behind_camera)
        self.assertFalse(camera.observe(np.eye(4),transform((.3,1,0)),(.04,.04,.04)).detected)

    def test_partial_visibility_and_near_clip(self):
        c=CameraConfig(translation=(0,0,0),rpy=(0,0,0),width=200,height=100,fx=100,fy=100)
        camera=PinholeCamera(c);obs=camera.observe(np.eye(4),transform((.95,0,1)),(.2,.2,.2))
        self.assertTrue(obs.detected);self.assertTrue(obs.partial);self.assertEqual(obs.bbox[2],200)
        obs=camera.observe(np.eye(4),transform((0,0,.015)),(.04,.04,.04))
        self.assertTrue(obs.detected);self.assertTrue(obs.partial);self.assertTrue(np.isfinite(obs.policy_vector()).all())

    def test_yolo_interface_matches_truth_and_rejects_stale(self):
        c=CameraConfig();obs=PinholeCamera(c).observe(np.eye(4),transform((.3,0,0)),(.04,.04,.04))
        yolo=detection_from_bbox(c,obs.bbox,timestamp=1.,now=1.1)
        np.testing.assert_allclose(yolo.policy_vector(),obs.policy_vector())
        self.assertIsNone(yolo.object_camera_xyz)
        self.assertFalse(detection_from_bbox(c,obs.bbox,timestamp=1.,now=2.).detected)
        self.assertFalse(detection_from_bbox(c,None).detected)

    def test_bbox_overlap_alone_is_not_visibility(self):
        c=CameraConfig(translation=(0,0,0),rpy=(0,0,0),width=200,height=100,fx=100,fy=100)
        obs=PinholeCamera(c).observe(np.eye(4),transform((1.1,.65,1),(0,0,-np.pi/4)),(.4,.03,.01))
        self.assertFalse(obs.detected)


class JointTests(unittest.TestCase):
    def test_position_mapping(self):
        e=fixture();e.reset(seed=1)
        np.testing.assert_allclose(e.core.map_joint_action(-np.ones(5)),e.core.arm.lower)
        np.testing.assert_allclose(e.core.map_joint_action(np.ones(5)),e.core.arm.upper)
        np.testing.assert_allclose(e.core.map_joint_action(np.zeros(5)),(e.core.arm.lower+e.core.arm.upper)/2)

    def test_velocity_acceleration_and_bounds(self):
        g=JointReference(np.zeros(5),-np.ones(5),np.ones(5),1.,2.);rng=np.random.default_rng(2);previous=np.zeros(5)
        for _ in range(150):
            q,v,a=g.step(rng.uniform(-1.5,1.5,5),.02)
            self.assertTrue(np.all(abs(q)<=1+1e-9));self.assertLessEqual(max(abs(v)),1+1e-9)
            self.assertLessEqual(max(abs(a)),2+1e-8);np.testing.assert_allclose((q-previous)/.02,v,atol=1e-9);previous=q

    def test_small_error_capture_no_chatter(self):
        g=JointReference(np.zeros(5),-np.ones(5),np.ones(5),1.,2.)
        target=np.full(5,1e-8)
        for _ in range(4):q,v,a=g.step(target,.02)
        np.testing.assert_array_equal(q,target);np.testing.assert_array_equal(v,np.zeros(5))

    def test_no_ik_or_projection_and_dimensions(self):
        with patch('reserch_test.rl.whole_body.arm.ArmModel.solve',side_effect=AssertionError('IK called')),patch('reserch_test.rl.whole_body.feasible_arm.PoseProjector.project',side_effect=AssertionError('projection called')):
            for stage,dim,act in ((1,56,5),(2,96,7)):
                e=fixture(stage);obs,_=e.reset(seed=1)
                self.assertEqual(e.action_space.shape,(act,));self.assertEqual(obs.shape,(dim,));self.assertEqual(obs.dtype,np.float32)
                obs,_,_,_,info=e.step(hold_action(e));self.assertFalse(info['ik_used']);self.assertTrue(np.isfinite(obs).all())

    def test_stage1_scripted_grasp_fixed_base_and_delay(self):
        e=fixture();e.reset(seed=1);base=e.core.drive.base_pose.copy();q=np.array(e.core.config.initial_q);q[0]-=.3
        a=2*(q-e.core.arm.lower)/(e.core.arm.upper-e.core.arm.lower)-1
        for _ in range(30):
            obs,r,te,tr,info=e.step(a);np.testing.assert_array_equal(e.core.drive.base_pose,base)
            self.assertNotIn('motion',info['reward_components'])
            if te or tr:break
        self.assertEqual(info['reason'],'success');self.assertTrue(e.core.gripper.geometric_grasp);self.assertFalse(e.core.gripper.physical_grasp)
        closing=next(r['t'] for r in e.core.trace if r['gripper']=='CLOSING')
        self.assertGreaterEqual(e.core.drive.time-closing,e.core.config.close_seconds-1e-8)

    def test_stage1_not_initially_detected(self):
        e=fixture();e.reset(seed=1)
        obs,_,te,tr,info=e.step(hold_action(e));self.assertFalse(e.core.gripper.ever_detected);self.assertFalse(te)

    def test_arm_collision_terminates(self):
        e=fixture();e.reset(seed=1)
        with patch.object(e.core.geometry,'arm_contacts',return_value=[0]):
            _,_,te,tr,info=e.step(hold_action(e))
        self.assertTrue(te);self.assertFalse(tr);self.assertEqual(info['reason'],'arm_collision')

    def test_stage2_body_collision_lidar_and_stop_gate(self):
        e=fixture(2);obs,_=e.reset(seed=1)
        self.assertEqual(len(obs[-36:]),36);self.assertLess(obs[-36:].min(),1.)
        e.core.gripper.ever_detected=e.core.gripper.closed=e.core.gripper.geometric_grasp=True
        e.core.drive.speed=0;self.assertEqual(e.core.success_reason(),'stopped_grasp')
        e.core.drive.speed=.3;self.assertEqual(e.core.success_reason(),'success')
        with patch.object(e.core.geometry,'swept',return_value=['tyre']):
            _,_,te,tr,info=e.step(hold_action(e))
        self.assertTrue(te);self.assertFalse(tr);self.assertEqual(info['reason'],'body_collision')

    def test_camera_moves_with_arm(self):
        e=fixture();e.reset(seed=1);old=e.core.camera_observation()
        e.core.joints.q[0]-=.2;e.core.sync_robot();new=e.core.camera_observation()
        self.assertGreater(np.linalg.norm(np.array(new.center_uv)-old.center_uv),1.)

    def test_external_camera_provider_preserves_schema(self):
        e=fixture();e.core.camera_provider=lambda now:detection_from_bbox(e.core.config.camera,None,timestamp=now)
        obs,_=e.reset(seed=1)
        self.assertEqual(obs.shape,(56,));np.testing.assert_array_equal(obs[44:49],np.zeros(5))
        self.assertGreater(np.linalg.norm(obs[29:35]),0.)  # 3D truth channel remains independent

    def test_timeout_and_seed(self):
        e=fixture(max_episode_seconds=.1);a,_=e.reset(seed=3);b,_=e.reset(seed=3);np.testing.assert_array_equal(a,b)
        _,_,te,tr,info=e.step(hold_action(e));self.assertFalse(te);self.assertTrue(tr)

    def test_csv_and_render(self):
        from reserch_test.trajectory_tools import Trajectory
        from reserch_test.rl.whole_body.joint_tools import export_arm
        import matplotlib;matplotlib.use('Agg')
        e=fixture();e.render_mode='rgb_array';e.reset(seed=1);e.step(hold_action(e))
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)/'base.csv';arm=Path(tmp)/'arm.csv';e.core.trajectory().save(base);export_arm(e.core.trajectory(),arm)
            t=Trajectory.load(base);t.validate_kinematics();self.assertIn('camera',t.metadata['whole_body_trace'][-1])
            with arm.open() as f:rows=list(csv.DictReader(line for line in f if not line.startswith('#')))
            self.assertIn('q1_target',rows[0]);self.assertIn('camera_u',rows[0])
        image=e.render();self.assertEqual(image.shape[2],3);e.close()

    def test_gym_api(self):
        from stable_baselines3.common.env_checker import check_env
        for stage in (1,2):
            e=fixture(stage,max_episode_seconds=.2);check_env(e,warn=True);e.close()


class TransferTests(unittest.TestCase):
    def test_expansion_preserves_arm_means_and_rejects_direct_resume(self):
        import torch
        from stable_baselines3 import PPO
        from reserch_test.rl.whole_body.joint_transfer import initialize_from_stage1
        from reserch_test.rl.train_ppo import build_ppo_model
        a=fixture();b=fixture(2);oa,_=a.reset(seed=1)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);source=PPO('MlpPolicy',a,n_steps=8,batch_size=8,seed=1,device='cpu');source.save(p/'source')
            save_config(p/'experiment.json',a.core.config,PPOConfig(),scene=a.core.base_scene.to_dict(),observation_names=COMMON_NAMES)
            target=PPO('MlpPolicy',b,n_steps=8,batch_size=8,seed=2,device='cpu');report=initialize_from_stage1(target,p/'source.zip')
            ob=np.r_[oa,np.ones(40)].astype(np.float32)
            with torch.no_grad():
                x,_=source.policy.obs_to_tensor(oa);y,_=target.policy.obs_to_tensor(ob)
                m1=source.policy.get_distribution(x).distribution.mean;m2=target.policy.get_distribution(y).distribution.mean
            np.testing.assert_allclose(m1.cpu(),m2[:,2:].cpu(),atol=1e-7);self.assertEqual(report['optimizer'],'fresh')
            with self.assertRaises(ValueError):build_ppo_model(b,PPOConfig(),p/'bad',warm_start=p/'source.zip',weights_only=True)
        a.close();b.close()


if __name__=='__main__':unittest.main()
