"""T1/T2 geometry, event-time, rewards, API and CSV checks; no learning."""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
import numpy as np
from reserch_test.manipulator_environment import Scene,rotation,Table,table_collisions
from reserch_test.trajectory_tools import Trajectory
from reserch_test.rl.passage_config import PassageConfig
from reserch_test.rl.passage_core import PassageCore,line_coordinates
from reserch_test.rl.configs import load_config,save_config,PPOConfig
from reserch_test.rl.base_trajectory_env import BaseTrajectoryEnv


def config(task='t2',**kwargs):
    base=PassageConfig(task=task,line_pose=(0.,0.,0.),minimum_speed=.35 if task=='t2' else .15,
        start_s=(-1.5,-.5),start_lateral=(-.05,.05) if task=='t2' else (-.45,.45),
        start_lateral_min_abs=0. if task=='t2' else .18,
        start_yaw_degrees=(-5.,5.) if task=='t2' else (-60.,60.))
    return replace(base,**kwargs)


class PassageTests(unittest.TestCase):
    def core(self,task='t2',**kwargs):return PassageCore(config(task,**kwargs),replace(Scene(),table_enabled=False))

    def test_line_coordinates_rotated(self):
        origin=np.array([2.,-3.,1.1]);xy=origin[:2]+rotation(origin[2])@np.array([.4,-.2])
        np.testing.assert_allclose(line_coordinates([*xy,1.3],origin),[.4,-.2,.2],atol=1e-12)

    def test_seed_and_observation(self):
        for task in ('t1','t2'):
            core=self.core(task);a,_=core.reset(seed=42);b,_=core.reset(seed=42)
            np.testing.assert_array_equal(a,b)
            self.assertEqual(a.shape,(44,));self.assertEqual(a.dtype,np.float32)
            self.assertTrue(np.isfinite(a).all());np.testing.assert_array_equal(a[8:],np.full(36,5.))
            s,e,yaw=core.coordinates();self.assertGreater(a[0],0.)
            if task=='t1':self.assertGreaterEqual(abs(e),.18)

    def test_t1_rejects_initial_aligned_state(self):
        with self.assertRaises(ValueError):self.core('t1').reset(options={'start_pose':[-1.,0.,0.]})

    def test_t1_joint_speed_success(self):
        core=self.core('t1');core.reset(options={'start_pose':[-1.,.05,.18],'initial_speed':0.})
        _,_,done,_,info=core.step([-1.,-1.])
        self.assertFalse(done);self.assertFalse(info['is_success'])
        core=self.core('t1');core.reset(options={'start_pose':[-1.,.05,.18],'initial_speed':.2})
        _,_,done,_,info=core.step([0.,-1.])
        self.assertTrue(done);self.assertTrue(info['is_success'])

    def test_t2_success_interpolated_and_csv(self):
        core=self.core();core.reset(options={'start_pose':[-.02,0.,0.],'initial_speed':.4})
        _,_,done,truncated,info=core.step([1/3,0.])
        self.assertTrue(done);self.assertFalse(truncated);self.assertTrue(info['is_success'])
        event=core.pass_event;self.assertAlmostEqual(event['time_s'],.05,places=5)
        self.assertAlmostEqual(event['s'],0.,places=10);self.assertAlmostEqual(event['speed_m_s'],.4,places=6)
        trajectory=core.trajectory();trajectory.validate_kinematics()
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'pass.csv';trajectory.save(path);loaded=Trajectory.load(path)
            np.testing.assert_allclose(loaded.samples,trajectory.samples)
            self.assertAlmostEqual(loaded.metadata['pass_event']['time_s'],event['time_s'])
        with self.assertRaises(RuntimeError):core.step([1.,0.])

    def test_t2_curved_event_uses_existing_drive(self):
        core=self.core();core.reset(options={'start_pose':[-.02,.01,.1],'initial_speed':.4})
        before=core.drive.base_pose.copy()
        _,_,_,_,info=core.step([1/3,1.])
        self.assertIsNotNone(core.pass_event)
        self.assertAlmostEqual(core.coordinates()[0],0.,places=10)
        core.trajectory().validate_kinematics()
        self.assertNotEqual(core.drive.base_pose[2],before[2])

    def test_t2_failure_reasons(self):
        for pose,v,reason in (([-.1,0.,0.],.2,'speed'),([-.02,.11,0.],.4,'position'),([-.02,0.,.3],.4,'yaw')):
            core=self.core();core.reset(options={'start_pose':pose,'initial_speed':v})
            for _ in range(10):
                _,_,done,truncated,info=core.step([2*v/.6-1,0.])
                if done or truncated:break
            self.assertTrue(done);self.assertFalse(truncated)
            self.assertEqual(info['reason'],'pass_failure');self.assertIn(reason,core.pass_event['failure_reasons'])

    def test_boundaries(self):
        core=self.core();c=core.config
        self.assertFalse(core.conditions(c.lateral_tolerance,0.,c.minimum_speed)['position'])
        self.assertFalse(core.conditions(0.,c.yaw_tolerance,c.minimum_speed)['yaw'])
        self.assertTrue(core.conditions(0.,0.,c.minimum_speed)['speed'])
        with self.assertRaises(ValueError):core.reset(options={'start_pose':[0.,0.,0.]})

    def test_no_forward_crossing_when_moving_back(self):
        core=self.core();core.reset(options={'start_pose':[-.2,0.,np.pi],'initial_speed':.4})
        _,_,done,_,_=core.step([1/3,0.])
        self.assertFalse(done);self.assertIsNone(core.pass_event)

    def test_speed_feasibility(self):
        with self.assertRaises(ValueError):config(start_s=(-.02,-.01))
        with self.assertRaises(ValueError):config(start_s=(-.5,0.))

    def test_reward_stop_and_forward(self):
        core=self.core();core.reset(options={'start_pose':[-1.,0.,0.]})
        _,stop,_,_,i=core.step([-1.,0.]);self.assertLess(stop,0.)
        core.reset(options={'start_pose':[-1.,0.,0.]})
        _,forward,_,_,i=core.step([1.,0.]);self.assertGreater(forward,stop)
        self.assertAlmostEqual(forward,sum(i['reward_components'].values()))
        self.assertGreater(i['reward_components']['longitudinal_progress'],0.)
        self.assertAlmostEqual(i['actual_velocity'][0],.08)

    def test_collision_priority_and_real_shapes(self):
        core=self.core();core.reset(options={'start_pose':[-.02,0.,0.],'initial_speed':.4})
        core.scene=replace(core.scene,table_enabled=True,table=Table((-.02,0.,0.),(.1,.1)))
        self.assertTrue(table_collisions(core.robot,core.scene))
        _,_,done,_,i=core.step([1/3,0.]);self.assertTrue(done)
        self.assertEqual(i['reason'],'collision');self.assertFalse(i['is_success'])
        self.assertEqual(len(core.robot.collision_footprints()),3)

    def test_timeout_and_bounds(self):
        core=self.core(max_episode_seconds=.1);core.reset(options={'start_pose':[-1.,0.,0.]})
        _,_,done,truncated,_=core.step([-1.,0.]);self.assertFalse(done);self.assertTrue(truncated)
        core=self.core();core.reset(options={'start_pose':[-2.999,0.,np.pi],'initial_speed':.6})
        _,_,done,truncated,i=core.step([1.,0.]);self.assertTrue(done);self.assertFalse(truncated)
        self.assertEqual(i['reason'],'out_of_bounds')

    def test_gym_api(self):
        from stable_baselines3.common.env_checker import check_env
        for task in ('t1','t2'):
            env=BaseTrajectoryEnv(config(task),replace(Scene(),table_enabled=False))
            try:check_env(env,warn=True)
            finally:env.close()

    def test_weights_transfer_and_legacy_guard(self):
        from stable_baselines3 import PPO
        from reserch_test.rl.train_ppo import build_ppo_model
        from reserch_test.rl.task_core import Task1Core
        import torch
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);scene=replace(Scene(),table_enabled=False)
            source=BaseTrajectoryEnv(config('t1'),scene);target=BaseTrajectoryEnv(config(),scene)
            try:
                policy=PPO('MlpPolicy',source,n_steps=2,batch_size=2,policy_kwargs={'net_arch':[64,64]},device='cpu')
                policy.save(root/'model.zip');save_config(root/'experiment.json',config('t1'),PPOConfig(),scene=scene.to_dict())
                transferred=build_ppo_model(target,PPOConfig(device='cpu'),root,root/'model.zip',weights_only=True)
                self.assertTrue(all(torch.equal(v,transferred.policy.state_dict()[k]) for k,v in policy.policy.state_dict().items()))
                self.assertEqual(len(transferred.policy.optimizer.state),0)
                from reserch_test.rl.configs import EnvConfig
                save_config(root/'experiment.json',EnvConfig(),PPOConfig(),scene=scene.to_dict())
                with self.assertRaises(ValueError):build_ppo_model(target,PPOConfig(),root,root/'model.zip',weights_only=True)
            finally:source.close();target.close()

    def test_shared_evaluation_and_export_cli(self):
        import contextlib,io,json
        from stable_baselines3 import PPO
        from reserch_test.rl.evaluate_policy import main as evaluate_main
        from reserch_test.rl.export_trajectory import main as export_main
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);c=config(max_episode_seconds=.2);scene=replace(Scene(),table_enabled=False)
            env=BaseTrajectoryEnv(c,scene)
            try:
                model=PPO('MlpPolicy',env,n_steps=2,batch_size=2,device='cpu')
                model.save(root/'model.zip');save_config(root/'experiment.json',c,PPOConfig(),scene=scene.to_dict())
            finally:env.close()
            with contextlib.redirect_stdout(io.StringIO()):
                evaluate_main(['--model',str(root/'model.zip'),'--episodes','1','--output',str(root/'evaluation.json'),
                    '--plot',str(root/'paths.png'),'--terminal-plot',str(root/'trace.png'),'--terminal-csv-dir',str(root/'traces')])
                export_main(['--model',str(root/'model.zip'),'--output',str(root/'trajectory.csv')])
            report=json.loads((root/'evaluation.json').read_text());self.assertEqual(report['summary']['episodes'],1)
            self.assertTrue((root/'traces/episode_000.csv').exists())
            trajectory=Trajectory.load(root/'trajectory.csv');trajectory.validate_kinematics()
            self.assertEqual(trajectory.metadata['source'],'t2')


if __name__=='__main__':unittest.main()
