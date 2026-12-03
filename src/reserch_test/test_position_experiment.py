"""Short P1/P2 checks, no learning."""
import contextlib
from dataclasses import replace
import io
from pathlib import Path
import tempfile
import unittest
import numpy as np

from reserch_test.manipulator_environment import Scene,wrap_angle
from reserch_test.rl.configs import load_config
from reserch_test.rl.task_d_core import create_task_core
from reserch_test.rl.position_experiment import PRESETS,prepare,snapshot


class StraightPolicy:
    def predict(self,observation,deterministic=True):
        return np.array([1.,0.],dtype=np.float32),None


class PositionTests(unittest.TestCase):
    def setup_core(self,label):
        config,_,data=load_config(PRESETS/f'task1_d_position_{label}.json')
        return create_task_core(config,Scene.from_dict(data['scene']))

    def test_sampling_and_matching(self):
        p1,p2=self.setup_core('p1'),self.setup_core('p2')
        for seed in range(24):
            a,_=p1.reset(seed=seed);b,_=p2.reset(seed=seed)
            np.testing.assert_array_equal(a,b)
            distance,error=p1.goal_errors()
            self.assertTrue(.2<=distance<=.5)
            self.assertAlmostEqual(error,0.)
            delta=np.array(p1.scene.goal.pose[:2])-p1.robot.base_pose[:2]
            bearing=np.arctan2(delta[1],delta[0])
            self.assertLessEqual(abs(wrap_angle(bearing-p1.robot.base_pose[2])),np.deg2rad(5)+1e-12)
            self.assertEqual(a.shape,(44,));np.testing.assert_array_equal(a[4:6],[0.,0.])

    def test_reward_and_acceleration(self):
        for label in ('p1','p2'):
            core=self.setup_core(label);core.reset(seed=3000)
            old_distance,_=core.goal_errors()
            _,reward,_,_,info=core.step([1.,1.])
            distance,error=core.goal_errors()
            r=info['reward_components']
            self.assertAlmostEqual(r['position_progress'],5*(old_distance-distance))
            self.assertAlmostEqual(info['actual_velocity'][0],.08)
            self.assertAlmostEqual(info['actual_velocity'][1],.2)
            self.assertAlmostEqual(reward,sum(r.values()))
            if label=='p1':
                self.assertEqual(r['orientation_progress'],0.)
                self.assertEqual(r['near_goal_orientation'],0.)
            else:
                self.assertLess(r['orientation_progress'],0.)
                self.assertLess(r['near_goal_orientation'],0.)

    def test_success_difference(self):
        for label,expected in (('p1',True),('p2',False)):
            core=self.setup_core(label)
            core.reset(seed=1,options={'start_pose':[1.76,0.,1.], 'goal_pose':[1.7,0.,0.]})
            _,_,terminated,_,info=core.step([-1.,0.])
            self.assertEqual(info['is_success'],expected)
            self.assertEqual(terminated,expected)

    def test_prepare_and_short_evaluation(self):
        from reserch_test.rl.position_experiment import evaluate_states
        with tempfile.TemporaryDirectory() as directory:
            manifest,rows=prepare(Path(directory)/'prepared',20)
            self.assertEqual(len(rows),30)
            for seed in (3000,3001,3002):
                for action in ('stop','forward_max','forward_slow','left','right'):
                    pair=[r for r in rows if r['seed']==seed and r['action']==action]
                    self.assertAlmostEqual(pair[0]['reward_position_progress'],pair[1]['reward_position_progress'])
            core=self.setup_core('p1')
            summary=evaluate_states(StraightPolicy(),replace(core.config,max_episode_seconds=.2),
                core.base_scene,manifest['states'][:1])
            self.assertEqual(summary['episodes'],1)
            self.assertGreater(summary['path_length_m'],0)

    def test_callback_no_learning(self):
        from stable_baselines3 import PPO
        from stable_baselines3.common.logger import configure
        from reserch_test.rl.base_trajectory_env import BaseTrajectoryEnv
        from reserch_test.rl.position_experiment import FixedProbeCallback
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            prepare(root/'prepared',20)
            core=self.setup_core('p1');config=replace(core.config,max_episode_seconds=.1)
            env=BaseTrajectoryEnv(config,core.base_scene)
            try:
                model=PPO('MlpPolicy',env,n_steps=2,batch_size=2,device='cpu')
                model.set_logger(configure(str(root),[]))
                callback=FixedProbeCallback(root/'prepared/states.json',config,core.base_scene,root,10)
                callback.init_callback(model)
                callback.on_training_start({}, {})
                self.assertTrue((root/'fixed_probe_metrics.csv').exists())
                self.assertEqual(callback.rows[0]['episodes'],20)
                self.assertEqual(model.num_timesteps,0)
            finally:
                env.close()


if __name__=='__main__':
    unittest.main()
