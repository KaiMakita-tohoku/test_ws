"""Paired experiment plumbing; no PPO learning."""
import contextlib
from dataclasses import replace
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from reserch_test.rl import terminal_comparison as comparison
from reserch_test.rl.configs import load_config, save_config


class ComparisonTests(unittest.TestCase):
    def test_prepare_and_train_routing(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)/'experiment'
            with contextlib.redirect_stdout(io.StringIO()):
                comparison.prepare(root,16,2000)
            manifest=json.loads((root/'states.json').read_text())
            self.assertEqual(len(manifest['states']),16)
            a=load_config(root/'E1.json'); b=load_config(root/'E2.json')
            self.assertEqual(a[:2],b[:2])
            for record in manifest['states']:
                obs=np.array(record['observation'])
                distance=np.linalg.norm(obs[:2])
                self.assertTrue(.05<=distance<=.5)
                self.assertFalse(distance<.1 and abs(np.arctan2(obs[2],obs[3]))<np.deg2rad(10))
            with patch('reserch_test.rl.train_ppo.main') as train:
                for condition in ('E1','E2'):
                    comparison.main(['train','--experiment-dir',str(root),'--condition',condition,
                                     '--output',str(root/condition),'--total-timesteps','100'])
                first,second=[call.args[0] for call in train.call_args_list]
                self.assertNotIn('--warm-start',first)
                self.assertEqual(second[second.index('--warm-start')+1],str(comparison.DETOUR.resolve()))
                self.assertIn('--save-initial-model',first)
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    comparison.main(['train','--experiment-dir',str(root),'--condition','E2',
                                     '--output',str(root/'other'),'--total-timesteps','101'])

    def test_distribution_probability(self):
        with patch.object(comparison,'gaussian_parameters',return_value=(np.array([-1.,.2]),np.array([.5,.3]))):
            result=comparison.distribution_statistics(None,[np.zeros(44)]*2)
        self.assertEqual(result['translation_mean_le_minus_one_fraction'],1.)
        self.assertEqual(result['deterministic_forward_fraction'],0.)
        self.assertAlmostEqual(result['stochastic_forward_probability'],.5)
        self.assertAlmostEqual(result['angular_gaussian_std'],.3)

    def test_monitor_and_paired_evaluation(self):
        from stable_baselines3 import PPO
        from reserch_test.rl.base_trajectory_env import BaseTrajectoryEnv
        from reserch_test.manipulator_environment import Scene
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            c,p,data=load_config(comparison.PRESET)
            c=replace(c,max_episode_seconds=.2)
            config=root/'short.json'
            save_config(config,c,p,scene=data['scene'])
            env=BaseTrajectoryEnv(c,Scene.from_dict(data['scene']))
            try:
                obs,_=env.reset(seed=2000)
                state={'seed':2000,'start_pose':env.core.robot.base_pose.tolist(),
                       'goal_pose':list(env.core.scene.goal.pose),'observation':obs.tolist()}
                manifest={'states':[state]}
                policy=PPO('MlpPolicy',env,n_steps=2,batch_size=2,device='cpu')
                models=[]
                for name in ('E1','E2'):
                    run=root/name; run.mkdir()
                    policy.num_timesteps=0; policy.save(run/'initial_model')
                    policy.num_timesteps=10; policy.save(run/'final_model')
                    models.append(str(run/'final_model.zip'))
                comparison.monitor(manifest,[root/'E1',root/'E2'],root/'monitor')
                self.assertTrue((root/'monitor/checkpoint_distributions.png').exists())
                with patch.object(comparison,'PRESET',config):
                    comparison.evaluate(manifest,models,config,root/'evaluation')
                result=json.loads((root/'evaluation/summary.json').read_text())
                self.assertEqual(len(result),4)
                self.assertTrue(all(r['episodes']==1 for r in result))
                self.assertTrue(all(0<=r['mean_zero_translation_time_fraction']<=1 for r in result))
            finally:
                env.close()


if __name__=='__main__':
    unittest.main()
