"""Fresh-initialization and experiment-plumbing checks, never calls learn()."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from dataclasses import asdict
import numpy as np
import torch
from reserch_test.rl.planar_grasp.config import load
from reserch_test.rl.planar_grasp.env import PlanarGraspEnv,Pinch
from reserch_test.rl.planar_grasp.train import make_fresh_ppo
from reserch_test.rl.planar_grasp.evaluate import aggregate,representative_indices,representative_videos


ROOT=Path(__file__).parent/'rl/experiments'


class FreshTrainingTests(unittest.TestCase):
    def test_settings_identical_and_instant_five_actions(self):
        c=load(ROOT/'planar_grasp_instant_fresh.json')
        self.assertEqual(asdict(c),asdict(load(ROOT/'planar_grasp_twist.json')))
        env=PlanarGraspEnv(c);obs,info=env.reset(seed=c.seed)
        self.assertEqual(env.action_space.shape,(5,));self.assertEqual(obs.shape,(86,));self.assertAlmostEqual(c.height,.795)
        g=Pinch(c);g.prime([.1,0],0);g.update([.05,0],0,.02)
        self.assertEqual(g.state,'HOLD');self.assertTrue(g.geometric_grasp);self.assertEqual(info['grasp_rule'],'instant_front_entry')

    def test_fresh_model_no_load_no_learn_and_fixed_seed(self):
        torch.set_num_threads(1);c=load(ROOT/'planar_grasp_instant_fresh.json')
        with patch('stable_baselines3.PPO.load',side_effect=AssertionError('pretrained load forbidden')),patch('stable_baselines3.PPO.learn',side_effect=AssertionError('learning forbidden in smoke')):
            env=PlanarGraspEnv(c);m=make_fresh_ppo(env,c,'cpu');m2=make_fresh_ppo(PlanarGraspEnv(c),c,'cpu')
            self.assertEqual(m.num_timesteps,0);self.assertEqual(m._n_updates,0)
            for a,b in zip(m.policy.parameters(),m2.policy.parameters()):self.assertTrue(torch.equal(a,b))
            before={k:v.clone() for k,v in m.policy.state_dict().items()}
            obs,_=env.reset(seed=c.seed)
            for _ in range(3):
                action,_=m.predict(obs,deterministic=True);obs,_,te,tr,_=env.step(action)
                if te or tr:break
            self.assertEqual(m._n_updates,0)
            for k,v in m.policy.state_dict().items():self.assertTrue(torch.equal(before[k],v))

    def test_seed_partitions_and_output_isolation(self):
        p=json.loads((ROOT/'planar_grasp_instant_fresh_plan.json').read_text())
        selection=set(p['selection_seeds']);comparison=set(p['comparison_seeds']);holdout=set(p['independent_seeds'])
        self.assertFalse(selection&comparison or selection&holdout or comparison&holdout)
        self.assertNotIn(p['training_seed'],selection|comparison|holdout)
        self.assertEqual(len(comparison),20);self.assertEqual(len(holdout),100);self.assertEqual(min(comparison),1000)
        self.assertIsNone(p['source_model']);self.assertFalse(p['resume']);self.assertEqual(p['requested_timesteps'],200000)

    def test_termination_counts_and_requested_metrics(self):
        base=dict(normal_entry=True,ever_normal_entry=True,geometric_grasp=True,collision=False,
            duration_s=1.,episode_return=1.,ee_distance_m=.06,grasp_speed_m_s=.25)
        rows=[dict(base,reason='success',success=True),dict(base,reason='stopped_grasp',success=False),
              dict(base,reason='finger_penetration',success=False,normal_entry=False,ever_normal_entry=False,geometric_grasp=False)]
        result=aggregate(rows)
        self.assertEqual(sum(result['termination_counts'].values()),3)
        self.assertAlmostEqual(result['success_rate'],1/3);self.assertAlmostEqual(result['stopped_grasp_rate'],1/3)
        self.assertAlmostEqual(result['normal_entry_rate'],2/3);self.assertAlmostEqual(result['finger_penetration_rate'],1/3)
        self.assertAlmostEqual(result['mean_grasp_speed_m_s'],.25)

    def test_representatives_choose_real_success_and_failure(self):
        rows=[{'success':False},{'success':False},{'success':True},{'success':True}]
        self.assertEqual(representative_indices(rows),{'success':2,'failure':0})
        self.assertEqual(representative_indices([{'success':True}]),{'success':0,'failure':None})

    def test_videos_use_saved_trace_without_policy_rollout(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)
            for i in range(2):(p/f'episode_{i:03d}_trace.json').write_text(json.dumps([{'t':i}]))
            rows=[{'success':False,'reason':'finger_penetration'},{'success':True,'reason':'success'}]
            env=SimpleNamespace(trace=[])
            with patch('reserch_test.rl.planar_grasp.view.movie',return_value={'actual_duration_s':2.}),patch('reserch_test.rl.planar_grasp.evaluate.rollout',side_effect=AssertionError('must not rerun policy')):
                result=representative_videos(env,p,rows,1000)
            self.assertEqual(result['success']['seed'],1001);self.assertEqual(result['failure']['seed'],1000)


if __name__=='__main__':unittest.main()
