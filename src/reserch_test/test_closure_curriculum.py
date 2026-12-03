"""FK curriculum, shaping and SB3 distribution/rollout integrity tests. No learn()."""
import csv
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from reserch_test.rl.configs import load_config,PPOConfig
from reserch_test.rl.whole_body.joint_core import JointPositionCore
from reserch_test.rl.whole_body.closure_curriculum import features,closure_rewards
from reserch_test.manipulator_environment import Scene
from reserch_test.rl.base_trajectory_env import BaseTrajectoryEnv


def fixture(phase='C',margin=False):
    c,_,data=load_config(Path(__file__).parent/'rl/experiments/joint_stage1.json')
    c=replace(c,curriculum_phase=phase,containment_reward=margin,close_seconds=1. if phase=='A' else .35)
    return c,Scene.from_dict(data['scene'])


class CurriculumTests(unittest.TestCase):
    def test_A_B_valid_not_already_successful_no_ik(self):
        with patch('reserch_test.rl.whole_body.arm.ArmModel.solve',side_effect=AssertionError('IK')),patch('reserch_test.rl.whole_body.feasible_arm.PoseProjector.project',side_effect=AssertionError('projection')):
            for phase in ('A','B'):
                c,s=fixture(phase);core=JointPositionCore(c,s)
                for seed in (1,2,3):
                    obs,info=core.reset(seed);f=features(core)
                    self.assertFalse(f['static_contained']);self.assertFalse(info['is_success']);self.assertEqual(obs.shape,(56,))
                    self.assertEqual(core.gripper.state,'CLOSING' if phase=='A' else 'OPEN')
                    self.assertEqual(core.gripper.progress,0.);np.testing.assert_array_equal(core.joints.velocity,np.zeros(5))
                    self.assertEqual(f['detector_overlap'],phase=='A')
                    if phase=='A':self.assertLessEqual(min(f['static_margin']),-.001)
                    ee,points=core.arm.fk(core.joints.q,points=True);base=core.base_transform()
                    self.assertFalse(core.geometry.arm_contacts(points@base[:3,:3].T+base[:3,3]))
                    self.assertFalse(core.geometry.gripper_contacts(base@ee,core.gripper.opening,core.arm))

    def test_seed_reproducibility_and_C_unchanged(self):
        for phase in ('A','B','C'):
            c,s=fixture(phase);core=JointPositionCore(c,s);a,_=core.reset(5);initial=core.initial_conditions.copy();b,_=core.reset(5)
            np.testing.assert_array_equal(a,b);self.assertEqual(initial,core.initial_conditions)
            if phase=='C':np.testing.assert_array_equal(core.joints.q,c.initial_q)
        c,s=fixture('A');slow=JointPositionCore(replace(c,close_seconds=1.),s);fast=JointPositionCore(replace(c,close_seconds=.35),s)
        slow.reset(5);fast.reset(5);np.testing.assert_array_equal(slow.joints.q,fast.joints.q)

    def test_signed_margin_rewards_and_orientation(self):
        c,_=fixture(margin=True)
        before={'margin':np.array([-.02,-.01,-.005])}
        after={'margin':np.array([-.01,-.005,-.0025]),'orientation':1.}
        r=closure_rewards(c,before,after,True,.02)
        self.assertTrue(all(r['closing_progress_'+axis]>0 for axis in 'xyz'))
        self.assertTrue(all(r['closing_deficit_'+axis]<0 for axis in 'xyz'))
        bad=closure_rewards(c,before,{**after,'orientation':0.},True,.02)
        self.assertLess(bad['closing_orientation'],0.)
        self.assertTrue(all(v==0 for v in closure_rewards(c,before,after,False,.02).values()))
        severe=closure_rewards(c,before,{'margin':np.array([-100.,100.,-100.]),'orientation':-1.},True,.02)
        self.assertTrue(np.isfinite(list(severe.values())).all())

    def test_reward_sum_and_logging(self):
        c,s=fixture('A',True);core=JointPositionCore(c,s);core.reset(1)
        a=2*(core.joints.q-core.arm.lower)/(core.arm.upper-core.arm.lower)-1
        obs,r,_,_,info=core.step(a)
        self.assertAlmostEqual(r,sum(info['reward_components'].values()))
        for axis in 'xyz':
            self.assertIn('closing_progress_'+axis,info['reward_components']);self.assertIn('containment_margin_'+axis+'_m',info)
        self.assertIn('initial_conditions',info);self.assertTrue(np.isfinite(obs).all())
        self.assertEqual(core.initial_conditions['gripper'],'CLOSING')

    def test_legacy_rewards_not_extended_when_disabled(self):
        c,s=fixture('C',False);core=JointPositionCore(c,s);core.reset(1)
        _,_,_,_,info=core.step(np.zeros(5))
        self.assertFalse(any(k.startswith('closing_') for k in info['reward_components']))

    def test_configs_preserve_comparison_hyperparameters(self):
        root=Path(__file__).parent/'rl/experiments';base,settings,_=load_config(root/'joint_stage1.json')
        for name in ('stage1_margin_only_C','stage1_curriculum_A','stage1_curriculum_B','stage1_curriculum_C','stage1_combined_A','stage1_combined_B','stage1_combined_C'):
            c,p,_=load_config(root/(name+'.json'));self.assertEqual(p,settings)
            self.assertEqual(c.joint_lower,base.joint_lower);self.assertEqual(c.joint_upper,base.joint_upper)
            self.assertEqual(c.curriculum_phase,name[-1]);self.assertEqual(c.containment_reward,('margin_only' in name or 'combined' in name))


class DistributionTests(unittest.TestCase):
    def test_comparison_uses_identical_initial_states_across_models(self):
        import json
        from stable_baselines3 import PPO
        from reserch_test.rl.configs import save_config
        from reserch_test.rl.whole_body.action_audit import BoundedMeanPolicy
        from reserch_test.rl.whole_body.curriculum_experiment import compare
        c,s=fixture();env=BaseTrajectoryEnv(c,s)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);models=[]
            for label,cls in [('linear','MlpPolicy'),('tanh',BoundedMeanPolicy)]:
                folder=root/label;folder.mkdir();model=PPO(cls,env,n_steps=8,batch_size=8,seed=1,device='cpu');model.save(folder/'model')
                save_config(folder/'experiment.json',c,PPOConfig(actor_mean_mode=label),scene=s.to_dict())
                models.append((label,folder/'model.zip'))
            summary=compare(models,c,s,['A'],[.35],1,1000,root/'evaluation')
            self.assertEqual(len(summary),2)
            data=json.loads((root/'evaluation/summary.json').read_text());self.assertTrue(data['common_initial_states_verified'])
            self.assertEqual(len(json.loads((root/'evaluation/initial_states.json').read_text())),1)
        env.close()

    def test_bounded_mean_logprob_and_reload(self):
        import torch
        from stable_baselines3 import PPO
        from reserch_test.rl.whole_body.action_audit import BoundedMeanPolicy,actor_statistics
        c,s=fixture();env=BaseTrajectoryEnv(c,s);obs,_=env.reset(seed=1)
        model=PPO(BoundedMeanPolicy,env,n_steps=8,batch_size=8,seed=1,device='cpu')
        with torch.no_grad():model.policy.action_net.weight.zero_();model.policy.action_net.bias.fill_(3.)
        tensor,_=model.policy.obs_to_tensor(np.tile(obs,(16,1)))
        with torch.no_grad():
            actions,_,logp=model.policy(tensor);_,logp_again,_=model.policy.evaluate_actions(tensor,actions)
        np.testing.assert_allclose(logp.cpu(),logp_again.cpu(),atol=1e-6)
        linear,mean,std=actor_statistics(model.policy,obs)
        self.assertTrue((abs(mean)<1).all());np.testing.assert_allclose(mean,np.tanh(linear),atol=1e-7)
        self.assertTrue((abs(actions.cpu().numpy())>1).any())  # Gaussian tails are not hidden
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'model';model.save(p);loaded=PPO.load(p,device='cpu')
            self.assertIsInstance(loaded.policy,BoundedMeanPolicy)
            np.testing.assert_allclose(actor_statistics(loaded.policy,obs)[1],mean)
            from reserch_test.rl.train_ppo import build_ppo_model
            from reserch_test.rl.configs import save_config
            fresh=build_ppo_model(env,PPOConfig(device='cpu',n_steps=8,batch_size=8,actor_mean_mode='tanh'),Path(temp)/'fresh')
            self.assertIsInstance(fresh.policy,BoundedMeanPolicy)
            save_config(Path(temp)/'experiment.json',c,PPOConfig(actor_mean_mode='tanh'),scene=s.to_dict())
            with self.assertRaises(ValueError):build_ppo_model(env,PPOConfig(device='cpu',n_steps=8,batch_size=8),Path(temp)/'bad',warm_start=p.with_suffix('.zip'))
            from reserch_test.rl.whole_body.joint_transfer import initialize_from_stage1
            mobile=BaseTrajectoryEnv(replace(c,task='joint_stage2',observation_mode='joint_camera_stage2_v1'),s)
            target=PPO('MlpPolicy',mobile,n_steps=8,batch_size=8,device='cpu')
            with self.assertRaises(ValueError):initialize_from_stage1(target,p.with_suffix('.zip'))
            mobile.close()
        env.close()

    def test_action_audit_reads_raw_rollout_without_changing_policy(self):
        import torch
        from stable_baselines3 import PPO
        from stable_baselines3.common.monitor import Monitor
        from reserch_test.rl.whole_body.action_audit import ActionAuditCallback
        c,s=fixture();env=Monitor(BaseTrajectoryEnv(replace(c,max_episode_seconds=.1),s))
        model=PPO('MlpPolicy',env,n_steps=8,batch_size=8,seed=2,device='cpu')
        before={k:v.clone() for k,v in model.policy.state_dict().items()}
        with tempfile.TemporaryDirectory() as temp:
            callback=ActionAuditCallback(Path(temp)/'actions.csv')
            _,cb=model._setup_learn(8,callback=callback)
            cb.on_training_start({},{});model.collect_rollouts(model.env,cb,model.rollout_buffer,n_rollout_steps=8);cb.on_training_end()
            with (Path(temp)/'actions.csv').open() as f:rows=list(csv.DictReader(f))
            with (Path(temp)/'curriculum_episodes.csv').open() as f:episodes=list(csv.DictReader(f))
            self.assertEqual(len(rows),8);self.assertEqual(len(episodes),8)
            saved=np.array([[float(r[f'sampled_action_{i}']) for i in range(1,6)] for r in rows])
            np.testing.assert_allclose(saved,model.rollout_buffer.actions[:,0],atol=1e-7)
            self.assertTrue(any(float(r['clip_rate'])>0 for r in rows))
            for key,value in before.items():torch.testing.assert_close(value,model.policy.state_dict()[key])
        env.close()


if __name__=='__main__':unittest.main()
