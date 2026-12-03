"""Load/schedule/counter checks only; no PPO learn calls."""
from dataclasses import asdict,replace
from pathlib import Path
import hashlib
import json
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

from reserch_test.rl import update_strength as experiment
from reserch_test.rl.configs import load_config


class UpdateTests(unittest.TestCase):
    def test_only_expected_configuration_differences(self):
        env,base,_=load_config(experiment.PRESETS/'task1_d_update_u0.json')
        original,settings,_=load_config(experiment.PRESETS/'task1_d_yaw_r30.json')
        self.assertEqual(env,original)
        for name,lr,clip in (('U0',1,1),('U1',1/3,1),('U2',1,.5),('U3',1/3,.5)):
            current,p,_=load_config(experiment.PRESETS/f'task1_d_update_{name.lower()}.json')
            self.assertEqual(current,original)
            self.assertEqual(p,replace(settings,learning_rate=settings.learning_rate*lr,
                clip_range=settings.clip_range*clip,eval_freq=5000,checkpoint_freq=5000))

    def test_source_restore_and_schedule_refresh(self):
        import torch
        from stable_baselines3.common.logger import configure
        from reserch_test.rl.base_trajectory_env import BaseTrajectoryEnv
        from reserch_test.manipulator_environment import Scene
        from reserch_test.rl.train_ppo import build_ppo_model
        from reserch_test.rl.policy_tools import load_ppo
        source=load_ppo(experiment.SOURCE,'cpu',44)
        c,p,data=load_config(experiment.PRESETS/'task1_d_update_u3.json')
        env=BaseTrajectoryEnv(c,Scene.from_dict(data['scene']))
        try:
            with tempfile.TemporaryDirectory() as directory:
                model=build_ppo_model(env,p,directory,str(experiment.SOURCE))
                self.assertEqual(model.num_timesteps,170000)
                self.assertTrue(all(torch.equal(v,model.policy.state_dict()[k]) for k,v in source.policy.state_dict().items()))
                left=source.policy.optimizer.state_dict()['state'];right=model.policy.optimizer.state_dict()['state']
                self.assertGreater(len(left),0)
                for key,values in left.items():
                    for field,value in values.items():
                        if torch.is_tensor(value):self.assertTrue(torch.equal(value,right[key][field]))
                for progress in (1.,.5,0.):
                    self.assertAlmostEqual(model.lr_schedule(progress),.0001)
                    self.assertAlmostEqual(model.clip_range(progress),.1)
                model.set_logger(configure(directory,[]))
                model._update_learning_rate(model.policy.optimizer)
                self.assertAlmostEqual(model.policy.optimizer.param_groups[0]['lr'],.0001)
                total,_=model._setup_learn(30000,reset_num_timesteps=False)
                self.assertEqual(total,200000);self.assertEqual(model.num_timesteps,170000)
                total,_=model._setup_learn(30000,reset_num_timesteps=True)
                self.assertEqual(total,30000);self.assertEqual(model.num_timesteps,0)
        finally:env.close()

    def test_routing_and_shared_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'resume_audit.json').write_text(json.dumps({'source_sha256':hashlib.sha256(experiment.SOURCE.read_bytes()).hexdigest()}))
            with patch('reserch_test.rl.train_ppo.main') as train:
                experiment.train('U1',root,root/'run',30000)
                arguments=train.call_args.args[0]
                self.assertIn('--continue-timesteps',arguments)
                self.assertIn('--selection-states',arguments)
                self.assertEqual(arguments[arguments.index('--warm-start')+1],str(experiment.SOURCE))
                with self.assertRaises(ValueError):experiment.train('U2',root,root/'other',40000)


if __name__=='__main__':unittest.main()
