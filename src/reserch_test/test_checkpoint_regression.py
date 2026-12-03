"""Short checkpoint/selection tests, no training."""
from dataclasses import replace
from pathlib import Path
import tempfile
import json
import unittest
from unittest.mock import patch
import numpy as np
from reserch_test.rl.checkpoint_regression import new_states,evaluate_model,PRESETS
from reserch_test.rl.configs import load_config
from reserch_test.manipulator_environment import Scene
from reserch_test.rl.success_selection import selection_score,make_selection_callback


class StopPolicy:
    def predict(self,obs,deterministic=True):return np.array([-1.,0.],dtype=np.float32),None


class RegressionTests(unittest.TestCase):
    def test_fresh_states_reproducible(self):
        a=new_states('R30',3);b=new_states('R30',3)
        self.assertEqual(a,b)
        self.assertEqual([r['seed'] for r in a],[100000,100001,100002])
        self.assertNotEqual(a,new_states('R30',3,900000))

    def test_short_evaluation(self):
        c,_,data=load_config(PRESETS/'task1_d_yaw_r30.json')
        rows,paths=evaluate_model(StopPolicy(),replace(c,max_episode_seconds=.2),Scene.from_dict(data['scene']),new_states('R30',2))
        self.assertEqual(len(rows),2)
        self.assertTrue(all(r['zero_speed_time_fraction']==1. for r in rows))
        self.assertTrue(all(not r['success'] for r in rows))
        self.assertTrue(all(r['yaw_condition_achieved'] for r in rows))

    def test_success_first_lexicographic_score(self):
        a={'success':.7,'position_condition_achieved':.7,'final_yaw_error_rad':1.,'final_position_error_m':1.}
        b={**a,'success':.6,'position_condition_achieved':1.,'final_yaw_error_rad':0.}
        self.assertGreater(selection_score(a),selection_score(b))
        self.assertGreater(selection_score({**a,'final_yaw_error_rad':.5}),selection_score(a))

    def test_unique_best_saves(self):
        from stable_baselines3 import PPO
        from stable_baselines3.common.logger import configure
        from reserch_test.rl.base_trajectory_env import BaseTrajectoryEnv
        c,_,data=load_config(PRESETS/'task1_d_yaw_r30.json');scene=Scene.from_dict(data['scene'])
        env=BaseTrajectoryEnv(c,scene)
        try:
            with tempfile.TemporaryDirectory() as directory:
                root=Path(directory);states=root/'states.json'
                states.write_text(json.dumps({'schema':'position-p1-p2-v1','states':new_states('R30',2,900000)}))
                model=PPO('MlpPolicy',env,n_steps=2,batch_size=2,device='cpu');model.set_logger(configure(str(root),[]))
                callback=make_selection_callback(states,c,scene,root,10);callback.init_callback(model)
                metrics={'success':.2,'position_condition_achieved':.4,'final_yaw_error_rad':.2,'final_position_error_m':.3}
                with patch('reserch_test.rl.success_selection.snapshot',return_value=metrics):callback.record()
                first=root/'success_selection/best_step_000000000.zip';original=first.read_bytes()
                callback.num_timesteps=10;model.num_timesteps=10
                with patch('reserch_test.rl.success_selection.snapshot',return_value={**metrics,'success':.3}):callback.record()
                self.assertEqual(first.read_bytes(),original)
                self.assertTrue((root/'success_selection/best_step_000000010.zip').exists())
                loaded=PPO.load(root/'success_selection/best_step_000000010.zip',device='cpu')
                self.assertEqual(loaded.num_timesteps,10)
        finally:env.close()


if __name__=='__main__':unittest.main()
