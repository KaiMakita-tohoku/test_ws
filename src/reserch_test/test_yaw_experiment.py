"""Bounded six-condition initialization and baseline checks. No learning."""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
import numpy as np
from reserch_test.rl.yaw_experiment import CONDITIONS,PRESETS,prepare,ProportionalPolicy,evaluate_one
from reserch_test.rl.configs import load_config
from reserch_test.rl.task_d_core import create_task_core
from reserch_test.manipulator_environment import Scene,wrap_angle


class YawExperimentTests(unittest.TestCase):
    def test_pairing_and_goals(self):
        for angle in (15,30,60):
            cores=[]
            for series in ('Y','R'):
                c,_,data=load_config(PRESETS/f'task1_d_yaw_{series.lower()}{angle}.json')
                cores.append(create_task_core(c,Scene.from_dict(data['scene'])))
            offsets=[]
            for seed in range(20):
                for core in cores:
                    obs,_=core.reset(seed=seed)
                    self.assertEqual(obs.shape,(44,))
                    np.testing.assert_array_equal(obs[4:8],[0.,0.,0.,0.])
                np.testing.assert_array_equal(cores[0].robot.base_pose,cores[1].robot.base_pose)
                for series,core in zip(('Y','R'),cores):
                    pose=core.robot.base_pose;goal=core.scene.goal.pose
                    bearing=np.arctan2(goal[1]-pose[1],goal[0]-pose[0])
                    deviation=float(wrap_angle(pose[2]-bearing))
                    self.assertLessEqual(abs(deviation),np.deg2rad(angle)+1e-12)
                    self.assertAlmostEqual(wrap_angle(goal[2]-(bearing if series=='Y' else pose[2])),0.)
                    self.assertTrue(.2<=np.linalg.norm(pose[:2]-goal[:2])<=.5)
                offsets.append(deviation)
            self.assertTrue(min(offsets)<0<max(offsets))

    def test_prepared_reusable_observations(self):
        with tempfile.TemporaryDirectory() as directory:
            sets=prepare(Path(directory)/'prepared',20)
            self.assertEqual(set(sets),set(CONDITIONS))
            for name,states in sets.items():
                c,_,data=load_config(PRESETS/f'task1_d_yaw_{name.lower()}.json')
                core=create_task_core(c,Scene.from_dict(data['scene']))
                state=states[0]
                obs,_=core.reset(seed=state['seed'],options={k:state[k] for k in ('start_pose','goal_pose')})
                np.testing.assert_array_equal(obs,np.array(state['observation'],dtype=np.float32))

    def test_proportional_and_short_trace(self):
        c,_,data=load_config(PRESETS/'task1_d_yaw_y60.json')
        c=replace(c,max_episode_seconds=.2)
        core=create_task_core(c,Scene.from_dict(data['scene']))
        obs,_=core.reset(seed=4000)
        policy=ProportionalPolicy(c)
        action,_=policy.predict(obs)
        heading=np.arctan2(obs[1],obs[0])
        self.assertGreater(action[1]*heading,0.)
        state={'seed':4000,'start_pose':core.robot.base_pose.tolist(),'goal_pose':list(core.scene.goal.pose),
               'observation':obs.tolist(),'initial_heading_deviation_deg':float(np.rad2deg(heading))}
        with tempfile.TemporaryDirectory() as directory:
            rows,summary=evaluate_one(policy,c,core.scene,[state],'Y60','proportional',Path(directory),distribution=False)
            self.assertEqual(len(rows),1)
            self.assertEqual(summary['initial_success'],0.)
            self.assertIsNone(summary['stop_side_saturation_fraction'])
            self.assertTrue((Path(directory)/'Y60_proportional_000.csv').exists())


if __name__=='__main__':
    unittest.main()
