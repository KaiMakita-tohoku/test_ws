"""Bounded terminal curriculum and raw-observation sensitivity tests."""
from pathlib import Path
import unittest
import numpy as np
from reserch_test.rl.configs import load_config
from reserch_test.rl.task_d_core import create_task_core
from reserch_test.manipulator_environment import Scene
from reserch_test.rl.angular_sensitivity import sweep

PRESET = Path(__file__).parent/'rl/experiments/task1_d_terminal_only.json'


class ProbePolicy:
    def __init__(self):
        self.inputs = []

    def predict(self, observation, deterministic=True):
        self.inputs.append(observation.copy())
        return np.array([-1., -observation[5]], dtype=np.float32), None


class TerminalOnlyTests(unittest.TestCase):
    def core(self):
        c, _, data = load_config(PRESET)
        return create_task_core(c, Scene.from_dict(data['scene']))

    def test_sampling_and_schema(self):
        core = self.core()
        yaw = []
        for seed in range(24):
            obs, _ = core.reset(seed=seed)
            distance, error = core.goal_errors()
            self.assertTrue(.05 <= distance <= .5)
            self.assertFalse(distance < .1 and abs(error) < np.deg2rad(10))
            self.assertEqual(obs.shape, (44,)); self.assertEqual(obs.dtype, np.float32)
            np.testing.assert_array_equal(obs[8:], np.full(36, 5.))
            np.testing.assert_array_equal(obs[4:6], [0., 0.])
            self.assertAlmostEqual(core.distance_field.distance(core.robot.base_pose), distance)
            yaw.append(error)
        self.assertLess(min(yaw), -2.); self.assertGreater(max(yaw), 2.)
        a, _ = core.reset(seed=44); b, _ = core.reset(seed=44)
        np.testing.assert_array_equal(a, b)

    def test_joint_success_and_timeout(self):
        core = self.core(); goal = np.array(core.base_scene.goal.pose)
        with self.assertRaises(ValueError):
            core.reset(seed=1, options={'start_pose': goal})
        start = goal.copy(); start[0] += .06; start[2] += .2
        core.reset(seed=1, options={'start_pose': start})
        _, _, terminated, _, info = core.step([-1., -1.])
        self.assertFalse(info['is_success'])
        for _ in range(4):
            _, _, terminated, _, info = core.step([-1., -.2/1.2])
            if terminated:
                break
        self.assertTrue(info['is_success'])
        core.reset(seed=42)
        for _ in range(100):
            _, _, done, truncated, _ = core.step([-1., 0.])
            if done or truncated:
                break
        self.assertTrue(truncated); self.assertAlmostEqual(core.drive.time, 10.)

    def test_sensitivity_scaling_and_frozen_inputs(self):
        obs = np.arange(44, dtype=np.float32)/100
        policy = ProbePolicy(); rows = sweep(policy, obs, 1.2)
        self.assertEqual(len(rows), 601)
        self.assertAlmostEqual(rows[200]['action_omega'], .1, places=6)
        self.assertAlmostEqual(rows[400]['target_omega_rad_s'], -.12, places=6)
        for fed in policy.inputs:
            np.testing.assert_array_equal(np.delete(fed, 5), np.delete(obs, 5))
        self.assertEqual(obs[5], np.float32(.05))

    def test_gym_api(self):
        from stable_baselines3.common.env_checker import check_env
        from reserch_test.rl.base_trajectory_env import BaseTrajectoryEnv
        core = self.core(); env = BaseTrajectoryEnv(core.config, core.scene)
        try:
            check_env(env, warn=True)
        finally:
            env.close()

    def test_warm_start_terminal_env(self):
        from reserch_test.rl.base_trajectory_env import BaseTrajectoryEnv
        from reserch_test.rl.train_ppo import build_ppo_model
        from stable_baselines3 import PPO
        from reserch_test.rl.configs import PPOConfig
        import tempfile
        core = self.core(); env = BaseTrajectoryEnv(core.config, core.scene)
        try:
            with tempfile.TemporaryDirectory() as directory:
                source = Path(directory)/'source.zip'
                PPO('MlpPolicy', env, n_steps=2, batch_size=2, device='cpu',
                    policy_kwargs={'net_arch': [64, 64]}).save(source)
                before = source.read_bytes()
                model = build_ppo_model(env, PPOConfig(device='cpu'), directory, str(source))
                obs, _ = env.reset(seed=1)
                self.assertEqual(model.predict(obs, deterministic=True)[0].shape, (2,))
                self.assertEqual(source.read_bytes(), before)
        finally:
            env.close()


if __name__ == '__main__':
    unittest.main()
