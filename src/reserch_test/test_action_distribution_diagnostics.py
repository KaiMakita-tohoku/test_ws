"""Small action conversion and Gaussian diagnostics checks; no learning."""
from pathlib import Path
import tempfile
import unittest
import numpy as np
from reserch_test.rl.action_distribution_diagnostics import target_and_applied, gaussian_parameters, observation_set, TERMINAL_CONFIG
from reserch_test.rl.configs import load_config
from reserch_test.rl.task_d_core import create_task_core
from reserch_test.manipulator_environment import Scene


class DistributionTests(unittest.TestCase):
    def test_conversion_and_real_core(self):
        c, _, data = load_config(TERMINAL_CONFIG)
        for action, expected in ((-1., 0.), (0., .3), (1., .6)):
            core = create_task_core(c, Scene.from_dict(data['scene']))
            core.reset(seed=1000)
            _, target, applied = target_and_applied([action, 0.], np.zeros(2), c)
            self.assertAlmostEqual(target[0], expected)
            _, _, _, _, info = core.step([action, 0.])
            np.testing.assert_allclose(info['target_velocity'], target)
            np.testing.assert_allclose(info['actual_velocity'], applied)
            self.assertAlmostEqual(applied[0], min(expected, .08))

    def test_positive_speed_ramps_up(self):
        c, _, data = load_config(TERMINAL_CONFIG)
        core = create_task_core(c, Scene.from_dict(data['scene']))
        core.reset(seed=1000)
        for i in range(4):
            _, _, _, _, info = core.step([1., 0.])
            self.assertAlmostEqual(info['actual_velocity'][0], (i+1)*.08)

    def test_raw_gaussian_and_clipped_predict(self):
        import torch
        from stable_baselines3 import PPO
        from reserch_test.rl.base_trajectory_env import BaseTrajectoryEnv
        c, _, data = load_config(TERMINAL_CONFIG)
        env = BaseTrajectoryEnv(c, Scene.from_dict(data['scene']))
        try:
            model = PPO('MlpPolicy', env, n_steps=2, batch_size=2, device='cpu')
            with torch.no_grad():
                model.policy.action_net.weight.zero_()
                model.policy.action_net.bias.copy_(torch.tensor([-2., .5]))
                model.policy.log_std.fill_(np.log(.25))
            obs, _ = env.reset(seed=1000)
            mean, std = gaussian_parameters(model, obs)
            np.testing.assert_allclose(mean, [-2., .5])
            np.testing.assert_allclose(std, [.25, .25])
            action, _ = model.predict(obs, deterministic=True)
            np.testing.assert_allclose(action, [-1., .5])
        finally:
            env.close()


if __name__ == '__main__':
    unittest.main()
