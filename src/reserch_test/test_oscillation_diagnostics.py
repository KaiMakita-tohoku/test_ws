"""Short diagnostic tests; no learning."""
from dataclasses import replace
from pathlib import Path
import unittest
import numpy as np
from reserch_test.rl.oscillation_diagnostics import AngularFilter, policy_input, record
from reserch_test.rl.configs import load_config
from reserch_test.rl.task_d_core import create_task_core
from reserch_test.manipulator_environment import Scene


class ConstantPolicy:
    def predict(self, observation, deterministic=True):
        return np.array([-1., 1.], dtype=np.float32), None


class OscillationTests(unittest.TestCase):
    def core(self):
        config, _, data = load_config(Path(__file__).parent/'rl/experiments/task1_d_alignment.json')
        return create_task_core(replace(config, max_episode_seconds=.3), Scene.from_dict(data['scene']))

    def test_previous_action_ablation(self):
        obs = np.arange(44, dtype=np.float32)
        modified = policy_input(obs, 'B', (6, 7))
        np.testing.assert_array_equal(modified[6:8], [0., 0.])
        np.testing.assert_array_equal(modified[:6], obs[:6])
        np.testing.assert_array_equal(modified[8:], obs[8:])
        self.assertEqual(obs[6], 6.)

    def test_filter_and_reset(self):
        f = AngularFilter(.2)
        self.assertAlmostEqual(f.update(1.), .2)
        self.assertAlmostEqual(f.update(-1.), -.04)
        f.reset()
        self.assertEqual(f.value, 0.)
        self.assertAlmostEqual(f.update(1.), .2)

    def test_filter_before_acceleration(self):
        rows, _, _ = record(ConstantPolicy(), self.core(), 'C', alpha=.1)
        self.assertAlmostEqual(rows[0]['omega_filtered_rad_s'], .12)
        # Limiting first then filtering would yield .02, instead of .12.
        self.assertAlmostEqual(rows[0]['omega_actual_rad_s'], .12, places=6)
        self.assertAlmostEqual(rows[1]['omega_filtered_rad_s'], .228)
        self.assertEqual(rows[1]['previous_action_omega_observed'], 1.)

    def test_log_and_reset_consistency(self):
        core = self.core()
        first, _, _ = record(ConstantPolicy(), core, 'C')
        second, _, _ = record(ConstantPolicy(), core, 'C')
        self.assertEqual(first, second)
        for row in first:
            self.assertAlmostEqual(row['reward'], sum(v for k, v in row.items() if k.startswith('reward_')))
            self.assertLessEqual(abs(row['omega_actual_rad_s']-row['omega_before_rad_s']), .2+1e-7)
            self.assertAlmostEqual(row['observation_07'], row['previous_action_omega_observed'])
        self.assertTrue(first[-1]['timeout'])

    def test_existing_policy_load(self):
        from reserch_test.rl.policy_tools import load_ppo
        from stable_baselines3 import PPO
        from reserch_test.rl.base_trajectory_env import BaseTrajectoryEnv
        import tempfile
        # An untrained 44D policy validates the actual SB3 serialization path.
        core = self.core()
        env = BaseTrajectoryEnv(core.config, core.scene)
        try:
            with tempfile.TemporaryDirectory() as directory:
                path = str(Path(directory)/'policy.zip')
                PPO('MlpPolicy', env, n_steps=2, batch_size=2, device='cpu').save(path)
                policy = load_ppo(path, 'cpu', 44)
                observation, _ = env.reset(seed=1000)
                self.assertEqual(policy.predict(observation, deterministic=True)[0].shape, (2,))
        finally:
            env.close()


if __name__ == '__main__':
    unittest.main()
