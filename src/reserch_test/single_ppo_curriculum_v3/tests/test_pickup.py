import json
import sys
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from generate_bank import activate

activate()
from single_pickplace.pickup_curriculum import split_bank, PickupEnv
from single_pickplace.env import DEFAULT_PHASES
from single_pickplace.rl.planar_grasp.config import TwistConfig


class PickupTests(unittest.TestCase):
    def test_no_single_trajectory_split(self):
        with self.assertRaises(ValueError):
            split_bank([{}])

    def test_a3_seed_and_observation(self):
        config=TwistConfig()
        phase=DEFAULT_PHASES[0]
        env=PickupEnv(config,1,'cpu',phase,(),pickup_bank={}, mixtures={},forced='A3',
                      evaluation=True,auto_reset=False,collect=False)
        try:
            import numpy as np
            env._reset_indices([0],[123])
            before=env.observation().cpu().numpy().copy()
            env.step(np.zeros((1,5)))
            env._reset_indices([0],[123])
            np.testing.assert_array_equal(before,env.observation().cpu().numpy())
            self.assertEqual(before.shape,(1,97))
            self.assertFalse(bool(env.carrying[0]))
        finally:
            env.close()

    def test_smoke_and_comparison_accept_uninitialized_held_banks(self):
        from unittest.mock import patch
        from single_pickplace.pickup_curriculum import run

        for options in ({'smoke': True}, {'comparison': True}, {'comparison': True, 'control': True}):
            with self.subTest(options=options), patch('single_pickplace.pickup_curriculum.train') as train:
                run(TwistConfig(), DEFAULT_PHASES, None, None, {}, 'unused',
                    device='cpu', seed=42, **options)
                _, held_train, held_eval, phases, _ = train.call_args.args
                self.assertEqual((held_train, held_eval), ((), ()))
                self.assertTrue(all(phase.pickup_only for phase in phases))

    def test_embedded_bank_origins(self):
        path=ROOT/'pickup_bank.json'
        if not path.exists():
            self.skipTest('Verified bank not yet available')
        bank=json.loads(path.read_text())
        splits=[{s['origin'] for rows in bank[key].values() for s in rows} for key in ('train','eval')]
        self.assertFalse(splits[0]&splits[1])
        self.assertTrue(all(splits))


if __name__=='__main__':
    unittest.main()
