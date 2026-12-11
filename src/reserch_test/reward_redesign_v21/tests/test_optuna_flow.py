import tempfile
import unittest
from pathlib import Path

import optuna

from common import BASE
from offline import seeded


class OptunaFlowTests(unittest.TestCase):
    def test_persistence_and_pruning(self):
        with tempfile.TemporaryDirectory() as folder:
            url = f'sqlite:///{Path(folder) / "study.sqlite"}'
            pruner = optuna.pruners.ThresholdPruner(lower=.05, n_warmup_steps=16384)
            study = optuna.create_study(storage=url, study_name='test', direction='maximize', pruner=pruner)
            space={'distance':[.10,20.,True]}
            study.enqueue_trial(seeded(space)[0],skip_if_exists=True)
            trial=study.ask()
            self.assertEqual(trial.suggest_float('distance',.10,20.,log=True),BASE['distance'])
            trial.report(0.,4096)
            self.assertFalse(trial.should_prune())
            trial.report(0.,16384)
            self.assertTrue(trial.should_prune())
            study.tell(trial,state=optuna.trial.TrialState.PRUNED)
            renewed=optuna.load_study(study_name='test',storage=url)
            self.assertEqual(renewed.trials[0].state,optuna.trial.TrialState.PRUNED)
            self.assertEqual(renewed.trials[0].intermediate_values,{4096:0.,16384:0.})
