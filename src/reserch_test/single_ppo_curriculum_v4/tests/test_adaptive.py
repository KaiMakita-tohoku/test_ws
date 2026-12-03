import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from generate_bank import activate

activate()
from single_pickplace.adaptive import Schedule, corrected_probabilities, run_adaptive
from single_pickplace.experiment_logs import ExperimentLogs
from single_pickplace.rl.planar_grasp.config import TwistConfig


class AdaptiveTests(unittest.TestCase):
    def test_hysteresis(self):
        s=Schedule()
        s.update(.9,4)
        self.assertEqual(s.level,0)
        s.update(.9,8)
        self.assertEqual(s.level,1)
        s.update(.4,12)
        self.assertEqual(s.support,.35)
        s.update(.2,16)
        self.assertEqual(s.level,1)
        s.update(.2,20)
        self.assertEqual(s.level,0)

    def test_length_correction(self):
        import numpy as np
        p=corrected_probabilities([.15,.85,0,0],[1,20,100,100])
        actual=np.array(p)*[1,20,100,100]
        np.testing.assert_allclose(actual/actual.sum(),[.15,.85,0,0])

    def test_export_after_additional_results(self):
        with TemporaryDirectory() as tmp:
            output=Path(tmp)/'run'
            output.mkdir()
            logs=ExperimentLogs(output)
            logs.export()
            (output/'normal_A_confirmation.json').write_text('{}')
            archive=logs.export()
            with ZipFile(archive) as z:
                self.assertIn('normal_A_confirmation.json',{Path(n).name for n in z.namelist()})

    def test_short_cpu_runner(self):
        bank=json.loads((ROOT.parent/'single_ppo_curriculum_v3/pickup_bank.json').read_text())
        run=next(ROOT.parent.glob('single_ppo_curriculum_v3_*115906*/curriculum/protocol.json'))
        c=TwistConfig(**json.loads(run.read_text())['config'])
        with TemporaryDirectory() as tmp:
            directory=Path(tmp)/'fit'
            _,report=run_adaptive(c,bank,directory,device='cpu',rollouts=2,_test_steps=2,
                settings=dict(minimum_rollouts=1,consecutive=1,interval=1),
                selection_seeds=[20000],confirmation_seeds=[100000])
            self.assertEqual(report['training_timesteps'],256)
            self.assertEqual(report['model_initializations'],1)
            self.assertEqual(report['optimizer_replacements'],0)
            self.assertTrue((directory/'normal_A_confirmation.json').is_file())
