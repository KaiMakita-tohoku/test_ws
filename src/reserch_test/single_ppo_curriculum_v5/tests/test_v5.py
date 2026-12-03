import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from bootstrap import activate

activate()
from single_pickplace.v5 import Mastery, Settings, check_groups, run_fine, step_bin
from single_pickplace.rl.planar_grasp.config import TwistConfig


class FineTests(unittest.TestCase):
    def test_boundaries(self):
        self.assertEqual([step_bin(x) for x in (1,2,3,4,5,8,9,16,17,32,33)],
            ['1','2','3-4','3-4','5-8','5-8','9-16','9-16','17-32','17-32','33+'])

    def test_mastery_and_lane_rehearsal(self):
        m=Mastery(('1','2','3-4','A3'),Settings())
        m.review({'1':.8},4)
        m.review({'1':.8},8)
        self.assertEqual(m.current,'2')
        self.assertEqual(m.mastered,['1'])
        self.assertEqual(m.lanes().count('A3'),8)
        m.review({'1':.1,'2':0},12)
        m.review({'1':.1,'2':0},16)
        self.assertEqual(m.current,'2')
        self.assertEqual(m.lanes().count('1'),16)
        self.assertEqual(len(m.lanes()),64)

    def test_guard_and_groups(self):
        bank=json.loads((ROOT/'fine_bank.json').read_text())
        check_groups(bank)
        with self.assertRaisesRegex(ValueError,'Smoke settings'):
            run_fine(TwistConfig(),bank,'unused',device='cpu',settings=Settings(minimum_rollouts=1))
        bank['eval']['1'].append(bank['train']['1'][0])
        with self.assertRaisesRegex(ValueError,'groups overlap'):
            check_groups(bank)

    def test_real_short_training(self):
        bank=json.loads((ROOT/'fine_bank.json').read_text())
        data=next(ROOT.parent.glob('single_ppo_curriculum_v4_*192845*/adaptive_*/protocol.json'))
        c=TwistConfig(**json.loads(data.read_text())['config'])
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'smoke'
            _,report=run_fine(c,bank,path,device='cpu',smoke=True,_test_steps=2,_rollouts=2,
                selection_seeds=[20000],confirm_seeds=[100000],
                settings=Settings(minimum_rollouts=1,consecutive=1,target_interval=1,
                                  mastered_interval=2,normal_interval=2,full_interval=16))
            self.assertEqual(report['training_timesteps'],256)
            self.assertEqual(report['model_initializations'],1)
            self.assertEqual(report['optimizer_replacements'],0)
            self.assertTrue((path/'normal_A_confirmation.json').is_file())
            self.assertEqual(len((path/'fine_decisions.jsonl').read_text().splitlines()),2)
