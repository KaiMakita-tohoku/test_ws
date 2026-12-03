import sys,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
class SeedGuards(unittest.TestCase):
 def config(self):
  from single_pickplace.rl.planar_grasp.config import TwistConfig
  return TwistConfig(**json.loads((ROOT/'configs/default_config.json').read_text()))
 def test_multi_seed_rejects_cross_overlap_before_first_fit(self):
  from single_pickplace.training import multi_seed
  with tempfile.TemporaryDirectory() as directory,patch('single_pickplace.training.train',side_effect=AssertionError('Must not train')):
   with self.assertRaises(ValueError):multi_seed(self.config(),[],[],[],Path(directory)/'run',training_seeds=[42,60000],selection_seeds=[20000],final_seeds=[60000])
 def test_stability_rejects_training_holdout_overlap(self):
  from single_pickplace.update_stability import run_update_stability
  from single_pickplace.env import Phase
  with tempfile.TemporaryDirectory() as directory,patch('single_pickplace.training.train',side_effect=AssertionError('Must not train')):
   with self.assertRaises(ValueError):run_update_stability(self.config(),[],[],Phase('a',(1.,0.,0.)),Path(directory)/'run',training_seeds=[90000],holdout_seeds=[90000])
 def test_optuna_rejects_seed_overlap_and_silent_rounding(self):
  from single_pickplace.reward_search import run_search
  with tempfile.TemporaryDirectory() as directory,patch('single_pickplace.reward_search.train',side_effect=AssertionError('Must not train')):
   with self.assertRaises(ValueError):run_search(self.config(),Path(directory)/'run',training_seeds=[40000],evaluation_seeds=[40000])
   with self.assertRaises(ValueError):run_search(self.config(),Path(directory)/'run',trial_steps=1000,rollout_steps=2)
 def test_best_evaluation_rejects_training_seed_before_loading(self):
  from single_pickplace.best_checkpoint import evaluate_best_checkpoint
  with tempfile.TemporaryDirectory() as directory:
   p=Path(directory);(p/'best_checkpoints.json').write_text(json.dumps({'pickup_probe':{'training_seed':42,'selection_seeds':[20000]}}))
   with self.assertRaises(ValueError):evaluate_best_checkpoint(p,[42])

 def test_automatic_selection_ignores_short_training_artifacts(self):
  from single_pickplace.best_checkpoint import select_checkpoint_directory
  with tempfile.TemporaryDirectory() as directory:
   p=Path(directory)/'single_ppo_curriculum_v2_test'/'short_training';p.mkdir(parents=True)
   (p/'model.zip').write_bytes(b'test')
   (p/'best_checkpoints.json').write_text(json.dumps({'pickup_probe':{'filename':'model.zip'}}))
   (p/'test_only.json').write_text(json.dumps({'test_only':True}))
   with self.assertRaises(FileNotFoundError):select_checkpoint_directory(search_roots=[directory])
