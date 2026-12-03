import json,sys,tempfile,unittest
from pathlib import Path
from dataclasses import replace
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
class StabilityRegression(unittest.TestCase):
 def test_matched_budget_and_seed_split_preserved(self):
  from single_pickplace.rl.planar_grasp.config import TwistConfig
  from single_pickplace.env import Phase
  from single_pickplace.update_stability import run_update_stability
  c=TwistConfig(**json.loads((ROOT/'configs/default_config.json').read_text()))
  calls=[]
  def fake_train(config,train_bank,validation_bank,phases,directory,**kw):
   Path(directory).mkdir(parents=True)
   (Path(directory)/'learning_curve.json').write_text(json.dumps([{'training_timesteps':128,'independent_evaluation':{'pickup_probe':{'metrics':{'normal_pickup_rate':.1}}}}]))
   calls.append((config,phases,kw));return object(),{'initial_weight_hash':'same'}
  with tempfile.TemporaryDirectory() as directory,patch('single_pickplace.training.train',side_effect=fake_train),patch('single_pickplace.training.evaluate',return_value={'pickup_probe':{'metrics':{'normal_pickup_rate':.1}}}),patch('single_pickplace.best_checkpoint.evaluate_best_checkpoint',return_value={'metrics':{'normal_pickup_rate':.1}}):
   r=run_update_stability(c,[],[],Phase('p',(1.,0.,0.)),Path(directory)/'compare',training_seeds=[42],steps=128,rollout_steps=2,selection_seeds=[80000],holdout_seeds=[90000],show_progress=False)
  self.assertEqual([(x.learning_rate,x.n_epochs,k['target_kl']) for x,p,k in calls],[(.0003,10,None),(.0001,3,None),(.0001,3,.01)])
  self.assertTrue(all(k['robots']==64 and p[0].max_steps==128 for x,p,k in calls))
  self.assertEqual(len(r['runs']),3);self.assertFalse(r['protocol']['holdout_used_for_selection'])
