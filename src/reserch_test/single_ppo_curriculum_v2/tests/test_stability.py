"""Matched budgets/resume plumbing mocked; real CPU PPO only 128 transitions."""
import json,sys,tempfile,unittest,copy
from pathlib import Path
from dataclasses import replace,asdict
from unittest.mock import patch
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))

class StabilityRegression(unittest.TestCase):
 def config(self):
  from single_pickplace.rl.planar_grasp.config import TwistConfig
  return TwistConfig(**json.loads((ROOT/'configs/default_config.json').read_text()))
 def fake_train(self,config,train_bank,validation_bank,phases,directory,**kw):
  directory=Path(directory);directory.mkdir(parents=True)
  seed=kw['seed'];steps=phases[0].max_steps;self.calls.append((config,phases,kw))
  metrics={'normal_pickup_rate':.1,'episodes':1,'episode_return_mean':-1.,'termination_counts':{'pickup_complete':1}}
  report={'seed':seed,'training_timesteps':steps,'model_initializations':1,'optimizer_replacements':0,
          'all_parameters_trainable':True,'initial_weight_hash':'same_'+str(seed),'final_weight_hash':'final','wall_seconds':1.}
  (directory/'training_report.json').write_text(json.dumps(report))
  (directory/'protocol.json').write_text(json.dumps({'config':asdict(replace(config,seed=seed))}))
  (directory/'learning_curve.json').write_text(json.dumps([{'training_timesteps':steps,'optimizer_step':2,'elapsed_training_wall_seconds':1.,'independent_evaluation':{'pickup_probe':{'metrics':metrics,'episodes':[]}}}]))
  for name in ('ppo_updates.jsonl','rollout_mixture.jsonl','stability_updates.jsonl'):(directory/name).write_text('')
  (directory/'best_checkpoints.json').write_text('{}')
  for name in ('latest_single_ppo.zip','best_pickup_probe_single_ppo.zip'):(directory/name).write_bytes(b'mocked checkpoint')
  return object(),report
 def fake_best(self,directory,seeds,**kw):
  output=Path(kw['output_directory']);output.mkdir();data={'metrics':{'normal_pickup_rate':.1}}
  (output/'best_checkpoint_evaluation.json').write_text(json.dumps(data));return data
 def run_study(self,path,**kw):
  from single_pickplace.env import Phase
  from single_pickplace.update_stability import run_update_stability
  return run_update_stability(self.config(),[],[],Phase('p',(1.,0.,0.)),path,training_seeds=[42],steps=128,
      rollout_steps=2,selection_seeds=[80000],holdout_seeds=[90000],show_progress=False,**kw)
 def mocks(self):
  return (patch('single_pickplace.training.train',side_effect=self.fake_train),
          patch('single_pickplace.training.evaluate',return_value={'pickup_probe':{'metrics':{'normal_pickup_rate':.1}}}),
          patch('single_pickplace.best_checkpoint.evaluate_best_checkpoint',side_effect=self.fake_best),
          patch('single_pickplace.stability_analysis.generate_stability_analysis',return_value={'summary':{}}))
 def test_matched_budget_and_seed_split_preserved_and_completed_skipped(self):
  self.calls=[]
  with tempfile.TemporaryDirectory() as d:
   a,b,c,e=self.mocks()
   with a,b,c,e:
    r=self.run_study(Path(d)/'study');self.run_study(Path(d)/'study')
   self.assertEqual(len(self.calls),3)
   self.assertEqual([(x.learning_rate,x.n_epochs,k['target_kl']) for x,p,k in self.calls],[(.0003,10,None),(.0001,3,None),(.0001,3,.01)])
   self.assertTrue(all(k['robots']==64 and p[0].max_steps==128 for x,p,k in self.calls))
   self.assertEqual(len(r['runs']),3);self.assertFalse(r['protocol']['holdout_used_for_selection'])
 def test_incomplete_fit_preserved_and_only_unfinished_restarted(self):
  self.calls=[]
  with tempfile.TemporaryDirectory() as d:
   path=Path(d)/'study';a,b,c,e=self.mocks()
   with a,b,c,e:self.run_study(path)
   interrupted=path/'gentle/seed_42';(interrupted/'run_complete.json').unlink();(interrupted/'fit_complete.json').unlink()
   a,b,c,e=self.mocks()
   with a,b,c,e:self.run_study(path)
   self.assertEqual(len(self.calls),4);self.assertEqual(self.calls[-1][0].n_epochs,3)
   self.assertEqual(len(list((path/'incomplete_preserved').iterdir())),1)
 def test_complete_fit_reuses_only_evaluation_not_training(self):
  self.calls=[]
  with tempfile.TemporaryDirectory() as d:
   path=Path(d)/'study';a,b,c,e=self.mocks()
   with a,b,c,e:self.run_study(path)
   case=path/'gentle/seed_42';(case/'run_complete.json').unlink()
   report=json.loads((case/'training_report.json').read_text());a,b,c,e=self.mocks()
   with a,b,c,e,patch('single_pickplace.stability_study._completed_fit_model',return_value=(object(),report)) as load:
    self.run_study(path)
   self.assertEqual(len(self.calls),3);self.assertEqual(load.call_count,1)
 def test_corrupted_completed_artifact_rejected(self):
  self.calls=[]
  with tempfile.TemporaryDirectory() as d:
   path=Path(d)/'study';a,b,c,e=self.mocks()
   with a,b,c,e:self.run_study(path)
   (path/'baseline/seed_42/latest_single_ppo.zip').write_bytes(b'changed')
   with self.assertRaisesRegex(ValueError,'artifact missing or changed'):self.run_study(path)
 def test_real_epoch_and_kl_observer_restores_methods(self):
  from single_pickplace.env import MixedTaskEnv,Phase
  from single_pickplace.training import make_model
  from single_pickplace.stability_diagnostics import StabilityDiagnostics
  torch.set_num_threads(1)
  cfg=replace(self.config(),duration=.2)
  for kl in (None,1e-12):
   with tempfile.TemporaryDirectory() as d:
    env=MixedTaskEnv(cfg,64,'cpu',Phase('p',(1.,0.,0.)),())
    try:
     model=make_model(env,cfg,42,'cpu',rollout_steps=2,target_kl=kl);observer=StabilityDiagnostics(d)
     model.learn(128,callback=observer);observer.capture();r=observer.update_records[-1]
     self.assertNotIn('train',model.__dict__);self.assertNotIn('get',model.rollout_buffer.__dict__)
     self.assertEqual(r['optimizer_steps'],r['optimizer_steps_cumulative'])
     if kl is None:
      self.assertEqual(r['epochs_entered'],10);self.assertEqual(r['epochs_completed'],10);self.assertEqual(r['optimizer_steps'],20)
      self.assertFalse(r['target_kl_early_stop'])
     else:
      self.assertTrue(r['target_kl_early_stop']);self.assertLess(r['optimizer_steps'],20)
      self.assertEqual(r['minibatches_attempted']-r['optimizer_steps'],1)
     model.save(Path(d)/'probe.zip')
    finally:env.close()
 def test_graphs_raw_csv_and_late_mean(self):
  from single_pickplace.env import Phase
  from single_pickplace.stability_analysis import generate_stability_analysis
  from single_pickplace.stability_study import study_protocol
  from single_pickplace.update_stability import stability_summary
  curve=[{'training_timesteps':i,'independent_evaluation':{'pickup_probe':{'metrics':{'normal_pickup_rate':v}}}} for i,v in [(128,.1),(256,.4),(384,.1),(512,0.)]]
  self.assertAlmostEqual(stability_summary(curve)['late_half_mean_pickup_rate'],(.4+.1)/3)
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);protocol=study_protocol(self.config(),[],[],Phase('p',(1.,0.,0.)),training_seeds=[42],steps=128,rollout_steps=2)
   (root/'protocol.json').write_text(json.dumps(protocol))
   self.calls=[];self.fake_train(self.config(),[],[],[replace(Phase('p',(1.,0.,0.)),min_steps=0,max_steps=128)],root/'baseline/seed_42',seed=42)
   generate_stability_analysis(root)
   self.assertEqual(len(list((root/'analysis').glob('*.png'))),8)
   self.assertEqual(len(list((root/'analysis').glob('*.svg'))),8)
   self.assertTrue((root/'analysis/selection_curve_raw.csv').exists())

 def test_observer_does_not_change_policy_update(self):
  from single_pickplace.env import MixedTaskEnv,Phase
  from single_pickplace.training import make_model,model_hash
  from single_pickplace.stability_diagnostics import StabilityDiagnostics
  torch.set_num_threads(1);cfg=replace(self.config(),duration=.2,n_epochs=1)
  hashes=[]
  for instrumented in (False,True):
   with tempfile.TemporaryDirectory() as d:
    env=MixedTaskEnv(cfg,64,'cpu',Phase('p',(1.,0.,0.)),(),seed=42)
    try:
     model=make_model(env,cfg,42,rollout_steps=2)
     callback=StabilityDiagnostics(d) if instrumented else None
     model.learn(128,callback=callback)
     hashes.append(model_hash(model))
    finally:env.close()
  self.assertEqual(hashes[0],hashes[1])
 def test_protocol_guard_and_auto_selection(self):
  from single_pickplace.env import Phase
  from single_pickplace.stability_study import study_protocol,select_stability_directory
  p=study_protocol(self.config(),[],[],Phase('p',(1.,0.,0.)),training_seeds=[42],steps=128,rollout_steps=2)
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);study=root/'single_ppo_curriculum_v2_saved/ppo_update_stability';study.mkdir(parents=True)
   (study/'protocol.json').write_text(json.dumps(p))
   self.assertEqual(select_stability_directory(p,root/'single_ppo_curriculum_v2_new',search_roots=[root]),study)
   changed={**p,'steps':256}
   with self.assertRaises(ValueError):select_stability_directory(changed,root/'single_ppo_curriculum_v2_new',search_roots=[root])

 def test_regenerated_fixed_bank_fingerprint_is_reproducible(self):
  from single_pickplace.state import reference_state
  from single_pickplace.stability_study import digest
  sample=json.loads((ROOT/'configs/reference_samples.json').read_text())[0]
  self.assertEqual(digest([reference_state(sample,self.config())]),digest([reference_state(sample,self.config())]))
