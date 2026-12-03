import sys,json,tempfile,unittest,copy
from pathlib import Path
from dataclasses import replace,asdict
from unittest.mock import patch
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from single_pickplace.mixed_integration import smoke_phases,validate_initial_states,_execute_mixed,run_mixed_curriculum_smoke
from single_pickplace.env import DEFAULT_PHASES,MixedTaskEnv,Phase
from single_pickplace.state import reference_state
from single_pickplace.rl.planar_grasp.config import TwistConfig

class MixedIntegrationTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  torch.set_num_threads(1)
  cls.c=TwistConfig(**json.loads((ROOT/'configs/default_config.json').read_text()))
  sample=json.loads((ROOT/'configs/reference_samples.json').read_text())[0]
  cls.bank=[reference_state(sample,cls.c)]
 def test_fixed_plan_preserves_production(self):
  before=[asdict(p) for p in DEFAULT_PHASES];phases=smoke_phases(DEFAULT_PHASES)
  self.assertEqual([asdict(p) for p in DEFAULT_PHASES],before)
  self.assertEqual(sum(p.max_steps for p in phases),32768)
  self.assertTrue(all(p.max_steps//4096==2 and p.advance_rule=='steps' for p in phases))
  self.assertEqual([p.weights for p in phases],[(1.,0.,0.),(.4,.6,0.),(.3,.4,.3),(.7,.1,.2)])
 def test_initial_validation_cpu_two_seeds_per_kind(self):
  with tempfile.TemporaryDirectory() as d:
   report=validate_initial_states(self.c,self.bank,DEFAULT_PHASES,Path(d)/'initial','cpu',seeds=[81,82])
   self.assertTrue(report['all_generated'])
   rows=[json.loads(s) for s in (Path(d)/'initial/initial_state_samples.jsonl').read_text().splitlines()]
   self.assertEqual(len(rows),6)
   for r in rows:
    self.assertFalse(r['fallback']);self.assertEqual(r['status'],'passed')
    if r['kind']!='A':
     self.assertTrue(r['hold_valid']);self.assertTrue(r['trajectory_valid']);self.assertGreaterEqual(r['time_slack_s'],0.)
     self.assertLessEqual(r['initial_cpu_tensor_observation_max_error'],2e-6)
 def test_cpu_micro_four_phases_no_loading(self):
  from stable_baselines3 import PPO
  # CPU-only plumbing fixture. Public CUDA route never uses these shortened settings.
  cfg=replace(self.c,n_epochs=1,batch_size=64)
  phases=[replace(p,min_steps=0,max_steps=128) for p in smoke_phases(DEFAULT_PHASES)]
  phases[0]=replace(phases[0],max_steps=256)
  with tempfile.TemporaryDirectory() as d,patch.object(PPO,'load',side_effect=AssertionError('No loading')):
   report=_execute_mixed(cfg,self.bank,phases,Path(d)/'mixed','cpu',rollout_steps=2)
   self.assertTrue(report['passed'],report.get('checks'))
   self.assertFalse(report['cuda_verified']);self.assertEqual(len(report['updates']),5)
   self.assertEqual(sum(report['transitions_by_kind'].values()),640)
   self.assertTrue(all(v>0 for v in report['transitions_by_kind'].values()))
   self.assertEqual(report['training']['model_initializations'],1)
   self.assertEqual(report['training']['optimizer_replacements'],0)
   for r in report['updates']:
    self.assertTrue(r['finite_buffer'] and r['finite_weights'] and r['finite_ppo_metrics'])
    self.assertGreater(r['ppo_update_seconds'],0.)
   for name in ('mixed_curriculum_smoke_report.json','rollout_mixture.jsonl','ppo_updates.jsonl','performance.json'):
    self.assertTrue((Path(d)/'mixed'/name).exists())
 def test_public_route_rejects_cpu_before_training(self):
  with patch('single_pickplace.mixed_integration._execute_mixed',side_effect=AssertionError('Must not run')):
   with self.assertRaises(RuntimeError):run_mixed_curriculum_smoke(self.c,self.bank,[],DEFAULT_PHASES,'/unused','cpu')
 def test_witnesses_cpu_plumbing(self):
  from single_pickplace.cuda_validation import compare_witnesses
  a=MixedTaskEnv(self.c,1,'cpu',Phase('a',(1.,0.,0.)),())
  b=MixedTaskEnv(self.c,1,'cpu',Phase('a',(1.,0.,0.)),())
  try:
   r=compare_witnesses(a,b)
   self.assertTrue(r['certification_match']);self.assertTrue(r['certificate_expected_cases'])
   self.assertTrue(r['contact_match']);self.assertTrue(r['contact_expected_cases'])
  finally:a.close();b.close()

 def test_generation_failure_no_fallback_and_partial_report(self):
  from single_pickplace.state import ResetGenerationError
  with tempfile.TemporaryDirectory() as d,patch('single_pickplace.env.relocate',side_effect=ResetGenerationError('forced candidate rejection')):
   report=validate_initial_states(self.c,self.bank,DEFAULT_PHASES,Path(d)/'initial','cpu',seeds=[81])
   self.assertEqual(report['by_kind']['A']['success_rate'],1.)
   self.assertEqual(report['by_kind']['B']['success_rate'],0.)
   self.assertEqual(report['by_kind']['C']['fallbacks'],0)
   self.assertFalse(report['all_generated'])
 def test_training_failure_writes_report(self):
  with tempfile.TemporaryDirectory() as d,patch('single_pickplace.mixed_integration.train',side_effect=RuntimeError('injected failure')):
   path=Path(d)/'mixed'
   with self.assertRaises(RuntimeError):_execute_mixed(self.c,self.bank,smoke_phases(),path,'cpu')
   report=json.loads((path/'mixed_curriculum_smoke_report.json').read_text())
   self.assertEqual(report['status'],'failed');self.assertFalse(report['passed'])

 def test_skipped_unit_validation_never_passes_bundle(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);(root/'cuda_test_results.json').write_text(json.dumps({'status':'skipped'}))
   with patch('single_pickplace.mixed_integration.torch.cuda.is_available',return_value=True),patch('single_pickplace.mixed_integration._execute_mixed',return_value={'passed':True}):
    report=run_mixed_curriculum_smoke(self.c,self.bank,self.bank,DEFAULT_PHASES,root/'mixed','cuda')
   self.assertTrue(report['integration_passed']);self.assertFalse(report['validation_bundle_passed'])
