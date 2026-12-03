import json,sys,tempfile,unittest,zipfile
from pathlib import Path
from unittest.mock import patch
from dataclasses import replace
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from single_pickplace import experiment_logs as logs

class ExperimentLogTests(unittest.TestCase):
 def tearDown(self):logs._ACTIVE=None
 def test_failure_keeps_partial_log_and_zip(self):
  with tempfile.TemporaryDirectory() as d:
   session=logs.start_experiment(Path(d)/'run')
   @logs.recorded('failure_test')
   def fail():
    logs.emit('reset_attempt',requested_kind='B',attempt=1)
    logs.emit('reset_failure',requested_kind='B',status='failed',reason='known geometry')
    logs.emit('initial_reset',requested_kind='B',actual_kind='A',remaining_time_s=45.,fallback=True)
    raise RuntimeError('deliberate test failure')
   with self.assertRaisesRegex(RuntimeError,'deliberate'):fail()
   self.assertTrue(session.archive.exists())
   with zipfile.ZipFile(session.archive) as z:
    self.assertIn('experiment_logs/runtime.json',z.namelist())
    events=z.read('experiment_logs/events.jsonl').decode();self.assertIn('stage_failed',events)
   summary=json.loads((session.logs/'reset_summary.json').read_text())
   self.assertEqual(summary['by_requested_kind']['B']['fallback_rate'],1.)
   self.assertEqual(summary['by_requested_kind']['B']['failure_reasons']['known geometry'],1)
 def test_error_maxima_and_tests_are_saved(self):
  with tempfile.TemporaryDirectory() as d:
   session=logs.start_experiment(Path(d)/'run')
   logs.emit('test_result',test_id='CUDA.test',status='skipped',reason='no hardware')
   logs.emit('cpu_gpu_error',state_max_errors={'pose':1e-10},observation_max_abs_error=1e-7,reward_max_abs_error=2e-7)
   logs.emit('cpu_gpu_error',state_max_errors={'pose':2e-10},observation_max_abs_error=0.,reward_max_abs_error=1e-7)
   session.export()
   errors=json.loads((session.logs/'cpu_gpu_errors.json').read_text())
   self.assertEqual(errors['maximum_errors']['state_pose'],2e-10)
   self.assertEqual(json.loads((session.logs/'test_results.json').read_text())['results'][0]['status'],'skipped')
 def test_logging_does_not_change_rng(self):
  import torch,numpy as np,random
  from single_pickplace.training import rng_snapshot,rng_restore
  with tempfile.TemporaryDirectory() as d:
   before=rng_snapshot();session=logs.start_experiment(Path(d)/'run');session.export();after=rng_snapshot()
   self.assertEqual(before[0],after[0]);self.assertTrue(np.array_equal(before[1][1],after[1][1]));self.assertTrue(torch.equal(before[2],after[2]))
 def test_phase_and_ppo_logs_are_persisted(self):
  import torch
  from single_pickplace.rl.planar_grasp.config import TwistConfig
  from single_pickplace.functional_checks import short_training_check
  torch.set_num_threads(1)
  c=TwistConfig(**json.loads((ROOT/'configs/default_config.json').read_text()))
  with tempfile.TemporaryDirectory() as d:
   session=logs.start_experiment(Path(d)/'run')
   result=short_training_check(c,[],session.root/'short','cpu')
   rows=[json.loads(x) for x in (session.root/'short/phase_continuity.jsonl').read_text().splitlines()]
   enter=[x for x in rows if x['event']=='phase_enter'];self.assertEqual(len(enter),2)
   self.assertTrue(all(x['unchanged_across_boundary'] for x in enter))
   self.assertEqual(enter[0]['before']['model_id'],enter[1]['before']['model_id'])
   self.assertGreater(enter[1]['before']['optimizer_steps'],enter[0]['before']['optimizer_steps'])
   self.assertTrue((session.root/'short/ppo_updates.jsonl').exists());self.assertTrue(session.archive.exists())
   self.assertEqual(result['training_timesteps'],256)
 def test_individual_unittest_results_are_serialized(self):
  import io
  class Cases(unittest.TestCase):
   def test_pass(self):pass
   @unittest.skip('deliberate skip')
   def test_skip(self):pass
   def test_fail(self):self.fail('deliberate failure')
  with tempfile.TemporaryDirectory() as d:
   session=logs.start_experiment(Path(d)/'run')
   result=unittest.TextTestRunner(stream=io.StringIO(),resultclass=logs.JsonTestResult).run(unittest.defaultTestLoader.loadTestsFromTestCase(Cases))
   self.assertFalse(result.wasSuccessful());session.export()
   rows=json.loads((session.logs/'test_results.json').read_text())['results']
   self.assertEqual(sorted(r['status'] for r in rows),['failed','passed','skipped'])
