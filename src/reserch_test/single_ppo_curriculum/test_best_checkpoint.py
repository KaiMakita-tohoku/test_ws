"""Best snapshot retention, independent evaluation, and live-state invariants."""
from dataclasses import asdict,replace
from pathlib import Path
from unittest.mock import patch
import hashlib,json,sys,tempfile,unittest
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from single_ppo_curriculum.build_notebook import prepare,audit,DESTINATION
from transport_reuse.bundle import BundleLoader

class BestCheckpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads=torch.get_num_threads();torch.set_num_threads(1)
        s,p,g,t=prepare();cls.loader=BundleLoader(s,p).install()
        from single_pickplace import best_checkpoint,training
        from single_pickplace.env import MixedTaskEnv,Phase
        from single_pickplace.rl.planar_grasp.config import TwistConfig
        cls.b=best_checkpoint;cls.t=training
        cls.config=replace(TwistConfig(**audit(g,t)['default_config']),duration=.2,n_epochs=1,batch_size=2)
        env=MixedTaskEnv(cls.config,1,'cpu',Phase('test',(1.,0.,0.)),())
        try:cls.model=training.make_model(env,cls.config,rollout_steps=2)
        finally:env.close()

    @classmethod
    def tearDownClass(cls):cls.loader.uninstall();torch.set_num_threads(cls.threads)

    def payload(self,score):return {'pickup_probe':{'metrics':{'normal_pickup_rate':score},'episodes':[]}}

    def test_peak_survives_degradation_and_equal_score_without_rollback(self):
        with tempfile.TemporaryDirectory() as directory:
            manager=self.b.BestCheckpoints(directory,[20000],False)
            self.model.num_timesteps=128;manager.update(self.model,self.payload(.05),'Phase1',1)
            with torch.no_grad():self.model.policy.action_net.bias.add_(.01)
            self.model.num_timesteps=256;manager.update(self.model,self.payload(.1),'Phase1',2)
            path=Path(directory)/'best_pickup_probe_single_ppo.zip'
            peak=path.read_bytes();peak_hash=self.t.model_hash(self.model)
            with torch.no_grad():self.model.policy.action_net.bias.add_(.01)
            current_hash=self.t.model_hash(self.model);identity=id(self.model.policy.optimizer)
            self.model.num_timesteps=384;self.assertEqual(manager.update(self.model,self.payload(0.),'Phase1',3),[])
            self.assertEqual(manager.update(self.model,self.payload(.1),'Phase1',3),[])
            self.assertEqual(path.read_bytes(),peak);self.assertEqual(self.t.model_hash(self.model),current_hash)
            self.assertEqual(id(self.model.policy.optimizer),identity)
            self.assertNotEqual(current_hash,peak_hash)
            index=json.loads((Path(directory)/'best_checkpoints.json').read_text())
            self.assertEqual(index['pickup_probe']['training_timesteps'],256)
            self.assertEqual(index['pickup_probe']['score'],.1)
            self.assertEqual(index['pickup_probe']['model_weights_sha256'],peak_hash)
            self.assertTrue(all(p.requires_grad for p in self.model.policy.parameters()))

    def test_pickup_and_full_placement_scores_have_separate_snapshots(self):
        with tempfile.TemporaryDirectory() as directory:
            manager=self.b.BestCheckpoints(directory,[20000],False)
            e={**self.payload(.8),'original_start':{'metrics':{'placement_success_rate':0.,'normal_pickup_rate':.3},'episodes':[]}}
            manager.update(self.model,e,'Phase1',1)
            e={**self.payload(.1),'original_start':{'metrics':{'placement_success_rate':.2,'normal_pickup_rate':.2},'episodes':[]}}
            manager.update(self.model,e,'Phase2',2)
            self.assertEqual(manager.entries['pickup_probe']['score'],.8)
            self.assertEqual(manager.entries['original_start']['score'],.2)
            self.assertTrue(manager.entries['pickup_probe']['pickup_only'])
            self.assertFalse(manager.entries['original_start']['pickup_only'])

    def test_disjoint_seed_evaluation_uses_saved_peak_and_preserves_selection(self):
        from single_pickplace.state import dump
        with tempfile.TemporaryDirectory() as directory:
            manager=self.b.BestCheckpoints(directory,[20000],False)
            manager.update(self.model,self.payload(.1),'Phase1',1)
            dump(Path(directory)/'protocol.json',{'config':asdict(self.config)})
            index=Path(directory)/'best_checkpoints.json';before=index.read_bytes()
            rng=torch.get_rng_state().clone();live=self.t.model_hash(self.model)
            with patch.object(self.model,'learn',side_effect=AssertionError('Evaluation cannot train')):
                result=self.b.evaluate_best_checkpoint(directory,[70000],output_directory=Path(directory)/'heldout')
            self.assertEqual(result['evaluation_robots'],64);self.assertEqual(result['evaluation_seeds'],[70000])
            self.assertEqual(result['checkpoint']['score'],.1)
            self.assertEqual(result['metrics']['normal_pickup_rate'],0.)
            self.assertFalse(result['selection_metadata_updated']);self.assertEqual(index.read_bytes(),before)
            self.assertTrue(torch.equal(rng,torch.get_rng_state()));self.assertEqual(live,self.t.model_hash(self.model))

    def test_overlap_and_missing_historical_checkpoint_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(FileNotFoundError,'復元できません'):
                self.b.evaluate_best_checkpoint(directory,[70000])
            manager=self.b.BestCheckpoints(directory,[20000],False);manager.update(self.model,self.payload(0.),'Phase1',0)
            self.assertFalse(manager.entries['pickup_probe']['positive_validation_success'])
            with self.assertRaises(ValueError):self.b.evaluate_best_checkpoint(directory,[20000])
            with self.assertRaises(ValueError):self.b.evaluate_best_checkpoint(directory,[70000],excluded_seeds=[70000])

    def test_optuna_can_score_best_or_final_explicitly(self):
        from single_pickplace.reward_search import _score
        report={'best_checkpoints':{'pickup_probe':{'score':.1}},
            'phases':[{'independent_evaluation':{'pickup_probe':{'metrics':{'normal_pickup_rate':0.}}}}]}
        self.assertEqual(_score(report,'pickup','best'),.1);self.assertEqual(_score(report,'pickup','final'),0.)

    def test_training_retains_peak_and_latest_without_loading_or_resetting_optimizer(self):
        from stable_baselines3 import PPO
        from single_pickplace.env import Phase
        cfg=replace(self.config,batch_size=64)
        phase=Phase('retention',(1.,0.,0.),pickup_only=True,min_steps=0,max_steps=256,advance_rule='steps')
        with tempfile.TemporaryDirectory() as directory:
            run=Path(directory)/'run'
            with (patch.object(PPO,'load',side_effect=AssertionError('Training cannot roll back to best')),
                  patch.object(self.t,'evaluate',side_effect=[self.payload(.1),self.payload(0.)]),
                  patch.object(self.t,'make_model',wraps=self.t.make_model) as constructor):
                model,report=self.t.train(cfg,[],[],[phase],run,robots=64,rollout_steps=2,eval_updates=1,
                    selection_seeds=[20000],evaluation_mode='pickup_only',show_progress=False)
            self.assertEqual(constructor.call_count,1);self.assertEqual(model.num_timesteps,256)
            diagnostics=[json.loads(line) for line in (run/'ppo_updates.jsonl').read_text().splitlines()]
            self.assertEqual([r['training_timesteps'] for r in diagnostics],[128,256])
            for row in diagnostics:
                for key in ('train/approx_kl','train/clip_fraction','train/entropy_loss','train/value_loss','train/explained_variance'):
                    self.assertIn(key,row['metrics'])
            self.assertEqual(report['optimizer_replacements'],0)
            best=PPO.load(run/'best_pickup_probe_single_ppo.zip',device='cpu')
            latest=PPO.load(run/'latest_single_ppo.zip',device='cpu')
            self.assertEqual(best.num_timesteps,128);self.assertEqual(latest.num_timesteps,256)
            self.assertGreater(self.t.optimizer_steps(latest),self.t.optimizer_steps(best))
            self.assertEqual(report['best_checkpoints']['pickup_probe']['score'],.1)
            self.assertEqual(self.t.model_hash(best),report['best_checkpoints']['pickup_probe']['model_weights_sha256'])
            self.assertEqual(self.t.model_hash(latest),self.t.model_hash(model))

    def test_directory_selection_prefers_current_run_then_latest_valid_task(self):
        import os
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            def make(name,kind,mtime):
                directory=root/name;directory.mkdir(parents=True)
                (directory/'model.zip').write_bytes(b'test')
                index=directory/'best_checkpoints.json'
                index.write_text(json.dumps({kind:{'filename':'model.zip'}}))
                os.utime(index,ns=(mtime,mtime))
                return directory
            older=make('single_ppo_curriculum_old/seed_42','pickup_probe',100)
            newer=make('single_ppo_curriculum_new/trial_0001/seed_42','pickup_probe',200)
            wrong=make('single_ppo_curriculum_newest/seed_42','original_start',300)
            select=self.b.select_checkpoint_directory
            self.assertEqual(select(search_roots=[root]),newer)
            self.assertEqual(select(preferred=[wrong,older],search_roots=[root]),older)
            self.assertEqual(select(explicit=older,preferred=[newer]),older)
            self.assertEqual(select(kind='original_start',search_roots=[root]),wrong)
            with self.assertRaises(FileNotFoundError):select(explicit=wrong,search_roots=[root])
            (newer/'model.zip').unlink()
            self.assertEqual(select(search_roots=[root]),older)
            with self.assertRaises(FileNotFoundError):select(kind='B',search_roots=[root])

    def test_gentle_ppo_is_fresh_and_all_parameters_trainable(self):
        from single_pickplace.env import MixedTaskEnv,Phase
        from single_pickplace.update_stability import stability_summary
        cfg=replace(self.config,learning_rate=.0001,n_epochs=3)
        env=MixedTaskEnv(cfg,64,'cpu',Phase('test',(1.,0.,0.)),())
        try:
            model=self.t.make_model(env,cfg,42,rollout_steps=2,target_kl=.01)
            baseline=self.t.make_model(env,replace(cfg,learning_rate=.0003,n_epochs=10),42,rollout_steps=2)
            self.assertEqual(self.t.model_hash(model),self.t.model_hash(baseline))
            self.assertEqual(model.target_kl,.01);self.assertEqual(model.n_epochs,3)
            self.assertEqual(model.learning_rate,.0001);self.t.assert_trainable(model)
        finally:env.close()
        curve=[{'training_timesteps':i,'independent_evaluation':self.payload(score)} for i,score in enumerate([0.,.25,.1])]
        summary=stability_summary(curve)
        self.assertAlmostEqual(summary['peak_to_final_drop'],.15)
        self.assertEqual(summary['best_timestep'],1)

    def test_notebook_evaluation_is_opt_in(self):
        nb=json.loads(DESTINATION.read_text());code='\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code')
        self.assertIn('RUN_BEST_CHECKPOINT_EVALUATION=False',code)
        self.assertIn('BEST_EVAL_SEEDS=list(range(70000,70020))',code)
        self.assertIn("OPTUNA_CHECKPOINT_SELECTION='best'",code)

if __name__=='__main__':unittest.main()
