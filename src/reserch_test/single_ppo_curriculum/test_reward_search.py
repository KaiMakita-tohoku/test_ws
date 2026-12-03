"""Optuna plumbing with mock objectives and one 128-transition PPO check."""
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
import json,sys,tempfile,unittest
import numpy as np
import optuna

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from single_ppo_curriculum.build_notebook import prepare,audit,DESTINATION
from transport_reuse.bundle import BundleLoader

class RewardSearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.threads=torch.get_num_threads();torch.set_num_threads(1)
        sources,packages,g,t=prepare();cls.loader=BundleLoader(sources,packages).install()
        from single_pickplace import reward_search,training
        from single_pickplace.rl.planar_grasp.config import TwistConfig
        cls.s=reward_search;cls.t=training;cls.config=TwistConfig(**audit(g,t)['default_config'])
        optuna.logging.set_verbosity(optuna.logging.WARNING)

    @classmethod
    def tearDownClass(cls):
        import torch
        cls.loader.uninstall();torch.set_num_threads(cls.threads)

    def fake_train(self,config,train_bank,validation_bank,phases,directory,**kwargs):
        Path(directory).mkdir(parents=True,exist_ok=False)
        score=.1 if config.reward_heading==2. else .4
        e={'pickup_probe':{'metrics':{'normal_pickup_rate':score},'episodes':[]},
           'original_start':{'metrics':{'placement_success_rate':score},'episodes':[]}}
        steps=sum(p.max_steps for p in phases)
        Path(directory,'mock_score.json').write_text(json.dumps({'score':score}))
        if kwargs.get('evaluation_hook'):kwargs['evaluation_hook']({'training_timesteps':steps,'independent_evaluation':e},None)
        return None,{'training_timesteps':steps,'phases':[{'independent_evaluation':e}],
            'best_checkpoints':{kind:{'score':score} for kind in ('pickup_probe','original_start')}}

    def search(self,directory,**kwargs):
        return self.s.run_search(self.config,directory,n_trials=kwargs.pop('n_trials',2),trial_steps=128,
            training_seeds=kwargs.pop('training_seeds',(42,)),evaluation_seeds=[40000],
            space={'reward_heading':(0.,6.,False)},rollout_steps=2,eval_updates=1,show_progress=False,**kwargs)

    def test_baseline_first_independent_objective_and_signs(self):
        with tempfile.TemporaryDirectory() as directory,patch.object(self.s,'train',side_effect=self.fake_train) as train:
            r=self.search(directory,training_seeds=(42,142))
            self.assertTrue(r['trials'][0]['baseline']);self.assertEqual(r['trials'][0]['params']['reward_heading'],2.)
            self.assertEqual(r['baseline_score'],.1);self.assertEqual(r['best_score'],.4)
            self.assertEqual(train.call_count,4)
            self.assertTrue(all(call.kwargs['robots']==64 for call in train.call_args_list))
            self.assertTrue(all(call.kwargs['evaluation_mode']=='pickup_only' for call in train.call_args_list))
            self.assertTrue(all(call.args[3][0].weights==(1.,0.,0.) for call in train.call_args_list))
            self.assertTrue(Path(directory,'study.sqlite3').exists());self.assertTrue(Path(directory,'trials.csv').exists())
            cfg,adopted=self.s.select_config(self.config,r)
            self.assertTrue(adopted);self.assertEqual(cfg.minimum_grasp_speed,.2)
            self.assertEqual(cfg.reward_heading,r['best_params']['reward_heading'])
            self.assertEqual(self.s.apply_params(self.config,{'reward_failure':3.}).reward_failure,-3.)
            with self.assertRaises(ValueError):self.s.apply_params(self.config,{'minimum_grasp_speed':.1})

    def test_zero_success_never_arbitrarily_changes_weights_or_prunes(self):
        def zero(config,train_bank,validation_bank,phases,directory,**kwargs):
            model,report=self.fake_train(config,train_bank,validation_bank,phases,directory,
                **{k:v for k,v in kwargs.items() if k!='evaluation_hook'})
            e={'pickup_probe':{'metrics':{'normal_pickup_rate':0.},'episodes':[]}}
            report['phases'][-1]['independent_evaluation']=e
            report['best_checkpoints']={'pickup_probe':{'score':0.}}
            if kwargs.get('evaluation_hook'):kwargs['evaluation_hook']({'training_timesteps':128,'independent_evaluation':e},None)
            return model,report
        with tempfile.TemporaryDirectory() as directory,patch.object(self.s,'train',side_effect=zero),patch.object(optuna.trial.Trial,'should_prune',side_effect=AssertionError('All-zero search must not prune')):
            report=self.search(directory,n_trials=4,pruning=True,pruning_min_steps=128)
            self.assertTrue(report['all_completed_zero']);self.assertFalse(report['improved_over_baseline'])
            cfg,adopted=self.s.select_config(self.config,report)
            self.assertIs(cfg,self.config);self.assertFalse(adopted)

    def test_resume_adds_trials_and_rejects_incompatible_budget(self):
        with tempfile.TemporaryDirectory() as directory,patch.object(self.s,'train',side_effect=self.fake_train):
            self.search(directory);resumed=self.search(directory,n_trials=1)
            self.assertEqual(len(resumed['trials']),3)
            self.assertEqual(sum(t['baseline'] for t in resumed['trials']),1)
            self.assertNotEqual(resumed['trials'][1]['params'],resumed['trials'][2]['params'])
            with self.assertRaisesRegex(ValueError,'protocol/source changed'):
                self.s.run_search(self.config,directory,trial_steps=256,rollout_steps=2,evaluation_seeds=[40000],
                    space={'reward_heading':(0.,6.,False)},eval_updates=1)

    def test_safety_seed_and_range_guards_run_before_learning(self):
        with tempfile.TemporaryDirectory() as directory,patch.object(self.s,'train',side_effect=AssertionError('Must validate before learning')):
            for kwargs in ({'robots':4},{'evaluation_seeds':[60000]}, {'space':{'minimum_grasp_speed':(.1,.3,False)}},
                           {'space':{'reward_transport':(1.,30.,True)}}, {'space':{'reward_heading':(3.,6.,False)}}):
                with self.assertRaises(ValueError):self.s.run_search(self.config,Path(directory)/'bad',**kwargs)

    def test_placement_mode_tunes_transport_with_one_curriculum_budget(self):
        with tempfile.TemporaryDirectory() as directory,patch.object(self.s,'train',side_effect=self.fake_train) as trainer:
            report=self.s.run_search(self.config,directory,[{'seed':1003}],[{'seed':1006}],objective='placement',
                n_trials=2,trial_steps=512,rollout_steps=2,eval_updates=1,evaluation_seeds=[40000],
                space={'reward_transport':(1.,30.,True)},show_progress=False)
            self.assertEqual(report['baseline_score'],.1)
            for call in trainer.call_args_list:
                self.assertEqual(call.kwargs['evaluation_mode'],'curriculum')
                self.assertEqual(len(call.args[3]),4)
                self.assertEqual(sum(phase.max_steps for phase in call.args[3]),512)
                self.assertEqual(call.args[0].minimum_grasp_speed,.2)
                self.assertEqual(call.args[0].reward_heading,self.config.reward_heading)

    def test_confirmation_uses_new_seeds_and_controls_adoption(self):
        def heldout(directory,seeds,*args,**kwargs):
            score=json.loads(Path(directory,'mock_score.json').read_text())['score']
            return {'metrics':{'normal_pickup_rate':score}}
        with (tempfile.TemporaryDirectory() as directory,patch.object(self.s,'train',side_effect=self.fake_train) as trainer,
              patch.object(self.s,'evaluate_best_checkpoint',side_effect=heldout) as evaluation):
            report=self.search(Path(directory)/'search')
            confirmed=self.s.confirm_candidates(self.config,report,Path(directory)/'confirm',
                training_seeds=(142,242),evaluation_seeds=[50000],top_k=1,show_progress=False)
            self.assertTrue(confirmed['improved_over_baseline']);self.assertTrue(confirmed['multiple_seed_validation'])
            self.assertEqual([c.kwargs['seed'] for c in trainer.call_args_list[-4:]],[142,242,142,242])
            self.assertTrue(all(call.kwargs['selection_seeds']==[40000] for call in trainer.call_args_list[-4:]))
            self.assertTrue(all(call.args[1]==[50000] for call in evaluation.call_args_list))
            self.assertFalse(confirmed['holdout_used_for_checkpoint_selection'])
            with self.assertRaises(ValueError):self.s.confirm_candidates(self.config,report,Path(directory)/'overlap',evaluation_seeds=[40000])
            changed={**report,'protocol':{**report['protocol'],'runtime_sha256':'different'}}
            with self.assertRaises(ValueError):self.s.confirm_candidates(self.config,changed,Path(directory)/'changed_source')
            cfg,adopted=self.s.select_config(self.config,report,{'improved_over_baseline':False})
            self.assertIs(cfg,self.config);self.assertFalse(adopted)

    def test_pruning_waits_for_completed_positive_startup_trials(self):
        calls=[]
        def candidate(config,train_bank,validation_bank,phases,directory,**kwargs):
            calls.append(config);score=.5 if len(calls)<=3 else 0.
            Path(directory).mkdir(parents=True,exist_ok=False)
            e={'pickup_probe':{'metrics':{'normal_pickup_rate':score},'episodes':[]}}
            kwargs['evaluation_hook']({'training_timesteps':128,'independent_evaluation':e},None)
            return None,{'training_timesteps':128,'phases':[{'independent_evaluation':e}],
                'best_checkpoints':{'pickup_probe':{'score':score}}}
        with tempfile.TemporaryDirectory() as directory,patch.object(self.s,'train',side_effect=candidate):
            report=self.search(directory,n_trials=4,pruning=True,pruning_min_steps=128)
            self.assertEqual([r['state'] for r in report['trials']],['COMPLETE','COMPLETE','COMPLETE','PRUNED'])
            self.assertTrue(report['trials'][0]['baseline'])

    def test_actual_one_trial_constructs_fresh_trainable_ppo_without_loading_weights(self):
        from stable_baselines3 import PPO
        cfg=replace(self.config,n_epochs=1,batch_size=64)
        evaluation={'pickup_probe':{'metrics':{'normal_pickup_rate':0.},'episodes':[]}}
        with (tempfile.TemporaryDirectory() as directory,
              patch.object(PPO,'load',side_effect=AssertionError('No policy loading in search')),
              patch.object(self.t,'evaluate',return_value=evaluation),
              patch.object(self.t,'make_model',wraps=self.t.make_model) as constructor):
            report=self.s.run_search(cfg,directory,n_trials=1,trial_steps=128,rollout_steps=2,eval_updates=1,
                training_seeds=[42],evaluation_seeds=[40000],space={'reward_heading':(0.,6.,False)},show_progress=False)
            self.assertEqual(constructor.call_count,1)
            training=json.loads((Path(directory)/'trial_0000/seed_42/training_report.json').read_text())
            self.assertEqual(training['training_timesteps'],128);self.assertTrue(training['all_parameters_trainable'])
            self.assertEqual(training['model_initializations'],1);self.assertFalse(training['pretrained_weights_used'])
            self.assertFalse(report['improved_over_baseline'])

    def test_notebook_keeps_search_opt_in(self):
        nb=json.loads(DESTINATION.read_text());code='\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code')
        self.assertIn('RUN_OPTUNA=False',code);self.assertNotIn('assert not RUN_OPTUNA',code)
        self.assertIn('RUN_OPTUNA_CONFIRMATION=False',code);self.assertIn('OPTUNA_PRUNING=False',code)
        self.assertIn('single_pickplace.reward_search',code)

if __name__=='__main__':unittest.main()
