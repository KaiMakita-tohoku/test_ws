"""Bounded CPU functional tests; no long learning or evaluation campaign."""
from dataclasses import replace
from pathlib import Path
import copy,json,sys,tempfile,unittest
from unittest.mock import patch
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from single_ppo_curriculum.build_notebook import prepare,audit,references,GRASP,TRANSPORT,RUN,DESTINATION
from transport_reuse.bundle import BundleLoader,sha256

class CurriculumTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.saved_threads=torch.get_num_threads();torch.set_num_threads(1)
        cls.hashes={p:sha256(p) for p in (GRASP,TRANSPORT,RUN/'fresh_training/best_model.zip')}
        sources,packages,g,t=prepare();cls.sources=sources;cls.report=audit(g,t)
        cls.loader=BundleLoader(sources,packages).install()
        from single_pickplace import state,env,training
        from single_pickplace.rl.planar_grasp.config import TwistConfig
        cls.s=state;cls.e=env;cls.t=training;cls.config=TwistConfig(**cls.report['default_config'])
        cls.bank=[state.reference_state(sample,cls.config) for sample in references()]

    @classmethod
    def tearDownClass(cls):
        for path,digest in cls.hashes.items():
            if sha256(path)!=digest:raise AssertionError('Original file changed: '+str(path))
        cls.loader.uninstall();torch.set_num_threads(cls.saved_threads)

    def make_env(self,kind='A',robots=4,**kwargs):
        phase=self.e.Phase('test',tuple(float(k==kind) for k in ('A','B','C')))
        return self.e.MixedTaskEnv(self.config,robots,'cpu',phase,self.bank,seed=72,**kwargs)

    def test_original_conditions_and_risk_audit(self):
        self.assertTrue(all(self.report['unchanged_core_modules'].values()))
        self.assertEqual(self.config.minimum_grasp_speed,.2)
        self.assertEqual(self.config.initial_arm,[0.,0.,0.])
        self.assertEqual(self.config.arm_jitter,[0.,0.,0.])
        self.assertFalse(self.config.allow_reverse)
        self.assertEqual(self.config.reward_pickup,30.)
        self.assertIn('reward_pickup',self.report['config_differences'])
        self.assertEqual(self.report['config_differences']['duration'],{'grasp':15.,'transport':45.})

    def test_six_reference_states_have_consistent_original_audit_and_continuation(self):
        from single_pickplace.rl.planar_grasp.env import PlanarGraspEnv
        self.assertEqual(len(self.bank),6)
        for state in self.bank:
            env=PlanarGraspEnv(self.config)
            try:
                self.s.restore(env,state);self.assertTrue(self.s.validate_hold(env,state,sweep=.02))
                self.assertGreaterEqual(env.grasp_speed,.2)
                self.assertTrue(env.arm.certify(env.arm.plan)[0])
                np.testing.assert_array_equal(env.arm.qd,state['arm']['qd'])
                np.testing.assert_array_equal(env.gripper.attached_relative,state['gripper']['attached_relative'])
                self.assertEqual(env.drive.speed,state['drive']['speed'])
                self.assertGreater(env.last_object_speed,0.)
            finally:env.close()

    def test_invalid_hold_and_speed_are_rejected(self):
        from single_pickplace.rl.planar_grasp.env import PlanarGraspEnv
        for change in ('speed','penetration','relative','plan'):
            state=copy.deepcopy(self.bank[0])
            if change=='speed':state['grasp_speed']=.199
            elif change=='penetration':state['gripper']['penetration']={'part':'left'}
            elif change=='relative':state['gripper']['attached_relative'][0]+=.2
            else:state['plan']['coeff'][0][0]+=.01
            env=PlanarGraspEnv(self.config)
            try:
                with self.assertRaises((ValueError,AssertionError)):self.s.restore(env,state)
            finally:env.close()

    def test_rigid_object_goal_curriculum_preserves_dynamic_state(self):
        from single_pickplace.rl.planar_grasp.transport_task import goal_state
        for distance in (.3,.7,1.5,None):
            original=self.bank[0];state=self.s.relocate(original,self.config,distance,np.random.default_rng(42))
            self.assertEqual(state['drive']['speed'],original['drive']['speed'])
            self.assertEqual(state['drive']['yaw_rate'],original['drive']['yaw_rate'])
            self.assertEqual(state['drive']['time'],original['drive']['time'])
            self.assertEqual(state['reference'],original['reference'])
            self.assertEqual(state['gripper']['attached_relative'],original['gripper']['attached_relative'])
            if distance is None:self.assertEqual(state['drive']['base_pose'],original['drive']['base_pose'])
            else:self.assertAlmostEqual(goal_state(self.config,np.array(state['object_xy']),state['object_yaw'])[0],distance,places=7)

    def test_all_phases_keep_64_shared_spaces_and_configured_mixtures(self):
        env=self.e.MixedTaskEnv(self.config,64,'cpu',self.e.DEFAULT_PHASES[0],self.bank,seed=11)
        try:
            for phase in self.e.DEFAULT_PHASES:
                env.configure_phase(phase);obs=env.reset()
                self.assertEqual(obs.shape,(64,97));self.assertEqual(env.action_space.shape,(5,))
                self.assertTrue(np.isfinite(obs).all())
                self.assertTrue(np.all(obs[:,-1]==float(phase.pickup_only)))
                for kind,expected in zip(('A','B','C'),phase.weights):
                    fraction=float(np.mean(env.reset_kinds==kind))
                    self.assertLessEqual(abs(fraction-expected),.2)
                    if expected==0:self.assertEqual(fraction,0.)
                held=env.initially_held
                self.assertTrue(bool(env.carrying[held].all()))
                self.assertTrue(bool((env.velocity[held,0]>=.2).all()))
        finally:env.close()

    def test_held_resets_do_not_pay_pickup_again_and_continue(self):
        env=self.make_env('B')
        try:
            action=env.previous_action.cpu().numpy()
            _,_,done,infos=env.step(action)
            self.assertFalse(done.any())
            self.assertTrue(all(info['reward_components']['pickup']==0 for info in infos))
            self.assertTrue(all(info['reward_components']['heading']==0 for info in infos))
            self.assertTrue(all(info['pickup_success'] and not info['normal_pickup_new'] for info in infos))
            self.assertTrue(all(not info['success'] for info in infos))
            self.assertTrue(all('transport' in info['reward_components'] for info in infos))
        finally:env.close()

    def test_legacy_numeric_trace_retains_original_capture_rule_and_continuation(self):
        from single_ppo_curriculum.diagnose_projection import original_projection_methods
        from single_pickplace.rl.planar_grasp.twist_arm import TwistArm
        legacy_prepare,legacy_finish=original_projection_methods()
        # Old commands are checked under their original endpoint projection;
        # the new projection is exercised by controlled real-entry tests below.
        with patch.object(TwistArm,'prepare_replan',legacy_prepare),patch.object(TwistArm,'finish_replan',legacy_finish):
            # Replay commands derived from an archived trace, without reading any
            # policy. This checks the original grasp audit in the new task itself.
            trace=json.loads((RUN/'trained_policy_20/episode_003_trace.json').read_text())
            commands=[trace[i] for i in range(1,len(trace),5)]
            for pickup_only in (True,False):
                phase=self.e.Phase('replay',(1.,0.,0.),pickup_only=pickup_only)
                env=self.e.MixedTaskEnv(self.config,1,'cpu',phase,(),seed=3,collect=True,auto_reset=False)
                try:
                    env._reset_indices([0],[1003])
                    for row in commands:
                        lower=env.lower.cpu().numpy();upper=env.upper.cpu().numpy()
                        action=np.r_[2*row['v']/self.config.max_speed-1,row['omega']/self.config.max_yaw_rate,
                          2*(np.array(row['joint_target'])-lower)/(upper-lower)-1][None,:].astype(np.float32)
                        _,_,done,infos=env.step(action)
                        if infos[0]['pickup_success'] or done[0]:break
                    info=infos[0]
                    self.assertTrue(info['normal_pickup_new']);self.assertIsNone(info['finger_penetration'])
                    self.assertGreaterEqual(info['grasp_speed_m_s'],.2)
                    self.assertIsNotNone(info['pre_grasp_lateral_m'])
                    self.assertIsNotNone(info['pre_contact_heading_error_rad'])
                    self.assertEqual(info['reward_components']['pickup'],30.)
                    self.assertEqual(len(env.bank),1)
                    self.assertEqual(env.bank[0]['origin'],'current_single_policy')
                    self.assertFalse(info['placed']);self.assertFalse(info['success'])
                    self.assertEqual(bool(done[0]),pickup_only)
                    if pickup_only:self.assertEqual(info['reason'],'pickup_complete')
                    else:
                        self.assertEqual(info['reason'],'running')
                        action[:,0]=-1
                        _,_,_,next_infos=env.step(action)
                        self.assertEqual(next_infos[0]['reward_components']['pickup'],0.)
                        self.assertEqual(next_infos[0]['reward_components']['heading'],0.)
                        self.assertTrue(next_infos[0]['pickup_success'])
                finally:env.close()

    def test_forward_only_action_semantics_match_source(self):
        env=self.make_env('B')
        try:
            old=env.velocity[:,0].clone()
            action=env.previous_action.cpu().numpy();action[:,0]=-1
            env.step(action)
            self.assertTrue(bool((env.velocity[:,0]>=0).all()))
            self.assertTrue(bool((env.velocity[:,0]<old).all()))
        finally:env.close()

    def test_new_projection_preserves_real_front_entry_and_one_time_pickup_reward(self):
        for state in (self.bank[0],self.bank[-1]):
            for pickup_only in (True,False):
                phase=self.e.Phase('controlled_entry',(1.,0.,0.),pickup_only=pickup_only)
                env=self.e.MixedTaskEnv(self.config,1,'cpu',phase,(),seed=19,auto_reset=False,collect=True)
                try:
                    ref=env.references[0];ref.arm.reset(state['reference']['q'])
                    ref.drive.base_pose=np.array(state['drive']['base_pose'])
                    # Construct a real pre-contact configuration by reversing
                    # a short base segment; fingers must actually pass audit.
                    prepose=ref.drive.predict(-.3,0.,.08)[0]
                    env.pose[0]=env.geometry.tensor(prepose);env.velocity[0]=env.geometry.tensor([.3,0.])
                    env.object_xy[0]=env.geometry.tensor(self.config.object_xy);env.object_yaw[0]=self.config.object_yaw
                    env._read_arms();relative=env.state()[-1][0].cpu().numpy();yaw=float(env.state()[4][0])
                    ref.gripper.reset();ref.gripper.prime(relative,self.config.object_yaw-yaw)
                    action=np.r_[2*.3/self.config.max_speed-1,0.,
                      2*(ref.arm.reference.q-ref.arm.lower)/(ref.arm.upper-ref.arm.lower)-1][None,:].astype(np.float32)
                    for _ in range(5):
                        _,_,done,infos=env.step(action)
                        if infos[0]['pickup_success'] or done[0]:break
                    info=infos[0]
                    self.assertTrue(info['normal_pickup_new']);self.assertIsNone(info['finger_penetration'])
                    self.assertGreaterEqual(info['grasp_speed_m_s'],.2)
                    self.assertEqual(info['reward_components']['pickup'],30.)
                    self.assertEqual(bool(done[0]),pickup_only)
                    self.assertEqual(info['reference_diagnostics']['projection_method'],'independent_swivel_coupled_bend_twist')
                    self.assertEqual(len(env.bank),1)
                    if not pickup_only:
                        _,_,_,again=env.step(action)
                        self.assertEqual(again[0]['reward_components']['pickup'],0.)
                        self.assertEqual(again[0]['reward_components']['heading'],0.)
                finally:env.close()

    def test_holding_failure_outside_and_timeout_are_terminal(self):
        for reason in ('holding_failure','out_of_bounds','timeout'):
            env=self.make_env('C')
            try:
                if reason=='holding_failure':env.normal[:]=False
                elif reason=='out_of_bounds':env.pose[:,:2]=-20
                else:env.time[:]=self.config.duration-.01
                action=env.previous_action.cpu().numpy()
                _,rewards,done,infos=env.step(action)
                self.assertTrue(done.all());self.assertTrue(np.isfinite(rewards).all())
                self.assertTrue((rewards<0).all())
                self.assertTrue(all(i['reason']==reason for i in infos))
                self.assertTrue(all(not i['TimeLimit.truncated'] for i in infos))
                self.assertTrue(all(i['terminal_observation'].shape==(97,) for i in infos))
                self.assertTrue(all(not i['success'] for i in infos))
            finally:env.close()

    def test_arrival_precedes_stable_release_and_placement(self):
        phase=self.e.Phase('support_test',(0.,1.,0.),short_distances=(0.,))
        env=self.e.MixedTaskEnv(self.config,1,'cpu',phase,self.bank[:1],seed=29)
        try:
            # A stationary held object on the support boundary has arrived but
            # must wait the whole configured dwell before automatic release.
            ref=env.references[0];ref.arm.reset(ref.arm.reference.q)
            env.velocity[:]=0;env._read_arms()
            action=np.r_[-1.,0.,2*(ref.arm.reference.q-ref.arm.lower)/(ref.arm.upper-ref.arm.lower)-1][None,:].astype(np.float32)
            _,_,done,infos=env.step(action)
            self.assertTrue(infos[0]['arrived']);self.assertFalse(infos[0]['placed']);self.assertFalse(done[0])
            for _ in range(4):_,_,done,infos=env.step(action)
            self.assertTrue(done[0]);self.assertTrue(infos[0]['placed']);self.assertTrue(infos[0]['full_task_success'])
            self.assertEqual(infos[0]['task_phase'],'placed')
        finally:env.close()

    def test_gamma_potential_away_closed_loop_and_failure_tail(self):
        from single_pickplace.rl.planar_grasp.transport_task import goal_state
        for gamma in (.99,.995,.997):
            cfg=replace(self.config,gamma=gamma)
            near=goal_state(cfg,np.array([3.8,-2.]),0.)[2]
            far=goal_state(cfg,np.array([4.4,-2.]),0.)[2]
            self.assertLess(cfg.reward_transport*(gamma*far-near),0.)
            potentials=np.array([near,far,near]);rewards=gamma*potentials[1:]-potentials[:-1]
            self.assertLessEqual(float(np.dot(gamma**np.arange(2),rewards)),0.)
            n=100;flow=(cfg.reward_distance*cfg.distance_cost_cap+cfg.reward_time)*cfg.dt
            wait=-flow*sum(gamma**i for i in range(n))-abs(cfg.reward_timeout)*gamma**n
            fail=-max(abs(cfg.reward_failure),abs(cfg.reward_timeout))-self.e.failure_tail(cfg,n*cfg.dt)
            self.assertLessEqual(fail,wait)

    def test_phase_metrics_never_count_reset_holds_as_new_pickups(self):
        row={'reason':'pickup_complete','initial_kind':'A','initially_held':False,'normal_pickup_new':True,
             'pickup_success':True,'training_success':True,'arrived':False,'placed':False,'grasp_speed_m_s':.3,'pre_grasp_lateral_m':-.01}
        held={**row,'reason':'success','initial_kind':'B','initially_held':True,'normal_pickup_new':False,'placed':True,'arrived':True}
        metrics=self.t.summarize([row,held])
        self.assertEqual(metrics['normal_pickup_rate'],1.)
        self.assertEqual(metrics['placement_success_rate'],.5)
        self.assertEqual(metrics['training_objective_success_rate'],1.)
        self.assertEqual(metrics['grasp_speed_mean_m_s'],.3)
        self.assertIsNone(self.t.summarize([held])['normal_pickup_rate'])

    def test_single_actor_critic_and_optimizer_continue_through_phase_changes(self):
        cfg=replace(self.config,n_epochs=1,batch_size=64)
        phases=[replace(p,min_steps=0,max_steps=128,advance_rule='steps') for p in self.e.DEFAULT_PHASES[:2]]
        metrics={'normal_pickup_rate':0.,'placement_success_rate':0.}
        evaluation={k:{'metrics':metrics,'episodes':[]} for k in ('original_start','pickup_probe','B','C')}
        from stable_baselines3 import PPO
        with tempfile.TemporaryDirectory() as directory,patch.object(PPO,'load',side_effect=AssertionError('No saved model loading')),patch.object(self.t,'evaluate',return_value=evaluation),patch.object(self.t,'make_model',wraps=self.t.make_model) as constructor:
            model,report=self.t.train(cfg,self.bank[::2],self.bank[1::2],phases,Path(directory)/'run',robots=64,
                rollout_steps=2,eval_updates=1,selection_seeds=[20000],eval_episodes=1)
            self.assertEqual(constructor.call_count,1);self.assertEqual(model.num_timesteps,256)
            self.assertEqual(report['model_initializations'],1);self.assertEqual(report['optimizer_replacements'],0)
            self.assertTrue(report['all_parameters_trainable']);self.assertEqual(len(report['phases']),2)
            self.t.assert_trainable(model)
            progress=json.loads((Path(directory)/'run/progress.json').read_text())
            events=[json.loads(line) for line in (Path(directory)/'run/progress.jsonl').read_text().splitlines()]
            self.assertEqual(progress['status'],'学習終了');self.assertEqual(progress['total_steps'],256)
            statuses={event['status'] for event in events}
            self.assertTrue({'Phase開始','学習中','独立評価結果','学習終了'}<=statuses)
            learning=[event for event in events if event['status']=='学習中']
            self.assertTrue(all('training_metrics' in event and 'transitions_per_second' in event for event in learning))
            self.assertEqual([event['phase'] for event in events if event['status']=='Phase開始'],['Phase1','Phase2'])

    def test_evaluation_uses_separate_64_robot_env_without_learning(self):
        cfg=replace(self.config,duration=.2,n_epochs=1,batch_size=64)
        env=self.e.MixedTaskEnv(cfg,64,'cpu',self.e.Phase('eval',(1.,0.,0.)),(),seed=12)
        try:
            model=self.t.make_model(env,cfg,rollout_steps=2)
            before=self.t.model_hash(model);steps=self.t.optimizer_steps(model)
            from single_pickplace.progress import TrainingProgress
            with tempfile.TemporaryDirectory() as directory:
                progress=TrainingProgress(directory,env,interval_seconds=0.)
                result=self.t.evaluate(model,cfg,(),[20001],components=False,progress=progress)
                state=json.loads((Path(directory)/'progress.json').read_text())
                self.assertEqual(state['completed'],1);self.assertEqual(state['episodes'],1)
            metrics=result['original_start']['metrics']
            self.assertEqual(metrics['episodes'],1);self.assertEqual(metrics['placement_success_rate'],0.)
            self.assertEqual(before,self.t.model_hash(model));self.assertEqual(steps,self.t.optimizer_steps(model))
            self.assertEqual(model.num_timesteps,0)
        finally:env.close()

    def test_evaluation_thresholds_and_seed_guards(self):
        low={'metrics':{'normal_pickup_rate':.5,'placement_success_rate':.9}}
        high={'metrics':{'normal_pickup_rate':.9,'placement_success_rate':.9}}
        evaluation={'original_start':low,'pickup_probe':low,'B':high,'C':high}
        self.assertFalse(self.t.phase_passed(0,self.e.DEFAULT_PHASES[0],evaluation))
        evaluation.update(original_start=high,pickup_probe=high)
        self.assertTrue(self.t.phase_passed(0,self.e.DEFAULT_PHASES[0],{'pickup_probe':high}))
        self.assertTrue(self.t.phase_passed(3,self.e.DEFAULT_PHASES[3],evaluation))
        with self.assertRaises(ValueError):self.t.multi_seed(self.config,[],[],[],Path('/tmp/not-created-single-ppo'),selection_seeds=[1],final_seeds=[1])
        with self.assertRaises(ValueError):self.e.Phase('bad',(.2,.2,.2))

    def test_certificate_setup_is_shared_only_for_matching_device_and_constraints(self):
        from single_pickplace import certificate_cache as cache
        from single_pickplace.rl.planar_grasp.env import PlanarGraspEnv
        first=PlanarGraspEnv(self.config)
        second=PlanarGraspEnv(replace(self.config,seed=142,duration=20.,reward_time=.2))
        try:
            with patch.dict(cache._CERTIFIERS,{},clear=True),patch.object(cache,'DeviceArmCertifier') as factory:
                a=cache.get_certifier(first.arm,'cpu')
                self.assertIs(a,cache.get_certifier(second.arm,'cpu'))
                self.assertEqual(factory.call_count,1)
                second.arm.config=replace(second.arm.config,joint_speed=1.)
                cache.get_certifier(second.arm,'cpu')
                self.assertEqual(factory.call_count,2)
                cache.get_certifier(first.arm,'cpu',compile_checks=False)
                self.assertEqual(factory.call_count,3)
                third=copy.deepcopy(first.arm);third.kin.coeff=third.kin.coeff.copy();third.kin.coeff.flat[0]+=1e-6
                cache.get_certifier(third,'cpu')
                self.assertEqual(factory.call_count,4)
                cache.get_certifier(first.arm,'cpu:1')
                self.assertEqual(factory.call_count,5)
        finally:first.close();second.close()

    def test_cached_certificate_preserves_acceptance_and_rechecks_each_plan(self):
        from single_pickplace import certificate_cache as cache
        from single_pickplace.rl.gpu_certificate import DeviceArmCertifier
        from single_pickplace.rl.planar_grasp.env import PlanarGraspEnv
        env=PlanarGraspEnv(self.config)
        try:
            self.s.restore(env,self.bank[0])
            with patch.dict(cache._CERTIFIERS,{},clear=True):
                reused=cache.get_certifier(env.arm,'cpu',compile_checks=False)
                fresh=DeviceArmCertifier(env.arm,'cpu',compile_checks=False)
                expected=fresh.certify_many([env.arm.plan])
                actual=reused.certify_many([env.arm.plan])
                np.testing.assert_array_equal(actual[0],expected[0]);np.testing.assert_array_equal(actual[1],expected[1])
                invalid=copy.deepcopy(env.arm.plan);invalid.coeff[0,0]=100.
                self.assertIs(reused,cache.get_certifier(env.arm,'cpu',compile_checks=False))
                valid,_=reused.certify_many([invalid]);self.assertFalse(valid[0])
                self.assertEqual(reused.profile['certificate_calls'],2)
        finally:env.close()

    def test_progress_callback_prints_and_records_without_changing_step_control(self):
        from single_pickplace.progress import TrainingProgress
        from types import SimpleNamespace
        from contextlib import redirect_stdout
        import io
        with tempfile.TemporaryDirectory() as directory,redirect_stdout(io.StringIO()) as output:
            progress=TrainingProgress(directory,SimpleNamespace(completed=[]),interval_seconds=0.)
            progress.set_phase(self.e.DEFAULT_PHASES[0],0,4,0,1024)
            progress.model=SimpleNamespace(num_timesteps=64)
            progress._on_training_start();progress.model.num_timesteps=128
            self.assertTrue(progress._on_step())
            progress.evaluation_tick('A',0,2,0.)
            progress.evaluation_tick('A',1,2,3.)
            current=json.loads((Path(directory)/'progress.json').read_text())
            self.assertEqual(current['status'],'評価中');self.assertEqual(current['completed'],1)
            self.assertEqual(current['total_steps'],128)
            text=output.getvalue()
            self.assertIn('遷移/秒',text);self.assertIn('Aの把持',text);self.assertIn('1/2話完了',text)

    def test_notebook_self_contained_and_expensive_flags_false(self):
        nb=json.loads(DESTINATION.read_text());text='\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code')
        for flag in ('RUN_TRAINING','RUN_MULTI_SEED','RUN_FINAL_EVALUATION','RUN_OPTUNA','RUN_FUNCTIONAL_SMOKE'):
            self.assertIn(flag+'=False',text)
        self.assertNotIn('checkpoint_b64',text)
        for name in ('state','env','training'):
            source=self.sources['single_pickplace.'+name]
            self.assertNotIn('PPO.load',source);self.assertNotIn('FrozenGrasp',source)
            self.assertNotIn('transport_reuse',source)
        for i,c in enumerate(nb['cells']):
            if c['cell_type']=='code':compile(''.join(c['source']),str(i),'exec')

if __name__=='__main__':unittest.main()
