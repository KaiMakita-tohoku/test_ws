"""Bounded functional tests; no Optuna, long training, or bulk evaluation."""
from pathlib import Path
from dataclasses import replace
import copy,json,sys,tempfile,unittest
from unittest.mock import patch
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from transport_reuse.build_notebook import prepare,CHECKPOINT,GRASP,TRANSPORT
from transport_reuse.bundle import BundleLoader,sha256


class ReuseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_hashes={p:sha256(p) for p in (GRASP,TRANSPORT,CHECKPOINT)}
        sources,packages,_,_=prepare();cls.loader=BundleLoader(sources,packages).install()
        from reuse_core import runtime,bank_env,learning,transfer
        cls.r=runtime;cls.b=bank_env;cls.l=learning;cls.t=transfer
        reference=json.loads((CHECKPOINT.parent.parent/'trained_policy_20/summary.json').read_text())
        import csv
        with (CHECKPOINT.parent.parent/'trained_policy_20/episodes.csv').open() as stream:
            cases={str(1000+i):{'reason':row['reason']} for i,row in enumerate(csv.DictReader(stream))}
        cls.provider=runtime.FrozenGrasp(CHECKPOINT,device='cpu',reference={'checkpoint_sha256':sha256(CHECKPOINT),'episodes':cases,'success_rate':reference['success_rate']})
        cls.config=runtime.compatible_transport_config(cls.provider.config)
        cls.bank,cls.collection=runtime.collect_bank(cls.provider,[1003],cls.config,max_successes=1,purpose='test',test_only=True)
        cls.payload=cls.bank.payloads[0]

    @classmethod
    def tearDownClass(cls):
        cls.provider.assert_unchanged()
        for p,value in cls.original_hashes.items():
            if sha256(p)!=value:raise AssertionError('Original modified: '+str(p))
        cls.loader.uninstall()

    def source_capture(self):
        from reuse_grasp.rl.planar_grasp.env import PlanarGraspEnv
        # Restore into the exact source class without rerunning a long rollout.
        env=PlanarGraspEnv(self.provider.config)
        self.r.restore_payload(env,self.payload)
        env.previous_action=np.array(self.payload['previous_action'])
        env.reason='success';env.done=True;env.parts=[];env.length=0.;env.episode_return=0.
        env.trace=[];env.base_rows=[]
        return env

    def test_original_source_replay_known_success_and_failure(self):
        result=self.provider.reproduce([1000,1003])
        self.assertEqual([r['reason'] for r in result['episodes']],['finger_penetration','success'])
        self.assertTrue(all(r['matches_reference'] for r in result['episodes']))
        self.assertFalse(result['full_reference_rate_reproduced'])
        self.assertEqual(result['recorded_reference_success_rate'],.3)
        self.r.dump(Path(__file__).with_name('short_reproduction_result.json'),result)

    def test_handoff_shares_objects_without_any_reset_or_state_jump(self):
        source=self.source_capture()
        def forbidden(*args,**kwargs):raise AssertionError('Reset called at switch')
        original=source.arm.reference.q.copy();velocity=source.drive.speed;time=source.drive.time
        with patch.object(type(source),'reset',forbidden),patch.object(type(source.drive),'reset',forbidden),patch.object(type(source.arm),'reset',forbidden):
            carry=self.r.handoff(source,self.config)
        self.assertIs(carry.drive,source.drive);self.assertIs(carry.robot,source.robot)
        self.assertIs(carry.arm,source.arm);self.assertIs(carry.gripper,source.gripper)
        self.assertEqual(carry.drive.time,time);self.assertEqual(carry.drive.speed,velocity)
        np.testing.assert_array_equal(carry.arm.reference.q,original)
        self.assertEqual(carry.handoff_report['object_pose_jump_m'],0.)
        before=np.array([carry.drive.speed,carry.drive.yaw_rate]);qd=carry.arm.qd.copy()
        action=self.r.mapped_grasp_action(source.previous_action)
        _,_,_,_,info=carry.step(action)
        self.assertLessEqual(abs(carry.drive.speed-before[0]),self.config.acceleration*self.config.dt+1e-7)
        self.assertLessEqual(abs(carry.drive.yaw_rate-before[1]),self.config.angular_acceleration*self.config.dt+1e-7)
        self.assertLessEqual(float(np.max(abs(carry.arm.qd-qd))),self.config.joint_acceleration*self.config.dt+1e-5)
        self.assertFalse(info['holding_failure'])
        carry.close();source.close()

    def test_invalid_grasp_never_switches(self):
        for kind in ('speed','penetration','entry'):
            env=self.source_capture()
            if kind=='speed':env.grasp_speed=self.config.minimum_grasp_speed/2
            elif kind=='penetration':env.gripper.penetration={'part':'right'}
            else:env.gripper.normal_entry=False
            with self.assertRaises(ValueError):self.r.handoff(env,self.config)
            env.close()

    def test_capture_codec_preserves_moving_reference_and_hold(self):
        target=self.r.CarryEnv(self.config)
        try:
            self.r.restore_payload(target,self.payload);self.r.initialize_carry_bookkeeping(target,self.config.duration)
            np.testing.assert_array_equal(target.arm.qd,self.payload['arm']['qd'])
            np.testing.assert_array_equal(target.arm.qdd,self.payload['arm']['qdd'])
            np.testing.assert_array_equal(target.gripper.attached_relative,self.payload['gripper']['attached_relative'])
            self.assertEqual(target.drive.wheel_angles,self.payload['drive']['wheel_angles'])
            self.assertEqual(target.drive.speed,self.payload['drive']['speed'])
            self.assertGreaterEqual(target.last_object_speed,0.)
            self.assertEqual(target.arm.elapsed,self.payload['arm_elapsed'])
        finally:target.close()

    def test_object_distance_curriculum_preserves_velocities_and_certified_hold(self):
        rng=np.random.default_rng(88)
        for distance in (.3,.7,1.5,None):
            state=self.r.relocate_capture(self.payload,self.config,distance,rng)
            self.assertEqual(state['drive']['speed'],self.payload['drive']['speed'])
            self.assertEqual(state['drive']['yaw_rate'],self.payload['drive']['yaw_rate'])
            np.testing.assert_array_equal(state['arm']['qd'],self.payload['arm']['qd'])
            np.testing.assert_array_equal(state['gripper']['attached_relative'],self.payload['gripper']['attached_relative'])
            if distance is None:np.testing.assert_array_equal(state['drive']['base_pose'],self.payload['drive']['base_pose'])
            else:
                from reuse_transport.rl.planar_grasp.transport_task import goal_state
                self.assertAlmostEqual(float(goal_state(self.config,np.array(state['object_xy']),state['object_yaw'])[0]),distance,places=7)

    def test_test_bank_is_not_accepted_as_training_bank(self):
        with self.assertRaises(ValueError):self.b.CarryVectorEnv(self.config,4,'cpu',bank=self.bank)
        with self.assertRaises(ValueError):self.r.CaptureBank([self.payload],self.provider.checkpoint_hash,purpose='train')

    def test_64_parallel_resets_keep_actual_capture_time_and_velocity(self):
        env=self.b.CarryVectorEnv(self.config,64,'cpu',bank=self.bank,distance=None,provider=self.provider,allow_test_bank=True)
        try:
            obs=env.reset();self.assertEqual(obs.shape,(64,96))
            np.testing.assert_allclose(env.time.numpy(),self.payload['drive']['time'])
            np.testing.assert_allclose(env.velocity[:,0].numpy(),self.payload['drive']['speed'])
            self.assertTrue(bool(env.carrying.all()));self.assertEqual(env.num_envs,64)
        finally:env.close()

    def test_B_semantic_observation_matches_original_generator(self):
        env=self.b.CarryVectorEnv(self.config,1,'cpu',bank=self.bank,distance=None,provider=self.provider,feature_transfer=True,allow_test_bank=True)
        try:
            observation=env.reset();state=self.r.CarryEnv(self.config)
            self.r.restore_payload(state,self.payload);self.r.initialize_carry_bookkeeping(state,self.config.duration)
            view=self.b.GraspObservationView(self.provider)
            expected=view.observe(state)
            np.testing.assert_allclose(observation['grasp'][0],expected,atol=2e-6,rtol=0)
            self.assertEqual(observation['transport'].shape,(1,96))
            self.assertEqual(observation['grasp'].shape,(1,86))
            state.close()
        finally:env.close()

    def test_short_PPO_updates_A_B_C_leave_source_and_B_encoders_unchanged(self):
        threads=torch.get_num_threads();torch.set_num_threads(1)
        try:
            for mode in ('A','B','C'):
                cfg=replace(self.config,n_epochs=1,batch_size=8,gamma=.995)
                env=self.b.CarryVectorEnv(cfg,4,'cpu',bank=None if mode=='C' else self.bank,
                    distance=None,provider=self.provider,feature_transfer=mode=='B',allow_test_bank=True)
                try:
                    model=self.l.make_learner(env,cfg,mode,self.provider,'cpu',rollout_steps=2)
                    if mode=='B':
                        before=self.r.state_hash(model.policy.features_extractor.actor_encoder)
                        self.assertEqual(before,self.r.state_hash(self.provider.model.policy.mlp_extractor.policy_net))
                    model.learn(total_timesteps=8)
                    self.assertEqual(model.num_timesteps,8)
                    if mode=='B':self.assertEqual(before,self.r.state_hash(model.policy.features_extractor.actor_encoder))
                    if mode=='B':
                        from stable_baselines3 import PPO
                        with tempfile.TemporaryDirectory() as directory:
                            model.save(Path(directory)/'transport')
                            restored=PPO.load(Path(directory)/'transport.zip',env=env,device='cpu')
                            self.assertEqual(before,self.r.state_hash(restored.policy.features_extractor.actor_encoder))
                            self.assertTrue(all(not p.requires_grad for p in restored.policy.features_extractor.actor_encoder.parameters()))
                            restored.predict(env.reset(),deterministic=True)
                    self.provider.assert_unchanged()
                finally:env.close()
        finally:torch.set_num_threads(threads)

    def test_gammas_match_PPO_and_potential_and_closed_loops_do_not_pay(self):
        from reuse_transport.rl.planar_grasp.transport_task import goal_state
        for gamma in self.l.GAMMAS:
            cfg=replace(self.config,gamma=gamma)
            phase=np.linspace(0,2*np.pi,31)
            xy=np.stack((1.+.2*np.cos(phase),-1.+.2*np.sin(phase)),-1)
            phi=goal_state(cfg,xy,np.zeros(len(phase)))[2]
            shaped=cfg.reward_transport*(gamma*phi[1:]-phi[:-1])
            self.assertLessEqual(float(np.dot(gamma**np.arange(len(shaped)),shaped)),1e-12)
            flow=(cfg.reward_distance*cfg.distance_cost_cap+cfg.reward_time)*cfg.dt
            steps=100
            waiting=-flow*sum(gamma**i for i in range(steps))-abs(cfg.reward_timeout)*gamma**steps
            immediate=-abs(cfg.reward_failure)-self.r.remaining_failure_cost(cfg,steps*cfg.dt)
            self.assertLessEqual(immediate,waiting+1e-8)

    def test_holding_failure_terminates_scalar_and_vector(self):
        scalar=self.r.CarryEnv(self.config)
        self.r.restore_payload(scalar,self.payload);self.r.initialize_carry_bookkeeping(scalar,self.config.duration)
        scalar.gripper.attached_relative=None
        _,reward,te,_,info=scalar.step(np.zeros(5,np.float32))
        self.assertTrue(te);self.assertTrue(info['holding_failure']);self.assertLess(reward,self.config.reward_failure)
        scalar.close()
        env=self.b.CarryVectorEnv(self.config,1,'cpu',bank=self.bank,provider=self.provider,allow_test_bank=True)
        try:
            env.gripper_state[0]=0
            _,rewards,done,infos=env.step(np.zeros((1,5),np.float32))
            self.assertTrue(done[0]);self.assertEqual(infos[0]['reason'],'holding_failure')
            self.assertTrue(infos[0]['holding_failure']);self.assertLess(rewards[0],self.config.reward_failure)
        finally:env.close()

    def test_arrival_and_placement_metrics_are_separate(self):
        result=self.l.aggregate([{'reason':'timeout','pickup_success':True,'arrived':True,'placed':False,'success':False,'transport_distance_m':0.}])
        self.assertEqual(result['arrival_rate'],1.);self.assertEqual(result['placement_rate'],0.)
        self.assertEqual(result['delivery_success_rate'],0.)

    def test_timeout_and_out_of_bounds_are_terminal_failures(self):
        for reason in ('timeout','out_of_bounds'):
            env=self.r.CarryEnv(self.config)
            try:
                self.r.restore_payload(env,self.payload)
                self.r.initialize_carry_bookkeeping(env,self.config.duration)
                if reason=='timeout':env.drive.time=self.config.duration-self.config.dt/2
                else:
                    delta=np.array([-20.,-20.])
                    env.drive.base_pose[:2]+=delta;env.object_xy+=delta
                _,reward,terminated,truncated,info=env.step(self.r.mapped_grasp_action(self.payload['previous_action']))
                self.assertTrue(terminated);self.assertFalse(truncated)
                self.assertEqual(info['reason'],reason)
                self.assertFalse(info['success']);self.assertLess(reward,0.)
            finally:env.close()

    def test_no_long_runs_or_optuna_in_default_notebook(self):
        from transport_reuse.build_notebook import DESTINATION
        n=json.loads(DESTINATION.read_text())
        code='\n'.join(''.join(c['source']) for c in n['cells'] if c['cell_type']=='code')
        for flag in ('RUN_A','RUN_B','RUN_C','RUN_GAMMA_COMPARISON','RUN_FULL_REPRODUCTION','COLLECT_TRAIN_BANK','COLLECT_VALIDATION_BANK','RUN_OPTUNA'):
            self.assertIn(flag+'=False',code)
        for i,c in enumerate(n['cells']):
            if c['cell_type']=='code':compile(''.join(c['source']),f'cell_{i}','exec')


if __name__=='__main__':unittest.main()
