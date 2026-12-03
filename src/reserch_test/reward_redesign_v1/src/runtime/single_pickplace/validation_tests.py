"""T01--T20 focused correctness tests; CUDA is explicit skip when unavailable."""
import copy,json,sys,tempfile,unittest
from pathlib import Path
from dataclasses import replace
from unittest.mock import patch
import numpy as np
import torch
ROOT=None
from single_pickplace.env import MixedTaskEnv,Phase,failure_tail
from single_pickplace.rl.planar_grasp.config import TwistConfig
from single_pickplace.rl.planar_grasp.env import PlanarGraspEnv
from single_pickplace.state import reference_state,restore,snapshot,relocate,validate_hold,validate_remaining_time,ResetGenerationError
from single_pickplace.training import train,make_model,evaluate_component,optimizer_steps,model_hash
from single_pickplace.validation import validate_training,wilson
from single_pickplace.bank import StateBank
from single_pickplace.experiment_logs import emit

class V2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.c=TwistConfig(**{'dt': 0.1, 'arm_dt': 0.02, 'duration': 45.0, 'max_speed': 1.0, 'max_yaw_rate': 1.2, 'acceleration': 0.8, 'angular_acceleration': 2.0, 'joint_speed': 2.0, 'joint_acceleration': 4.0, 'shoulder_bend': [-1.5707963267948966, 1.5707963267948966], 'shoulder_revolve': [-3.141592653589793, 3.141592653589793], 'initial_arm': [0.0, 0.0, 0.0], 'arm_jitter': [0.0, 0.0, 0.0], 'start': [-1.0, -1.0, 0.0], 'start_jitter': [0.5, 0.5, 1.5707963267948966], 'table_pose': [0.15, 0.0, 0.0], 'table_size': [1.0, 0.6], 'table_height': 0.75, 'object_xy': [0.15, -0.275], 'object_size': [0.04, 0.04, 0.09], 'object_yaw': 1.5707963267948966, 'tool_offset': 0.11, 'close_seconds': 0.35, 'opening': 0.09, 'detector_length': 0.08, 'detector_height': 0.07, 'pinch_length': 0.05, 'pinch_centre_tolerance': 0.008, 'finger_thickness': 0.005, 'finger_length': 0.07, 'sweep_resolution': 0.002, 'camera_offset': 0.1, 'camera_yaw': 0.0, 'camera_fov_degrees': 60.0, 'camera_max_depth': 2.0, 'camera_near': 0.001, 'reward_penetration': -6.760650370674614, 'minimum_grasp_speed': 0.2, 'workspace': [-3.0, 5.0, -4.0, 3.0], 'reward_success': 30.0, 'reward_reach': 4.7488413420321125, 'reward_insertion': 0.5704645193190141, 'reward_distance': 0.8587836012114892, 'distance_cost_cap': 1.0, 'approach_longitudinal_scale': 0.25, 'approach_lateral_scale': 0.08, 'approach_entry_margin': 0.005, 'reward_collision': -10.656836259542704, 'reward_timeout': -1.873885516696246, 'reward_failure': -5.703027727781078, 'reward_time': 0.3704884508393768, 'seed': 42, 'learning_rate': 0.0003, 'n_steps': 1024, 'batch_size': 64, 'n_epochs': 10, 'gamma': 0.99, 'clip_range': 0.2, 'eval_freq': 10000, 'eval_episodes': 5, 'arm_mode': 'three', 'elbow_twist': [-3.141592653589793, 3.141592653589793], 'reference_max_seconds': 6.0, 'reference_max_depth': 9, 'destination_table_pose': [3.0, -2.0, 0.0], 'allow_reverse': False, 'release_at_delivery': True, 'reward_pickup': 30.0, 'reward_heading': 2.0})
        samples=[{'seed': 1003, 'final': {'t': 3.1000000000000023, 'base': [0.31639658481165733, -0.9040206293211865, 0.9295185785428022], 'v': 0.35803754448890684, 'omega': 0.427856969833374, 'q': [-0.5880228792951611, 1.1954827661587515, 0.8889485986151531, -0.19295360980365642, 0.0], 'qd': [-0.18205164165375523, -0.08873460895934977, -0.1536449456970479, 0.06430239281908118, 0.0], 'qdd': [-2.0736083436641723, -1.008924104233578, -1.7649478525020323, 0.3639204087877108, 0.0]}, 'entry_path': [{'t': 3.0800000000000023, 'yaw': 1.709933784470905, 'object_relative': [0.05828589239136209, -0.01057915590963505]}, {'t': 3.1000000000000023, 'yaw': 1.7205313416150187, 'object_relative': [0.05403870864901738, -0.012882798649362249]}], 'recorded_success': True, 'recorded_penetration': None}, {'seed': 1006, 'final': {'t': 2.760000000000002, 'base': [0.20411449195815495, -0.9307808143257645, 0.7084238336751661], 'v': 0.35480840504169464, 'omega': 0.11120435893535614, 'q': [-0.6739298141055583, 1.1988347756518147, 0.8988019073700304, -0.09953088039403217, 0.0], 'qd': [-0.028006177578948868, -0.012654205310759281, -0.0238103401751199, -0.05293644217152899, 0.0], 'qdd': [-0.46817215669407514, -0.16255482689919082, -0.32210533711803063, -1.2257107311622981, 0.0]}, 'entry_path': [{'t': 2.740000000000002, 'yaw': 1.4837896118627876, 'object_relative': [0.057523607480971156, -0.01117847971914665]}, {'t': 2.760000000000002, 'yaw': 1.4873571555897627, 'object_relative': [0.052759690431683784, -0.008356468045391651]}], 'recorded_success': True, 'recorded_penetration': None}, {'seed': 1009, 'final': {'t': 4.080000000000001, 'base': [0.36067082109433746, -0.8918589268303543, 0.9811582723255753], 'v': 0.3047006112337112, 'omega': 0.4251560568809509, 'q': [-0.5630779073027787, 1.194456620081744, 0.8869055203258753, -0.19689321625600628, 0.0], 'qd': [-0.03344992648156114, -0.07200273475700729, -0.1170634656135953, 0.18330549214930303, 0.0], 'qdd': [-0.35429998592004935, -0.493520830107185, -0.8261365678373298, 0.9331793135449358, 0.0]}, 'entry_path': [{'t': 4.060000000000001, 'yaw': 1.745877473841071, 'object_relative': [0.058753311718539876, 0.01749595750636887]}, {'t': 4.080000000000001, 'yaw': 1.7514074649315323, 'object_relative': [0.05552948346971912, 0.01759542730538705]}], 'recorded_success': True, 'recorded_penetration': None}, {'seed': 1011, 'final': {'t': 2.920000000000002, 'base': [0.22361541996637327, -0.9242739516155907, 0.7657421411731586], 'v': 0.3700242657959461, 'omega': 0.40852253437042235, 'q': [-0.6170788750226995, 1.1953154801499095, 0.89122721073878, -0.13949175325715885, 0.0], 'qd': [0.01812448709546341, -0.06371553953493711, -0.11101128607474028, 0.0375283342461962, 0.0], 'qdd': [-0.027276596725374146, -0.4824807039664013, -0.8522076415669427, -0.03595305379859567, 0.0]}, 'entry_path': [{'t': 2.900000000000002, 'yaw': 1.522716511409474, 'object_relative': [0.05807343749426453, 4.26837924418072e-05]}, {'t': 2.920000000000002, 'yaw': 1.5297786130679554, 'object_relative': [0.05393853096357216, 0.0007236750162120378]}], 'recorded_success': True, 'recorded_penetration': None}, {'seed': 1016, 'final': {'t': 2.880000000000002, 'base': [0.28418052504902724, -0.922523882943483, 0.7801238683703762], 'v': 0.44319387525320053, 'omega': 0.17351087331771847, 'q': [-0.6580431604702313, 1.1980595345841516, 0.8941941847657864, -0.18040057453637293, 0.0], 'qd': [-0.01675964202691723, -0.013198433909489988, -0.02653868789743927, -0.06064767542674878, 0.0], 'qdd': [-0.3923928083995054, -0.30901438944234194, -0.6226161202993069, -1.4199415265184503, 0.0]}, 'entry_path': [{'t': 2.860000000000002, 'yaw': 1.6231450735789517, 'object_relative': [0.056496103303308516, -0.003635282905047477]}, {'t': 2.880000000000002, 'yaw': 1.6278802965856367, 'object_relative': [0.05105334573745469, 0.00015770454486328662]}], 'recorded_success': True, 'recorded_penetration': None}, {'seed': 1019, 'final': {'t': 2.940000000000002, 'base': [0.25887967860966515, -0.9204945404612896, 0.816381913417106], 'v': 0.39131177961826324, 'omega': 0.15854285955429076, 'q': [-0.6455411182137898, 1.1941158069312876, 0.8907235800320858, -0.09068663589188489, 0.0], 'qd': [-0.08694292058984777, -0.04873524599805477, -0.08618208744994131, -0.012617823337936209, 0.0], 'qdd': [1.1212891839677208, 1.0622037184389708, 1.7824703279158989, -3.4417451530983736, 0.0]}, 'entry_path': [{'t': 2.920000000000002, 'yaw': 1.5530438822113333, 'object_relative': [0.05903536260616038, 0.0010874795153535352]}, {'t': 2.940000000000002, 'yaw': 1.557775382265853, 'object_relative': [0.05379371298808851, 0.0030114621517581]}], 'recorded_success': True, 'recorded_penetration': None}]
        cls.bank=[reference_state(s,cls.c) for s in samples[:2]]
    def env(self,n=1,c=None,phase=None,bank=None,**kw):
        env=MixedTaskEnv(c or self.c,n,'cpu',phase or Phase('A',(1.,0.,0.)),self.bank if bank is None else bank,**kw)
        self.addCleanup(env.close);return env
    def action(self,env):
        # Keep certified initial target rather than creating an unrelated large move.
        return np.c_[np.full(env.n,-1.),np.zeros(env.n),np.zeros((env.n,3))]

    def test_T01_loss_same_control_step_T03_T04_reward_consistency(self):
        env=self.env(auto_reset=False)
        original=env._update_grasp_state
        def lose(*a):
            out=original(*a);env.picked_up[:]=True;env.carrying[:]=False;env.normal[:]=True;env.gripper_state[:]=2
            return out
        with patch.object(env,'_update_grasp_state',side_effect=lose):
            _,r,d,infos=env.step(self.action(env))
        self.assertTrue(d[0]);i=infos[0];self.assertEqual(i['reason'],'holding_failure')
        self.assertLessEqual(i['duration_s'],self.c.arm_dt+1e-9)
        self.assertAlmostEqual(i['reward_components']['failure'],self.c.reward_failure,places=6)
        self.assertNotIn('holding_failure',i['reward_components'])
        self.assertAlmostEqual(sum(i['reward_components'].values()),float(r[0]),places=5)
        self.assertAlmostEqual(i['episode_return'],float(r[0]),places=5)
        self.assertAlmostEqual(i['reward_components']['failure_tail'],-failure_tail(self.c,self.c.duration-i['duration_s']),places=6)

    def test_T01_T05_held_loss_pbrs_closed_once(self):
        from single_pickplace.rl.planar_grasp.transport_task import goal_state
        env=self.env(phase=Phase('B',(0.,1.,0.)),evaluation=True,auto_reset=False)
        env._reset_indices([0],[81]);old_phi=float(goal_state(self.c,env.object_xy,env.object_yaw)[2][0])
        original=env._update_grasp_state
        def lose(*args):
            out=original(*args);env.carrying[:]=False;return out
        action=np.c_[np.full(1,-1.),np.zeros(1),2*(env.u.cpu().numpy()-env.references[0].arm.lower)/(env.references[0].arm.upper-env.references[0].arm.lower)-1]
        with patch.object(env,'_update_grasp_state',side_effect=lose):_,reward,done,infos=env.step(action)
        self.assertTrue(done[0]);info=infos[0];self.assertEqual(info['reason'],'holding_failure')
        self.assertFalse(info['object_attached'])
        self.assertAlmostEqual(info['reward_components']['transport'],-self.c.reward_transport*old_phi,places=7)
        self.assertEqual(info['reward_components']['pickup'],0.)
        self.assertAlmostEqual(sum(info['reward_components'].values()),float(reward[0]),places=5)

    def test_T02_termination_priority(self):
        env=self.env();z=torch.zeros(1,dtype=torch.bool);o=~z
        def reason(capture=False,valid=False,delivered=False,outside=False,hit=False):
            return int(env._check_termination(o if valid else z,o if delivered else z,o if outside else z,o if capture else z,o if hit else z)[0])
        env.time[:]=env.episode_limit;self.assertEqual(reason(),6)
        self.assertEqual(reason(delivered=True),1)
        env.picked_up[:]=True;env.carrying[:]=False;self.assertEqual(reason(delivered=True),7)
        env.penetration[:]=True;self.assertEqual(reason(),3);self.assertEqual(reason(hit=True),2)

    def test_T03_T04_T05_T06_terminal_and_reset(self):
        c=replace(self.c,duration=.2);env=self.env(c=c)
        total=0.
        for _ in range(2):
            obs,r,d,infos=env.step(self.action(env));total+=float(r[0])
            self.assertAlmostEqual(sum(infos[0]['reward_components'].values()),float(r[0]),places=5)
        i=infos[0];self.assertTrue(d[0]);self.assertEqual(i['reason'],'timeout')
        self.assertTrue(i['terminated']);self.assertFalse(i['truncated']);self.assertFalse(i['TimeLimit.truncated'])
        self.assertAlmostEqual(total,i['episode']['r'],places=5)
        self.assertFalse(np.array_equal(obs[0],i['terminal_observation']))
        self.assertEqual(float(env.time[0]),0.)
        # For non-held heading PBRS, terminal value is exactly zero.
        frozen=self.env(c=c,auto_reset=False);phi=__import__('single_pickplace.angle_reward',fromlist=['heading_potential']).heading_potential
        p0=float(phi(frozen.state()[-1])[0]);discounted=0.
        for k in range(2):
            _,r,d,infos=frozen.step(self.action(frozen));discounted+=c.gamma**k*infos[0]['reward_components']['heading']
        self.assertAlmostEqual(discounted,-c.reward_heading*p0,places=8)

    def test_T07_cpu_tensor_common_transitions(self):
        c=replace(self.c,duration=1.);env=self.env(c=c,auto_reset=False);scalar=PlanarGraspEnv(c);self.addCleanup(scalar.close)
        env._reset_indices([0],[123]);scalar.reset(seed=123)
        for action in [np.array([-.9,.05,0.,0.,0.])]*3:
            env.step(action[None]);scalar.step(action)
            env.sync_to_reference([0])
            emit('cpu_scalar_tensor_error',max_pose_error=float(np.max(np.abs(env.pose[0].cpu().numpy()-scalar.drive.base_pose))),max_joint_error=float(np.max(np.abs(env.references[0].arm.q-scalar.arm.q))))
            np.testing.assert_allclose(env.pose[0],scalar.drive.base_pose,atol=1e-9,rtol=0)
            np.testing.assert_allclose(env.references[0].arm.q,scalar.arm.q,atol=1e-8,rtol=0)
            np.testing.assert_allclose(env.velocity[0],[scalar.drive.speed,scalar.drive.yaw_rate],atol=1e-12,rtol=0)
            self.assertAlmostEqual(float(env.time[0]),scalar.drive.time,places=12)

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable; Colab CUDA test cell provided')
    def test_T07_cuda_tensor_equivalence(self):
        a=self.env(c=replace(self.c,duration=.2),auto_reset=False)
        b=MixedTaskEnv(a.c,1,'cuda',Phase('A',(1.,0.,0.)),self.bank,auto_reset=False);self.addCleanup(b.close)
        a._reset_indices([0],[123]);b._reset_indices([0],[123])
        from single_pickplace.cuda_validation import compare_witnesses,TOLERANCES,TOLERANCE_REASON
        for _ in range(2):
            action=np.array([[-.9,.05,.02,0.,0.]],np.float32)
            oa,ra,da,ia=a.step(action);ob,rb,db,ib=b.step(action)
            state_errors={name:float(torch.max(torch.abs(getattr(a,name).cpu()-getattr(b,name).cpu()))) for name in ('pose','velocity','time','q','qd','qdd','object_xy','object_yaw')}
            delta_pose=(a.pose-b.pose.cpu()).cpu().numpy() if a.pose.device.type=='cpu' else (a.pose.cpu()-b.pose.cpu()).numpy()
            delta_velocity=(a.velocity.cpu()-b.velocity.cpu()).numpy()
            physical_errors={'base_x_m':float(abs(delta_pose[0,0])),'base_y_m':float(abs(delta_pose[0,1])),
                'base_yaw_rad':float(abs(delta_pose[0,2])),'base_speed_m_s':float(abs(delta_velocity[0,0])),
                'base_yaw_rate_rad_s':float(abs(delta_velocity[0,1])),'time_s':state_errors['time'],
                'joint_position_rad':state_errors['q'],'joint_velocity_rad_s':state_errors['qd'],
                'joint_acceleration_rad_s2':state_errors['qdd'],'object_position_m':state_errors['object_xy'],
                'object_yaw_rad':state_errors['object_yaw']}
            emit('cpu_gpu_error',state_max_errors=state_errors,physical_max_abs_errors=physical_errors,observation_max_abs_error=float(np.max(np.abs(oa-ob))),reward_max_abs_error=float(np.max(np.abs(ra-rb))),
                termination_match=[i['reason'] for i in ia]==[i['reason'] for i in ib] and bool(np.array_equal(da,db)),
                contact_match=all(x[key]==y[key] for x,y in zip(ia,ib) for key in ('collision','left_finger_penetration','right_finger_penetration','root_penetration')),
                tolerances=TOLERANCES,tolerance_reason=TOLERANCE_REASON)
            np.testing.assert_allclose(a.pose.cpu(),b.pose.cpu(),atol=1e-9,rtol=0)
            np.testing.assert_allclose(oa,ob,atol=2e-6,rtol=0)
            np.testing.assert_allclose(ra,rb,atol=2e-6,rtol=0)
            self.assertEqual([i['reason'] for i in ia],[i['reason'] for i in ib]);np.testing.assert_array_equal(da,db)
            for key,error in state_errors.items():self.assertLessEqual(error,TOLERANCES[key])
            for x,y in zip(ia,ib):
                for key in ('collision','left_finger_penetration','right_finger_penetration','root_penetration'):self.assertEqual(x[key],y[key])
        witnesses=compare_witnesses(a,b);emit('cuda_validation_witnesses',**witnesses)
        self.assertTrue(witnesses['certification_match']);self.assertTrue(witnesses['certificate_expected_cases'])
        self.assertTrue(witnesses['contact_match']);self.assertTrue(witnesses['contact_expected_cases'])

    def test_T08_restore_and_reuse(self):
        a=PlanarGraspEnv(self.c);b=PlanarGraspEnv(self.c);self.addCleanup(a.close);self.addCleanup(b.close)
        restore(a,self.bank[0]);restore(b,self.bank[1]);restore(b,self.bank[0])
        self.assertEqual(snapshot(a,'x',1),snapshot(b,'x',1))
        action=np.asarray(self.bank[0]['previous_action'])
        for _ in range(2):
            a.step(action);b.step(action)
            np.testing.assert_allclose(a.drive.base_pose,b.drive.base_pose,atol=1e-10,rtol=0)
            np.testing.assert_allclose(a.arm.q,b.arm.q,atol=1e-9,rtol=0)

    def test_T09_temporal_geometry(self):
        validator=PlanarGraspEnv(self.c);self.addCleanup(validator.close)
        for distance in (.3,.7,1.5,None):
            state=relocate(self.bank[0],self.c,distance,np.random.default_rng(123),validator=validator)
            restore(validator,state);self.assertTrue(validate_hold(validator,state,sweep=self.c.dt))
            self.assertLessEqual(state['time_feasibility']['minimum_seconds'],state['time_feasibility']['remaining_seconds'])
            self.assertEqual(state['drive']['time'],self.bank[0]['drive']['time'])
        late=copy.deepcopy(self.bank[0]);late['drive']['time']=self.c.duration-.01
        restore(validator,late)
        with self.assertRaises(ResetGenerationError):validate_remaining_time(validator)

    def test_T10_seed_order_and_robot_count(self):
        for weights in ((1.,0.,0.),(0.,1.,0.),(0.,0.,1.)):
            phase=Phase('seed_test',weights);a=self.env(2,phase=phase,evaluation=True,auto_reset=False)
            b=self.env(1,phase=phase,evaluation=True,auto_reset=False)
            a._reset_indices([0,1],[81,82]);b._reset_indices([0],[82])
            self.assertEqual(a.initial_metadata[1],b.initial_metadata[0])
            prior=copy.deepcopy(a.initial_metadata);a._reset_indices([0,1],[82,81])
            self.assertEqual(prior[0],a.initial_metadata[1]);self.assertEqual(prior[1],a.initial_metadata[0])
            a._reset_indices([1],[999]);a._reset_indices([0],[82])
            self.assertEqual(prior[1],a.initial_metadata[0])

    def test_T11_eval_batch_invariance_and_freeze(self):
        c=replace(self.c,duration=.2);env=self.env(1,c=c,bank=());model=make_model(env,c,rollout_steps=2)
        a=evaluate_component(model,c,(),[81,82],robots=20);b=evaluate_component(model,c,(),[82,81],robots=64)
        ea={x['evaluation_seed']:x for x in a['episodes']};eb={x['evaluation_seed']:x for x in b['episodes']}
        for seed in ea:
            self.assertEqual(ea[seed]['initial_state'],eb[seed]['initial_state'])
            self.assertEqual(ea[seed]['reason'],eb[seed]['reason'])
            self.assertAlmostEqual(ea[seed]['episode_return'],eb[seed]['episode_return'],places=7)
        frozen=self.env(c=c,auto_reset=False);frozen.step(self.action(frozen));frozen.step(self.action(frozen))
        before=(frozen.time.clone(),frozen.pose.clone(),frozen.previous_action.clone(),frozen.episode_steps.clone(),frozen.returns.clone())
        frozen.step(np.ones((1,5)))
        for old,new in zip(before,(frozen.time,frozen.pose,frozen.previous_action,frozen.episode_steps,frozen.returns)):self.assertTrue(torch.equal(old,new))

    def test_T11_twenty_and_sixtyfour_lanes_match(self):
        c=replace(self.c,duration=.1)
        a=self.env(20,c=c,auto_reset=False,evaluation=True,bank=())
        b=self.env(64,c=c,auto_reset=False,evaluation=True,bank=())
        a._reset_indices(list(range(20)),list(range(81,101)))
        b._reset_indices(list(range(64)),list(range(81,145)))
        self.assertEqual(a.initial_metadata,b.initial_metadata[:20])
        oa,ra,da,ia=a.step(self.action(a));ob,rb,db,ib=b.step(self.action(b))
        np.testing.assert_allclose(oa,ob[:20],atol=2e-6,rtol=0)
        np.testing.assert_allclose(ra,rb[:20],atol=2e-6,rtol=0)
        self.assertEqual([x['reason'] for x in ia],[x['reason'] for x in ib[:20]])

    def test_T14_T15_fallback_expected_errors_only(self):
        phase=Phase('B',(0.,1.,0.));env=self.env(phase=phase,reset_attempts=2)
        with patch('single_pickplace.env.relocate',side_effect=ResetGenerationError('candidate')):
            env._reset_indices([0],[123])
        self.assertEqual(env.reset_kinds[0],'A');self.assertEqual(env.requested_kinds[0],'B')
        self.assertTrue(env.initial_metadata[0]['fallback'])
        evaluation=self.env(phase=phase,evaluation=True)
        with patch('single_pickplace.env.relocate',side_effect=ResetGenerationError('candidate')):
            with self.assertRaises(ResetGenerationError):evaluation._reset_indices([0],[123])
        with patch('single_pickplace.env.relocate',side_effect=RuntimeError('bug')):
            with self.assertRaisesRegex(RuntimeError,'bug'):env._reset_indices([0],[123])

    def test_T16_invalid_config(self):
        for args in [dict(weights=(np.nan,0.,1.)),dict(weights=(-1.,1.,1.)),dict(short_distances=()),dict(long_distances=(0.,)),dict(pickup_threshold=np.nan),dict(min_steps=3,max_steps=2)]:
            with self.assertRaises(ValueError):Phase('bad',**({'weights':(1.,0.,0.),**args}))
        for kw in [dict(rollout_steps=0),dict(eval_updates=0),dict(selection_seeds=[]),dict(selection_seeds=[42])]:
            args=dict(robots=64,rollout_steps=64,eval_updates=8,selection_seeds=[20000],seed=42,confirmation_seeds=[100000]);args.update(kw)
            with self.assertRaises(ValueError):validate_training(self.c,[Phase('A',(1.,0.,0.))],**args)
        with self.assertRaises(ValueError):StateBank(self.bank,max_bank=1)
        with self.assertRaises(ValueError):StateBank([],max_bank=0)
        b=validate_training(self.c,[Phase('A',(1.,0.,0.))],64,64,8,[20000],42,[100000])
        self.assertEqual(b[0]['actual_max_steps'],397312);self.assertEqual(b[0]['requested_max_steps'],400000)

    def test_T17_reservoir_fixed_fifo_independence(self):
        bank=StateBank([{'seed':0,'v':[1]}],max_bank=5,history_capacity=2,recent_capacity=2)
        rng=np.random.default_rng(1)
        for i in range(1,101):bank.add({'seed':i,'v':[i]},rng)
        self.assertEqual(len(bank),5);self.assertEqual(bank.fixed,[{'seed':0,'v':[1]}]);self.assertEqual([s['seed'] for s in bank.recent],[99,100])
        state=bank.sample(rng);state['v'][0]=-1
        self.assertTrue(all(s['v'][0]>=0 for s in bank))

    def test_T12_T13_T18_training_single_optimizer_and_logging(self):
        c=replace(self.c,duration=.2,n_epochs=1,batch_size=64)
        phases=[Phase('p1',(1.,0.,0.),pickup_only=True,min_steps=0,max_steps=128,advance_rule='steps'),
                Phase('p2',(.4,.6,0.),min_steps=0,max_steps=128,advance_rule='steps')]
        def fake_eval(*args,**kw):
            return {k:{'metrics':{'normal_pickup_rate':0.,'placement_success_rate':0.,'transport_arrival_rate':0.},'episodes':[]} for k in ('pickup_probe','original_start','B','C')}
        with tempfile.TemporaryDirectory() as directory,patch('single_pickplace.training.evaluate',side_effect=fake_eval):
            # Tiny horizon deliberately makes held resets temporally impossible;
            # verifies bounded training fallback rather than weakening time tests.
            model,report=train(c,self.bank,[],phases,Path(directory)/'run',rollout_steps=2,eval_updates=1,selection_seeds=[20000],show_progress=False)
            self.assertEqual(report['model_initializations'],1);self.assertEqual(report['optimizer_replacements'],0)
            self.assertTrue(report['all_parameters_trainable']);self.assertGreater(optimizer_steps(model),0)
            logs=[json.loads(x) for x in (Path(directory)/'run/rollout_mixture.jsonl').read_text().splitlines()]
            self.assertEqual(sum(x['mixture_accounting']['total_transitions'] for x in logs),256)
            for x in logs:self.assertEqual(sum(y['transitions'] for y in x['mixture_accounting']['by_initial_state'].values()),128)

    def test_confirmation_wilson_and_no_false_advancement(self):
        self.assertAlmostEqual(wilson(0,20)[0],0.);self.assertLess(wilson(20,20)[0],1.)
        c=replace(self.c,duration=.2,n_epochs=1,batch_size=64)
        phase=Phase('p',(1.,0.,0.),pickup_only=True,min_steps=0,max_steps=128)
        payload=lambda rate:{'pickup_probe':{'metrics':{'normal_pickup_rate':rate},'episodes':[]}}
        with tempfile.TemporaryDirectory() as directory,patch('single_pickplace.training.evaluate',side_effect=[payload(1.),payload(0.)]) as ev:
            _,r=train(c,[],[],[phase],Path(directory)/'run',rollout_steps=2,eval_updates=1,selection_seeds=[20000],evaluation_mode='pickup_only',show_progress=False)
            self.assertFalse(r['all_phases_passed']);self.assertEqual(ev.call_count,2)
            self.assertEqual(len(ev.call_args_list[1].args[3]),100)
            self.assertEqual(r['phases'][0]['transition_reason'],'budget_exhausted')

    def test_confirmation_success_preserves_model_and_records_counts(self):
        c=replace(self.c,duration=.2,n_epochs=1,batch_size=64)
        phases=[Phase(name,(1.,0.,0.),pickup_only=True,min_steps=0,max_steps=128) for name in ('first','second')]
        def successful(model,config,bank,seeds,*args,**kw):
            return {'pickup_probe':{'metrics':{'normal_pickup_rate':1.},
                     'episodes':[{'normal_pickup_new':True,'arrived':False,'placed':False} for _ in seeds]}}
        with tempfile.TemporaryDirectory() as directory,patch('single_pickplace.training.evaluate',side_effect=successful):
            _,r=train(c,[],[],phases,Path(directory)/'run',rollout_steps=2,eval_updates=1,selection_seeds=[20000],evaluation_mode='pickup_only',show_progress=False)
            records=json.loads((Path(directory)/'run/learning_curve.json').read_text())
            self.assertTrue(r['all_phases_passed']);self.assertEqual(r['model_initializations'],1);self.assertEqual(r['optimizer_replacements'],0)
            for record in records:
                counts=record['confirmation_counts']['pickup_probe']['normal_pickup_new']
                self.assertEqual(counts['successes'],100);self.assertEqual(counts['trials'],100)
                self.assertGreater(counts['wilson_95'][0],.95)
            self.assertTrue(all(p['transition_reason']=='normal_and_confirmation_passed' for p in r['phases']))

    def test_reset_failure_checkpoint_saved_before_stop(self):
        c=replace(self.c,duration=.2,n_epochs=1,batch_size=64)
        phase=Phase('test',(1.,0.,0.),pickup_only=True,min_steps=0,max_steps=128,advance_rule='steps')
        payload={'pickup_probe':{'metrics':{'normal_pickup_rate':0.},'episodes':[]}}
        with tempfile.TemporaryDirectory() as directory,patch('single_pickplace.training.evaluate',return_value=payload),patch.object(MixedTaskEnv,'reset_health',return_value={'stop_requested':True}):
            run=Path(directory)/'run'
            with self.assertRaisesRegex(RuntimeError,'checkpoint saved'):
                train(c,[],[],[phase],run,rollout_steps=2,eval_updates=1,selection_seeds=[20000],evaluation_mode='pickup_only',show_progress=False)
            self.assertTrue((run/'reset_generation_failure_checkpoint.zip').exists())
            self.assertTrue((run/'reset_generation_stop.json').exists())

    def test_generation_failure_warning_and_persistent_health_stop(self):
        env=self.env(reset_warning_rate=.1,reset_stop_rate=.5,reset_stop_windows=3)
        for window in range(3):
            env.reset_counts['B']['reset_requests']+=20
            env.reset_counts['B']['generation_failures']+=100
            with self.assertWarns(RuntimeWarning):health=env.reset_health()
            self.assertGreater(health['generation_failure_rate'],.8)
            self.assertEqual(health['stop_requested'],window==2)
        env.reset_counts['A']['reset_requests']+=20
        self.assertFalse(env.reset_health()['stop_requested'])

    def test_T09_observed_remaining_time_matches_actual_deadline(self):
        env=self.env(phase=Phase('pickup',(1.,0.,0.),pickup_only=True))
        index=env.references[0].observation_names.index('time_remaining_0')
        expected=float((env.episode_limit[0]-env.time[0])/self.c.duration)
        self.assertAlmostEqual(float(env.observation()[0,index]),expected,places=7)
        self.assertAlmostEqual(expected,min(15.,self.c.duration)/self.c.duration,places=12)
        env.time[0]=env.episode_limit[0]
        self.assertEqual(float(env.observation()[0,index]),0.)

if __name__=='__main__':unittest.main(verbosity=2)
