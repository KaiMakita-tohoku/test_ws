"""Regression checks for exact notebook certification and runtime selection.

Run: python -m unittest discover -s src/reserch_test -p test_multi_gpu_notebook_runtime.py
No notebook bootstrap, package installation, training output or CUDA is needed.
"""
import ast
import importlib.abc
import importlib.util
import json
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch


class NotebookRuntimeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.notebook = json.loads(Path(__file__).with_name('planar_grasp_colab_multi_gpu.ipynb').read_text())
        cls.sources = {}
        cls.packages = set()
        prefix = '_planar_notebook_runtime_test'

        def register(name, source, package=False):
            cls.sources[name] = source
            if package:
                cls.packages.add(name)

        class Loader(importlib.abc.MetaPathFinder, importlib.abc.Loader):
            def find_spec(self, fullname, path=None, target=None):
                if fullname in cls.sources:
                    return importlib.util.spec_from_loader(fullname, self, is_package=fullname in cls.packages)

            def create_module(self, spec):
                return None

            def exec_module(self, module):
                module.__file__ = '<test-notebook:' + module.__name__ + '>'
                exec(compile(cls.sources[module.__name__], module.__file__, 'exec'), module.__dict__)

        for i in [*range(9, 39), 40]:
            exec(''.join(cls.notebook['cells'][i]['source']).replace('inline_planar', prefix), {'register': register})
        cls.loader = Loader()
        sys.meta_path.insert(0, cls.loader)
        cls.prefix = prefix
        cls.arm_module = __import__(prefix + '.rl.planar_grasp.twist_arm', fromlist=['TwistArm'])
        cls.config_module = __import__(prefix + '.rl.planar_grasp.config', fromlist=['TwistConfig'])
        cls.interval = cls.arm_module.I
        for node in ast.parse(''.join(cls.notebook['cells'][4]['source'])).body:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'EXPERIMENT_CONFIG' for t in node.targets):
                cls.config = cls.config_module.TwistConfig(**eval(compile(ast.Expression(node.value), '<config>', 'eval'), {'np': np}))

    @classmethod
    def tearDownClass(cls):
        sys.meta_path.remove(cls.loader)
        for name in list(sys.modules):
            if name == cls.prefix or name.startswith(cls.prefix + '.'):
                del sys.modules[name]

    def test_every_cell_compiles(self):
        for i, cell in enumerate(self.notebook['cells']):
            if cell['cell_type'] == 'code':
                compile(''.join(cell['source']), f'cell_{i}', 'exec')

    def test_scalar_interval_multiplication_preserves_rounding(self):
        rng = np.random.default_rng(42)
        for _ in range(500):
            lo, hi = sorted(rng.uniform(-10, 10, 2))
            value = float(rng.uniform(-5, 5))
            interval = self.interval(lo, hi)
            cached = interval * value
            original = interval * self.interval(value)
            self.assertEqual((cached.lo, cached.hi), (original.lo, original.hi))

    def test_cached_polynomial_bounds_match_original_extrema(self):
        rng = np.random.default_rng(19)
        for _ in range(12):
            plan = self.arm_module.Quintic(*rng.normal(size=(4, 3)), duration=float(rng.uniform(.2, 6)))
            for start, end in [sorted(rng.uniform(0, plan.duration, 2)) for _ in range(10)]:
                bounds = plan.bounds(start, end)
                for order in range(3):
                    for joint in range(3):
                        c = plan.coeff[:, joint].copy()
                        for _ in range(order):
                            c = np.arange(1, len(c)) * c[1:]
                        derivative = np.arange(1, len(c)) * c[1:]
                        roots = np.polynomial.polynomial.polyroots(derivative) if np.any(abs(derivative) > 1e-14) else []
                        lo, hi = start / plan.duration, end / plan.duration
                        points = [lo, hi, *[r.real for r in roots if abs(r.imag) < 1e-9 and lo < r.real < hi]]
                        values = np.polynomial.polynomial.polyval(points, c) / plan.duration**order
                        expected = self.interval.rounded(float(min(values)), float(max(values)))
                        actual = bounds[order][joint]
                        self.assertEqual((actual.lo, actual.hi), (expected.lo, expected.hi))

    def test_certification_memoization_preserves_decisions_and_motion(self):
        cached = self.arm_module.TwistArm(self.config)
        uncached = self.arm_module.TwistArm(self.config)
        uncached.kin.coefficients = uncached.kin.coefficients.__wrapped__
        targets = np.random.default_rng(42).uniform(cached.lower, cached.upper, (12, 3))
        for target in targets:
            for _ in range(5):
                cached.step(target, self.config.arm_dt)
                uncached.step(target, self.config.arm_dt)
                for attr in ['q', 'qd', 'qdd', 'accepted_target']:
                    np.testing.assert_array_equal(getattr(cached, attr), getattr(uncached, attr))
                self.assertEqual({k: v for k, v in cached.audit.items() if k != 'planning_seconds'},
                                 {k: v for k, v in uncached.audit.items() if k != 'planning_seconds'})
                self.assertLessEqual(max(abs(cached.qd)), self.config.joint_speed + 1e-8)
                self.assertLessEqual(max(abs(cached.qdd)), self.config.joint_acceleration + 1e-8)
                self.assertAlmostEqual(cached.fk()[0][2], self.config.height)

    def test_cpu_runtime_selection_and_actual_ppo_update(self):
        # Execute the actual factory/selection cell using a temporary output.
        previous_threads = torch.get_num_threads()
        previous_torch = torch.get_rng_state()
        previous_numpy = np.random.get_state()
        import random
        previous_python = random.getstate()
        try:
            torch.set_num_threads(1)
            with tempfile.TemporaryDirectory() as directory:
                namespace = dict(np=np, torch=torch, json=json, OUTPUT=Path(directory),
                    EXPERIMENT_CONFIG=self.config.__dict__, DEVICE=torch.device('cpu'), DEVICE_INFO={},
                    EXECUTION_MODE='cpu', CUDA_ERROR=None, NUM_ROBOTS=4, MIN_ROLLOUT_STEPS_PER_ROBOT=64,
                    verify_model_device=lambda *args, **kwargs: None)
                exec(''.join(self.notebook['cells'][41]['source']).replace('inline_planar', self.prefix), namespace)
                self.assertEqual(namespace['PHYSICS_DEVICE'], torch.device('cpu'))
                self.assertEqual(namespace['DEVICE'], torch.device('cpu'))
                env = namespace['TorchMultiRobotEnv'](self.config, 4, 'cpu')
                try:
                    model = namespace['make_multi_ppo'](env, 4, 'cpu', rollout_transitions=64)
                    model.learn(total_timesteps=64)
                    self.assertEqual(model.num_timesteps, 64)
                    self.assertEqual(model._n_updates, self.config.n_epochs)
                    self.assertGreater(model.runtime_timings['ppo_update_seconds'], 0)
                    self.assertGreater(model.runtime_timings['rollout_seconds'], 0)
                    self.assertTrue(all(torch.isfinite(v).all() for v in model.policy.parameters()))
                    # Production evaluation loads the archive with the base PPO
                    # class, even though training uses TimedPPO.
                    model.save(Path(directory) / 'policy')
                    restored = namespace['PPO'].load(Path(directory) / 'policy', device='cpu')
                    observation = env.reset()
                    np.testing.assert_array_equal(model.predict(observation, deterministic=True)[0],
                                                  restored.predict(observation, deterministic=True)[0])
                finally:
                    env.close()
        finally:
            torch.set_num_threads(previous_threads)
            torch.set_rng_state(previous_torch)
            np.random.set_state(previous_numpy)
            random.setstate(previous_python)

    def test_many_robots_preserve_temporal_rollout(self):
        with tempfile.TemporaryDirectory() as directory:
            namespace = dict(np=np, torch=torch, json=json, OUTPUT=Path(directory),
                EXPERIMENT_CONFIG=self.config.__dict__, DEVICE=torch.device('cpu'), DEVICE_INFO={},
                EXECUTION_MODE='cpu', CUDA_ERROR=None, NUM_ROBOTS=512, MIN_ROLLOUT_STEPS_PER_ROBOT=64,
                verify_model_device=lambda *args, **kwargs: None)
            exec(''.join(self.notebook['cells'][41]['source']).replace('inline_planar', self.prefix), namespace)
            self.assertEqual(namespace['ROLLOUT_STEPS_PER_ROBOT'], 64)
            self.assertEqual(namespace['ROLLOUT_TRANSITIONS'], 32768)
            self.assertGreaterEqual(namespace['ROLLOUT_STEPS_PER_ROBOT'] * self.config.dt, 6.4)
            import gymnasium as gym
            from stable_baselines3.common.vec_env import DummyVecEnv
            class ShapeOnlyEnv(gym.Env):
                observation_space = gym.spaces.Box(-np.inf, np.inf, (86,), np.float32)
                action_space = gym.spaces.Box(-1., 1., (5,), np.float32)
                def reset(self, *, seed=None, options=None):
                    super().reset(seed=seed)
                    return np.zeros(86, np.float32), {}
            env = DummyVecEnv([ShapeOnlyEnv for _ in range(512)])
            try:
                model = namespace['make_multi_ppo'](env, 512, 'cpu')
                self.assertEqual(model.n_steps, 64)
                self.assertEqual(model.rollout_buffer.buffer_size, 64)
                self.assertEqual(model.n_envs, 512)
                self.assertEqual(model.batch_size, self.config.batch_size)
                self.assertEqual(model.n_epochs, self.config.n_epochs)
            finally:
                env.close()

    def test_infeasible_goal_keeps_small_feasible_motion(self):
        arm = self.arm_module.TwistArm(self.config)
        # A feasible pose near the boundary found in the stopped episode.
        current = np.array([-.8950157147546816, 1.1861936193230265, .681055079286854])
        requested = np.array([-1.5811949729919434, 1.5179960789040652, .16926529789335776])
        arm.reset(current)
        request, goal, duration = arm.prepare_replan(requested)
        self.assertGreater(arm.goal_projection_scale, 0)
        self.assertLess(arm.goal_projection_scale, .125)
        self.assertGreater(np.linalg.norm(goal-current), 1e-8)
        arm.kin.full(goal)
        self.assertLess(np.linalg.norm(goal-current), np.linalg.norm(requested-current))
        self.assertGreater(duration, 0)
        module = __import__(self.prefix + '.rl.gpu_certificate', fromlist=['DeviceArmCertifier'])
        certifier = module.DeviceArmCertifier(arm, 'cpu', compile_checks=False)
        certifier.replan_many([arm], [requested])
        self.assertTrue(arm.audit['replan_accepted'])
        self.assertGreater(np.linalg.norm(arm.accepted_target-current), 1e-8)
        for _ in range(5):
            arm.advance(self.config.arm_dt)
            self.assertLessEqual(max(abs(arm.qd)), self.config.joint_speed + 1e-8)
            self.assertLessEqual(max(abs(arm.qdd)), self.config.joint_acceleration + 1e-8)

    def test_precontact_alignment_potential_has_useful_gradient(self):
        module = __import__(self.prefix + '.rl.planar_grasp.reward_shapes', fromlist=['entry_potential'])
        relative = np.array([[.35, 0.], [.10, 0.], [.10, .10]])
        values = module.entry_potential(self.config, relative, np.zeros(3))
        self.assertGreater(values[1], values[0])
        self.assertGreater(values[1], values[2])
        tensor_values = module.entry_potential(self.config, torch.tensor(relative), torch.zeros(3, dtype=torch.float64))
        np.testing.assert_allclose(values, tensor_values.numpy(), rtol=1e-12)

    def test_closed_circuits_do_not_earn_discounted_shaping_reward(self):
        module = __import__(self.prefix + '.rl.planar_grasp.reward_shapes', fromlist=['entry_potential'])
        gamma = self.config.gamma
        for center, amplitude in [(.12, .03), (.6, .2), (1.2, .2)]:
            x = center + amplitude * np.sin(np.linspace(0, 8*np.pi, 161))
            relative = np.stack((x, np.full_like(x, .10)), axis=-1)
            potential = module.entry_potential(self.config, relative, np.zeros(len(x)))
            insertion = self.config.reward_insertion * (gamma*potential[1:] - potential[:-1])
            discounted = gamma**np.arange(len(insertion))
            expected = self.config.reward_insertion * (gamma**len(insertion)*potential[-1] - potential[0])
            self.assertAlmostEqual(float(np.dot(discounted, insertion)), float(expected), places=10)
            self.assertLessEqual(float(np.dot(discounted, insertion)), 1e-12)
            distance = np.linalg.norm(relative, axis=-1)
            reach = self.config.reward_reach * (distance[:-1] - distance[1:])
            cost = -self.config.reward_distance * np.minimum(distance[1:], self.config.distance_cost_cap) * self.config.dt
            self.assertLess(float(np.dot(discounted, insertion + reach + cost)), 0.)

    def test_scalar_and_batched_shaping_use_agent_step_gamma_and_terminal_zero(self):
        from dataclasses import replace
        scalar_module = __import__(self.prefix + '.rl.planar_grasp.env', fromlist=['PlanarGraspEnv'])
        vector_module = __import__(self.prefix + '.rl.multi_gpu', fromlist=['TorchMultiRobotEnv'])
        shaping = __import__(self.prefix + '.rl.planar_grasp.reward_shapes', fromlist=['entry_potential'])
        for duration in [self.config.duration, self.config.dt]:
            config = replace(self.config, duration=duration)
            scalar = scalar_module.PlanarGraspEnv(config)
            vector = vector_module.TorchMultiRobotEnv(config, 1, 'cpu', auto_reset=False)
            try:
                scalar.reset(seed=1000);vector.seed(1000);vector.reset()
                _, _, yaw, relative, _ = scalar.state()
                initial_potential = shaping.entry_potential(config, relative, scalar.object_yaw-yaw)
                action = np.array([-1., 0., 0., 0., 0.], dtype=np.float32)
                _, reward, terminated, truncated, info = scalar.step(action)
                _, vector_reward, done, infos = vector.step(action[None])
                self.assertEqual(bool(done[0]), terminated or truncated)
                for key, value in info['reward_components'].items():
                    self.assertAlmostEqual(value, infos[0]['reward_components'][key], places=10)
                self.assertAlmostEqual(reward, float(vector_reward[0]), places=6)
                terminal = terminated or truncated
                if duration == config.dt:
                    self.assertTrue(terminated)
                    self.assertFalse(truncated)
                    self.assertFalse(infos[0]['TimeLimit.truncated'])
                    self.assertEqual(info['reason'], 'timeout')
                expected = -initial_potential if terminal else (config.gamma-1)*initial_potential
                self.assertAlmostEqual(info['reward_components']['insertion'], config.reward_insertion*expected, places=10)
                self.assertLess(info['reward_components']['distance'], 0.)
                self.assertLessEqual(abs(info['reward_components']['distance']), config.reward_distance*config.distance_cost_cap*config.dt+1e-12)
            finally:
                scalar.close();vector.close()

    def reward_search(self):
        return __import__(self.prefix + '.rl.reward_search', fromlist=['RewardObjective'])

    def test_reward_search_rejects_geometry_and_held_out_seed_leakage(self):
        search = self.reward_search()
        space = {'reward_reach': (1.,16.,True)}
        search.validate_search(self.config,space,[42],[3000,3001],[1000,2000],4,64,32)
        with self.assertRaises(ValueError):
            search.validate_search(self.config,{'table_height':(.1,2.,False)},[42],[3000],[1000],4,64,32)
        with self.assertRaises(ValueError):
            search.validate_search(self.config,space,[42],[1000],[1000,2000],4,64,32)
        with self.assertRaises(ValueError):
            search.validate_search(self.config,space,[42],[43],[1000],4,64,32)
        self.assertEqual(search.training_rungs(200000,4096),[53248,102400,151552,200704])

    def test_reward_search_uses_signed_penalties_and_fixed_success_anchor(self):
        search = self.reward_search()
        class Trial:
            def suggest_float(self,name,low,high,log):
                return {'reward_reach':8.,'reward_collision':30.,'reward_distance':1.}[name]
        weights = search.sampled_weights(Trial(),{'reward_reach':(1,16,True),'reward_collision':(10,80,True),'reward_distance':(.05,3,True)})
        self.assertEqual(weights,{'reward_reach':8.,'reward_collision':-30.,'reward_distance':1.})
        self.assertNotIn('reward_success',weights)

    def test_zero_or_equal_success_never_claims_optimized_improvement(self):
        from types import SimpleNamespace
        search = self.reward_search()
        def trial(number,value,baseline=False,state='COMPLETE'):
            return SimpleNamespace(number=number,value=value,state=SimpleNamespace(name=state),user_attrs={'baseline':baseline})
        base = trial(0,0.,True)
        baseline,best,selected,status = search.select_completed_trial([base,trial(1,0.),trial(2,.9,state='PRUNED')])
        self.assertIs(selected,base)
        self.assertEqual(status,'no_success_baseline_kept')
        base = trial(0,.2,True)
        self.assertIs(search.select_completed_trial([base,trial(1,.2)])[2],base)
        improved = trial(2,.3)
        self.assertIs(search.select_completed_trial([base,trial(1,.2),improved])[2],improved)
        with self.assertRaises(RuntimeError):search.select_completed_trial([trial(1,.5)])

    def test_search_validation_restores_training_rng_even_on_error(self):
        import random
        search = self.reward_search()
        before = search.rng_state()
        def evaluate(*args):
            random.random();np.random.random();torch.manual_seed(3000);torch.rand(2)
            return {'success_rate':.25}
        self.assertEqual(search.evaluate_preserving_rng(evaluate,None,self.config,[3000]),{'success_rate':.25})
        after = search.rng_state()
        self.assertEqual(before[0],after[0]);np.testing.assert_array_equal(before[1][1],after[1][1])
        self.assertEqual(before[1][2:],after[1][2:]);self.assertTrue(torch.equal(before[2],after[2]))
        def fail(*args):
            torch.manual_seed(999)
            raise RuntimeError('evaluation failure')
        with self.assertRaises(RuntimeError):search.evaluate_preserving_rng(fail,None,self.config,[3000])
        self.assertTrue(torch.equal(before[2],torch.get_rng_state()))

    def test_search_objective_runs_fresh_ppo_with_the_trial_weights(self):
        from dataclasses import replace
        search = self.reward_search()
        cfg = replace(self.config,duration=.2,batch_size=32,n_epochs=1)
        class Trial:
            number = 0
            def __init__(self):self.user_attrs={'baseline':True};self.reports=[]
            def suggest_float(self,*args,**kwargs):return 2.
            def set_user_attr(self,key,value):self.user_attrs[key]=value
            def report(self,value,step):self.reports.append((value,step))
            def should_prune(self):return False
        before = search.rng_state();threads=torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            with tempfile.TemporaryDirectory() as directory:
                namespace = dict(np=np,torch=torch,json=json,OUTPUT=Path(directory),EXPERIMENT_CONFIG=cfg.__dict__,
                    DEVICE=torch.device('cpu'),DEVICE_INFO={},EXECUTION_MODE='cpu',CUDA_ERROR=None,NUM_ROBOTS=4,
                    MIN_ROLLOUT_STEPS_PER_ROBOT=64,verify_model_device=lambda *args,**kwargs:None)
                exec(''.join(self.notebook['cells'][41]['source']).replace('inline_planar',self.prefix),namespace)
                initial=[]
                def model_factory(*args,**kwargs):
                    self.assertEqual(kwargs['experiment_config'].reward_distance,2.)
                    model=namespace['make_multi_ppo'](*args,**kwargs)
                    initial.append(model.num_timesteps)
                    return model
                trial=Trial()
                objective=search.RewardObjective(cfg,{'reward_distance':(.05,3.,True)},[42],[3000],1,4,64,32,
                    'cpu','cpu','cpu',namespace['TorchMultiRobotEnv'],model_factory,namespace['evaluation'].evaluate,
                    directory,RuntimeError)
                score=objective(trial)
                self.assertEqual(score,0.)
                self.assertEqual(initial,[0])
                self.assertEqual([step for _,step in trial.reports],[32,64])
                self.assertEqual(trial.user_attrs['actual_training_transitions'],64)
                path=Path(directory)/'trial_0000'/'seed_42'
                self.assertTrue((path/'final_model.zip').exists())
                self.assertEqual(json.loads((path/'config.json').read_text())['reward_distance'],2.)
                self.assertTrue(json.loads((path/'initialization.json').read_text())['fresh_initialization'])
        finally:
            search.restore_rng(before);torch.set_num_threads(threads)

    def test_search_pruning_closes_environment_and_preserves_progress(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        search=self.reward_search()
        class Pruned(Exception):pass
        class Trial:
            number=1
            def __init__(self):self.user_attrs={}
            def suggest_float(self,*args,**kwargs):return 8.
            def set_user_attr(self,key,value):self.user_attrs[key]=value
            def report(self,value,step):pass
            def should_prune(self):return True
        closed=[]
        class Model:
            num_timesteps=0
            def learn(self,total_timesteps,reset_num_timesteps):self.num_timesteps+=total_timesteps
            def save(self,path):Path(str(path)+'.zip').write_text('test checkpoint')
        env=SimpleNamespace(close=lambda:closed.append(True),profile={},arm_certifier=None)
        with tempfile.TemporaryDirectory() as directory,patch.object(search,'VecMonitor',lambda env,*args,**kwargs:env):
            objective=search.RewardObjective(self.config,{'reward_reach':(1,16,True)},[42],[3000],1,4,128,32,
                'cpu','cpu','cpu',lambda *args,**kwargs:env,lambda *args,**kwargs:Model(),
                lambda *args,**kwargs:{'success_rate':0.},directory,Pruned)
            trial=Trial()
            with self.assertRaises(Pruned):objective(trial)
            self.assertEqual(closed,[True])
            self.assertEqual(trial.user_attrs['actual_training_transitions'],32)
            completion=json.loads((Path(directory)/'trial_0001'/'seed_42'/'completed.json').read_text())
            self.assertEqual(completion['state'],'PRUNED')

    @unittest.skipUnless(importlib.util.find_spec('optuna') is not None,'Optuna unavailable in offline test environment')
    def test_actual_optuna_sqlite_study_and_resume(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        search=self.reward_search()
        class Model:
            num_timesteps=0
            def learn(self,total_timesteps,reset_num_timesteps):self.num_timesteps+=total_timesteps
            def save(self,path):Path(str(path)+'.zip').write_text('test checkpoint')
        env_factory=lambda *args,**kwargs:SimpleNamespace(close=lambda:None,profile={},arm_certifier=None)
        with tempfile.TemporaryDirectory() as directory,patch.object(search,'VecMonitor',lambda env,*args,**kwargs:env):
            args=(self.config,{'reward_reach':(1,16,True)},[42],[3000],[1000],1,2,1,8,2,
                'cpu','cpu','cpu',env_factory,lambda *args,**kwargs:Model(),lambda *args,**kwargs:{'success_rate':0.},directory,{},2026)
            selected,report=search.optimize_reward_weights(*args)
            self.assertEqual(report['status'],'no_success_baseline_kept')
            self.assertEqual(selected.reward_reach,self.config.reward_reach)
            self.assertTrue((Path(directory)/'study.sqlite3').exists())
            self.assertFalse(report['final_test_seeds_used'])
            selected,resumed=search.optimize_reward_weights(*args)
            self.assertEqual(resumed['trial_count'],2)

    def make_tensor_certifier(self, device='cpu'):
        module = __import__(self.prefix + '.rl.gpu_certificate', fromlist=['DeviceArmCertifier'])
        arm = self.arm_module.TwistArm(self.config)
        return arm, module.DeviceArmCertifier(arm, device, compile_checks=False)

    def test_tensor_certification_accepts_whole_safe_paths_and_rejects_unsafe(self):
        arm, certifier = self.make_tensor_certifier()
        cases = [([0., 0., 0.], 1.), ([.3, .2, .1], 2.),
                 ([.4, .4, .3], 4.), ([2., 1., 2.], .12)]
        plans = [self.arm_module.Quintic(arm.reference.q, np.zeros(3), np.zeros(3), np.array(target), duration)
                 for target, duration in cases]
        valid, counts = certifier.certify_many(plans)
        np.testing.assert_array_equal(valid, [True, True, True, False])
        self.assertGreater(counts[2], 1)  # Exercise adaptive subdivision.
        for plan, accepted in zip(plans, valid):
            if accepted:
                for t in np.linspace(0, plan.duration, 201):
                    q, v, a = arm.kin.motion(*plan.at(t))
                    self.assertTrue(np.all(q >= arm.model.lower - 1e-10))
                    self.assertTrue(np.all(q <= arm.model.upper + 1e-10))
                    self.assertLessEqual(max(abs(v)), self.config.joint_speed + 1e-8)
                    self.assertLessEqual(max(abs(a)), self.config.joint_acceleration + 1e-8)
        self.assertEqual(certifier.device.type, 'cpu')  # CUDA arithmetic exercised on CPU in CI.

    def test_bernstein_derivative_bounds_enclose_full_polynomials(self):
        arm, certifier = self.make_tensor_certifier()
        rng = np.random.default_rng(18)
        plans = [self.arm_module.Quintic(*rng.normal(size=(4, 3)), duration=float(rng.uniform(.2, 6)))
                 for _ in range(10)]
        controls = certifier._controls(certifier.tensor(np.stack([p.coeff for p in plans])),
                                       certifier.tensor([p.duration for p in plans]))
        left, right = certifier._split(controls)
        for i, plan in enumerate(plans):
            for start, end, bounds in [(0., 1., controls), (0., .5, left), (.5, 1., right)]:
                lo = bounds.lo[i].amin(1).numpy()
                hi = bounds.hi[i].amax(1).numpy()
                for fraction in np.linspace(start, end, 101):
                    values = np.stack(plan.at(fraction * plan.duration))
                    self.assertTrue(np.all(values >= lo), (i, start, fraction))
                    self.assertTrue(np.all(values <= hi), (i, start, fraction))

    def test_samples_never_replace_whole_interval_certification(self):
        from dataclasses import replace
        arm, certifier = self.make_tensor_certifier()
        certifier.c = replace(self.config, reference_max_depth=1)
        calls = []
        def inconclusive(u, v, a, midpoint):
            calls.append(len(midpoint))
            # Thirteen point checks pass; no whole interval can be certified.
            return torch.full((len(midpoint),), len(calls) == 1, dtype=torch.bool)
        certifier._check_chunks = inconclusive
        plan = self.arm_module.Quintic(arm.reference.q, np.zeros(3), np.zeros(3), arm.reference.q, 1.)
        valid, counts = certifier.certify_many([plan])
        self.assertFalse(valid[0])
        self.assertEqual(int(counts[0]), 3)
        self.assertEqual(calls, [13, 1, 2])

    def test_batched_environment_never_calls_cpu_certification(self):
        from unittest.mock import patch
        module = __import__(self.prefix + '.rl.multi_gpu', fromlist=['TorchMultiRobotEnv'])
        env = module.TorchMultiRobotEnv(self.config, 4, 'cpu')
        _, certifier = self.make_tensor_certifier()
        env.arm_certifier = certifier  # Exercise the CUDA coordination branch using CPU tensors.
        def cpu_certification_is_forbidden(*args):
            raise AssertionError('CPU interval certification was called')
        for reference in env.references:
            reference.arm.certify = cpu_certification_is_forbidden
        target = np.array([.3, .2, .1])
        actions = np.zeros((4, 5), np.float32)
        actions[:, 2:] = 2 * (target - env.references[0].arm.lower) / (env.references[0].arm.upper - env.references[0].arm.lower) - 1
        try:
            for _ in range(3):
                obs, reward, done, info = env.step(actions)
                self.assertTrue(np.isfinite(obs).all())
                self.assertTrue(np.isfinite(reward).all())
            self.assertGreater(certifier.profile['certificate_plans'], 0)
            self.assertTrue(all(e.arm.audit['certification_backend'] == 'cpu' for e in env.references))
            self.assertGreater(env.profile['gpu_certificate_s'], 0)
            from stable_baselines3 import PPO
            model = PPO('MlpPolicy', env, n_steps=4, batch_size=16, n_epochs=1,
                        device='cpu', seed=42, verbose=0)
            model.learn(total_timesteps=16)
            self.assertEqual(model.num_timesteps, 16)
            self.assertEqual(model._n_updates, 1)
            self.assertTrue(all(torch.isfinite(p).all() for p in model.policy.parameters()))
        finally:
            env.close()

    def test_rejected_batch_keeps_existing_safe_plan(self):
        arm, certifier = self.make_tensor_certifier()
        certifier.replan_many([arm], [np.array([.3, .2, .1])])
        self.assertTrue(arm.audit['replan_accepted'])
        safe_plan = arm.plan
        certifier.certify_many = lambda plans: (np.zeros(len(plans), bool), np.zeros(len(plans), np.int64))
        certifier.replan_many([arm], [np.array([.4, .3, .2])])
        self.assertIs(arm.plan, safe_plan)
        self.assertFalse(arm.audit['replan_accepted'])
        self.assertTrue(arm.audit['continuing_safe_plan'])
        arm.advance(self.config.arm_dt)
        self.assertGreater(arm.elapsed, 0)

    def test_interval_kernel_can_be_traced_as_one_dynamic_graph(self):
        arm, certifier = self.make_tensor_certifier()
        module = __import__(self.prefix + '.rl.gpu_certificate', fromlist=['TensorInterval'])
        plan = self.arm_module.Quintic(arm.reference.q, np.zeros(3), np.zeros(3), np.array([.3, .2, .1]), 2.)
        controls = certifier._controls(certifier.tensor(np.stack([plan.coeff])), certifier.tensor([plan.duration]))
        bounds = module.TensorInterval.rounded(controls.lo.amin(2), controls.hi.amax(2), controls.valid.all(2))
        check = torch.compile(certifier._check, backend='eager', fullgraph=True, dynamic=True)
        result = check(bounds[:, 0], bounds[:, 1], bounds[:, 2], certifier.tensor(plan.at(1.)[0][None]))
        self.assertTrue(result.all())

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA device unavailable')
    def test_cuda_certificate_device_and_decisions(self):
        arm, certifier = self.make_tensor_certifier('cuda')
        self.assertTrue(certifier.coeff.is_cuda)
        plans = [self.arm_module.Quintic(arm.reference.q, np.zeros(3), np.zeros(3),
                                       np.array([.3, .2, .1]), duration) for duration in [2., .02]]
        valid, counts = certifier.certify_many(plans)
        np.testing.assert_array_equal(valid, [True, False])


if __name__ == '__main__':
    unittest.main()
