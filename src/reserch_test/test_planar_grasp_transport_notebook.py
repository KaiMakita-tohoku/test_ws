"""Transport notebook invariants without installing notebook dependencies."""
import ast
import hashlib
import importlib.abc
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from dataclasses import replace

import numpy as np
import torch


class TransportNotebookTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.notebook=json.loads(Path(__file__).with_name('planar_grasp_colab_transport.ipynb').read_text())
        cls.sources={};cls.packages=set();cls.prefix='_transport_notebook_test'
        def register(name,source,package=False):
            cls.sources[name]=source
            if package:cls.packages.add(name)
        for i in [*range(9,39),40]:
            exec(''.join(cls.notebook['cells'][i]['source']).replace('inline_planar',cls.prefix),{'register':register})
        class Loader(importlib.abc.MetaPathFinder,importlib.abc.Loader):
            def find_spec(self,fullname,path=None,target=None):
                if fullname in cls.sources:return importlib.util.spec_from_loader(fullname,self,is_package=fullname in cls.packages)
            def create_module(self,spec):return None
            def exec_module(self,module):
                module.__file__='<transport-test:'+module.__name__+'>'
                exec(compile(cls.sources[module.__name__],module.__file__,'exec'),module.__dict__)
        cls.loader=Loader();sys.meta_path.insert(0,cls.loader)
        cfg=__import__(cls.prefix+'.rl.planar_grasp.config',fromlist=['TwistConfig'])
        for node in ast.parse(''.join(cls.notebook['cells'][4]['source'])).body:
            if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='EXPERIMENT_CONFIG' for t in node.targets):
                cls.config=cfg.TwistConfig(**eval(compile(ast.Expression(node.value),'<config>','eval'),{'np':np}))
        cls.scalar=__import__(cls.prefix+'.rl.planar_grasp.env',fromlist=['PlanarGraspEnv']).PlanarGraspEnv
        cls.vector=__import__(cls.prefix+'.rl.multi_gpu',fromlist=['TorchMultiRobotEnv']).TorchMultiRobotEnv
        cls.task=__import__(cls.prefix+'.rl.planar_grasp.transport_task',fromlist=['goal_state'])
        cls.geometry=__import__(cls.prefix+'.manipulator_environment',fromlist=['rotation'])

    @classmethod
    def tearDownClass(cls):
        sys.meta_path.remove(cls.loader)
        for name in list(sys.modules):
            if name==cls.prefix or name.startswith(cls.prefix+'.'):del sys.modules[name]

    def test_notebook_cells_compile_and_has_no_base_waypoints(self):
        for i,cell in enumerate(self.notebook['cells']):
            if cell['cell_type']=='code':compile(''.join(cell['source']),f'cell_{i}','exec')
        code='\n'.join(''.join(cell['source']) for cell in self.notebook['cells'] if cell['cell_type']=='code')
        for token in ['make_base_goal','reward_base_approach','base_goal_pose']:self.assertNotIn(token,code)

    def test_two_identical_tables_and_destination_in_workspace(self):
        env=self.scalar(self.config)
        try:
            env.reset(seed=1000)
            self.assertEqual(len(env.tables),2)
            self.assertEqual(tuple(env.tables[1].pose),(3.,-2.,0.))
            self.assertEqual(env.tables[0].size,env.tables[1].size)
            self.assertEqual(env.tables[0].height,env.tables[1].height)
            polygon=env.tables[1].polygon();xmin,xmax,ymin,ymax=self.config.workspace
            self.assertTrue(np.all((polygon[:,0]>xmin)&(polygon[:,0]<xmax)&(polygon[:,1]>ymin)&(polygon[:,1]<ymax)))
            scene=env.scene.from_dict(env.scene.to_dict())
            self.assertEqual(scene.additional_tables,env.scene.additional_tables)
        finally:env.close()

    def test_observation_contains_goal_and_remains_scalar_vector_consistent(self):
        a=self.scalar(self.config);b=self.vector(self.config,2,'cpu',auto_reset=False)
        try:
            obs,_=a.reset(seed=1000);b.seed(1000);batch=b.reset()
            self.assertEqual(obs.shape,(96,));self.assertEqual(batch.shape,(2,96))
            np.testing.assert_allclose(obs,batch[0],atol=2e-6,rtol=0)
            names=a.observation_names
            self.assertIn('destination_body_x',names);self.assertIn('carrying',names)
            self.assertAlmostEqual(obs[names.index('carrying')],0.)
        finally:a.close();b.close()

    def test_second_table_is_a_real_collision_obstacle(self):
        a=self.scalar(self.config);b=self.vector(self.config,1,'cpu',auto_reset=False)
        try:
            a.reset(seed=1000);a.drive.reset([3.,-2.,0.]);a.sync()
            b.pose[0]=b.geometry.tensor([3.,-2.,0.])
            action=np.zeros(5,np.float32)
            _,_,te,tr,info=a.step(action);_,_,done,infos=b.step(action[None])
            self.assertTrue(te);self.assertFalse(tr);self.assertTrue(done[0])
            self.assertEqual(info['reason'],'body_collision');self.assertEqual(infos[0]['reason'],'body_collision')
            self.assertTrue(info['collision_parts'])
        finally:a.close();b.close()

    def test_lidar_sees_destination_table(self):
        a=self.scalar(self.config);b=self.vector(self.config,1,'cpu',auto_reset=False)
        try:
            a.reset(seed=1000);pose=np.array([3.,-1.,-np.pi/2])
            scalar=a.lidar.scan(pose,a.tables,0.).ranges/5.
            vector=b.geometry.lidar(b.geometry.tensor(pose[None])).cpu().numpy()[0]
            np.testing.assert_allclose(scalar,vector,atol=1e-6,rtol=0)
            self.assertAlmostEqual(vector[0],.7/5.,places=6)
        finally:a.close();b.close()

    def test_support_checks_entire_object_and_yaw(self):
        positions=np.array([[3.,-2.],[3.49,-2.],[3.,-1.701]])
        yaws=np.array([0.,0.,np.pi/4])
        gap,supported,potential=self.task.goal_state(self.config,positions,yaws)
        np.testing.assert_array_equal(supported,[True,False,False])
        self.assertEqual(gap[0],0.);self.assertTrue(np.all(gap[1:]>0))
        tg,ts,tp=self.task.goal_state(self.config,torch.tensor(positions),torch.tensor(yaws))
        np.testing.assert_allclose(gap,tg.numpy(),atol=1e-12)
        np.testing.assert_array_equal(supported,ts.numpy())

    def pickup_pair(self):
        ref=self.scalar(self.config);ref.reset(seed=1000)
        yaw=np.pi/2-ref.drive.heading_offset;ref.close()
        cfg=replace(self.config,start=(.15,-.65,yaw),start_jitter=(0.,0.,0.))
        a=self.scalar(cfg,record=True);b=self.vector(cfg,1,'cpu',auto_reset=False)
        a.reset(seed=1);b.seed(1);b.reset()
        action=np.zeros(5,np.float32);action[0]=.22/cfg.max_speed
        action[2:]=2*(np.array(cfg.initial_arm)-a.arm.lower)/(a.arm.upper-a.arm.lower)-1
        pickup_reward=0.
        for _ in range(20):
            x=a.step(action);y=b.step(action[None])
            np.testing.assert_allclose(x[0],y[0][0],atol=3e-5,rtol=0)
            self.assertAlmostEqual(x[1],float(y[1][0]),places=5)
            self.assertFalse(x[2] or x[3]);self.assertFalse(y[2][0])
            pickup_reward+=x[4]['reward_components']['pickup']
            if x[4]['pickup_success']:break
        self.assertTrue(x[4]['pickup_success']);self.assertTrue(y[3][0]['pickup_success'])
        self.assertAlmostEqual(pickup_reward,cfg.reward_pickup)
        return cfg,a,b,action

    def test_pickup_continues_and_carried_object_tracks_reverse_motion(self):
        cfg,a,b,action=self.pickup_pair()
        try:
            old_xy=a.object_xy.copy();grasp_speed=a.grasp_speed
            action[0]=-.3/cfg.max_speed
            for _ in range(8):
                x=a.step(action);y=b.step(action[None])
                self.assertFalse(x[2] or x[3]);self.assertFalse(y[2][0])
                self.assertEqual(x[4]['task_phase'],'transport')
                self.assertTrue(x[4]['object_attached'])
                self.assertEqual(x[4]['reward_components']['pickup'],0.)
                np.testing.assert_allclose(a.object_xy,b.object_xy[0].numpy(),atol=3e-6,rtol=0)
                np.testing.assert_allclose(x[0],y[0][0],atol=3e-5,rtol=0)
                self.assertAlmostEqual(x[1],float(y[1][0]),places=5)
            self.assertLess(a.object_xy[1],old_xy[1])
            self.assertLess(a.drive.speed,0.)
            self.assertAlmostEqual(a.grasp_speed,grasp_speed)
        finally:a.close();b.close()

    def place_pair(self,release=True):
        cfg=replace(self.config,release_at_delivery=release)
        a=self.scalar(cfg);b=self.vector(cfg,1,'cpu',auto_reset=False)
        a.reset(seed=1);b.seed(1);b.reset()
        tool,local_yaw,_=a.arm.fk();attached=np.array([.05,0.]);yaw=-np.pi/2-local_yaw
        desired_xy=np.array([3.,-1.732])
        root=desired_xy-self.geometry.rotation(yaw)@(tool[:2]+self.geometry.rotation(local_yaw)@attached)
        pose=np.r_[root,yaw];a.drive.reset(pose);a.sync()
        for env in [a,b.references[0]]:
            grip=env.gripper;grip.attached_relative=attached.copy();grip.attached_relative_yaw=0.
            grip.geometric_grasp=True;grip.state='HOLD';grip.closed=True;grip.normal_entry=True
            grip.detected=True;grip.entry_state['entry_count']=1
        a.picked_up=True;a.state()
        b.pose[0]=b.geometry.tensor(pose);b.picked_up[0]=True;b.carrying[0]=True
        b.gripper_state[0]=2;b.normal[0]=True;b.detected[0]=True
        b.attached_relative[0]=b.geometry.tensor(attached);b.attached_yaw[0]=0.;b.state()
        return cfg,a,b

    def test_delivery_requires_settling_then_detaches_and_freezes_object(self):
        cfg,a,b=self.place_pair()
        try:
            for index in range(5):
                x=a.step(np.zeros(5,np.float32));y=b.step(np.zeros((1,5),np.float32))
                self.assertEqual(x[2],index==4);self.assertEqual(bool(y[2][0]),index==4)
                np.testing.assert_allclose(x[0],y[0][0],atol=3e-5,rtol=0)
                self.assertAlmostEqual(x[1],float(y[1][0]),places=5)
            self.assertTrue(x[4]['success']);self.assertTrue(x[4]['placed']);self.assertFalse(x[4]['object_attached'])
            self.assertTrue(y[3][0]['placed']);self.assertFalse(y[3][0]['object_attached'])
            placed=a.object_xy.copy();a.drive.reset([-1.,-1.,0.]);a.sync();a.state()
            np.testing.assert_array_equal(a.object_xy,placed)
            b.pose[0]=b.geometry.tensor([-1.,-1.,0.]);b.state()
            np.testing.assert_allclose(b.object_xy[0].numpy(),placed,atol=1e-12)
        finally:a.close();b.close()

    def test_held_delivery_option(self):
        cfg,a,b=self.place_pair(release=False)
        try:
            for _ in range(5):
                x=a.step(np.zeros(5,np.float32));y=b.step(np.zeros((1,5),np.float32))
            self.assertTrue(x[4]['success']);self.assertFalse(x[4]['placed']);self.assertTrue(x[4]['object_attached'])
            self.assertFalse(y[3][0]['placed']);self.assertTrue(y[3][0]['object_attached'])
        finally:a.close();b.close()

    def test_object_on_destination_without_pickup_is_not_success(self):
        a=self.scalar(self.config);b=self.vector(self.config,1,'cpu',auto_reset=False)
        try:
            a.reset(seed=1000);a.object_xy=np.array([3.,-2.]);a.object_yaw=0.
            b.object_xy[0]=b.geometry.tensor([3.,-2.]);b.object_yaw[0]=0.
            for _ in range(6):
                x=a.step(np.zeros(5,np.float32));y=b.step(np.zeros((1,5),np.float32))
                self.assertFalse(x[4]['success']);self.assertFalse(y[3][0]['success'])
                self.assertEqual(a.placement_elapsed,0.);self.assertEqual(float(b.placement_elapsed[0]),0.)
        finally:a.close();b.close()

    def test_moving_object_is_not_placed(self):
        cfg,a,b=self.place_pair()
        try:
            a.drive.speed=.2;b.velocity[0,0]=.2
            action=np.zeros(5,np.float32);action[0]=.2
            x=a.step(action);y=b.step(action[None])
            self.assertFalse(x[4]['delivered']);self.assertFalse(y[3][0]['delivered'])
            self.assertEqual(a.placement_elapsed,0.);self.assertEqual(float(b.placement_elapsed[0]),0.)
        finally:a.close();b.close()

    def test_slow_capture_does_not_start_transport(self):
        ref=self.scalar(self.config);ref.reset(seed=1000);yaw=np.pi/2-ref.drive.heading_offset;ref.close()
        cfg=replace(self.config,start=(.15,-.5,yaw),start_jitter=(0.,0.,0.))
        a=self.scalar(cfg);b=self.vector(cfg,1,'cpu',auto_reset=False)
        try:
            a.reset(seed=1);b.seed(1);b.reset()
            action=np.zeros(5,np.float32);action[0]=.1
            for _ in range(10):
                x=a.step(action);y=b.step(action[None])
                np.testing.assert_allclose(x[0],y[0][0],atol=3e-5,rtol=0)
                self.assertEqual(x[2],bool(y[2][0]))
                if x[2]:break
            self.assertTrue(x[2]);self.assertEqual(x[4]['reason'],'stopped_grasp')
            self.assertFalse(x[4]['pickup_success']);self.assertFalse(y[3][0]['pickup_success'])
            self.assertEqual(x[4]['reward_components']['pickup'],0.)
        finally:a.close();b.close()

    def test_leaving_table_resets_placement_dwell(self):
        cfg,a,b=self.place_pair()
        try:
            action=np.zeros(5,np.float32)
            for _ in range(2):a.step(action);b.step(action[None])
            original=a.drive.base_pose.copy();outside=original.copy();outside[1]+=.2
            a.drive.reset(outside);a.sync();a.state();b.pose[0]=b.geometry.tensor(outside);b.state()
            x=a.step(action);y=b.step(action[None])
            self.assertFalse(x[2]);self.assertFalse(y[2][0])
            self.assertEqual(a.placement_elapsed,0.);self.assertEqual(float(b.placement_elapsed[0]),0.)
            a.drive.reset(original);a.sync();a.state();b.pose[0]=b.geometry.tensor(original);b.state()
            for i in range(5):
                x=a.step(action);y=b.step(action[None])
                self.assertEqual(x[2],i==4);self.assertEqual(bool(y[2][0]),i==4)
        finally:a.close();b.close()

    def test_transport_potential_cannot_reward_a_closed_loop(self):
        phase=np.linspace(0,4*np.pi,121)
        positions=np.stack((1.+.2*np.cos(phase),-1.+.2*np.sin(phase)),-1)
        _,_,potential=self.task.goal_state(self.config,positions,np.zeros(len(phase)))
        gamma=self.config.gamma
        rewards=self.config.reward_transport*(gamma*potential[1:]-potential[:-1])
        self.assertLessEqual(float(np.dot(gamma**np.arange(len(rewards)),rewards)),1e-12)

    def test_controlled_pick_retreat_transport_and_place_without_teleporting(self):
        cfg,a,b,command=self.pickup_pair()
        def wrap(angle):return np.arctan2(np.sin(angle),np.cos(angle))
        def step(speed,turn):
            action=command.copy();action[0]=speed/cfg.max_speed;action[1]=turn/cfg.max_yaw_rate
            x=a.step(action);y=b.step(action[None])
            self.assertEqual(x[2],bool(y[2][0]))
            np.testing.assert_allclose(a.object_xy,b.object_xy[0].numpy(),atol=3e-6,rtol=0)
            self.assertFalse(x[4]['collision'])
            self.assertIsNone(x[4]['finger_penetration'])
            if x[2]:self.assertTrue(x[4]['success'])
            return x[4]
        def rotate(target):
            for _ in range(80):
                error=wrap(target-(a.drive.base_pose[2]+a.drive.heading_offset))
                if abs(error)<.005 and abs(a.drive.yaw_rate)<.02:return
                step(0.,float(np.clip(2*error,-.8,.8)))
            self.fail('controlled rotation did not converge')
        try:
            for _ in range(40):
                if a.drive.base_pose[1]<=-1.10:break
                step(-.3,0.)
            for _ in range(5):step(0.,0.)
            rotate(0.)
            for _ in range(180):
                dx=3.-a.drive.base_pose[0]
                if dx<.008:break
                error=wrap(-(a.drive.base_pose[2]+a.drive.heading_offset))
                step(float(np.clip(1.2*dx,0.,.55)),float(np.clip(2*error,-.5,.5)))
            for _ in range(8):step(0.,0.)
            rotate(-np.pi/2)
            for _ in range(120):
                if self.task.goal_state(cfg,a.object_xy,a.object_yaw)[1]:break
                error=wrap(-np.pi/2-(a.drive.base_pose[2]+a.drive.heading_offset))
                step(.12,float(np.clip(2*error,-.3,.3)))
            for _ in range(10):
                info=step(0.,0.)
                if info['success']:break
            self.assertTrue(info['success']);self.assertTrue(info['placed']);self.assertFalse(info['object_attached'])
            self.assertLess(a.drive.time,cfg.duration)
            self.assertTrue(self.task.goal_state(cfg,a.object_xy,a.object_yaw)[1])
            evaluation=__import__(self.prefix+'.rl.planar_grasp.evaluate',fromlist=['aggregate'])
            summary=evaluation.aggregate([info])
            self.assertEqual(summary['pickup_rate'],1.);self.assertEqual(summary['delivery_success_rate'],1.)
            self.assertEqual(summary['placement_rate'],1.)
            self.assertAlmostEqual(summary['mean_grasp_time_s'],info['grasp_time_s'])
            self.assertAlmostEqual(summary['mean_delivery_time_s'],a.drive.time)
            view=__import__(self.prefix+'.rl.planar_grasp.view',fromlist=['plot'])
            with tempfile.TemporaryDirectory() as directory:
                path=Path(directory)/'two_tables.png';view.plot(a,path)
                self.assertGreater(path.stat().st_size,1000)
        finally:a.close();b.close()

    def test_ppo_updates_with_new_observation_and_partial_episode_resets(self):
        from stable_baselines3 import PPO
        threads=torch.get_num_threads();torch.set_num_threads(1)
        env=self.vector(replace(self.config,duration=.2),4,'cpu')
        try:
            model=PPO('MlpPolicy',env,n_steps=4,batch_size=16,n_epochs=1,seed=42,device='cpu',verbose=0)
            model.learn(total_timesteps=16)
            self.assertEqual(model.observation_space.shape,(96,));self.assertEqual(model.num_timesteps,16)
            self.assertTrue(all(torch.isfinite(p).all() for p in model.policy.parameters()))
        finally:env.close();torch.set_num_threads(threads)


if __name__=='__main__':unittest.main()
