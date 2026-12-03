"""Short whole-body kinematic/sensor/FSM/PPO checks. No PPO learning."""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

from reserch_test.manipulator_environment import Scene,Table,GraspObject,Box2D
from reserch_test.mobile_manipulator_2d import MobileManipulator2D,ARM_JOINTS,HOME_SLIDE
from reserch_test.rl.whole_body.config import WholeBodyConfig
from reserch_test.rl.whole_body.arm import ArmModel,transform,rpy
from reserch_test.rl.whole_body.motion import PoseTrajectory,JointTrajectory
from reserch_test.rl.whole_body.grasp import GeometricGripper
from reserch_test.rl.whole_body.geometry import WorldGeometry,polygon_distance
from reserch_test.rl.whole_body.core import WholeBodyCore,OBSERVATION_NAMES


def scene():return Scene(Table((.15,0.,0.),(1.,.6)),GraspObject((.15,-.18,0.),(.04,.04),z=.78),Box2D((1.5,-.85,0.),(.2,.2)))


def grasp_fixture(speed=.3,history=False):
    c=WholeBodyConfig(start_jitter=(0.,0.,0.),initial_speed=(speed,speed),close_seconds=.02,
        require_speed_history=history,arm_collision=False)
    arm=ArmModel(c);ee=arm.fk(c.initial_q);angles=rpy(ee[:3,:3])
    base=transform([*c.start_pose[:2],0.],[0.,0.,c.start_pose[2]])
    obj=base@ee@np.array([.115,-speed*.04,0.,1.])
    c=replace(c,ee_height=float(ee[2,3]),object_size=(.03,.03,.03),object_rpy=(float(angles[0]),float(angles[1]),0.))
    s=Scene(Table((*obj[:2],0.),(1.,1.),height=float(obj[2]-.015)),
            GraspObject((*obj[:2],float(angles[2])),(.03,.03),z=float(obj[2])),Box2D((1.,1.,0.),(.1,.1)),False)
    core=WholeBodyCore(c,s);core.reset(seed=1)
    encode=lambda value,bounds:2*(value-bounds[0])/(bounds[1]-bounds[0])-1
    action=np.array([2*speed/c.max_speed-1,0.,encode(ee[0,3],c.ee_x),encode(ee[1,3],c.ee_y),
                     encode(angles[1],c.ee_pitch),encode(angles[2],c.ee_yaw)])
    return core,action


class WholeBodyTests(unittest.TestCase):
    def test_actual_urdf_fk_matches_existing_snapshot(self):
        c=WholeBodyConfig();arm=ArmModel(c);robot=MobileManipulator2D()
        for q in (c.initial_q,(0.,.5,1.,.2,.1)):
            robot.set_state((0.,0.,0.),{**dict(zip(ARM_JOINTS,q)),'Left_Slide_Unit':HOME_SLIDE,'Right_Slide_Unit':HOME_SLIDE})
            np.testing.assert_allclose(arm.fk(q),robot.transforms['Gripper_Base_Link'],atol=1e-12)
        self.assertTrue(all(j['type']=='continuous' for j in arm.chain if j['name'] in ARM_JOINTS))

    def test_ik_pitch_yaw_limits_and_failure(self):
        c=WholeBodyConfig();arm=ArmModel(c);actual=arm.fk(c.initial_q);angles=rpy(actual[:3,:3])
        target=np.r_[actual[:3,3],angles[1:]];result=arm.solve(target,c.initial_q)
        self.assertTrue(result['accepted']);self.assertTrue(np.isfinite(result['q']).all())
        self.assertTrue(np.all(result['q']>=arm.lower));self.assertTrue(np.all(result['q']<=arm.upper))
        self.assertLess(abs(result['roll_residual_rad']),c.roll_tolerance)
        unreachable=arm.solve([100.,0.,.78,0.,0.],c.initial_q)
        self.assertEqual(unreachable['status'],'outside_bound')
        np.testing.assert_array_equal(unreachable['q'],c.initial_q)

    def test_singular_linear_solve_failure_is_safe(self):
        c=WholeBodyConfig();arm=ArmModel(c);ee=arm.fk(c.initial_q)
        desired=np.r_[ee[:3,3]+[.03,0.,0.],rpy(ee[:3,:3])[1:]]
        with patch('numpy.linalg.solve',side_effect=np.linalg.LinAlgError('singular')):
            result=arm.solve(desired,c.initial_q)
        self.assertFalse(result['accepted']);self.assertEqual(result['status'],'numerical_failure')
        np.testing.assert_array_equal(result['q'],c.initial_q);self.assertTrue(np.isfinite(result['q']).all())

    def test_ee_speed_acceleration_and_yaw_wrap(self):
        c=WholeBodyConfig();motion=PoseTrajectory([0.,0.,.78,0.,np.pi-.01],c)
        last=motion.pose.copy();old_velocity=motion.velocity.copy()
        for i in range(120):
            target=[(-1.)**(i//10),.5,.78,.9*(-1)**(i//7),-np.pi+.01]
            pose,velocity,acceleration=motion.step(target,.02)
            self.assertLessEqual(np.linalg.norm(velocity[:3]),c.ee_speed+1e-10)
            self.assertLessEqual(np.linalg.norm((velocity-old_velocity)[:3])/.02,c.ee_acceleration+1e-10)
            self.assertLessEqual(np.linalg.norm(velocity[3:]),c.ee_angular_speed+1e-10)
            physical_acc=np.sqrt(np.sum(acceleration[3:]**2)+(velocity[3]*velocity[4])**2)
            self.assertLessEqual(physical_acc,c.ee_angular_acceleration+1e-9)
            self.assertLessEqual(np.linalg.norm(pose[:3]-last[:3]),c.ee_speed*.02+1e-10)
            last=pose.copy();old_velocity=velocity.copy()
        wrap=PoseTrajectory([0.,0.,.78,0.,np.pi-.01],c)
        pose,_,_=wrap.step([0.,0.,.78,0.,-np.pi+.01],.02)
        self.assertGreater(pose[4],np.pi-.01)

    def test_joint_bounds_speed_acceleration(self):
        tracker=JointTrajectory([.8,-.8],[-1.,-1.],[1.,1.],1.,2.)
        old=np.zeros(2)
        for i in range(200):
            q,v,a=tracker.step([10.,-10.] if i<100 else [-10.,10.],.02)
            self.assertTrue(np.all(abs(q)<=1.+1e-10));self.assertTrue(np.all(abs(v)<=1.+1e-10))
            self.assertTrue(np.all(abs(v-old)<=2*.02+1e-9));old=v.copy()

    def test_body_limits_and_ik_safe_hold(self):
        c=WholeBodyConfig(initial_speed=(0.,0.),max_episode_seconds=.2)
        core=WholeBodyCore(c,scene());core.reset(seed=2);before=core.joints.q.copy()
        def failure(desired,q):return {'q':q.copy(),'accepted':False,'status':'numerical_failure','position_error_m':1.,'orientation_error_rad':1.,'roll_residual_rad':0.,'pitch_yaw_error_rad':1.}
        with patch.object(core.arm,'solve',side_effect=failure):
            obs,_,_,_,info=core.step([1.,1.,1.,1.,1.,1.])
        self.assertAlmostEqual(info['actual_velocity'][0],.08);self.assertAlmostEqual(info['actual_velocity'][1],.2)
        np.testing.assert_array_equal(core.joints.q,before);self.assertTrue(np.isfinite(obs).all())
        self.assertEqual(core.ik_failures,5)

    def test_pitch_yaw_actions_and_roll_command(self):
        core=WholeBodyCore(WholeBodyConfig(),scene());core.reset(seed=4)
        before=core.command.pose.copy();core.step([0.,0.,0.,0.,1.,.8])
        self.assertAlmostEqual(core.raw_target[3],core.config.ee_pitch[1])
        self.assertAlmostEqual(core.raw_target[4],core.config.ee_yaw[0]+.9*(core.config.ee_yaw[1]-core.config.ee_yaw[0]))
        self.assertGreater(core.command.pose[3],before[3]);self.assertGreater(core.command.pose[4],before[4])
        self.assertTrue(all(r['command_roll_rad']==0. for r in core.trace))
        self.assertTrue(all(r['command'][2]==core.config.ee_height for r in core.trace))

    def test_safety_intervention_separate_from_policy(self):
        velocities=[]
        for enabled in (False,True):
            c=WholeBodyConfig(safety_monitor=enabled,arm_collision=False,initial_speed=(.3,.3))
            core=WholeBodyCore(c,scene());core.reset(seed=3);pose=core.drive.base_pose.copy()
            front=max(p[:,0].max() for p in core.robot.collision_footprints().values())
            core.scene=replace(core.scene,table=Table((front+.2,pose[1],0.),(.2,2.)))
            core.geometry=WorldGeometry(c,core.scene)
            _,_,_,_,info=core.step([1.,0.,0.,0.,0.,0.]);velocities.append(info['actual_velocity'][0])
            self.assertEqual(info['safety_intervened'],enabled)
            self.assertEqual(core.episode_metrics()['safety_monitor_enabled'],enabled)
        self.assertLess(velocities[1],velocities[0])

    def test_b2_randomization_reproducible(self):
        from reserch_test.rl.configs import load_config
        config,_,data=load_config(Path(__file__).parent/'rl/experiments/b2.json')
        core=WholeBodyCore(config,Scene.from_dict(data['scene']))
        a,_=core.reset(seed=12);pa=core.drive.base_pose.copy();sa=core.scene.to_dict()
        b,_=core.reset(seed=12);np.testing.assert_array_equal(a,b);self.assertEqual(sa,core.scene.to_dict())
        core.reset(seed=13);self.assertFalse(np.array_equal(pa,core.drive.base_pose));self.assertNotEqual(sa,core.scene.to_dict())

    def test_lidar_height_and_sensor_offset(self):
        from reserch_test.rl.lidar_observation import PlanarLidar
        c=WholeBodyConfig(obstacles=((1.,0.,.45,.2,.2,.5,0.),))
        world=WorldGeometry(c,replace(scene(),table_enabled=False))
        scan=PlanarLidar().scan([.2,0.,0.],world.lidar_boxes(),0.)
        self.assertAlmostEqual(scan.ranges[0],.7,places=6)
        scan=PlanarLidar().scan([.2,0.,np.pi/2],world.lidar_boxes(),0.)
        self.assertAlmostEqual(scan.ranges[27],.7,places=6)
        table_world=WorldGeometry(c,scene())
        self.assertFalse(table_world.solids[0].intersects_height(c.lidar_height))
        self.assertTrue(all(s.intersects_height(c.lidar_height) for s in table_world.solids[1:5]))
        self.assertEqual(len(WorldGeometry(replace(c,lidar_height=2.),scene()).lidar_boxes()),0)
        far=replace(scene(),table=Table((10.,0.,0.),(1.,.6)),object=GraspObject((10.,-.18,0.),(.04,.04),z=.78))
        core=WholeBodyCore(WholeBodyConfig(),far);core.reset(seed=2)
        self.assertGreater(core.min_clearance,5.);self.assertEqual(core.min_lidar,5.)

    def test_clearance_and_safety_does_not_mutate_state(self):
        a=np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.]])
        self.assertAlmostEqual(polygon_distance(a,a+[1.04,0.]),.04)
        self.assertEqual(polygon_distance(a,a),0.)
        c=WholeBodyConfig(arm_collision=False);core=WholeBodyCore(c,scene());core.reset(seed=3)
        pose=core.drive.base_pose.copy();q=core.robot.joint_values.copy()
        max_x=max(p[:,0].max() for p in core.robot.collision_footprints().values())
        core.scene=replace(core.scene,table=Table((max_x+.14,pose[1],0.),(.2,2.)))
        core.geometry=WorldGeometry(c,core.scene)
        clearance,part=core.geometry.clearance(core.robot);self.assertAlmostEqual(clearance,.04,places=6)
        result=core.geometry.safety(core.robot,core.drive,.4,0.)
        self.assertTrue(result['predicted_collision']);self.assertTrue(result['near_obstacle'])
        np.testing.assert_array_equal(core.drive.base_pose,pose);self.assertEqual(core.robot.joint_values,q)
        rotating=core.geometry.safety(core.robot,core.drive,0.,1.2)
        self.assertGreaterEqual(rotating['prediction_horizon_s'],1.2/c.max_yaw_acceleration+c.safety_reaction_seconds)

    def test_arm_contact_proxy(self):
        geometry=WorldGeometry(WholeBodyConfig(),scene())
        points=np.array([[.15,0.,.9],[.15,0.,.65]])
        self.assertTrue(geometry.arm_contacts(points))

    def test_gripper_mesh_collision_and_static_feasibility(self):
        from reserch_test.rl.whole_body.audit import audit
        from reserch_test.rl.configs import load_config
        c=WholeBodyConfig();arm=ArmModel(c);geometry=WorldGeometry(c,scene())
        self.assertIn('Gripper_Base_Link',geometry.gripper_contacts(transform([.15,0.,.78]),.09,arm))
        self.assertEqual(geometry.gripper_contacts(transform([.15,-.4,.78],[0.,0.,np.pi/2]),.09,arm),[])
        c,_,data=load_config(Path(__file__).parent/'rl/experiments/b1.json');report=audit(c,Scene.from_dict(data['scene']))
        self.assertEqual(report['jacobian_rank'],5)
        self.assertTrue(report['static_preflight']['geometric_hold'])
        self.assertFalse(report['static_preflight']['physical_grasp'])
        self.assertEqual(report['static_preflight']['arm_gripper_contacts'],[])

    def test_detector_intersection_not_centre_only(self):
        c=WholeBodyConfig(close_seconds=.04);gripper=GeometricGripper(c)
        obj=transform([.16,0.,0.])
        gripper.update(np.eye(4),obj,[.04,.03,.03],.02)
        self.assertTrue(gripper.detected);self.assertEqual(gripper.state,'CLOSING')
        self.assertEqual(gripper.progress,0.)
        for _ in range(3):gripper.update(np.eye(4),obj,[.04,.03,.03],.02)
        self.assertEqual(gripper.state,'FAILED')

    def test_delay_geometric_hold_and_escape(self):
        c=WholeBodyConfig(close_seconds=.04)
        for escape in (False,True):
            grip=GeometricGripper(c);obj=transform([.11,0.,0.])
            grip.update(np.eye(4),obj,[.03,.03,.03],.02)
            self.assertTrue(grip.close_command);self.assertFalse(grip.closed)
            if escape:obj=transform([.5,0.,0.])
            grip.update(np.eye(4),obj,[.03,.03,.03],.02);self.assertFalse(grip.closed)
            grip.update(np.eye(4),obj,[.03,.03,.03],.02)
            self.assertEqual(grip.state,'FAILED' if escape else 'HOLD')
            self.assertFalse(grip.physical_grasp)

    def test_object_larger_than_opening_fails(self):
        grip=GeometricGripper(WholeBodyConfig(close_seconds=.02));obj=transform([.11,0.,0.])
        grip.update(np.eye(4),obj,[.03,.13,.03],.02);grip.update(np.eye(4),obj,[.03,.13,.03],.02)
        self.assertEqual(grip.state,'FAILED')

    def test_nonstop_geometric_success_and_stopped_failure(self):
        for speed,expected in ((.3,'success'),(0.,'stopped_grasp')):
            core,action=grasp_fixture(speed)
            _,_,terminated,truncated,info=core.step(action)
            self.assertTrue(terminated);self.assertFalse(truncated)
            self.assertEqual(info['reason'],expected);self.assertTrue(core.gripper.geometric_grasp)
            self.assertFalse(info['physical_grasp']);self.assertEqual(info['is_success'],speed>0)

    def test_pregrasp_speed_window(self):
        core,action=grasp_fixture(.3,True)
        _,_,terminated,_,info=core.step(action)
        self.assertTrue(terminated);self.assertEqual(info['reason'],'insufficient_motion_history')

    def test_body_collision_priority(self):
        core=WholeBodyCore(WholeBodyConfig(),scene());core.reset(seed=1)
        pose=core.drive.base_pose
        core.scene=replace(core.scene,table=Table((*pose[:2],0.),(.2,.2)))
        core.geometry=WorldGeometry(core.config,core.scene)
        _,_,done,_,info=core.step(np.zeros(6))
        self.assertTrue(done);self.assertEqual(info['reason'],'body_collision');self.assertFalse(info['is_success'])

    def test_gym_api_dimensions_and_seed(self):
        from reserch_test.rl.base_trajectory_env import BaseTrajectoryEnv
        from stable_baselines3.common.env_checker import check_env
        env=BaseTrajectoryEnv(WholeBodyConfig(max_episode_seconds=.2),scene())
        try:
            a,_=env.reset(seed=22);b,_=env.reset(seed=22);np.testing.assert_array_equal(a,b)
            self.assertEqual(a.shape,(114,));self.assertEqual(a.dtype,np.float32)
            self.assertEqual(len(OBSERVATION_NAMES),114);self.assertEqual(env.action_space.shape,(6,))
            check_env(env,warn=True)
        finally:env.close()

    def test_rgb_render_after_reset(self):
        import matplotlib
        matplotlib.use('Agg')
        from reserch_test.rl.base_trajectory_env import BaseTrajectoryEnv
        env=BaseTrajectoryEnv(WholeBodyConfig(max_episode_seconds=.1),scene(),render_mode='rgb_array')
        try:
            env.reset(seed=5);pixels=env.render()
            self.assertEqual(pixels.ndim,3);self.assertEqual(pixels.shape[2],3)
        finally:env.close()

    def test_csv_and_monolithic_ppo_save_load(self):
        from stable_baselines3 import PPO
        from reserch_test.rl.base_trajectory_env import BaseTrajectoryEnv
        from reserch_test.rl.whole_body.tools import export_arm
        from reserch_test.trajectory_tools import Trajectory
        env=BaseTrajectoryEnv(WholeBodyConfig(max_episode_seconds=.2),scene())
        try:
            model=PPO('MlpPolicy',env,n_steps=2,batch_size=2,device='cpu')
            self.assertEqual(model.policy.action_net.out_features,6)
            obs,_=env.reset(seed=2);action,_=model.predict(obs,deterministic=True);env.step(action)
            trajectory=env.core.trajectory();trajectory.validate_kinematics()
            with tempfile.TemporaryDirectory() as directory:
                root=Path(directory);trajectory.save(root/'base.csv');export_arm(trajectory,root/'arm.csv')
                loaded=Trajectory.load(root/'base.csv');self.assertEqual(loaded.metadata['arm_mode'],'recorded')
                model.save(root/'model.zip');restored=PPO.load(root/'model.zip',device='cpu')
                self.assertEqual(restored.predict(obs,deterministic=True)[0].shape,(6,))
                self.assertIn('q5',(root/'arm.csv').read_text())
        finally:env.close()

    def test_shared_cli_and_recorded_arm_replay(self):
        import contextlib,io,sys,json
        import matplotlib
        matplotlib.use('Agg')
        from stable_baselines3 import PPO
        from reserch_test.rl.base_trajectory_env import BaseTrajectoryEnv
        from reserch_test.rl.configs import save_config,PPOConfig
        from reserch_test.rl.evaluate_policy import main as evaluate_cli
        from reserch_test.rl.export_trajectory import main as export_cli
        from reserch_test.trajectory_tools import Trajectory
        c=WholeBodyConfig(max_episode_seconds=.1);env=BaseTrajectoryEnv(c,scene())
        try:
            with tempfile.TemporaryDirectory() as directory:
                root=Path(directory);model=PPO('MlpPolicy',env,n_steps=2,batch_size=2,device='cpu')
                model.save(root/'model.zip');save_config(root/'experiment.json',c,PPOConfig(),scene=scene().to_dict())
                with contextlib.redirect_stdout(io.StringIO()):
                    evaluate_cli(['--model',str(root/'model.zip'),'--episodes','1','--output',str(root/'evaluation.json')])
                    export_cli(['--model',str(root/'model.zip'),'--output',str(root/'base.csv')])
                self.assertTrue((root/'base_arm.csv').exists())
                report=json.loads((root/'evaluation.json').read_text());self.assertEqual(report['summary']['episodes'],1)
                trajectory=Trajectory.load(root/'base.csv')
                project=str(Path(__file__).parent);sys.path.insert(0,project)
                try:
                    from reserch_test.trajectory_view import TrajectoryView
                    view=TrajectoryView(trajectory,Scene.from_dict(trajectory.metadata['scene']),with_controls=False)
                    view.update(view.frame_count-1)
                    self.assertIn('recorded',view.reach_status)
                    import matplotlib.pyplot as plt
                    plt.close(view.fig)
                finally:sys.path.remove(project)
        finally:env.close()


if __name__=='__main__':unittest.main()
