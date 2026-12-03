"""Short constraints/solver/integration regression tests; never trains PPO."""
import unittest
import tempfile
from unittest.mock import patch
from dataclasses import replace
from pathlib import Path
import numpy as np
from reserch_test.rl.whole_body.arm import ArmModel,transform,rpy,rotation_log
from reserch_test.rl.whole_body.config import WholeBodyConfig
from reserch_test.rl.whole_body.feasible_arm import PoseProjector,ConsistentIK,FeasibleArmController,geometric_jacobian,pose5,log_error_jacobian
from reserch_test.rl.whole_body.motion import JointTrajectory
from reserch_test.rl.configs import load_config
from reserch_test.rl.whole_body.core import WholeBodyCore


class FeasibleArmTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c=WholeBodyConfig();cls.arm=ArmModel(cls.c);cls.q=np.array(cls.c.initial_q)

    def test_geometric_jacobian_matches_fk(self):
        q=self.q+.03;t,j=geometric_jacobian(self.arm,q)
        for i in range(5):
            trial=self.arm.fk(q+np.eye(5)[i]*1e-6)
            numerical=np.r_[(trial[:3,3]-t[:3,3])/1e-6,rotation_log(trial[:3,:3]@t[:3,:3].T)/1e-6]
            np.testing.assert_allclose(j[:,i],numerical,atol=1e-6)

    def test_constraint_jacobian_matches_fk(self):
        p=PoseProjector(self.arm);e,j=p.constraint(self.q)
        for i in range(5):
            np.testing.assert_allclose(j[:,i],(p.constraint(self.q+np.eye(5)[i]*1e-6)[0]-e)/1e-6,atol=1e-5)

    def test_so3_error_jacobian_matches_residual(self):
        target=transform((.1,.2,.7),(.7,-.6,2.));t,j=geometric_jacobian(self.arm,self.q)
        def error(q):
            t=self.arm.fk(q);return np.r_[target[:3,3]-t[:3,3],rotation_log(target[:3,:3]@t[:3,:3].T)]
        e=error(self.q);a=log_error_jacobian(e,j)
        for i in range(5):np.testing.assert_allclose(a[:,i],-(error(self.q+np.eye(5)[i]*1e-6)-e)/1e-6,atol=2e-6)

    def test_folded_fk_target_with_distant_initial_guess(self):
        q=np.array([-1.88553078,-3.09533153,1.80279751,1.03578761,1.289091])
        result=ConsistentIK(self.arm).solve(self.arm.fk(q),self.q)
        self.assertTrue(result['accepted'])
        self.assertLess(result['position_error_m'],self.c.consistent_ik_position_tolerance)

    def test_projection_prioritizes_height_roll_and_bounds(self):
        p=PoseProjector(self.arm)
        for desired in ([.46,.6,.78,.83,4.71],[-.3,.1,.78,-1.2,-1.5]):
            result=p.project(desired,self.q)
            self.assertTrue(result['accepted']);self.assertTrue(p.certified(result['q']))
            self.assertLess(abs(result['height_error_m']),self.c.projection_height_tolerance)
            self.assertLess(abs(result['roll_error_rad']),self.c.projection_roll_tolerance)
            np.testing.assert_allclose(result['transform'],self.arm.fk(result['q']))

    def test_yaw_periodicity(self):
        p=PoseProjector(self.arm);raw=pose5(self.arm.fk(self.q));other=raw.copy();other[4]+=2*np.pi
        a=p.project(raw,self.q);b=p.project(other,self.q)
        np.testing.assert_allclose(a['transform'],b['transform'],atol=1e-7)

    def test_fk_witness_ik_is_verified(self):
        p=PoseProjector(self.arm);r=p.project([.3,.4,.78,.3,2.],self.q)
        s=ConsistentIK(self.arm).solve(r['transform'],self.q,witness=r['q'])
        self.assertTrue(s['accepted']);self.assertTrue(p.certified(s['q']))
        self.assertLess(s['position_error_m'],self.c.consistent_ik_position_tolerance)
        self.assertLess(s['orientation_error_rad'],self.c.consistent_ik_orientation_tolerance)

    def test_bad_witness_rejected(self):
        with self.assertRaises(ValueError):ConsistentIK(self.arm).solve(transform((2,2,2)),self.q,witness=self.q)

    def test_unresolved_is_not_declared_unreachable(self):
        c=replace(self.c,consistent_ik_iterations=1);arm=ArmModel(c)
        s=ConsistentIK(arm).solve(transform((.2,.1,.7),(0,1.,2.)),self.q,multistart=False)
        self.assertEqual(s['status'],'numerical_failure');np.testing.assert_array_equal(s['q'],self.q)
        self.assertTrue(np.isfinite(s['candidate_q']).all())

    def test_outside_bound(self):
        s=ConsistentIK(self.arm).solve(transform((5,5,5)),self.q)
        self.assertEqual(s['status'],'outside_bound');self.assertFalse(s['accepted'])

    def test_failure_holds_previous_command(self):
        ctrl=FeasibleArmController(self.arm,self.q);original=ctrl.projector.project
        def fail(*a,**kw):
            r=original(*a,**kw);r['accepted']=False;return r
        with patch.object(ctrl.projector,'project',side_effect=fail):
            r=ctrl.step([.4,.5,.78,.2,2.],self.q,.02)
        self.assertFalse(r['ik']['accepted']);self.assertTrue(r['reference_hold'])
        np.testing.assert_array_equal(r['ik']['q'],self.q)

    def test_smoothing_output_is_recertified_and_limits_logged(self):
        ctrl=FeasibleArmController(self.arm,self.q);joints=JointTrajectory(self.q,self.arm.lower,self.arm.upper,1.,2.)
        start=ctrl.pose.copy()
        for _ in range(12):
            r=ctrl.step([.4,.5,.78,.3,2.],joints.q,.02)
            self.assertTrue(ctrl.projector.certified(ctrl.reference_q))
            if not r['reference_acceleration_exception']:
                self.assertLessEqual(np.linalg.norm(r['acceleration'][:3]),self.c.ee_acceleration+1e-8)
                self.assertLessEqual(np.linalg.norm(r['angular_acceleration']),self.c.ee_angular_acceleration+1e-8)
            self.assertLessEqual(np.linalg.norm(r['velocity'][:3]),self.c.ee_speed+1e-8)
            q,qd,qdd=joints.step(r['ik']['q'],.02)
            self.assertLessEqual(np.max(abs(qdd)),2.+1e-8)
        self.assertGreater(np.linalg.norm(ctrl.pose-start),1e-4)

    def test_new_config_changes_only_arm_control(self):
        root=Path(__file__).parent/'rl/experiments'
        old,oldppo,_=load_config(root/'b1.json');new,newppo,_=load_config(root/'b1_projected.json')
        self.assertEqual(replace(new,arm_control_mode='legacy'),old);self.assertEqual(newppo,oldppo)

    def test_core_dimensions_and_trace(self):
        root=Path(__file__).parent/'rl/experiments/b1_projected.json'
        from reserch_test.manipulator_environment import Scene
        config,_,data=load_config(root);core=WholeBodyCore(config,Scene.from_dict(data['scene']))
        obs,_=core.reset(seed=1);self.assertEqual(obs.shape,(114,))
        obs,_,_,_,_=core.step(np.zeros(6))
        self.assertTrue(np.isfinite(obs).all());self.assertIn('arm_control',core.trace[-1])
        self.assertEqual(len(core.trace[-1]['action']),6)
        self.assertIn('projection_failure_fraction',core.episode_metrics())
        from reserch_test.trajectory_tools import Trajectory
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'base.csv';core.trajectory().save(path);loaded=Trajectory.load(path)
            self.assertIn('arm_control',loaded.metadata['whole_body_trace'][-1])


if __name__=='__main__':unittest.main()
