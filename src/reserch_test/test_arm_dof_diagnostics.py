"""Differential-kinematic checks; no learning or simulation rollouts."""
import unittest
import numpy as np
from reserch_test.rl.planar_grasp.arm import HeightArm
from reserch_test.rl.planar_grasp.config import Config
from reserch_test.rl.planar_grasp.dof_diagnostics import jacobian,tangent,spectrum,height_project,pose,solve_bounded,finite_step


class DOFTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.arm=HeightArm(Config());cls.q=cls.arm.q.copy();cls.j=jacobian(cls.arm.model,cls.q)
    def test_central_difference_stability(self):
        np.testing.assert_allclose(self.j,jacobian(self.arm.model,self.q,h=2e-5),atol=2e-8)
    def test_null_height_and_rank(self):
        for active,rank in [((0,1,2),2),((0,1,2,3),3),((0,1,2,4),2),((0,1,2,3,4),3)]:
            n=tangent(self.j,active);np.testing.assert_allclose(self.j[2]@n,0,atol=1e-8)
            self.assertEqual(spectrum(self.j,active)['planar_rank'],rank)
    def test_wrist_is_not_planar_control_axis(self):
        self.assertLess(np.linalg.norm(self.j[:,4]),1e-5)
    def test_finite_height_twist_projection(self):
        for angle in (-.5,.5):
            q=self.q.copy();q[3]=angle;q=height_project(self.arm.model,q,.795,.11)
            self.assertIsNotNone(q);self.assertAlmostEqual(pose(self.arm.model,q)[2],.795,places=7)
            self.assertGreaterEqual(self.arm.model.fk(q,True)[1][4,2],.795)
    def test_bounded_feasible_and_infeasible(self):
        a=np.eye(2);bounds=np.ones(2)
        self.assertTrue(solve_bounded(a,np.array([.2,-.3]),-bounds,bounds)['feasible'])
        self.assertFalse(solve_bounded(a,np.array([2.,0]),-bounds,bounds)['feasible'])
    def test_hard_height_cannot_be_traded_for_position(self):
        result=solve_bounded(np.eye(2),np.array([2.,0.]),-np.ones(2),np.ones(2),np.array([[1.,1.]]),np.zeros(1))
        self.assertFalse(result['feasible']);self.assertAlmostEqual(sum(result['rate']),0.,places=10)
    def test_current_manifold_derivative(self):
        q=np.array(self.arm.config.initial_arm);h=1e-5
        actual=np.column_stack([(pose(self.arm.model,self.arm.full(q+np.eye(2)[i]*h))-
            pose(self.arm.model,self.arm.full(q-np.eye(2)[i]*h)))/(2*h) for i in range(2)])
        t=np.zeros((5,2));t[0,0]=1;t[1,1]=1;t[2]=-self.j[2,:2]/self.j[2,2]
        np.testing.assert_allclose(actual,self.j@t,atol=1e-7)
    def test_finite_step_matches_jacobian(self):
        from reserch_test.mobile_manipulator_2d import MobileManipulator2D,DifferentialDrive2D
        from reserch_test.manipulator_environment import rotation
        drive=DifferentialDrive2D(MobileManipulator2D());base=np.array([-.55,-.72,.2])
        p=pose(self.arm.model,self.q);yaw=base[2]+p[3]
        ee=rotation(base[2])@p[:2]+base[:2]
        relative=rotation(yaw).T@(np.array(self.arm.config.object_xy)-ee)
        rate=np.array([.1,.05,0,0,0]);rate[2]=-self.j[2]@rate/self.j[2,2]
        row={'base':base,'q':self.q,'yaw':yaw,'object_relative':relative,'v':.2,'omega':.1}
        result=finite_step(self.arm,drive,row,rate)
        self.assertTrue(result['projection_valid']);self.assertLess(abs(result['height_error_m']),1e-7)
        self.assertLess(result['linearization_error_m_s'],.001)


if __name__=='__main__':unittest.main()
