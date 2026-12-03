"""Short offline diagnostics checks; no PPO or training dependencies."""
import unittest
import tempfile
from pathlib import Path
import numpy as np
from reserch_test.rl.whole_body.arm import ArmModel, transform, rpy
from reserch_test.rl.whole_body.config import WholeBodyConfig
from reserch_test.rl.whole_body.arm_diagnostics import dls, residual, tracking, load_targets, reachable_endpoint


class ArmDiagnosticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.arm=ArmModel(WholeBodyConfig())

    def test_full_fk_exact_seed(self):
        rng=np.random.default_rng(3)
        for q in rng.uniform(-2,2,(5,5)):
            result=dls(self.arm,self.arm.fk(q),q)
            self.assertTrue(result['strict_ok'])
            self.assertLess(result['orientation_error_rad'],1e-7)

    def test_instrumentation_matches_production(self):
        q=np.array(self.arm.config.initial_q)
        for desired in ([.2,.35,.78,.1,1.7],[.45,.5,.78,1.,3.]):
            target=transform(desired[:3],(0,desired[3],desired[4]))
            result=dls(self.arm,target,q); original=self.arm.solve(desired,q)
            self.assertAlmostEqual(result['position_error_m'],original['position_error_m'],places=10)
            self.assertAlmostEqual(result['orientation_error_rad'],original['orientation_error_rad'],places=10)
            if not original['accepted']:
                np.testing.assert_array_equal(original['q'],q)

    def test_rpy_convention_and_roll_projection(self):
        angles=np.array([.7,.2,-.4]);t=transform((.1,.2,.3),angles)
        np.testing.assert_allclose(rpy(t[:3,:3]),angles,atol=1e-10)
        projected=transform(t[:3,3],(0,angles[1],angles[2]))
        self.assertGreater(np.linalg.norm(t[:3,:3]-projected[:3,:3]),.5)

    def test_outside_bound_matches_production(self):
        q=np.array(self.arm.config.initial_q);pose=[5.,5.,5.,0.,0.]
        result=dls(self.arm,transform(pose[:3]),q);original=self.arm.solve(pose,q)
        self.assertEqual(result['iterations'],0)
        self.assertEqual(result['stop_reason'],'outside_bound')
        self.assertAlmostEqual(result['position_error_m'],original['position_error_m'])

    def test_saved_targets_are_not_reinterpreted(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'arm.csv'
            columns=['t',*(f'q{i+1}' for i in range(5)),
                     *(prefix+n for prefix in ('raw_target_','command_') for n in ('x','y','z','pitch','yaw'))]
            import csv
            with p.open('w',newline='') as f:
                f.write('# metadata\n');w=csv.writer(f);w.writerow(columns)
                for t in (0.,.02,.04):w.writerow([t,*([.1]*5),1,2,.78,.2,3,4,5,.78,.3,6])
            rows=load_targets(p,2)
            self.assertEqual(len(rows),4)
            np.testing.assert_allclose(rows[0]['pose'],[1,2,.78,.2,3])
            np.testing.assert_allclose(rows[1]['pose'],[4,5,.78,.3,6])

    def test_fixed_height_endpoints_have_zero_roll(self):
        for offset in (-.12,0,.12):
            q=np.array(self.arm.config.initial_q);q[0]+=offset;t=self.arm.fk(q)
            self.assertAlmostEqual(t[2,3],.78,places=7)
            self.assertLess(abs(rpy(t[:3,:3])[0]),1e-7)
        for sign in (-1,1):
            t=self.arm.fk(reachable_endpoint(self.arm,sign))
            self.assertAlmostEqual(t[2,3],.78,places=7)
            self.assertLess(abs(rpy(t[:3,:3])[0]),1e-7)

    def test_tracking_finite_and_joint_limits(self):
        rows=tracking(self.arm,.12)
        for row in rows:
            self.assertTrue(np.isfinite([v for v in row.values() if isinstance(v,(int,float))]).all())
            if row['mode']!='extended_fast_joints':
                self.assertLessEqual(row['joint_speed'],1+1e-9)
                self.assertLessEqual(row['joint_acceleration'],2+1e-9)
            for i in range(5):
                self.assertGreaterEqual(row[f'q_{i}'],self.arm.lower[i])
                self.assertLessEqual(row[f'q_{i}'],self.arm.upper[i])


if __name__=='__main__':unittest.main()
