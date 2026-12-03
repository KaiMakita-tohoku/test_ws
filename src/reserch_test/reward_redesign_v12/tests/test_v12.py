from dataclasses import asdict
import unittest
from single_pickplace.factorial import CONDITIONS,EDGES,condition
from single_pickplace.progress_v11 import CANDIDATES,LABELS


class FactorialTests(unittest.TestCase):
    def test_only_requested_factor_changes(self):
        self.assertEqual({n for e in EDGES for n in e},set(CONDITIONS))
        for left,right in EDGES:
            ga,ra,fa=condition(left)
            gb,rb,fb=condition(right)
            self.assertEqual(ga,gb)
            self.assertEqual(ga,.995)
            for r in (ra,rb):
                self.assertTrue(r.grasp_metric)
                self.assertEqual(r.progress_rule,'record_positive')
                self.assertEqual((r.linear_base,r.stall_cost,r.clearance_scale),(0.,0.,0.))
                self.assertEqual((r.entry_distance,r.entry_weight),(.07,2.))
            diff={k for k,v in asdict(ra).items() if v!=asdict(rb)[k]}
            self.assertEqual(diff,{'study_v11'} if fa==fb else set())
        self.assertEqual(CANDIDATES[LABELS.index(CONDITIONS['V12-C'][0])],('grasp','b',.2,.5))
