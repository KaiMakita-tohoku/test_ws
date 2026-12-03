"""Entry capture is absorbing; old leave/re-entry closure tests are retired."""
import unittest
import numpy as np
from reserch_test.rl.planar_grasp.env import Pinch
from reserch_test.rl.planar_grasp.config import Config

class EntryContactTests(unittest.TestCase):
    def entered(self):
        g=Pinch(Config());g.prime([.1,0],0);g.update([.05,0],0,.02);return g
    def test_post_capture_contact_keeps_attachment(self):
        g=self.entered();g.update([0,.12],0,.02)
        self.assertEqual(g.state,'HOLD');self.assertIsNone(g.penetration)
        np.testing.assert_allclose(g.attached_relative,[.05,0])
    def test_same_side_crossing_before_capture_fails(self):
        g=Pinch(Config());g.prime([0,.12],0);g.update([0,0],0,.02)
        self.assertEqual(g.state,'FAILED');self.assertIsNone(g.attached_relative)
    def test_reset_clears_attachment(self):
        g=self.entered();g.reset();self.assertIsNone(g.attached_relative)
        self.assertEqual(g.state,'OPEN');self.assertFalse(g.geometric_grasp)
    def test_capture_event_only_once(self):
        g=self.entered()
        for _ in range(5):g.update([.1,0],0,.02)
        self.assertEqual(g.entry_state['entry_count'],1)
    def test_failed_state_is_absorbing(self):
        g=Pinch(Config());g.prime([0,.12],0);g.update([0,0],0,.02)
        g.prime([.1,0],0);g.update([.05,0],0,.02)
        self.assertEqual(g.state,'FAILED');self.assertFalse(g.geometric_grasp)

if __name__=='__main__':unittest.main()
