import unittest
import numpy as np

from common import BASE
from dataset import split
from learning import score
from offline import pairs
from reward import coefficients, features


class ResearchTests(unittest.TestCase):
    def test_features(self):
        names=('safety_penalty','obstacle_entry','time','remaining_time_settlement','ir_first','grasp','carry_dense','goal','terminal')
        parts=dict(zip(names,(0.,-.3,-.02,-2.3,1.,30.,.34,60.,-5.)))
        row=dict(legacy=parts,broad_integral=[.01,.02,.03],cost=1.)
        base=np.array(features(row))
        self.assertAlmostEqual(base@coefficients(BASE),sum(parts.values())+.06-30.)
        new=BASE|dict(time=.4,obstacle=0.,safety=12.)
        self.assertAlmostEqual(base@coefficients(new)-base@coefficients(BASE),-2.32+.3+18.)

    def test_objective_ignores_reward(self):
        row=dict(reason='timeout',ee_min=.1,grasp=False,success=False,entry=True)
        same=score(row|{'train_reward':12345})
        self.assertEqual(same,score(row))
        self.assertEqual(score(row|{'unsafe':True}),0)
        self.assertGreater(same,score(row|{'entry':False,'ee_min':1.}))
        self.assertEqual(score(row|{'success':True}),1.)

    def test_grouping(self):
        self.assertEqual(split(90016),'optimization')
        g=dict(family='initial',seed=90016,split='optimization')
        a=[g|dict(kind='stop'),g|dict(kind='stochastic')]
        self.assertEqual(pairs(a,'optimization')[1].tolist(),[[1,0]])
        self.assertEqual(len(pairs(a,'validation')[1]),0)


if __name__=='__main__':
    unittest.main()
