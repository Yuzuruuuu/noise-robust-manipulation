import unittest
import numpy as np
import torch
from experiments.pusht_lowrank.scripts.h_prepare import allocation
from experiments.pusht_lowrank.scripts.h_model import budget, pose_target


class HComponents(unittest.TestCase):
    def test_exact_budget(self):
        expected={'H_B50':(23136,362,18100),'H_aug':(34704,543,27150),
                  'H_pose':(23136,362,18100),'H_full':(34704,543,27150),
                  'H_B_steps27150':(23136,362,27150)}
        for group,values in expected.items():
            b=budget(group)
            self.assertEqual(tuple(b[k] for k in ('count','batches','steps')),values)
        self.assertEqual(budget('H_full')['count']*50,budget('H_B_steps27150')['count']*75)

    def test_largest_remainder(self):
        lengths=[100]*184+[4736]
        counts=allocation(lengths)
        self.assertEqual(int(counts.sum()),11568)
        self.assertTrue(np.all(counts<=lengths))
        quotas=np.array(lengths)/2
        self.assertTrue(np.all(np.abs(counts-quotas)<1))

    def test_pose_wrap_and_detach(self):
        raw=torch.tensor([[0.,512.,0.],[256.,256.,2*np.pi]],requires_grad=True)
        q=pose_target(raw)
        self.assertFalse(q.requires_grad)
        torch.testing.assert_close(q,torch.tensor([[-1.,1.,0.,1.],[0.,0.,0.,1.]]),atol=2e-7,rtol=0)

if __name__=='__main__':
    unittest.main()
