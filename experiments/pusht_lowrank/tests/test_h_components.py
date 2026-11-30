import unittest
import numpy as np
import torch
from torch import nn
from experiments.pusht_lowrank.scripts.h_prepare import allocation
from experiments.pusht_lowrank.scripts.h_model import SpatialPoseHead, budget, pose_objective, pose_target


class HComponents(unittest.TestCase):
    def test_exact_budget(self):
        expected={'H_B50':(23136,362,18100),'H_aug':(34704,543,27150),
                  'H_pose':(23136,362,18100),'H_full':(34704,543,27150),
                  'H_B_steps27150':(23136,362,27150)}
        for group,values in expected.items():
            b=budget(group)
            self.assertEqual(tuple(b[k] for k in ('count','batches','steps')),values)
        self.assertEqual(budget('H_full')['count']*50,budget('H_B_steps27150')['count']*75)
        self.assertEqual(budget('H_pose_spatial'), budget('H_pose'))
        self.assertEqual(budget('H_full_spatial'), budget('H_full'))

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

    def test_spatial_pose_target_and_objective(self):
        raw = torch.tensor([[0., 512., 0.], [256., 256., 2 * np.pi]], requires_grad=True)
        target = pose_target(raw, spatial=True)
        self.assertFalse(target.requires_grad)
        torch.testing.assert_close(target, torch.tensor([[0., 1., 0., 1.], [.5, .5, 0., 1.]]), atol=2e-7, rtol=0)

        head = SpatialPoseHead()
        self.assertEqual(sum(param.numel() for param in head.parameters()), 101708)
        self.assertEqual(head(torch.zeros(2, 128, 14, 14)).shape, (2, 4))
        prediction = target + torch.tensor([[.5, -2., 1., -1.], [0., 0., 0., 0.]])
        loss, position, orientation = pose_objective(nn.ModuleDict({'pose_head': head}), prediction, raw)
        torch.testing.assert_close(position, torch.tensor(.40625))
        torch.testing.assert_close(orientation, torch.tensor(.5))
        torch.testing.assert_close(loss, torch.tensor(.90625))

if __name__=='__main__':
    unittest.main()
