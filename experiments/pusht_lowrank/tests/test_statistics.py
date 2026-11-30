import unittest
import numpy as np
import torch
from experiments.pusht_lowrank.scripts.report import paired_statistics, wilson
from experiments.pusht_lowrank.scripts.analyze import Spectrum, trajectory_ci
from experiments.pusht_lowrank.scripts.common import learning_rate, consistency_weight, STEPS, WARMUP_STEPS

class StatisticsTests(unittest.TestCase):
    def test_paired_bootstrap_and_interaction(self):
        s=np.zeros((4,100,3))
        s[1,:,:]=1
        *_,d=paired_statistics(s,s)
        self.assertEqual(d['B-A']['ood']['success_ci95_pp'],[100.,100.])
        self.assertEqual(d['(D-B)-(C-A)']['ood']['success_ci95_pp'],[-100.,-100.])
        s=np.tile(np.random.default_rng(42).integers(0,2,(1,100,3)),(4,1,1))
        *_,d=paired_statistics(s,s)
        self.assertEqual(d['B-A']['ood']['success_ci95_pp'],[0.,0.])

    def test_wilson_boundaries(self):
        np.testing.assert_allclose(wilson(0),[0.,3.699349820698568],atol=1e-12)
        np.testing.assert_allclose(wilson(100),[96.30065017930144,100.],atol=1e-12)

    def test_centered_spectrum(self):
        s=Spectrum(4)
        s.add(torch.ones(2,4,2,2))
        self.assertTrue(s.result()['collapsed'])
        s=Spectrum(4)
        x=torch.arange(64,dtype=torch.float64).reshape(16,1,2,2)
        s.add(x.repeat(1,4,1,1))
        self.assertAlmostEqual(s.result()['effective_rank'],1.,places=8)
        self.assertAlmostEqual(s.result()['top_k_energy']['8'],1.)

    def test_mae_resamples_trajectories(self):
        errors=np.array([[[1.]],[[3.]],[[100.]]])
        valid=np.array([[[True]],[[True]],[[False]]])
        result=trajectory_ci(errors,valid,np.array([0,0,0]))
        self.assertEqual(result['mae_pixels'],2.)
        self.assertEqual(result['ci95'],[2.,2.])

    def test_schedule_endpoints(self):
        self.assertEqual(learning_rate(0),1e-4)
        self.assertEqual(learning_rate(STEPS-1),1e-5)
        self.assertAlmostEqual(consistency_weight(0),.1/WARMUP_STEPS)
        self.assertEqual(consistency_weight(WARMUP_STEPS-1),.1)
        self.assertEqual(consistency_weight(STEPS-1),.1)

if __name__=='__main__':
    unittest.main()
