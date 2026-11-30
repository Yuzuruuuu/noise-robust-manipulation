"""Verify the ablation removes the bottleneck but preserves RMS, weights and RNG."""
import copy
import unittest

import torch
from torch import nn

from experiments.robotwin.scripts.model import RMSFullProjection
from experiments.robotwin.scripts.protocol import read_config, training_budget, validate_config


class FullBaselineTest(unittest.TestCase):
    def test_dense_projection_preserves_weights_rng_and_gradient(self):
        torch.manual_seed(42)
        full = nn.Conv2d(384, 512, 1)
        before = torch.get_rng_state().clone()
        weights = full.weight.detach().clone()
        projection = RMSFullProjection(full)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertIs(projection.full, full)
        self.assertTrue(torch.equal(weights, projection.full.weight))
        self.assertEqual(sum(p.numel() for p in projection.parameters()), 384 * 512 + 512)
        self.assertEqual(sum(isinstance(m, nn.Conv2d) for m in projection.modules()), 1)
        self.assertEqual(int(torch.linalg.matrix_rank(weights[:, :, 0, 0])), 384)
        x = torch.randn(2, 384, 3, 3, requires_grad=True)
        normalized = x * torch.rsqrt(x.square().mean(1, keepdim=True) + 1e-6)
        torch.testing.assert_close(projection(x), full(normalized), rtol=0, atol=0)
        projection(x).square().mean().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertGreater(full.weight.grad.abs().sum(), 0)

    def test_full_config_matches_training_budget_and_rejects_bottleneck(self):
        b = read_config("experiment.json")
        a = copy.deepcopy(b)
        a["method"], a["model"]["rank"] = "A_full", None
        validate_config(a)
        self.assertEqual(training_budget(a, 36088), training_budget(b, 36088))
        a["model"]["rank"] = 128
        with self.assertRaises(ValueError):
            validate_config(a)


if __name__ == "__main__":
    unittest.main()
