import copy
import unittest
import torch
from experiments.pusht_lowrank.scripts.f_visual_vae import VisualVAEProjection


class VisualVAETest(unittest.TestCase):
    def test_rng_replay_and_deterministic_eval(self):
        torch.set_num_threads(2)
        before = torch.get_rng_state()
        p = VisualVAEProjection()
        self.assertTrue(torch.equal(before,torch.get_rng_state()))
        x = torch.randn(2,384,3,3)
        state = copy.deepcopy(p.state_dict())
        before = torch.get_rng_state()
        p.begin(True)
        expected = p(x)
        self.assertTrue(torch.equal(before,torch.get_rng_state()))
        p.load_state_dict(state)
        p.begin(False)
        self.assertTrue(torch.equal(expected,p(x)))
        p.eval()
        p.begin(True)
        expected = p(x)
        p.begin(False)
        self.assertTrue(torch.equal(expected,p(x)))
        self.assertEqual(expected.shape,(2,512,3,3))

    def test_losses_and_gradient_paths(self):
        p = VisualVAEProjection()
        x = torch.randn(2,384,3,3,requires_grad=True)
        p.begin(True)
        y = p(x)
        rec,kl = p.losses[0]
        mu = p.mu(p.encoder(x))
        torch.testing.assert_close(kl,0.5*mu.square().mean())
        # Target is detached: actual rec gradient must equal explicit detached target.
        state = copy.deepcopy(p.state_dict())
        g = torch.autograd.grad(rec,x,retain_graph=True)[0]
        # Verify decoder output target has no second gradient contribution directly.
        captured = []
        hook = p.decoder.register_forward_hook(lambda m,i,o: captured.append(o))
        p.load_state_dict(state)
        p.begin()
        y = p(x)
        expected = (captured[0]-x.detach()).square().mean()
        torch.testing.assert_close(p.losses[0][0],expected)
        actual_grad = torch.autograd.grad(p.losses[0][0], x, retain_graph=True)[0]
        target_detached_grad = torch.autograd.grad(expected, x, retain_graph=True)[0]
        torch.testing.assert_close(actual_grad, target_detached_grad)
        hook.remove()
        self.assertGreater(float(g.abs().sum()),0)
        y.square().mean().backward(retain_graph=True)
        self.assertGreater(float(x.grad.abs().sum()),0)
        self.assertIsNotNone(p.encoder[0].weight.grad)
        self.assertIsNotNone(p.projection.weight.grad)
        p.zero_grad()
        p.losses[0][0].backward()
        self.assertIsNotNone(p.decoder[0].weight.grad)
        self.assertIsNotNone(p.encoder[0].weight.grad)

if __name__ == '__main__':
    unittest.main()
