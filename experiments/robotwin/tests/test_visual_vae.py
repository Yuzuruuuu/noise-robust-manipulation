import copy
import unittest
import torch
from experiments.robotwin.scripts.visual_vae import VisualVAEProjection


class VisualVAETest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.module = VisualVAEProjection()
        self.x = torch.randn(2, 384, 14, 14, requires_grad=True)

    def test_independent_rng_and_replay(self):
        rng = torch.get_rng_state().clone()
        m = VisualVAEProjection()
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        state = copy.deepcopy(m.state_dict())
        first = m(self.x)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        m.load_state_dict(state, strict=True)
        m.begin()
        self.assertTrue(torch.equal(first, m(self.x)))
        self.assertFalse(torch.equal(first, m(self.x)))

    def test_shapes_gradients_and_reductions(self):
        m = self.module
        m.begin(True)
        out = m(self.x)
        self.assertEqual(tuple(out.shape), (2,512,14,14))
        self.assertEqual(m.records[0]['latent_shape'], [2,128,14,14])
        rec, kl = m.losses[0]
        x = self.x * torch.rsqrt(self.x.square().mean(1,keepdim=True)+1e-6)
        mu = m.mu(m.encoder(x))
        self.assertTrue(torch.allclose(kl, 0.5 * mu.square().mean()))
        out.square().mean().backward(retain_graph=True)
        for tensor in (self.x, m.encoder[0].weight, m.mu.weight, m.projection.weight):
            self.assertGreater(tensor.grad.abs().sum().item(), 0)
        m.zero_grad(); self.x.grad = None
        rec.backward()
        for tensor in (self.x, m.encoder[0].weight, m.decoder[0].weight):
            self.assertGreater(tensor.grad.abs().sum().item(), 0)

    def test_training_logging_preserves_samples_and_rng(self):
        m = self.module.train()
        initial = copy.deepcopy(m.state_dict())
        global_rng = torch.get_rng_state().clone()
        m.begin(False)
        unlogged = m(self.x).detach().clone()
        losses = [v.detach().clone() for v in m.losses[0]]
        visual_rng = m.generator.get_state().clone()
        m.load_state_dict(initial, strict=True)
        m.begin(True)
        logged = m(self.x)
        self.assertTrue(torch.equal(unlogged, logged))
        self.assertTrue(torch.equal(global_rng, torch.get_rng_state()))
        self.assertTrue(torch.equal(visual_rng, m.generator.get_state()))
        for expected, actual in zip(losses, m.losses[0]):
            self.assertTrue(torch.equal(expected, actual))

    def test_reconstruction_target_is_detached(self):
        m = self.module
        # Remove all input dependence from the encoder while keeping a nonzero
        # reconstruction error: a target gradient would then be the only path.
        with torch.no_grad():
            m.encoder[0].weight.zero_()
        m.begin()
        m(self.x)
        m.losses[0][0].backward()
        self.assertIsNotNone(self.x.grad)
        self.assertEqual(self.x.grad.abs().max().item(), 0.)

    def test_eval_mu_and_logging_invariance(self):
        m = self.module.eval()
        m.begin(False)
        state = m.generator.get_state().clone()
        first = m(self.x)
        m.begin(True)
        self.assertTrue(torch.equal(first, m(self.x)))
        self.assertTrue(torch.equal(state, m.generator.get_state()))
        m.intervention = 'zero'
        self.assertFalse(torch.equal(first, m(self.x)))


if __name__ == '__main__':
    unittest.main()
