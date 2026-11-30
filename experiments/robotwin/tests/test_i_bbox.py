import copy
import unittest
import torch
from experiments.robotwin.scripts.i_bbox import CupBBoxHead, masked_bbox_loss
from experiments.robotwin.scripts.i_protocol import read_config, validate_config


class BBoxObjective(unittest.TestCase):
    def test_rng_isolation_query_and_gradient(self):
        before = torch.get_rng_state().clone()
        head = CupBBoxHead()
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        z = torch.randn(2, 8, 512, requires_grad=True)
        pred = head(z)
        self.assertTrue((pred[..., :2] <= pred[..., 2:]).all())
        self.assertTrue(((pred >= 0) & (pred <= 1)).all())
        loss = masked_bbox_loss(pred, torch.zeros_like(pred), torch.ones(2, 3, dtype=torch.bool))
        loss.backward()
        self.assertGreater(z.grad[:, 0].abs().sum().item(), 0)
        self.assertEqual(z.grad[:, 1:].abs().sum().item(), 0)
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters()))

    def test_mask_and_camera_mean_scale(self):
        pred = torch.full((2, 3, 4), 0.5, requires_grad=True)
        target = torch.zeros_like(pred)
        valid = torch.tensor([[True, False, False], [True, False, False]])
        loss = masked_bbox_loss(pred, target, valid)
        self.assertAlmostEqual(loss.item(), 0.475, places=6)
        self.assertAlmostEqual((0.1 * loss).item(), 0.0475, places=6)
        loss.backward()
        self.assertEqual(pred.grad[:, 1:].abs().sum().item(), 0)
        self.assertAlmostEqual(masked_bbox_loss(pred, target, torch.ones_like(valid)).item(), loss.item())

    def test_empty_is_differentiable_zero(self):
        pred = torch.full((2, 3, 4), 0.5, requires_grad=True)
        loss = masked_bbox_loss(pred, torch.zeros_like(pred), torch.zeros(2, 3, dtype=torch.bool))
        loss.backward()
        self.assertEqual(loss.item(), 0)
        self.assertEqual(pred.grad.abs().sum().item(), 0)

    def test_protocol_rejects_changed_weight(self):
        config = read_config('I_lowrank_augmentation_bbox.json')
        validate_config(config)
        config = copy.deepcopy(config)
        config['model']['bbox']['weight'] = 0.3
        with self.assertRaises(ValueError):
            validate_config(config)


if __name__ == '__main__':
    unittest.main()
