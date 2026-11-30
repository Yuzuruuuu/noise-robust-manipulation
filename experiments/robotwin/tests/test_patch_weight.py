import copy
import unittest

import torch

from experiments.robotwin.scripts.model import RMSLowRankProjection, RMSPatchWeightProjection
from experiments.robotwin.scripts.protocol import read_config, validate_config
from experiments.robotwin.scripts.protocol import digest
from experiments.robotwin.scripts.prepare_e_scenes import rebind


class PatchWeightTest(unittest.TestCase):
    def test_identity_rng_and_learning(self):
        torch.manual_seed(8)
        base = RMSLowRankProjection()
        inputs = torch.randn(2, 384, 14, 14)
        expected = base(inputs).detach()
        state = torch.get_rng_state().clone()
        gate = RMSPatchWeightProjection.from_lowrank(base)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertIs(gate.down, base.down)
        self.assertEqual(sum(p.numel() for p in gate.gate.parameters()), 8321)
        torch.testing.assert_close(gate(inputs), expected, rtol=0, atol=0)
        optimizer = torch.optim.AdamW(gate.parameters(), lr=.001)
        hidden = gate.gate[0].weight.detach().clone()
        for step in range(2):
            optimizer.zero_grad()
            gate(inputs).square().mean().backward()
            self.assertGreater(float(gate.gate[2].weight.grad.abs().sum()), 0)
            hidden_grad = float(gate.gate[0].weight.grad.abs().sum())
            self.assertEqual(hidden_grad, 0) if step == 0 else self.assertGreater(hidden_grad, 0)
            optimizer.step()
        self.assertFalse(torch.equal(hidden, gate.gate[0].weight))
        gate.capture = True
        gate(inputs)
        w = gate.captured_weights[-1]
        self.assertGreater(float((w[0]-w[1]).abs().sum()), 0)
        self.assertTrue(bool(((w >= 0) & (w <= 2)).all()))

    def test_intervention_preserves_rng_and_mean(self):
        gate = RMSPatchWeightProjection.from_lowrank(RMSLowRankProjection())
        torch.nn.init.normal_(gate.gate[2].weight)
        inputs = torch.randn(2, 384, 14, 14)
        gate.capture = True
        state = torch.get_rng_state()
        for intervention in ('normal', 'mean', 'shuffle', 'ones'):
            gate.intervention = intervention
            gate(inputs)
        normal, mean, shuffled, ones = gate.captured_weights
        torch.testing.assert_close(normal.mean((-2, -1)), mean.mean((-2, -1)))
        torch.testing.assert_close(normal.flatten(1).sort().values, shuffled.flatten(1).sort().values)
        self.assertTrue(torch.equal(ones, torch.ones_like(ones)))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_protocol_rejects_method_drift(self):
        config = read_config('E_lowrank_patch_weight.json')
        validate_config(config)
        for area, key, value in [('model', 'consistency', True), ('model', 'patch_weight', {}),
                                  ('training', 'batch_size_per_gpu', 32),
                                  ('training', 'consistency', {'weight': .1})]:
            bad = copy.deepcopy(config); bad[area][key] = value
            with self.assertRaises(ValueError): validate_config(bad)

    def test_scene_rebind_preserves_full_records_and_rejects_drift(self):
        d = read_config('D_lowrank_consistency.json')
        e = read_config('E_lowrank_patch_weight.json')
        frozen = {'config_sha256': digest(d), 'scenes': [
            {'seed': seed, 'initial_state': {'pose': [seed, 0, 1], 'objects': {'cup': [1, 2, 3]}}}
            for seed in range(200000, 200020)]}
        result = rebind(frozen, {'config': d}, e, 'source-hash')
        self.assertEqual(result['scenes'], frozen['scenes'])
        self.assertEqual(result['config_sha256'], digest(e))
        self.assertEqual(result['reuse_provenance']['selected_scenes_sha256'], digest(frozen['scenes']))
        bad = copy.deepcopy(frozen); bad['scenes'].reverse()
        with self.assertRaises(ValueError): rebind(bad, {'config': d}, e, 'source-hash')
        bad_e = copy.deepcopy(e); bad_e['training']['lr_start'] *= 2
        with self.assertRaises(ValueError): rebind(frozen, {'config': d}, bad_e, 'source-hash')


if __name__ == '__main__':
    unittest.main()
