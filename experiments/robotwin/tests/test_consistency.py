"""Exercise real ACT auxiliary forward/gradients with a small synthetic backbone."""
import copy
import sys
import unittest
from unittest.mock import patch

import torch
from torch import nn

from experiments.robotwin.scripts.protocol import ROOT, read_config, validate_config
sys.path.insert(0, str(ROOT / 'third_party/lerobot/src'))
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.dinoact.configuration_dinoact import DINOACTConfig
from lerobot.policies.dinoact.modeling_dinoact import DINOACTPolicy
from experiments.robotwin.scripts.model import RMSLowRankProjection
from experiments.robotwin.scripts.consistency import consistency_loss, feature_actions, sample_noise, training_loss


class TinyBackbone(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.embed_dim = 32
        self.conv = nn.Conv2d(3, 32, 1)
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        return {'feature_map': self.conv(x)}


class ConsistencyTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(42)
        self.config = read_config('D_lowrank_consistency.json')
        inputs = {f'observation.images.{name}': PolicyFeature(type=FeatureType.VISUAL, shape=(3, 2, 2))
                  for name in self.config['cameras']}
        inputs['observation.state'] = PolicyFeature(type=FeatureType.STATE, shape=(14,))
        cfg = DINOACTConfig(input_features=inputs,
                           output_features={'action': PolicyFeature(type=FeatureType.ACTION, shape=(14,))},
                           chunk_size=8, n_action_steps=8, dim_model=32, n_heads=4,
                           n_encoder_layers=1, n_decoder_layers=1, n_vae_encoder_layers=1,
                           dim_feedforward=64, latent_dim=8, dropout=0.1, use_rot6d_chordal_loss=False,
                           device='cpu')
        with patch('lerobot.policies.dinoact.modeling_dinoact.DINOv3ACTBackbone', TinyBackbone):
            self.policy = DINOACTPolicy(cfg)
        self.policy.model.encoder_img_feat_input_proj = RMSLowRankProjection.from_full_projection(
            self.policy.model.encoder_img_feat_input_proj, rank=16)
        self.batch = {name: torch.randn(2, *feature.shape) for name, feature in inputs.items()}
        self.batch.update(action=torch.randn(2, 8, 14), action_is_pad=torch.tensor([[False]*8, [False]*3+[True]*5]))

    def features(self):
        return [self.policy.model.backbone(self.batch[k])['feature_map']
                for k in self.policy.config.image_features]

    def test_zero_noise_deployment_equivalence_and_label_isolation(self):
        model = self.policy.model
        model.eval()
        expected = self.policy.predict_action_chunk(self.batch)
        model.train()
        features = self.features()
        before = torch.get_rng_state().clone()
        actual = feature_actions(model, self.batch, features)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        changed = {**self.batch, 'action': torch.full_like(self.batch['action'], 1e6)}
        torch.testing.assert_close(feature_actions(model, changed, features), actual, rtol=0, atol=0)
        loss = consistency_loss(model, self.batch, features, [torch.zeros_like(x) for x in features], sigma=0)
        self.assertEqual(loss.item(), 0)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertTrue(model.training)

    def test_aux_gradients_padding_checkpoint_equivalence_and_rng(self):
        model = self.policy.model
        features = self.features()
        before = torch.get_rng_state().clone()
        noise = sample_noise(features, [5, 11], 2, 42)
        again = sample_noise(features, [5, 11], 2, 42)
        for x, y in zip(noise, again): torch.testing.assert_close(x, y, rtol=0, atol=0)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        gradients = []
        for use_checkpoint in (False, True):
            self.policy.zero_grad()
            features = self.features()
            loss = consistency_loss(model, self.batch, features, noise, checkpoint_aux=use_checkpoint)
            self.assertGreater(loss.item(), 0)
            loss.backward()
            gradients.append({n:p.grad.clone() for n,p in model.named_parameters() if p.grad is not None})
            self.assertGreater(model.backbone.conv.weight.grad.abs().sum().item(), 0)
            self.assertIsNone(model.vae_encoder_action_input_proj.weight.grad)
            self.assertTrue(model.training)
        self.assertEqual(gradients[0].keys(), gradients[1].keys())
        for key in gradients[0]: torch.testing.assert_close(gradients[0][key], gradients[1][key])
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        features = self.features()
        with torch.no_grad():
            ref = feature_actions(model, self.batch, features)
            plus = feature_actions(model, self.batch, features, noise, 1)
            minus = feature_actions(model, self.batch, features, noise, -1)
            valid = (~self.batch['action_is_pad']).unsqueeze(-1).expand_as(plus)
            expected = ((plus-ref).square()+(minus-ref).square())[valid].mean()/(2*.05**2)
        torch.testing.assert_close(loss.detach(), expected)

    def test_supervised_identity_and_single_encoding(self):
        state = torch.get_rng_state().clone()
        expected, _ = self.policy(self.batch)
        torch.set_rng_state(state)
        actual, _ = training_loss(self.policy, self.batch, self.config, 0, 0, [0, 1], 564, weight_override=0)
        torch.testing.assert_close(expected, actual, rtol=0, atol=0)
        self.policy.model.backbone.calls = 0
        loss, values = training_loss(self.policy, self.batch, self.config, 0, 0, [0, 1], 564)
        self.assertEqual(self.policy.model.backbone.calls, 3)
        self.assertAlmostEqual(values['lambda'], .1/2820)
        loss.backward()
        self.assertEqual(self.policy.model.backbone.calls, 3)
        self.assertGreater(self.policy.model.vae_encoder_action_input_proj.weight.grad.abs().sum().item(), 0)
        validate_config(self.config)
        invalid = copy.deepcopy(self.config); invalid['model']['consistency'] = False
        with self.assertRaises(ValueError): validate_config(invalid)


if __name__ == '__main__':
    unittest.main()
