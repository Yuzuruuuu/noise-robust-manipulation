"""协议风险检查：低秩/梯度、无验证集、配对、镜头时间一致性、RNG 隔离。"""

import copy
import unittest

import numpy as np
import torch
from torch import nn

from experiments.robotwin.scripts.corruptions import RGBCorruptor
from experiments.robotwin.scripts.model import RMSLowRankProjection
from experiments.robotwin.scripts.observations import ObservationAdapter
from experiments.robotwin.tests.fixtures import CODEC_WORKSPACE
from experiments.robotwin.scripts.protocol import (
    conditions, evaluation_manifest, learning_rate, read_config, training_budget, validate_config,
)


class ComponentsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.config = read_config("experiment.json")
        cls.config["agentic_root"] = str(CODEC_WORKSPACE)
        cls.noise = read_config("corruptions.json")
        cls.conditions = {c["id"]: c for c in conditions(cls.noise)}
        cls.rgb = np.random.default_rng(10).integers(0, 256, (224, 224, 3), dtype=np.uint8)

    def corruptor(self, name, seed=9):
        return RGBCorruptor(self.conditions[name], seed, self.noise)

    def test_projection_is_svd_truncation_and_preserves_rng(self):
        full = nn.Conv2d(384, 512, 1)
        before = torch.get_rng_state().clone()
        low = RMSLowRankProjection.from_full_projection(full)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        product = low.up.weight[:, :, 0, 0] @ low.down.weight[:, :, 0, 0]
        u, s, vh = torch.linalg.svd(full.weight[:, :, 0, 0].double(), full_matrices=False)
        reference = (u[:, :128] * s[:128]) @ vh[:128]
        torch.testing.assert_close(product.double(), reference, atol=1e-7, rtol=1e-4)
        self.assertEqual(int(torch.linalg.matrix_rank(product)), 128)
        self.assertEqual(sum(p.numel() for p in low.parameters()), 115200)
        x = torch.randn(2, 384, 14, 14, requires_grad=True)
        y = low(x)
        self.assertEqual(y.shape, (2, 512, 14, 14))
        y.square().mean().backward()
        self.assertGreater(x.grad.abs().sum(), 0)
        self.assertTrue(torch.isfinite(low(torch.zeros_like(x))).all())

    def test_no_validation_and_real_epoch_budget(self):
        validate_config(self.config)
        cfg = copy.deepcopy(self.config)
        cfg["training"]["validation_enabled"] = True
        with self.assertRaises(ValueError):
            validate_config(cfg)
        budget = training_budget(self.config, 130)
        self.assertEqual(budget["updates_per_epoch"], 3)
        self.assertEqual(budget["total_updates"], 150)
        self.assertAlmostEqual(learning_rate(self.config, 0, 150), 1e-4)
        self.assertAlmostEqual(learning_rate(self.config, 149, 150), 1e-5)

    def test_complete_paired_matrix(self):
        m = evaluation_manifest(self.config, self.noise)
        self.assertEqual(m["condition_count"], 25)
        self.assertEqual(len(m["runs"]), 500)
        self.assertEqual(len({r["id"] for r in m["runs"]}), 500)
        for seed in range(200000, 200020):
            group = [r for r in m["runs"] if r["scene_seed"] == seed]
            self.assertEqual(len(group), 25)
            self.assertEqual(len({r["corruption_seed"] for r in group}), 1)

    def test_native_codec_and_input_whitelist(self):
        import cv2
        statistics = {f"{kind}_{stat}": [value] * 14
                      for kind in ("state", "action")
                      for stat, value in (("mean", 0.0), ("std", 1.0))}
        adapter = ObservationAdapter(self.config, statistics)
        red = np.zeros((240, 320, 3), dtype=np.uint8)
        red[:, :, 0] = 255
        standard = adapter.codec.encode_image_bit(red)
        ok, legacy = cv2.imencode(".jpg", red)
        self.assertTrue(ok)
        for encoded in (standard, legacy):
            decoded = adapter.decode_training_frame(encoded)
            self.assertGreater(decoded[:, :, 0].mean(), 250)
            self.assertLess(decoded[:, :, 2].mean(), 5)
        np.testing.assert_array_equal(adapter.simulator_frame(red),
                                      adapter.decode_training_frame(standard))
        views = {camera: adapter.simulator_frame(red) for camera in self.config["cameras"]}
        views["privileged_metadata"] = {"object_pose": [0, 0, 0]}
        obs = adapter.prepare(views, np.zeros(14), self.corruptor("clean"))
        self.assertEqual(set(obs), {"observation.state"} |
                         {f"observation.images.{c}" for c in self.config["cameras"]})
        for name, value in obs.items():
            self.assertTrue(torch.isfinite(value).all())
        self.assertEqual(obs["observation.state"].shape, (1, 14))

    def test_clean_identity_no_alias_and_head_only_isolation(self):
        clean = self.corruptor("clean").apply(self.rgb, "head_camera", 0)
        np.testing.assert_array_equal(clean, self.rgb)
        self.assertFalse(np.shares_memory(clean, self.rgb))
        for name in self.conditions:
            c = self.corruptor(name)
            original = self.rgb.copy()
            out = c.apply(self.rgb, "head_camera", 0)
            self.assertEqual(out.shape, self.rgb.shape)
            self.assertEqual(out.dtype, np.uint8)
            np.testing.assert_array_equal(self.rgb, original)
            if name.endswith("head_only"):
                np.testing.assert_array_equal(c.apply(self.rgb, "left_camera", 0), self.rgb)
                np.testing.assert_array_equal(c.apply(self.rgb, "right_camera", 0), self.rgb)

    def test_noise_reproducibility_and_global_rng_isolation(self):
        np.random.seed(123)
        expected = np.random.random(10)
        np.random.seed(123)
        for family in ("gaussian", "shot"):
            a = self.corruptor(f"{family}_s2_all_cameras")
            b = self.corruptor(f"{family}_s2_all_cameras")
            image = a.apply(self.rgb, "head_camera", 12)
            np.testing.assert_array_equal(image, b.apply(self.rgb, "head_camera", 12))
            self.assertFalse(np.array_equal(image, a.apply(self.rgb, "head_camera", 13)))
            self.assertFalse(np.array_equal(image, a.apply(self.rgb, "left_camera", 12)))
        np.testing.assert_array_equal(np.random.random(10), expected)

    def test_lens_dirt_is_fixed_per_episode_and_nested_across_severity(self):
        previous = np.zeros(self.rgb.shape[:2], dtype=bool)
        for severity, coverage in enumerate((0.1, 0.2, 0.3), 1):
            c = self.corruptor(f"lens_dirt_s{severity}_all_cameras")
            alpha = c.dirt_alpha("head_camera", 224, 224)
            covered = alpha >= 0.5
            self.assertAlmostEqual(float(covered.mean()), coverage, delta=1 / (224 * 224))
            self.assertTrue(np.all(covered[previous]))
            previous = covered
            np.testing.assert_array_equal(c.apply(self.rgb, "head_camera", 0),
                                          c.apply(self.rgb, "head_camera", 99))
            self.assertFalse(np.array_equal(alpha, c.dirt_alpha("left_camera", 224, 224)))
            other = self.corruptor(f"lens_dirt_s{severity}_all_cameras", seed=10)
            self.assertFalse(np.array_equal(alpha, other.dirt_alpha("head_camera", 224, 224)))


if __name__ == "__main__":
    unittest.main()
