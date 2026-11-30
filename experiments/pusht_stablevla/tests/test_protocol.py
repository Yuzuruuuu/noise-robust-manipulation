import unittest
from unittest.mock import patch
import numpy as np
import torch
from ..scripts.common import ROOT, EXP, STEPS, learning_rate, read_json, sha256
from ..scripts.model import masked_l1
from ..scripts.report import arrays, differences


class ProtocolTests(unittest.TestCase):
    def test_fixed_schedule_and_data_protocol(self):
        self.assertEqual(STEPS, 36200)
        self.assertEqual(learning_rate(0), 1e-4)
        self.assertEqual(learning_rate(STEPS - 1), 1e-5)
        with self.assertRaises(ValueError):
            learning_rate(STEPS)
        for path in ['configs/evaluation.json', 'configs/initial_states.json',
                     'envs/pusht.py', 'envs/adapter.py', 'scripts/architecture.py', 'scripts/rollout.py']:
            self.assertEqual(sha256(EXP / path), sha256(ROOT / 'experiments/pusht_lowrank' / path))
        self.assertFalse(read_json(EXP / 'configs/method.json')['validation_enabled'])

    def test_padding_and_reduction(self):
        pred = torch.ones(2, 4, 2, requires_grad=True)
        target = torch.zeros_like(pred)
        pad = torch.tensor([[False, False, True, True], [False, False, False, False]])
        target[pad] = 1e6
        loss = masked_l1(pred, target, pad)
        self.assertEqual(loss.item(), .75)
        loss.backward()
        self.assertTrue(torch.equal(pred.grad[pad], torch.zeros_like(pred.grad[pad])))

    def test_paired_report_and_missing_results(self):
        sr = np.tile([1., 0., 1.], (100, 1))
        draws = np.random.default_rng(42).integers(0, 100, (10000, 100))
        result = differences(sr, sr, sr, sr, draws)
        self.assertEqual(result['ood']['success_ci95_pp'], [0., 0.])
        self.assertEqual(result['original']['coverage_difference'], 0.)
        with self.assertRaises(ValueError):
            arrays([])

    def test_rollout_chunk_stop_clip_and_failure(self):
        from ..scripts import rollout
        class FakeEnv:
            def __init__(self, *args):
                self.n = 0
            def reset(self, *args):
                return np.zeros((224, 224, 3), np.uint8), np.zeros(2, np.float32)
            def state(self):
                return np.zeros(5)
            def coverage(self):
                return .96 if self.n == 6 else .1
            def step(self, action):
                np.testing.assert_array_equal(action, [0, 512])
                self.n += 1
                return self.reset(), self.coverage(), self.n == 6, False
            def close(self):
                pass
        class Predictor:
            def reset(self):
                self.forward_count = 0
            def __call__(self, *args):
                self.forward_count += 1
                return np.tile([-1., 600.], (4, 1))
        with patch.object(rollout, 'PushTAdapter', FakeEnv):
            summary = rollout.run_episode(Predictor(), 200000, 'original')
            self.assertEqual(summary['executed_steps'], 6)
            self.assertEqual(summary['inference_steps'], [0, 4])
            self.assertEqual(summary['clip_count'], 6)
            self.assertTrue(summary['success_reach'])
            with patch.object(Predictor, '__call__', return_value=np.full((4, 2), np.nan)):
                bad = rollout.run_episode(Predictor(), 200000, 'original')
            self.assertFalse(bad['valid_run'])
            self.assertFalse(bad['success_reach'])
            self.assertEqual(bad['max_coverage'], 0.)


if __name__ == '__main__':
    unittest.main()
