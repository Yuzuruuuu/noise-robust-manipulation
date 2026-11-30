"""原生数据对齐、轨迹尾部、统计范围和断点随机状态的回归检查。"""

import copy
import json
import random
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
import torch

from experiments.robotwin.scripts.dataset import BatchAdapter, Demonstrations
from experiments.robotwin.scripts.io_utils import sha256, write_json
from experiments.robotwin.scripts.observations import ObservationAdapter
from experiments.robotwin.tests.fixtures import CODEC_WORKSPACE
from experiments.robotwin.scripts.prepare_data import FIELDS, prepare
from experiments.robotwin.scripts.protocol import read_config
from experiments.robotwin.scripts.train import random_state, restore_random_state, save_checkpoint


class TrainingTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.config = read_config("experiment.json")
        self.config["agentic_root"] = str(CODEC_WORKSPACE)
        self.config["model"]["image_size"] = 16
        dummy = {f"{k}_{s}": [v] * 14 for k in ("state", "action") for s, v in (("mean", 0.), ("std", 1.))}
        self.codec = ObservationAdapter(self.config, dummy).codec
        self.entries = []
        for index, frames in enumerate((2, 3)):
            path = self.root / f"episode{index}.hdf5"
            state = np.repeat((100 * index + np.arange(frames, dtype=np.float32))[:, None], 14, axis=1)
            with h5py.File(path, "w") as f:
                for group, values in (("state", state), ("action", state + 1)):
                    for field, positions in zip(FIELDS, (slice(0, 6), slice(6, 7), slice(7, 13), slice(13, 14))):
                        f.create_dataset(f"{group}/{field}", data=values[:, positions])
                rgb = np.zeros((24, 32, 3), np.uint8); rgb[..., 0] = 255
                jpg = self.codec.encode_image_bit(rgb)
                for camera in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
                    f.create_dataset(f"vision/{camera}/colors", data=np.asarray([jpg] * frames, dtype=f"S{len(jpg)}"))
            self.entries.append({"path": path.name, "sha256": sha256(path), "frames": frames, "index": index,
                                 "seed": index, "expert_native_success": True})
        self.source = self.root / "dataset.json"
        write_json(self.source, {"status": "complete", "task": "place_empty_cup", "episodes": self.entries})

    def tearDown(self):
        self.temp.cleanup()

    def test_native_alignment_windows_and_train_only_statistics(self):
        manifest = prepare(self.config, self.source, self.root / "cache", expected_episodes=2)
        data = Demonstrations(self.root / "cache", chunk_size=4)
        self.assertEqual(len(data), 5)
        np.testing.assert_array_equal(data[0]["action"][:, 0], [1, 2, 2, 2])
        np.testing.assert_array_equal(data[0]["action_is_pad"], [False, False, True, True])
        np.testing.assert_array_equal(data[1]["action"][:, 0], [2, 2, 2, 2])
        np.testing.assert_array_equal(data[2]["action"][:, 0], [101, 102, 103, 103])
        self.assertEqual(manifest["statistics"]["state_mean"][0], np.mean([0, 1, 100, 101, 102]))
        self.assertEqual(manifest["split"], "train_only")
        self.assertGreater(data[0]["rgb"][0, :, :, 0].mean(), 250)
        batch = next(iter(torch.utils.data.DataLoader(data, batch_size=2)))
        prepared = BatchAdapter(self.config, manifest["statistics"], "cpu")(batch)
        self.assertEqual(prepared["action"].shape, (2, 4, 14))
        self.assertEqual(prepared["observation.state"].shape, (2, 14))
        self.assertNotIn("task", prepared)

    def test_reject_changed_source_and_test_seed_leakage(self):
        self.entries[0]["sha256"] = "bad"
        write_json(self.source, {"status": "complete", "task": "place_empty_cup", "episodes": self.entries})
        with self.assertRaisesRegex(ValueError, "modified"):
            prepare(self.config, self.source, self.root / "bad", expected_episodes=2)
        self.entries[0]["seed"] = 200000
        write_json(self.source, {"status": "complete", "task": "place_empty_cup", "episodes": self.entries})
        with self.assertRaisesRegex(ValueError, "overlap"):
            prepare(self.config, self.source, self.root / "leak", expected_episodes=2)

    def test_optimizer_and_rng_checkpoint_replays_next_update(self):
        random.seed(42); np.random.seed(42); torch.manual_seed(42)
        model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Dropout(.1), torch.nn.Linear(4, 2))
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

        def update():
            optimizer.zero_grad(set_to_none=True)
            x = torch.randn(5, 3) * (random.random() + np.random.random())
            model(x).square().mean().backward(); optimizer.step()

        update()
        path = self.root / "resume.pt"
        save_checkpoint(path, {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "rng": random_state()})
        update()
        expected = copy.deepcopy(model.state_dict())
        payload = torch.load(path, map_location="cpu", weights_only=False)
        model.load_state_dict(payload["model"]); optimizer.load_state_dict(payload["optimizer"])
        restore_random_state(payload["rng"]); update()
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, expected[name], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
