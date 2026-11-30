"""只包含训练示范的缓存与动作窗口；不会创建验证集。"""

import json
from pathlib import Path

import numpy as np


class Demonstrations:
    def __init__(self, directory, chunk_size=8):
        self.directory, self.chunk_size = Path(directory), chunk_size
        self.manifest = json.loads((self.directory / "manifest.json").read_text())
        if self.manifest["split"] != "train_only":
            raise ValueError("Only the complete training dataset is allowed")
        self.arrays = {name: np.load(self.directory / f"{name}.npy", mmap_mode="r")
                       for name in ("rgb", "state", "action", "episode_end")}

    def __len__(self):
        return len(self.arrays["state"])

    def __getitem__(self, index):
        end = int(self.arrays["episode_end"][index])
        indices = np.arange(index, index + self.chunk_size)
        return {"index": index, "rgb": np.asarray(self.arrays["rgb"][index]).copy(),
                "state": np.asarray(self.arrays["state"][index]).copy(),
                "action": np.asarray(self.arrays["action"][np.minimum(indices, end - 1)]).copy(),
                "action_is_pad": indices >= end}


class BatchAdapter:
    def __init__(self, config, statistics, device):
        import torch
        self.config, self.device = config, device
        self.stats = {name: torch.tensor(value, dtype=torch.float32, device=device)
                      for name, value in statistics.items()}
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device)[None, None, :, None, None]
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device)[None, None, :, None, None]

    def __call__(self, batch):
        rgb = batch["rgb"].to(self.device, non_blocking=True).permute(0, 1, 4, 2, 3).float() / 255
        rgb = (rgb - self.mean) / self.std
        state = batch["state"].to(self.device, non_blocking=True)
        action = batch["action"].to(self.device, non_blocking=True)
        result = {"observation.state": (state - self.stats["state_mean"]) / self.stats["state_std"],
                  "action": (action - self.stats["action_mean"]) / self.stats["action_std"],
                  "action_is_pad": batch["action_is_pad"].to(self.device, non_blocking=True)}
        result.update({f"observation.images.{name}": rgb[:, i]
                       for i, name in enumerate(self.config["cameras"])})
        return result
