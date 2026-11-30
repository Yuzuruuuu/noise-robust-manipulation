"""RoboTwin JPEG/RGB 到 B 模型观测的显式适配；不接收环境真值。"""

import importlib.util

import cv2
import numpy as np
import torch

from .protocol import ROOT


class ObservationAdapter:
    def __init__(self, config, statistics, device="cpu"):
        self.config, self.device = config, device
        path = (ROOT / config["agentic_root"] / "third_party/RoboTwin/data/decode_image_bit.py").resolve()
        spec = importlib.util.spec_from_file_location("robotwin_b_image_codec", path)
        self.codec = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.codec)
        self.statistics = {}
        for name in ("state_mean", "state_std", "action_mean", "action_std"):
            value = np.asarray(statistics[name], dtype=np.float32)
            if value.shape != (14,) or not np.isfinite(value).all():
                raise ValueError(f"Expected 14 finite values for {name}")
            if name.endswith("std") and np.any(value <= 0):
                raise ValueError("Normalization standard deviations must be positive")
            self.statistics[name] = torch.tensor(value, device=device)
        self.rgb_mean = torch.tensor([0.485, 0.456, 0.406], device=device)[:, None, None]
        self.rgb_std = torch.tensor([0.229, 0.224, 0.225], device=device)[:, None, None]

    def decode_training_frame(self, encoded):
        # Native decoder handles the legacy/marked distinction and already returns RGB.
        rgb = self.codec.decode_image_bit(encoded)
        size = self.config["model"]["image_size"]
        return cv2.resize(rgb, (size, size), interpolation=cv2.INTER_CUBIC)

    def simulator_frame(self, rgb):
        # Match the native collector's default JPEG quality and marker semantics.
        return self.decode_training_frame(self.codec.encode_image_bit(rgb))

    def prepare(self, resized_rgb, measured_state, corruptor=None, observation_index=0):
        state = np.asarray(measured_state, dtype=np.float32)
        if state.shape != (14,) or not np.isfinite(state).all():
            raise ValueError("Expected finite measured 14D state")
        result = {"observation.state": ((torch.tensor(state, device=self.device)
                   - self.statistics["state_mean"]) / self.statistics["state_std"])[None]}
        size = self.config["model"]["image_size"]
        for camera in self.config["cameras"]:
            rgb = resized_rgb[camera]
            if rgb.dtype != np.uint8 or rgb.shape != (size, size, 3):
                raise ValueError("Adapter requires resized uint8 RGB")
            if corruptor is not None:
                rgb = corruptor.apply(rgb, camera, observation_index)
            value = torch.from_numpy(rgb.copy()).to(self.device).permute(2, 0, 1).float() / 255
            result[f"observation.images.{camera}"] = ((value - self.rgb_mean) / self.rgb_std)[None]
        return result

    def unnormalize_action(self, action):
        if action.shape[-1] != 14 or not torch.isfinite(action).all():
            raise ValueError("Invalid normalized policy action")
        return action * self.statistics["action_std"] + self.statistics["action_mean"]
