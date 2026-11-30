"""Shared RGB observations for the RoDDy robot variants."""

import math
import time
from typing import Any

import cv2
import mros
import numpy as np
from mros.sensor_msgs.msg import CompressedImage


class RoddyCameraMixin:
    @property
    def _camera_topics(self) -> dict[str, str]:
        topics = {"head": getattr(self.config, "head_rgb_topic", None) or self.HEAD_RGB_TOPIC}
        for name in ("chest", "left_wrist", "right_wrist"):
            if getattr(self.config, f"using_{name}_camera", False):
                topics[name] = getattr(self, f"{name.upper()}_RGB_TOPIC")
        return topics

    @property
    def _cameras_ft(self) -> dict[str, tuple]:
        # The bundled camera publishers output 640x480 images.
        return {name: (480, 640, 3) for name in self._camera_topics}

    def _connect_cameras(self) -> None:
        for name, topic in self._camera_topics.items():
            setattr(self, f"{name}_rgb_subscriber", mros.subscribe(topic, CompressedImage, None))

    def _get_camera_observation(self) -> dict[str, np.ndarray]:
        return {
            name: self._read_camera_rgb(getattr(self, f"{name}_rgb_subscriber"), topic)
            for name, topic in self._camera_topics.items()
        }

    def _read_camera_rgb(self, subscriber: Any, topic: str) -> np.ndarray:
        timeout_s = getattr(self.config, "camera_timeout_s", None)
        deadline = None
        if timeout_s is not None:
            timeout_s = float(timeout_s)
            if not math.isfinite(timeout_s) or timeout_s <= 0:
                raise ValueError("camera_timeout_s must be finite and positive, or None")
            deadline = time.monotonic() + timeout_s

        # None preserves the legacy behavior of waiting for the first image.
        while deadline is None or time.monotonic() < deadline:
            msg = subscriber.readMsgRT()
            if msg is not None:
                image = self.compressed_msg_to_numpy(msg)
                if image is None:
                    raise ValueError(f"Failed to decode compressed image from {topic}")
                return image[:, :, ::-1].copy()
            time.sleep(0.005)
        raise TimeoutError(f"No camera image received from {topic} within {timeout_s:.3f}s")

    def compressed_msg_to_numpy(self, msg: CompressedImage) -> np.ndarray | None:
        """Decode a JPEG/PNG message as BGR, preserving the existing helper API."""
        try:
            return cv2.imdecode(np.frombuffer(msg.data, dtype=np.uint8), cv2.IMREAD_COLOR)
        except Exception:
            return None
