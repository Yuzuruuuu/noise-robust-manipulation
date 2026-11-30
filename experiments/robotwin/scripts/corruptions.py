"""评测用 RGB 扰动；独立随机数，不修改调用者图像、状态或环境。"""

import hashlib
import math

import cv2
import numpy as np


def rng_for(seed, camera, family, frame):
    key = f"{seed}|{camera}|{family}|{frame}".encode()
    integer = int.from_bytes(hashlib.sha256(key).digest()[:8], "little")
    return np.random.default_rng(integer)


def gaussian_blur(image, sigma):
    if sigma <= 0:
        raise ValueError("Blur sigma must be positive")
    radius = math.ceil(3 * sigma)
    return cv2.GaussianBlur(image, (2 * radius + 1, 2 * radius + 1), sigma,
                            borderType=cv2.BORDER_REFLECT_101)


class RGBCorruptor:
    def __init__(self, condition, episode_seed, specification):
        self.condition = condition
        self.seed = episode_seed
        self.specification = specification
        self._fields = {}

    def dirt_alpha(self, camera, height, width):
        key = (camera, height, width)
        if key not in self._fields:
            settings = self.specification["lens_dirt"]
            rng = rng_for(self.seed, camera, "lens_dirt", 0)
            y, x = np.mgrid[:height, :width].astype(np.float32)
            x, y = (x + 0.5) / width, (y + 0.5) / height
            field = np.zeros((height, width), np.float32)
            for _ in range(settings["field_blobs"]):
                cx, cy = rng.uniform(0, 1, 2)
                rx, ry = rng.uniform(*settings["radius_range_fraction"], size=2)
                field += np.exp(-0.5 * (((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2))
            field /= max(float(field.max()), 1e-12)
            self._fields[key] = field
        field = self._fields[key]
        coverage = self.condition["parameters"]["coverage"]
        threshold = np.quantile(field, 1 - coverage)
        edge = self.specification["lens_dirt"]["soft_edge_field_width"]
        # coverage is the fraction of pixels with alpha >= 0.5, before opacity.
        return np.clip(0.5 + (field - threshold) / edge, 0, 1).astype(np.float32)

    def apply(self, image, camera, frame_index):
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Expected HWC uint8 RGB at policy input resolution")
        if frame_index < 0:
            raise ValueError("Frame index must be nonnegative")
        c = self.condition
        if c["family"] == "clean" or camera not in c["cameras"]:
            return image.copy()
        x = image.astype(np.float32) / 255.0
        p = c["parameters"]
        rng = rng_for(self.seed, camera, c["family"], frame_index)
        if c["family"] == "gaussian":
            x = x + rng.normal(0, p["sigma"], size=x.shape)
        elif c["family"] == "shot":
            x = rng.poisson(x * p["peak"]) / p["peak"]
        elif c["family"] == "gaussian_blur":
            x = gaussian_blur(x, p["sigma_px"])
        elif c["family"] == "lens_dirt":
            settings = self.specification["lens_dirt"]
            alpha = p["opacity"] * self.dirt_alpha(camera, *image.shape[:2])[..., None]
            blurred = gaussian_blur(x, p["blur_sigma_px"])
            tint = np.array(settings["brown_rgb"], dtype=np.float32)
            dirty = settings["tint_fraction"] * tint + (1 - settings["tint_fraction"]) * blurred
            x = (1 - alpha) * x + alpha * dirty
        else:
            raise ValueError(f"Unknown corruption family: {c['family']}")
        return np.rint(np.clip(x, 0, 1) * 255).astype(np.uint8)

    def apply_views(self, images, frame_index):
        return {camera: self.apply(image, camera, frame_index) for camera, image in images.items()}
