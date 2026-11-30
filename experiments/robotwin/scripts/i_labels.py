"""Visible cup masks to normalized half-open boxes; no simulator dependency."""
import cv2
import numpy as np


def mask_box(mask, size=224):
    mask = np.asarray(mask)
    if mask.ndim != 2:
        raise ValueError('Expected a 2D cup instance mask')
    small = cv2.resize(mask.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST).astype(bool)
    y, x = np.nonzero(small)
    if len(x) == 0:
        return np.zeros(4, np.float32), False, 0
    box = np.array([x.min(), y.min(), x.max() + 1, y.max() + 1], np.float32) / size
    return box, True, int(small.sum())
