"""Training-only targets over the exact H merged index; GT never enters adapters."""
import json
from pathlib import Path

import numpy as np

from .h_augmentation import MixedDemonstrations
from .io_utils import sha256


class BBoxDemonstrations(MixedDemonstrations):
    def __init__(self, source, augmented, labels, chunk_size=8, expected_label_hash=None):
        super().__init__(source, augmented, chunk_size)
        self.labels_directory = Path(labels)
        path = self.labels_directory / 'manifest.json'
        if expected_label_hash is None or sha256(path) != expected_label_hash:
            raise ValueError('Labels must be explicitly pinned by accepted manifest hash')
        self.labels_manifest = json.loads(path.read_text())
        m = self.labels_manifest
        if (m['status'] != 'accepted' or m['source_cache_manifest_sha256'] != sha256(Path(source) / 'manifest.json')
                or m['frames'] != len(self.base) or m['cameras'] != self.manifest['cameras']
                or m['coordinate_definition'] != 'visible_mask_224_nearest_half_open_xyxy_div224'):
            raise ValueError('Label source/version/coordinate mismatch')
        for name, expected in m['files'].items():
            if sha256(self.labels_directory / name) != expected:
                raise ValueError(f'Label fingerprint mismatch: {name}')
        self.boxes = np.load(self.labels_directory / 'cup_bbox.npy', mmap_mode='r')
        self.valid = np.load(self.labels_directory / 'cup_bbox_valid.npy', mmap_mode='r')
        if (self.boxes.shape != (len(self.base), 3, 4) or self.boxes.dtype != np.float32
                or self.valid.shape != (len(self.base), 3) or self.valid.dtype != bool
                or not np.isfinite(self.boxes).all() or not self.valid.any()):
            raise ValueError('Invalid or wholly empty bbox supervision')

    def __getitem__(self, index):
        sample = super().__getitem__(index)
        # MixedDemonstrations preserves the source index even for dirty RGB.
        source_index = sample['index']
        sample['cup_bbox'] = np.array(self.boxes[source_index], copy=True)
        sample['cup_bbox_valid'] = np.array(self.valid[source_index], copy=True)
        return sample
