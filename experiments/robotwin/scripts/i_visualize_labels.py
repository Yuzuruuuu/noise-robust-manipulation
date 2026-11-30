"""Make per-episode first/middle/last three-view mask and bbox acceptance sheets."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .i_labels import mask_box


def sheet(directory, output):
    audit = json.loads((directory / 'replay_audit.json').read_text())
    boxes = np.load(directory / 'cup_bbox.npy')
    validity = np.load(directory / 'cup_bbox_valid.npy')
    indices = [0, len(boxes) // 2, len(boxes) - 1]
    rows = []
    for index in indices:
        cells = []
        for c, camera in enumerate(audit['cameras']):
            with np.load(directory / 'raw_sync' / f'{index:06d}_{camera}.npz') as raw:
                rgb = cv2.resize(raw['rgb'], (224, 224), interpolation=cv2.INTER_CUBIC)
                mask = cv2.resize(raw['cup_mask'].astype(np.uint8), (224, 224), interpolation=cv2.INTER_NEAREST).astype(bool)
                box, valid, area = mask_box(raw['cup_mask'])
                np.testing.assert_array_equal(box, boxes[index, c])
                if valid != validity[index, c]:
                    raise ValueError('Validity differs from raw mask')
                overlay = rgb.copy()
                overlay[mask] = (0.5 * overlay[mask] + 0.5 * np.array([255, 0, 0])).astype(np.uint8)
                if valid:
                    x1, y1, x2, y2 = np.rint(box * 224).astype(int)
                    cv2.rectangle(overlay, (x1, y1), (min(x2, 223), min(y2, 223)), (0, 255, 0), 1)
                canvas = np.full((256, 448, 3), 255, np.uint8)
                canvas[32:] = np.concatenate([rgb, overlay], axis=1)
                cv2.putText(canvas, f'{camera} frame={index} area={area}', (5, 21),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
                cells.append(canvas)
        rows.append(np.concatenate(cells, axis=1))
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output), cv2.cvtColor(np.concatenate(rows), cv2.COLOR_RGB2BGR))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episode', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    sheet(args.episode, args.output)


if __name__ == '__main__':
    main()
