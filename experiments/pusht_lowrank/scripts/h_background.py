"""User-approved source-foreground-preserving background replacement; never rerender objects."""
import argparse
from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image
from .common import EXP, ROOT, read_json, write_json, sha256
from ..envs.adapter import background


def composite(original, native):
    # White is the source renderer's background; keep every non-white pixel,
    # including contact markers and antialiased boundary mixtures, exactly.
    mask = np.all(original == 255, axis=2)
    resized = cv2.resize(native, (original.shape[1], original.shape[0]))
    result = original.copy()
    result[mask] = resized[mask]
    assert np.array_equal(result[~mask], original[~mask])
    assert np.array_equal(result[mask], resized[mask])
    return result, mask


def generate():
    torch.set_num_threads(4)
    root = EXP / 'data/H_augmentation'
    assert not (root / 'manifest.json').exists(), 'Frozen augmentation already exists'
    selected = read_json(root / 'selection.json')
    pose = read_json(EXP / 'data/H_pose/manifest.json')
    assert sha256(EXP / 'data/H_pose/manifest.json') == selected['pose_manifest_sha256']
    mapping = read_json(ROOT / 'data/pusht_lerobot/train/meta/source_mapping.json')['episodes']
    rows = [dict(row) for row in selected['rows']]
    extras = {row['source_index']: row for row in rows[23136:]}
    assert len(extras) == 11568
    (root / 'images').mkdir(exist_ok=True)
    comparisons = root / 'foreground_comparisons'; comparisons.mkdir(exist_ok=True)
    index = 0; generated = 0; checked = 0; source_hashes = {}; edge_pixels = 0; foreground_pixels = 0
    for episode in mapping:
        source = episode['source_episode_index']
        path = ROOT / 'data/pusht_dataset/obses' / f'episode_{source:03d}.pth'
        digest = sha256(path)
        assert pose['inputs'][str(path.relative_to(ROOT))] == digest
        source_hashes[str(path.relative_to(ROOT))] = digest
        images = torch.load(path, weights_only=True).numpy()
        for frame in range(episode['length']):
            original = images[frame]
            assert original.shape == (224, 224, 3) and original.dtype == np.uint8
            mask = np.all(original == 255, axis=2)
            assert mask.any() and (~mask).any()
            # A white-background round trip must reproduce the full source image bitwise.
            clean, _ = composite(original, np.full((512, 512, 3), 255, np.uint8))
            assert np.array_equal(clean, original)
            checked += 1
            if index in extras:
                row = extras[index]
                rgb, mask = composite(original, background(row['condition'], row['appearance_seed']))
                dst = root / row['image']; Image.fromarray(rgb).save(dst)
                decoded = np.asarray(Image.open(dst))
                assert np.array_equal(decoded, rgb)
                assert np.array_equal(decoded[~mask], original[~mask])
                row['sha256'] = sha256(dst)
                boundary = (~mask) & (cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) != 0)
                edge_pixels += int(boundary.sum()); foreground_pixels += int((~mask).sum())
                row['foreground_pixels'] = int((~mask).sum())
                row['source_rgb_sha256'] = __import__('hashlib').sha256(original.tobytes()).hexdigest()
                generated += 1
                # Fixed per-trajectory representatives, plus the known incompatible source.
                if generated % 500 == 1 or source == 159 and frame < 2:
                    overlay = np.repeat(mask[:, :, None], 3, axis=2).astype(np.uint8) * 255
                    Image.fromarray(np.concatenate([original, rgb, overlay], axis=1)).save(comparisons / f'{index:05d}.png')
            index += 1
        print(dict(checked=checked, generated=generated), flush=True)
    assert checked == 23136 and generated == 11568 and len(rows) == 34704
    method = dict(name='source_foreground_exact_white_background_replacement', user_approved=True,
                  foreground='All non-white RGB pixels unchanged, including original antialiased edges and contact markers',
                  background='Native 512x512 palette/texture, cv2 bilinear resize to 224, replace only source RGB=(255,255,255)',
                  limitation='Original antialiased boundary mixtures retain white contribution; no inferred alpha or reconstructed geometry. Not identical to native 512 foreground recompositing.',
                  script_sha256=sha256(Path(__file__)), adapter_sha256=sha256(EXP/'envs/adapter.py'))
    audit = dict(passed=True, source_frames=checked, augmented_frames=generated,
                 clean_source_bitwise_equal=True, all_nonwhite_pixels_bitwise_unchanged=True,
                 preserved_foreground_pixels=foreground_pixels, preserved_boundary_pixels=edge_pixels,
                 png_roundtrip_exact=True, method=method, source_hashes=source_hashes)
    write_json(root / 'foreground_audit.json', audit)
    write_json(root / 'manifest.json', dict(seed=42, original=23136, color_native=5784, texture_native=5784,
               total=34704, pose_manifest_sha256=selected['pose_manifest_sha256'],
               selection_sha256=sha256(root/'selection.json'), method=method,
               foreground_audit_sha256=sha256(root/'foreground_audit.json'), rows=rows))


if __name__ == '__main__':
    generate()
