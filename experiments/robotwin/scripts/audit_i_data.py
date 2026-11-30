"""Accept every synchronous replay and build a fingerprinted read-only label cache."""
import argparse
import json
from pathlib import Path

import numpy as np

from .i_labels import mask_box
from .io_utils import sha256, write_json
from .i_visualize_labels import sheet


def assemble(replays, source_cache, output):
    source = json.loads((source_cache / 'manifest.json').read_text())
    if len(source['episodes']) != 200 or source.get('split') != 'train_only':
        raise ValueError('I acceptance requires all 200 training demonstrations')
    if output.exists():
        raise FileExistsError('Use a new label cache; never overwrite accepted labels')
    boxes, validity, areas, mappings, evidence = [], [], [], [], []
    for episode in source['episodes']:
        directory = replays / f"episode_{episode['index']:04d}"
        audit_path = directory / 'replay_audit.json'
        audit = json.loads(audit_path.read_text())
        replay_hdf5 = directory / 'data' / f"episode_{episode['index']:07d}.hdf5"
        if sha256(replay_hdf5) != audit['replay_hdf5_sha256']:
            raise ValueError('Replay HDF5 changed after alignment audit')
        if (not audit['old_rgb_labels_approved'] or not audit['alignment']['exact_equal']
                or audit['seed'] != episode['seed'] or audit['index'] != episode['index']
                or audit['training_frames'] != episode['stop'] - episode['start']
                or audit['source_hdf5_sha256'] != episode['sha256']):
            raise ValueError(f"Unaligned episode {episode['index']}")
        if any(not field['exact_equal'] for field in audit['alignment']['fields'].values()):
            raise ValueError('Incomplete per-field alignment')
        if audit['raw_frames'] != audit['training_frames'] + 1 or audit['dropped_raw_tail'] != audit['training_frames']:
            raise ValueError('Incorrect dropped-tail mapping')
        arrays = []
        for name in ('cup_bbox.npy', 'cup_bbox_valid.npy', 'cup_mask_area.npy'):
            if sha256(directory / name) != audit['label_files'][name]:
                raise ValueError(f'Modified label: {directory / name}')
            arrays.append(np.load(directory / name))
        b, v, a = arrays
        if b.shape != (audit['training_frames'], 3, 4) or v.shape != b.shape[:2] or a.shape != v.shape:
            raise ValueError('Label shape mismatch')
        if b.dtype != np.float32 or v.dtype != bool or not np.isfinite(b).all():
            raise ValueError('Invalid label dtype/values')
        if ((b < 0) | (b > 1)).any() or (b[..., :2] > b[..., 2:]).any() or not np.array_equal(v, a > 0):
            raise ValueError('Invalid normalized boxes or mask areas')
        if b[~v].any() or not v.any():
            raise ValueError('Invalid placeholder or entire episode lacks supervision')
        for frame, record in enumerate(audit['records']):
            if record['raw_frame'] != frame:
                raise ValueError('Raw frame sequence mismatch')
            for c, camera in enumerate(audit['cameras']):
                path = directory / 'raw_sync' / f'{frame:06d}_{camera}.npz'
                if sha256(path) != record['files_sha256'][camera]:
                    raise ValueError('Raw image/mask hash mismatch')
                with np.load(path) as raw:
                    mask = raw['actor_ids'] == audit['actor_mapping']['cup_actor_id']
                    if raw['actor_ids'].dtype != np.uint32 or not np.array_equal(mask, raw['cup_mask']):
                        raise ValueError('Cup actor ID mapping mismatch')
                    rb, rv, ra = mask_box(mask)
                    if frame < len(b) and (not np.array_equal(rb, b[frame, c]) or rv != v[frame, c] or ra != a[frame, c]):
                        raise ValueError('Label differs from raw visible mask')
        boxes.append(b); validity.append(v); areas.append(a)
        mappings.extend({'cache_frame': episode['start'] + f, 'episode': episode['index'],
                         'seed': episode['seed'], 'raw_frame': f,
                         'physics_step': audit['records'][f]['physics_step']} for f in range(len(b)))
        evidence.append({'index': episode['index'], 'path': str(audit_path), 'sha256': sha256(audit_path),
                         'source_hdf5_sha256': episode['sha256'], 'native_sources': audit['native_sources'],
                         'collector_sha256': audit['collector_sha256'], 'label_code_sha256': audit['label_code_sha256']})
        print(json.dumps({'accepted_episodes': len(evidence), 'total': len(source['episodes'])}), flush=True)
    if any(e['native_sources'] != evidence[0]['native_sources'] or e['collector_sha256'] != evidence[0]['collector_sha256']
           or e['label_code_sha256'] != evidence[0]['label_code_sha256'] for e in evidence):
        raise ValueError('Collection source drift')
    output.mkdir(parents=True)
    all_boxes, all_valid, all_areas = np.concatenate(boxes), np.concatenate(validity), np.concatenate(areas)
    if len(all_boxes) != source['frames'] or [m['cache_frame'] for m in mappings] != list(range(source['frames'])):
        raise ValueError('Training frame mapping is not one-to-one and contiguous')
    for name, array in [('cup_bbox.npy', all_boxes), ('cup_bbox_valid.npy', all_valid), ('cup_mask_area.npy', all_areas)]:
        np.save(output / name, array)
    write_json(output / 'frame_mapping.json', mappings)
    for episode in source['episodes']:
        sheet(replays / f"episode_{episode['index']:04d}", output / 'overlays' / f"episode_{episode['index']:04d}.png")
    result = {'version': 'i-visible-cup-labels-v1', 'status': 'accepted', 'frames': len(all_boxes),
              'source_cache_manifest_sha256': sha256(source_cache / 'manifest.json'),
              'cameras': source['cameras'], 'coordinate_definition': 'visible_mask_224_nearest_half_open_xyxy_div224',
              'valid_per_camera': all_valid.sum(0).tolist(),
              'tiny_visible_area_le4_per_camera': ((all_areas > 0) & (all_areas <= 4)).sum(0).tolist(),
              'edge_truncated_per_camera': (((all_boxes[..., :2] == 0).any(-1) | (all_boxes[..., 2:] == 1).any(-1)) & all_valid).sum(0).tolist(),
              'episodes': evidence, 'audit_code_sha256': sha256(Path(__file__)),
              'files': {n: sha256(output / n) for n in ('cup_bbox.npy', 'cup_bbox_valid.npy', 'cup_mask_area.npy', 'frame_mapping.json')}}
    write_json(output / 'manifest.json', result)
    for path in output.rglob('*'):
        if path.is_file():
            path.chmod(0o444)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--replays', type=Path, required=True)
    p.add_argument('--source-cache', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    assemble(a.replays.resolve(), a.source_cache.resolve(), a.output.resolve())


if __name__ == '__main__':
    main()
