"""Replay preserved expert paths, synchronously record raw actor masks, audit alignment.

Never writes to the original collection. A mismatch explicitly prevents associating
new labels with old RGB. Keep raw frames including the converter's discarded tail.
"""
import argparse
import json
import pickle
import shutil
import time
import types
from pathlib import Path

import h5py
import numpy as np

from .backend import (assert_same_snapshot, close_task, initialize_backend,
                      make_task, seed_scene, snapshot, task_arguments)
from .i_labels import mask_box
from .io_utils import sha256, write_json
from .protocol import read_config

CAMERAS = ('head_camera', 'left_camera', 'right_camera')


def compare_hdf5(original, replay):
    comparisons = {}
    with h5py.File(original, 'r') as old, h5py.File(replay, 'r') as new:
        names = []
        old.visititems(lambda k, v: names.append(k) if isinstance(v, h5py.Dataset) else None)
        for name in names:
            if not name.startswith(('state/', 'action/', 'vision/', 'additional_info/')):
                continue
            a, b = old[name][()], new[name][()]
            equal = a.shape == b.shape and np.array_equal(a, b)
            record = {'exact_equal': bool(equal), 'old_shape': list(a.shape), 'new_shape': list(b.shape)}
            if a.shape == b.shape and a.dtype.kind in 'fiu':
                record['max_absolute_difference'] = float(np.max(np.abs(a.astype(float) - b.astype(float))))
            comparisons[name] = record
    return {'exact_equal': all(v['exact_equal'] for v in comparisons.values()), 'fields': comparisons}


def replay(config, collection, index, output):
    start = time.monotonic()
    manifest = json.loads(collection.read_text())
    entry = manifest['episodes'][index]
    if entry['index'] != index or output.exists():
        raise ValueError('Index mismatch or output already exists; use a new attempt directory')
    original = collection.parent / entry['path']
    if sha256(original) != entry['sha256']:
        raise ValueError('Source fingerprint mismatch')
    source_attempt = original.parent.parent
    trajectory = source_attempt / '_traj_data' / f'episode{index}.pkl'
    initial_path = source_attempt / 'initial_state.json'
    output.mkdir(parents=True)
    (output / '_traj_data').mkdir()
    shutil.copy2(trajectory, output / '_traj_data' / trajectory.name)
    native_root = initialize_backend(config)
    import sapien
    task = make_task(config)
    args = task_arguments(config, output)
    args.update(need_plan=False, save_data=True)
    seed_scene(entry['seed'])
    task.setup_demo(now_ep_num=index, seed=entry['seed'], **args)
    initial = snapshot(task)
    assert_same_snapshot(initial, json.loads(initial_path.read_text()))
    write_json(output / 'initial_state.json', initial)
    with trajectory.open('rb') as stream:
        paths = pickle.load(stream)
    args.update(paths)
    task.set_path_lst(args)
    cup_id = int(task.cup.actor.per_scene_id)
    coaster_id = int(task.coaster.actor.per_scene_id)
    bodies = [c for c in task.cup.actor.components if isinstance(c, sapien.render.RenderBodyComponent)]
    if cup_id == coaster_id or not bodies:
        raise RuntimeError('Ambiguous cup actor or no cup render bodies')
    identity = {'cup_actor_id': cup_id, 'coaster_actor_id': coaster_id,
                'cup_entity_name': task.cup.actor.name, 'render_body_count': len(bodies),
                'render_shapes_per_body': [len(b.render_shapes) for b in bodies],
                'segmentation_channel': 1, 'id_dtype': 'uint32',
                'mapping': 'SAPIEN Segmentation channel1 equals Entity.per_scene_id'}
    write_json(output / 'actor_mapping.json', identity)
    camera_objects = dict(zip(task.cameras.static_camera_name, task.cameras.static_camera_list))
    camera_objects.update(left_camera=task.cameras.left_camera, right_camera=task.cameras.right_camera)
    raw = output / 'raw_sync'
    raw.mkdir()
    records, boxes, valid, areas = [], [], [], []
    original_picture = task._take_picture

    def capture(self):
        if not self.save_data:
            return original_picture()
        before = self.scene.physics_steps
        frame = self.FRAME_IDX
        original_picture()
        frame_boxes, frame_valid, frame_areas = [], [], []
        hashes = {}
        for camera in CAMERAS:
            ids = camera_objects[camera].get_picture('Segmentation')[..., 1].astype(np.uint32)
            rgb = self.now_obs['observation'][camera]['rgb']
            mask = ids == cup_id
            box, is_valid, area = mask_box(mask)
            path = raw / f'{frame:06d}_{camera}.npz'
            np.savez_compressed(path, rgb=rgb, actor_ids=ids, cup_mask=mask)
            hashes[camera] = sha256(path)
            frame_boxes.append(box)
            frame_valid.append(is_valid)
            frame_areas.append(area)
        if self.scene.physics_steps != before:
            raise RuntimeError('Physics advanced between RGB and mask')
        records.append({'raw_frame': frame, 'physics_step': before, 'files_sha256': hashes})
        boxes.append(frame_boxes)
        valid.append(frame_valid)
        areas.append(frame_areas)
        write_json(output / 'progress.json', {'frames': len(records), 'elapsed_seconds': time.monotonic() - start})

    task._take_picture = types.MethodType(capture, task)
    try:
        task.play_once()
        success = bool(task.check_success())
        instructions = json.loads((source_attempt / 'instruction' / f'episode_{index:07d}.json').read_text())
        close_task(task)
        task.merge_pkl_to_hdf5_video(instructions=instructions.get('seen', []) if isinstance(instructions, dict) else [])
        generated = output / 'data' / f'episode_{index:07d}.hdf5'
        alignment = compare_hdf5(original, generated)
        frame_count = len(records) - 1
        for name, value, dtype in [('cup_bbox', boxes, np.float32), ('cup_bbox_valid', valid, bool),
                                   ('cup_mask_area', areas, np.int32)]:
            np.save(output / f'{name}.npy', np.asarray(value, dtype=dtype)[:-1])
        result = {'version': 'i-sync-replay-v1', 'seed': entry['seed'], 'index': index,
                  'source_hdf5_sha256': sha256(original), 'replay_hdf5_sha256': sha256(generated),
                  'trajectory_sha256': sha256(trajectory), 'initial_sha256': sha256(initial_path),
                  'collector_sha256': sha256(Path(__file__)),
                  'label_code_sha256': sha256(Path(__file__).with_name('i_labels.py')),
                  'native_sources': {name: sha256(native_root / name) for name in
                                     ('envs/_base_task.py', 'envs/place_empty_cup.py',
                                      'envs/camera/camera.py', 'envs/utils/pkl2hdf5.py',
                                      'data/decode_image_bit.py')},
                  'label_files': {name: sha256(output / name) for name in
                                  ('cup_bbox.npy', 'cup_bbox_valid.npy', 'cup_mask_area.npy')},
                  'actor_mapping': identity,
                  'raw_frames': len(records), 'training_frames': frame_count,
                  'dropped_raw_tail': len(records) - 1, 'records': records,
                  'coordinate_definition': 'visible_mask_224_nearest_half_open_xyxy_div224',
                  'cameras': list(CAMERAS), 'native_success': success, 'alignment': alignment,
                  'old_rgb_labels_approved': success and alignment['exact_equal'] and frame_count == entry['frames'],
                  'elapsed_seconds': time.monotonic() - start}
        write_json(output / 'replay_audit.json', result)
        print(json.dumps({k: v for k, v in result.items() if k not in ('records', 'alignment')}), flush=True)
        return result
    finally:
        close_task(task)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--collection', type=Path, required=True)
    parser.add_argument('--index', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--render-pci', required=True)
    args = parser.parse_args()
    config = read_config('experiment.json')
    config.update(render_device='cuda:0', render_pci=args.render_pci)
    replay(config, args.collection.resolve(), args.index, args.output.resolve())


if __name__ == '__main__':
    main()
