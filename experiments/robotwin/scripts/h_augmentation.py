"""Frozen offline H RGB variants; labels always indexed in the original trajectory."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from .corruptions import RGBCorruptor
from .dataset import Demonstrations
from .io_utils import sha256, write_json
from .protocol import conditions, read_config

SOURCE_SHA = 'da2ade63bf8a9016ffe7484f8711b3d40bfa7bc449f03c9b0db81d073765060b'
NAMESPACE = 'H_train_aug_v1'


def seed_for(*parts):
    return int.from_bytes(hashlib.sha256('/'.join(map(str, (NAMESPACE, *parts))).encode()).digest()[:8], 'little')


def mapping(manifest, specification):
    levels = [c for c in conditions(specification) if c['scope'] == 'all_cameras' and c['severity'] in (1, 2)]
    counts = np.array([e['stop'] - e['start'] for e in manifest['episodes']])
    quotas = counts // 2
    total = int(counts.sum() // 2)
    order = np.argsort(-(counts % 2), kind='stable')
    quotas[order[:total-int(quotas.sum())]] += 1
    rng = np.random.default_rng(seed_for('condition_assignment'))
    sizes = np.full(8, total // 8)
    sizes[rng.permutation(8)[:total % 8]] += 1
    assignments = np.repeat(np.arange(8), sizes)
    rng.shuffle(assignments)
    records = []
    for ep, quota in zip(manifest['episodes'], quotas):
        selected = np.random.default_rng(seed_for('selection', ep['index'])).choice(
            counts[ep['index']], int(quota), replace=False)
        for frame in sorted(selected.tolist()):
            condition = levels[int(assignments[len(records)])]
            records.append({'source_index': ep['start']+frame, 'episode': ep['index'], 'frame': frame,
                            'condition': condition['id'], 'seed': seed_for(ep['index'], condition['family'], condition['severity'])})
    return levels, records


def verify_source(directory):
    directory = Path(directory)
    if sha256(directory/'manifest.json') != SOURCE_SHA:
        raise ValueError('H source manifest differs from frozen B')
    manifest = json.loads((directory/'manifest.json').read_text())
    for name, record in manifest['files'].items():
        if sha256(directory/name) != record['sha256']:
            raise ValueError(f'Corrupt source: {name}')
    return manifest


def generate(source, output):
    import cv2
    cv2.setNumThreads(1)
    start = time.monotonic()
    manifest = verify_source(source)
    spec = read_config('corruptions.json')
    levels, records = mapping(manifest, spec)
    output = Path(output)
    if (output/'manifest.json').exists():
        MixedDemonstrations(source, output)
        return
    output.mkdir(parents=True, exist_ok=True)
    rgb = np.load(Path(source)/'rgb.npy', mmap_mode='r')
    definitions = {c['id']: c for c in levels}
    shards, previews = [], set()
    for begin in range(0, len(records), 512):
        part = records[begin:begin+512]
        name = f'rgb_{begin:06d}.npy'
        target = np.lib.format.open_memmap(output/(name+'.partial'), mode='w+', dtype=np.uint8,
                                         shape=(len(part), *rgb.shape[1:]))
        corruptors = {}
        for row, rec in enumerate(part):
            c = definitions[rec['condition']]
            key = (rec['episode'], rec['condition'])
            corruptor = corruptors.setdefault(key, RGBCorruptor(c, rec['seed'], spec))
            clean = rgb[rec['source_index']]
            for cam, camera in enumerate(manifest['cameras']):
                target[row,cam] = corruptor.apply(clean[cam], camera, rec['frame'])
            if c['id'] not in previews:
                preview = np.concatenate([np.concatenate([clean[i], target[row,i]], axis=1) for i in range(3)], axis=0)
                cv2.imwrite(str(output/(c['id']+'.png')), cv2.cvtColor(preview, cv2.COLOR_RGB2BGR))
                previews.add(c['id'])
        target.flush()
        shape = list(target.shape)
        del target
        (output/(name+'.partial')).replace(output/name)
        shards.append({'path': name, 'start': begin, 'stop': begin+len(part), 'shape': shape,
                       'dtype': 'uint8', 'sha256': sha256(output/name)})
        write_json(output/'status.json', {'status':'generating', 'samples':begin+len(part), 'total':len(records),
                                          'elapsed_seconds':time.monotonic()-start})
        print(f'Generated {begin+len(part)}/{len(records)}', flush=True)
    result = {'version': NAMESPACE, 'source_manifest_sha256': SOURCE_SHA, 'source_files':manifest['files'],
              'namespace':NAMESPACE, 'seed_rule':'SHA256 slash-joined namespace/parts first 8 bytes little endian',
              'selection_seed_rule':'namespace/selection/episode', 'condition_seed':seed_for('condition_assignment'),
              'corruption_seed_rule':'namespace/episode/family/severity; RGBCorruptor derives camera/frame RNG',
              'conditions':levels, 'specification':spec, 'records':records, 'shards':shards,
              'counts':{c['id']:sum(r['condition']==c['id'] for r in records) for c in levels},
              'source_code_sha256':{n:sha256(Path(__file__).with_name(n)) for n in ('h_augmentation.py','corruptions.py','protocol.py')},
              'generation_seconds':time.monotonic()-start, 'bytes':sum((output/s['path']).stat().st_size for s in shards)}
    verify_source(source)
    write_json(output/'manifest.json', result)


class MixedDemonstrations:
    def __init__(self, source, augmented, chunk_size=8):
        self.base = Demonstrations(source, chunk_size)
        self.manifest = self.base.manifest
        self.directory = Path(augmented)
        self.augmentation = json.loads((self.directory/'manifest.json').read_text())
        if self.augmentation['source_manifest_sha256'] != sha256(Path(source)/'manifest.json'):
            raise ValueError('Augmentation source mismatch')
        self.records = self.augmentation['records']
        expected_conditions, expected_records = mapping(self.manifest, read_config('corruptions.json'))
        if (self.records != expected_records or self.augmentation['conditions'] != expected_conditions
                or self.augmentation['specification'] != read_config('corruptions.json')):
            raise ValueError('Augmentation mapping/condition drift')
        self.arrays = []
        stop = 0
        for shard in self.augmentation['shards']:
            if shard['start'] != stop or shard['stop'] <= stop:
                raise ValueError('Noncontiguous augmentation shards')
            path = self.directory/shard['path']
            if sha256(path) != shard['sha256']:
                raise ValueError(f'Corrupt augmentation shard: {path}')
            array = np.load(path, mmap_mode='r')
            if (list(array.shape) != shard['shape'] or array.dtype != np.uint8
                    or len(array) != shard['stop']-shard['start']
                    or array.shape[1:] != self.base.arrays['rgb'].shape[1:]):
                raise ValueError('Invalid augmentation array')
            self.arrays.append(array)
            stop = shard['stop']
        if stop != len(self.records):
            raise ValueError('Incomplete augmentation shards')
        self.stops = np.array([s['stop'] for s in self.augmentation['shards']])

    def __len__(self):
        return len(self.base)+len(self.records)

    def __getitem__(self, index):
        if index < len(self.base):
            sample = self.base[index]
            sample['augmented'] = False
            return sample
        offset = index-len(self.base)
        rec = self.records[offset]
        sample = self.base[rec['source_index']]
        shard = int(np.searchsorted(self.stops, offset, side='right'))
        start = self.augmentation['shards'][shard]['start']
        sample['rgb'] = np.asarray(self.arrays[shard][offset-start]).copy()
        sample['augmented'] = True
        return sample


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    generate(a.source, a.output)
