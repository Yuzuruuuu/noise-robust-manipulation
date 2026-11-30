"""Read-only full source inventory before assigning any I bbox labels.

Run with the server's h5py environment; this is evidence of available fields,
not evidence that a replay is aligned or that labels have passed acceptance.
"""
import argparse
import hashlib
import json
from pathlib import Path

import h5py


def fingerprint(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def audit(source):
    manifest = json.loads(source.read_text())
    records = []
    offset = 0
    for entry in manifest['episodes']:
        path = source.parent / entry['path']
        attempt = path.parent.parent
        fields = {}
        with h5py.File(path, 'r') as data:
            def visit(name, obj):
                if isinstance(obj, h5py.Dataset):
                    fields[name] = {'shape': list(obj.shape), 'dtype': str(obj.dtype)}
            data.visititems(visit)
        actual_hash = fingerprint(path)
        auxiliaries = [p for p in attempt.rglob('*') if p.is_file() and p != path]
        records.append({
            'index': entry['index'], 'seed': entry['seed'], 'frames': entry['frames'],
            'path': str(path), 'sha256': actual_hash,
            'source_hash_matches': actual_hash == entry['sha256'], 'fields': fields,
            'candidate_label_fields': [k for k in fields if any(
                word in k.lower() for word in ('seg', 'mask', 'bbox', 'object', 'cup'))],
            'auxiliaries': [{'path': str(p), 'bytes': p.stat().st_size,
                             'sha256': fingerprint(p)} for p in sorted(auxiliaries)],
            'trajectory_present': (attempt / '_traj_data' / f"episode{entry['index']}.pkl").exists(),
            'initial_state_present': (attempt / 'initial_state.json').exists(),
            'cache_frame_mapping': {'start': offset, 'stop': offset + entry['frames'],
                                    'raw_frame_start': 0, 'stride': 1},
        })
        offset += entry['frames']
        print(json.dumps({'audited': len(records), 'total': len(manifest['episodes'])}), flush=True)
    return {'version': 'i-source-audit-v1', 'source': str(source),
            'source_sha256': fingerprint(source), 'episodes': records, 'frames': offset,
            'all_source_hashes_match': all(r['source_hash_matches'] for r in records),
            'all_trajectories_present': all(r['trajectory_present'] for r in records),
            'all_initial_states_present': all(r['initial_state_present'] for r in records),
            'episodes_with_candidate_labels': sum(bool(r['candidate_label_fields']) for r in records),
            'replay_alignment_verified': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--collection', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.collection.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    if not result['all_source_hashes_match']:
        raise RuntimeError('Source data fingerprint mismatch')


if __name__ == '__main__':
    main()
