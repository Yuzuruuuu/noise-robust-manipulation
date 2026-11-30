"""Durable serial replay worker. Stop on mismatch; never silently skip a scene."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from .io_utils import sha256, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--collection', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--indices', required=True, help='Comma-separated original episode indices')
    parser.add_argument('--render-pci', required=True)
    parser.add_argument('--gpu-index', type=int, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    indices = [int(x) for x in args.indices.split(',')]
    if len(set(indices)) != len(indices):
        raise ValueError('Duplicate indices')
    code_hashes = {name: sha256(Path(__file__).with_name(name)) for name in
                   ('i_collect_shard.py', 'i_replay.py', 'i_labels.py', 'backend.py')}
    status_path = output / f'worker_gpu{args.gpu_index}.json'
    state = {'status': 'running', 'indices': indices, 'completed': [], 'pid': os.getpid(),
             'gpu_index': args.gpu_index, 'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
             'render_pci': args.render_pci, 'code_hashes': code_hashes, 'start_unix': time.time()}
    write_json(status_path, state)
    try:
        for index in indices:
            for name, expected in code_hashes.items():
                if sha256(Path(__file__).with_name(name)) != expected:
                    raise RuntimeError('Worker source changed while running')
            directory = output / f'episode_{index:04d}'
            audit_path = directory / 'replay_audit.json'
            if not audit_path.exists():
                if directory.exists():
                    raise RuntimeError(f'Incomplete attempt preserved at {directory}; inspect before retry')
                state.update(current_index=index, updated_unix=time.time())
                write_json(status_path, state)
                cmd = [sys.executable, '-u', '-m', 'scripts.i_replay', '--collection', str(args.collection.resolve()),
                       '--index', str(index), '--output', str(directory), '--render-pci', args.render_pci]
                with (output / f'episode_{index:04d}.log').open('w') as log:
                    subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
            audit = json.loads(audit_path.read_text())
            if not audit['old_rgb_labels_approved'] or audit['collector_sha256'] != code_hashes['i_replay.py']:
                raise RuntimeError(f'Episode {index} failed strict old-data association or source fingerprint')
            state['completed'].append(index)
            state.update(updated_unix=time.time())
            write_json(status_path, state)
            print(json.dumps({'completed': len(state['completed']), 'total': len(indices), 'index': index}), flush=True)
        state.update(status='completed', end_unix=time.time())
    except Exception as error:
        state.update(status='failed', error=str(error), end_unix=time.time())
        raise
    finally:
        write_json(status_path, state)


if __name__ == '__main__':
    main()
