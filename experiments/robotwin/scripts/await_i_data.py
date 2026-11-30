"""Wait for live collection workers, then audit labels and pin runtime data inputs.

This supervisor does not start training or modify any collector. A failed or
missing worker stops the supervisor with evidence rather than retrying silently.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from .io_utils import sha256, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--source-cache', type=Path, required=True)
    a = p.parse_args()
    root = a.root.resolve()
    scripts = Path(__file__).parent
    pins = {name: sha256(scripts / name) for name in
            ('await_i_data.py', 'audit_i_data.py', 'i_labels.py', 'i_visualize_labels.py', 'io_utils.py')}
    status = {'status': 'waiting_for_collection', 'pid': os.getpid(), 'started_unix': time.time(), 'code_sha256': pins}
    path = root / 'reports' / 'data_supervisor.json'
    try:
        while True:
            for name, expected in pins.items():
                if sha256(scripts / name) != expected:
                    raise RuntimeError('Data acceptance code changed while supervisor was running')
            completed = set()
            for gpu in (2, 3, 4, 5):
                worker = json.loads((root / 'data/replays_v1' / f'worker_gpu{gpu}.json').read_text())
                if worker['status'] == 'failed':
                    raise RuntimeError(f'GPU{gpu} collection failed: {worker.get("error")}')
                if worker['status'] != 'completed':
                    cmdline = Path(f"/proc/{worker['pid']}/cmdline")
                    if not cmdline.exists() or b'scripts.i_collect_shard' not in cmdline.read_bytes():
                        raise RuntimeError(f'GPU{gpu} worker missing; inspect preserved attempt')
                completed.update(worker['completed'])
            status.update(accepted_replays=len(completed), updated_unix=time.time())
            write_json(path, status)
            if completed == set(range(200)):
                break
            time.sleep(30)
        augmentation = root / 'reports/augmentation_audit.json'
        if not augmentation.exists():
            raise RuntimeError('Augmentation audit not ready after collection; inspect its process')
        augmented = json.loads(augmentation.read_text())
        if augmented['status'] != 'passed' or not augmented['all_augmented_pixels_replayed']:
            raise RuntimeError('Augmentation audit failed')
        if sha256(root / 'data/h_augmentation_v1/manifest.json') != augmented['manifest_sha256']:
            raise RuntimeError('Augmentation changed after audit')
        status.update(status='auditing_all_raw_masks', updated_unix=time.time())
        write_json(path, status)
        command = [sys.executable, '-u', '-m', 'experiments.robotwin.scripts.audit_i_data',
                   '--replays', str(root / 'data/replays_v1'), '--source-cache', str(a.source_cache.resolve()),
                   '--output', str(root / 'data/labels_v1')]
        with (root / 'reports/label_audit.log').open('x') as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        manifest_path = root / 'data/labels_v1/manifest.json'
        labels = json.loads(manifest_path.read_text())
        assert labels['status'] == 'accepted' and len(labels['episodes']) == 200
        runtime = json.loads((root / 'runtime.pending.json').read_text())
        assert labels['source_cache_manifest_sha256'] == runtime['cache_manifest_sha256']
        runtime['labels'] = {'directory': str(manifest_path.parent), 'manifest_sha256': sha256(manifest_path),
                             'status': 'accepted_old_rgb_exact_replay'}
        runtime_path = root / 'runtime.data_accepted.json'
        if runtime_path.exists():
            raise FileExistsError('Accepted runtime already exists; inspect rather than overwrite')
        write_json(runtime_path, runtime)
        status.update(status='data_ready_for_preflight', finished_unix=time.time(),
                      labels_manifest_sha256=sha256(manifest_path), runtime_path=str(runtime_path),
                      runtime_sha256=sha256(runtime_path), augmentation_audit_sha256=sha256(augmentation))
    except Exception as error:
        status.update(status='failed', error=str(error), finished_unix=time.time())
        raise
    finally:
        write_json(path, status)


if __name__ == '__main__':
    main()
