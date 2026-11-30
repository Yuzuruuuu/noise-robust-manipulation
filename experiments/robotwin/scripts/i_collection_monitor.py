"""Read-only replay-worker monitor, emitting board-compatible collection metrics."""
import argparse
import json
import time
from pathlib import Path

from .io_utils import append_json, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--replays', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--devices', default='2,3,4,5')
    a = p.parse_args()
    devices = [int(x) for x in a.devices.split(',')]
    a.output.mkdir(parents=True, exist_ok=True)
    while True:
        workers, completed, failures = [], set(), []
        for device in devices:
            path = a.replays / f'worker_gpu{device}.json'
            if not path.exists():
                workers.append({'gpu_index': device, 'status': 'awaiting_start'})
                continue
            state = json.loads(path.read_text())
            cmdline = Path(f"/proc/{state['pid']}/cmdline")
            live = cmdline.exists() and b'scripts.i_collect_shard' in cmdline.read_bytes()
            state['verified_live'] = live
            if state['status'] == 'failed' or (state['status'] == 'running' and not live):
                failures.append({'gpu': device, 'error': state.get('error', 'worker process missing')})
            completed.update(state['completed'])
            workers.append(state)
        done = all(w['status'] == 'completed' for w in workers) and len(completed) == 200
        result = {'run_id': 'i-sync-collection-v1', 'step': len(completed), 'total_steps': 200,
                  'status': 'failed' if failures else 'completed' if done else 'running',
                  'unit': 'strictly_aligned_episodes', 'workers': workers, 'failures': failures,
                  'updated_unix': time.time()}
        append_json(a.output / 'collection_progress.jsonl', {k: v for k, v in result.items() if k != 'workers'})
        write_json(a.output / 'collection_status.json', result)
        if done or failures:
            return
        time.sleep(30)


if __name__ == '__main__':
    main()
