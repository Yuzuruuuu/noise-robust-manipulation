"""保留原有 rollout 语义，只绑定分片 GPU、记录执行设备并隔离心跳路径。"""
import argparse
import os
import sys
from pathlib import Path

from . import backend, e_rollout as rollout


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--render-pci', required=True)
    parser.add_argument('--gpu-index', type=int, required=True)
    args, rest = parser.parse_known_args()
    sys.argv = [sys.argv[0], *rest]
    initialize = backend.initialize_backend
    writer = rollout.write_json

    def bound(config):
        return initialize({**config, 'render_device': 'cuda:0', 'render_pci': args.render_pci})

    def tracked(path, value):
        path = Path(path)
        if path.name == 'heartbeat.json':
            path = path.parent / 'workers' / f'gpu{args.gpu_index}' / 'heartbeat.json'
        if path.name in ('outcome.json', 'attempt.json', 'heartbeat.json'):
            value = {**value, 'execution_device': {'gpu_index': args.gpu_index, 'render_pci': args.render_pci,
                     'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES')}}
        return writer(path, value)

    backend.initialize_backend = bound
    rollout.write_json = tracked
    rollout.main()


if __name__ == '__main__':
    main()
