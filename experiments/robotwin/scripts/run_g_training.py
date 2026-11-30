"""Durable G preflight/smoke/formal training; evaluation is a separately frozen phase."""
import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

from .io_utils import sha256, write_json
from .protocol import EXP, ROOT, digest, read_config


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--gpu', type=int, required=True)
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    output = args.output.resolve(); output.mkdir(parents=True, exist_ok=True)
    lock = (output/'training.lock').open('w'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    config = read_config('experiment.json')
    assert config['method'] == 'G_full_dinov3_large'
    initial = json.loads((output/'preflight/initialization_audit.json').read_text())
    assert initial['status'] == 'passed' and initial['config_sha256'] == digest(config)
    assert initial['strict_restore'] and initial['rng_update_replay']
    assert initial['strict_restore_inference_equal'] and initial['historical_A_matches']
    assert initial['optimizer_coverage_complete'] and len(initial['batch64_updates']) == 4
    closed = json.loads((output/'closed_loop_check/status.json').read_text())
    assert closed['status'] == 'passed' and closed['diagnostic'] and closed['formal_rollouts'] == 0
    assert closed['config_sha256'] == digest(config)
    for name, expected in closed['source_sha256'].items():
        assert sha256(EXP/'scripts'/name) == expected, name
    manifest = {str(path): sha256(path) for folder in ('scripts', 'configs')
                for path in sorted((EXP/folder).glob('*')) if path.is_file()}
    manifest['runtime_config_digest'] = digest(config)
    dependency = ROOT/config.get('lerobot_source','third_party/lerobot/src')
    for path in sorted(dependency.rglob('*.py')): manifest[str(path)] = sha256(path)
    for key in ('backbone', 'initialization_backbone'):
        for path in sorted((ROOT/config[key]).glob('*')):
            if path.is_file(): manifest[str(path)] = sha256(path)
    manifest_path = output/'source_manifest.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError('Frozen G training sources changed')
    write_json(manifest_path, manifest)
    hardware = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,pci.bus_id,memory.free',
                                        '--format=csv,noheader,nounits'], text=True)
    device = next([v.strip() for v in line.split(',')] for line in hardware.splitlines()
                  if int(line.split(',')[0]) == args.gpu)
    apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                                   '--format=csv,noheader,nounits'], text=True)
    required_mib = initial['peak_cuda_reserved_gib'] * 1024 + 256
    if os.environ.get('CUDA_VISIBLE_DEVICES') != device[1] or float(device[3]) < required_mib or device[1] in apps:
        raise RuntimeError(f'Selected physical GPU must be idle with at least {required_mib:.0f} MiB free, based on measured preflight')
    status = {'status': 'running', 'phase': 'smoke', 'pid': os.getpid(), 'started_unix': time.time(),
              'gpu_index': args.gpu, 'gpu_uuid': device[1], 'gpu_pci': device[2]}

    def update(**fields):
        status.update(fields, updated_unix=time.time()); write_json(output/'training_job_status.json', status)

    def run(arguments, logfile):
        command = [sys.executable, '-u', '-m', 'experiments.robotwin.scripts.train', *map(str, arguments)]
        with (output/logfile).open('a') as log:
            child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            update(child_pid=child.pid, command=command)
            code = child.wait()
        if code: raise RuntimeError(f'Training exited {code}; see {logfile}')

    try:
        update()
        cache = args.cache
        if not args.resume:
            run(['--cache', cache, '--output', output/'smoke_batch64', '--smoke-steps', 4], 'smoke.log')
        smoke = json.loads((output/'smoke_batch64/smoke_complete.json').read_text())
        assert smoke['status'] == 'passed' and smoke['steps'] == 4 and smoke['batch_size'] == 64
        if not (output/'run/final.pt').exists():
            update(phase='training')
            arguments = ['--cache', cache, '--output', output/'run']
            if args.resume and (output/'run/latest.pt').exists(): arguments.append('--resume')
            run(arguments, 'training.log')
        final = json.loads((output/'run/status.json').read_text())
        assert final['status'] == 'complete' and final['step'] == 28200 and final['completed_epochs'] == 50
        for path, expected in manifest.items():
            assert (digest(config) if path == 'runtime_config_digest' else sha256(path)) == expected
        update(status='completed', phase='training_completed', child_pid=None, exit_code=0,
               checkpoint_sha256=sha256(output/'run/final.pt'), next='final checkpoint audit, 180 new G rollouts, A pairing and report pending')
    except BaseException:
        update(status='failed', traceback=traceback.format_exc())
        raise


if __name__ == '__main__':
    main()
