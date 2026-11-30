"""Durable F preflight/smoke/formal training; evaluation is a separately frozen phase."""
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
    p.add_argument('--b-root', type=Path, required=True)
    p.add_argument('--gpu', type=int, required=True)
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    output = args.output.resolve(); output.mkdir(parents=True, exist_ok=True)
    lock = (output/'training.lock').open('w'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    config = read_config('experiment.json')
    assert config['method'] == 'F_vae_latent128'
    initial = json.loads((output/'preflight/initialization_audit.json').read_text())
    assert initial['status'] == 'passed' and initial['config_sha256'] == digest(config)
    assert initial['optimizer_state_restored_exact'] and initial['optimizer_rng_replay_within_tolerance']
    assert initial['strict_save_load_actions_exact'] and initial['logging_action_rng_invariant']
    assert len(initial['batch64_updates']) == 4
    provenance = json.loads((args.b_root/'provenance.json').read_text())
    manifest = {str(path): sha256(path) for folder in ('scripts', 'configs')
                for path in sorted((EXP/folder).glob('*')) if path.is_file()}
    manifest['runtime_config_digest'] = digest(config)
    for key in ('lerobot_source', 'backbone'):
        base = (ROOT/config[key]).resolve()
        for name, expected in provenance[key].items():
            path = base/name
            if sha256(path) != expected: raise ValueError(f'Historical B dependency changed: {path}')
            manifest[str(path)] = expected
    manifest_path = output/'source_manifest.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError('Frozen F training sources changed')
    write_json(manifest_path, manifest)
    hardware = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,pci.bus_id,memory.free',
                                        '--format=csv,noheader,nounits'], text=True)
    device = next([v.strip() for v in line.split(',')] for line in hardware.splitlines()
                  if int(line.split(',')[0]) == args.gpu)
    apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                                   '--format=csv,noheader,nounits'], text=True)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != device[1] or float(device[3]) < 28000 or device[1] in apps:
        raise RuntimeError('Selected physical GPU must be idle and have at least 28000 MiB free')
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
        cache = args.b_root/'data/cache'
        if not args.resume:
            run(['--cache', cache, '--output', output/'smoke_batch64', '--smoke-steps', 4,
                 '--max-cuda-memory-gib', 29], 'smoke.log')
        smoke = json.loads((output/'smoke_batch64/smoke_complete.json').read_text())
        assert smoke['status'] == 'passed' and smoke['steps'] == 4 and smoke['batch_size'] == 64
        if not (output/'run/final.pt').exists():
            update(phase='training')
            arguments = ['--cache', cache, '--output', output/'run', '--max-cuda-memory-gib', 29]
            if args.resume and (output/'run/latest.pt').exists(): arguments.append('--resume')
            run(arguments, 'training.log')
        final = json.loads((output/'run/status.json').read_text())
        assert final['status'] == 'complete' and final['step'] == 28200 and final['completed_epochs'] == 50
        for path, expected in manifest.items():
            assert (digest(config) if path == 'runtime_config_digest' else sha256(path)) == expected
        update(status='completed', phase='training_completed', child_pid=None, exit_code=0,
               checkpoint_sha256=sha256(output/'run/final.pt'), next='180 new F rollouts, diagnostics and report pending')
    except BaseException:
        update(status='failed', traceback=traceback.format_exc())
        raise


if __name__ == '__main__':
    main()
