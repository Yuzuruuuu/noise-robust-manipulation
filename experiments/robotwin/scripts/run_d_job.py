"""Durable D training and 20-scene evaluation, with explicit checkpoint/exit gates."""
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
    p.add_argument('--b-config', type=Path, required=True)
    p.add_argument('--gpu', type=int, required=True)
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    output = args.output.resolve(); output.mkdir(parents=True, exist_ok=True)
    lock = (output/'job.lock').open('w'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    config = read_config('experiment.json')
    assert config['method'] == 'D_lowrank_consistency' and config['evaluation']['scene_count'] == 20
    manifest = {str(path): sha256(path) for folder in ('scripts', 'configs')
                for path in sorted((EXP/folder).glob('*')) if path.is_file()}
    manifest['runtime_config_digest'] = digest(config)
    manifest_path = output/'source_manifest.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError('Source changed; cannot mix training/evaluation versions')
    write_json(manifest_path, manifest)
    hardware = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,pci.bus_id,memory.free',
                                        '--format=csv,noheader,nounits'], text=True)
    device = next(line.split(', ') for line in hardware.splitlines() if int(line.split(',')[0]) == args.gpu)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != device[1] or float(device[3]) < 28000:
        raise RuntimeError('Need selected physical GPU UUID and at least 28000 MiB free')
    status = {'status': 'running', 'phase': 'prepare', 'pid': os.getpid(), 'started_unix': time.time(),
              'gpu_index': args.gpu, 'gpu_uuid': device[1], 'gpu_pci': device[2]}

    def update(**fields):
        status.update(fields, updated_unix=time.time()); write_json(output/'job_status.json', status)

    def run(module, arguments, logfile):
        command = [sys.executable, '-u', '-m', 'experiments.robotwin.scripts.'+module, *map(str, arguments)]
        with (output/logfile).open('a') as log:
            child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            update(child_pid=child.pid, command=command)
            code = child.wait()
        if code: raise RuntimeError(f'{module} exited {code}; see {logfile}')

    try:
        update()
        cache = args.b_root/'data/cache'
        run('prepare_d_scenes', ['--scenes', args.b_root/'initial_states.json', '--source-config', args.b_config,
                                '--output', output/'initial_states.json'], 'prepare.log')
        if not args.resume:
            update(phase='consistency_audit')
            run('audit_consistency', ['--cache', cache, '--output', output/'initialization_audit.json'], 'audit.log')
            update(phase='batch64_smoke')
            run('train', ['--cache', cache, '--output', output/'smoke_batch64', '--smoke-steps', 4,
                          '--max-cuda-memory-gib', 29], 'smoke.log')
        final = output/'run/final.pt'
        if not final.is_file():
            update(phase='training')
            arguments = ['--cache', cache, '--output', output/'run', '--max-cuda-memory-gib', 29]
            if args.resume and (output/'run/latest.pt').is_file(): arguments.append('--resume')
            run('train', arguments, 'training.log')
        training = json.loads((output/'run/status.json').read_text())
        assert final.is_file() and training['status'] == 'complete' and training['completed_epochs'] == 50
        update(phase='evaluation', training_exit_code=0, checkpoint_sha256=sha256(final))
        run('evaluate_parallel', ['--scenes', output/'initial_states.json', '--checkpoint', final,
                                 '--output', output/'evaluation_20', '--gpus', args.gpu], 'evaluation.log')
        update(phase='result_audit', evaluation_exit_code=0)
        run('audit_d_results', ['--root', output, '--b-root', args.b_root], 'result_audit.log')
        update(status='completed', phase='completed', exit_code=0)
    except BaseException:
        update(status='failed', traceback=traceback.format_exc())
        raise


if __name__ == '__main__':
    main()
