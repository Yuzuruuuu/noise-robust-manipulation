"""Durable full-baseline audit, real-data batch64 smoke check and final training."""
import argparse
import fcntl
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

from .io_utils import sha256, write_json
from .protocol import ROOT, read_config


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / 'job.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    config = read_config('experiment.json')
    assert config['method'] == 'A_full'
    status = {'status': 'running', 'phase': 'audit', 'pid': os.getpid(), 'started_unix': time.time()}

    def update(**fields):
        status.update(fields, updated_unix=time.time())
        write_json(output / 'job_status.json', status)

    def run(module, arguments, logfile):
        with (output / logfile).open('a') as log:
            command = [sys.executable, '-u', '-m', 'experiments.robotwin.scripts.' + module, *map(str, arguments)]
            child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            update(child_pid=child.pid, command=command)
            code = child.wait()
            if code:
                raise RuntimeError(f'{module} exited {code}; see {logfile}')

    try:
        update()
        if not args.resume:
            run('audit_full_baseline', ['--output', output / 'initialization_audit.json'], 'audit.log')
            update(phase='batch64_smoke')
            run('train', ['--cache', args.cache, '--output', output / 'smoke_batch64',
                          '--smoke-steps', 4, '--max-cuda-memory-gib', 26], 'smoke.log')
        update(phase='training')
        arguments = ['--cache', args.cache, '--output', output / 'run', '--max-cuda-memory-gib', 26]
        if args.resume:
            arguments.append('--resume')
        run('train', arguments, 'training.log')
        final = output / 'run/final.pt'
        if not final.is_file():
            raise RuntimeError('Trainer exited without final checkpoint')
        update(status='completed', phase='training_completed', checkpoint=str(final),
               checkpoint_sha256=sha256(final), exit_code=0)
    except BaseException:
        update(status='failed', traceback=traceback.format_exc())
        raise


if __name__ == '__main__':
    main()
