"""Wait for verified final training, then run the configured native-background matrix and audit."""
import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

from .evaluate_parallel import stop_process
from .io_utils import sha256, write_json
from .protocol import ROOT, read_config


def process_matches(pid, needle):
    try:
        return needle in Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0', b' ').decode()
    except FileNotFoundError:
        return False


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', required=True, type=Path)
    p.add_argument('--plan', required=True, type=Path)
    p.add_argument('--gpus', nargs='+', type=int, required=True)
    args = p.parse_args()
    if not set(args.gpus) <= {1, 3, 5, 6, 7}:
        raise ValueError('GPU outside user allocation')
    root, plan = args.root.resolve(), args.plan.resolve()
    lock = (root / 'finish_job.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    files = [*Path(__file__).parent.glob('*.py'), plan, Path(os.environ['LOW_RANK_ROBOTWIN_CONFIG'])]
    signature = {str(path):sha256(path) for path in files}
    status = {'status':'running', 'phase':'waiting_for_training', 'pid':os.getpid(), 'started_unix':time.time()}
    write_json(root / 'finish_source_manifest.json', signature)
    child = None

    def update(**fields):
        status.update(fields, updated_unix=time.time())
        write_json(root / 'finish_status.json', status)

    def run(module, options, logfile, python=None):
        nonlocal child
        command = [python or sys.executable, '-u', '-m', 'experiments.robotwin.scripts.'+module, *map(str, options)]
        with (root / logfile).open('a') as log:
            child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            update(child_pid=child.pid, command=command)
            code = child.wait()
        if code:
            raise RuntimeError(f'{module} exited {code}; see {logfile}')

    def terminated(signum, frame):
        raise KeyboardInterrupt(f'Signal {signum}')

    signal.signal(signal.SIGTERM, terminated)
    signal.signal(signal.SIGINT, terminated)
    try:
        while True:
            job = json.loads((root / 'job_status.json').read_text())
            if job['status'] == 'completed' and job['exit_code'] == 0:
                break
            if job['status'] == 'failed':
                raise RuntimeError('Training supervisor reported failure')
            if not process_matches(job['pid'], 'train_baseline_job'):
                raise RuntimeError('Training supervisor missing; no automatic restart')
            update(training_pid=job.get('child_pid'))
            time.sleep(30)
        if sha256(root / 'run/final.pt') != job['checkpoint_sha256']:
            raise ValueError('Final checkpoint hash differs from normal-exit record')
        for path, expected in signature.items():
            if sha256(path) != expected:
                raise ValueError(f'Evaluation source changed while waiting: {path}')
        for check in ['checks/native_background_v3/verification.json', 'checks/closed_loop_native/summary.json']:
            result = json.loads((root / check).read_text())
            if result['status'] not in ['passed', 'diagnostic_complete']:
                raise ValueError(f'Incomplete prerequisite: {check}')
        update(phase='waiting_for_evaluation_gpus')
        while True:
            inventory = subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free','--format=csv,noheader,nounits'],text=True)
            compute = subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader,nounits'],text=True)
            occupied = set(compute.splitlines())
            available = []
            for line in inventory.splitlines():
                index, uuid, free = [v.strip() for v in line.split(',')]
                if int(index) in args.gpus and float(free) >= 18000 and uuid not in occupied:
                    available.append(int(index))
            if available:
                break
            update(note='Waiting for an authorized GPU with >=18000MiB free and no existing compute process')
            time.sleep(30)
        evaluation = root / 'evaluation_native'
        update(phase='evaluation', gpus=available)
        run('evaluate_parallel', ['--scenes',root/'initial_states.json','--checkpoint',root/'run/final.pt',
             '--output',evaluation,'--plan',plan,'--gpus',*available], 'evaluation_native.log')
        update(phase='audit')
        run('audit_native_baseline', ['--root',root,'--evaluation',evaluation,'--scenes',root/'initial_states.json',
                                     '--plan',plan], 'completion_audit.log',
            python=read_config('experiment.json')['simulation_python'])
        update(status='completed', phase='evaluation_and_audit_completed', exit_code=0)
    except BaseException:
        update(status='failed', traceback=traceback.format_exc())
        raise
    finally:
        stop_process(child)


if __name__ == '__main__':
    main()
