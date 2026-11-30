"""Run A's configured B-protocol scene prefix, then strictly audit all resulting artifacts."""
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
from .protocol import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--b-root', type=Path, required=True)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--gpus', type=int, nargs='+', required=True)
    args = parser.parse_args()
    root, b_root, plan = args.root.resolve(), args.b_root.resolve(), args.plan.resolve()
    lock = (root/'noise900_job.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    evaluation = root/'evaluation_v2'
    files = [*Path(__file__).parent.glob('*.py'), plan, Path(os.environ['LOW_RANK_ROBOTWIN_CONFIG']),
             Path(__file__).parents[1]/'configs/corruptions.json']
    signature = {str(p): sha256(p) for p in files}
    manifest = root/'noise900_source_manifest.json'
    if manifest.exists() and json.loads(manifest.read_text()) != signature:
        raise ValueError('Frozen noise evaluation source changed')
    write_json(manifest, signature)
    status = {'status': 'running', 'phase': 'preflight', 'pid': os.getpid(), 'started_unix': time.time()}
    child = None

    def update(**fields):
        status.update(fields, updated_unix=time.time())
        write_json(root/'noise900_job_status.json', status)

    def run(module, options, name):
        nonlocal child
        command = [sys.executable, '-u', '-m', 'experiments.robotwin.scripts.'+module, *map(str, options)]
        with (root/name).open('a') as log:
            child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            update(command=command, child_pid=child.pid)
            code = child.wait()
        if code:
            raise RuntimeError(f'{module} exited {code}; see {name}')

    def terminate(signum, frame):
        raise KeyboardInterrupt(f'Signal {signum}')

    signal.signal(signal.SIGINT, terminate)
    signal.signal(signal.SIGTERM, terminate)
    options = ['--root', root, '--b-root', b_root, '--evaluation', evaluation, '--plan', plan]
    try:
        update()
        run('audit_noise_baseline', [*options, '--preflight', '--output', root/'noise900_preflight.json'], 'noise900_preflight.log')
        inventory = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,utilization.gpu,memory.used,memory.free', '--format=csv,noheader,nounits'], text=True)
        occupied = set(subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid', '--format=csv,noheader,nounits'], text=True).splitlines())
        available = []
        for line in inventory.splitlines():
            index, uuid, util, used, free = [v.strip() for v in line.split(',')]
            if int(index) in args.gpus and uuid not in occupied and float(util) <= 10 and float(used) <= 1024 and float(free) >= 18000:
                available.append(int(index))
        if not available:
            raise RuntimeError('No idle GPU remains; no job was crowded or terminated')
        update(phase='evaluation', gpus=available)
        run('evaluate_parallel', ['--scenes', root/'initial_states.json', '--checkpoint', root/'run/final.pt',
                                 '--output', evaluation, '--plan', plan, '--gpus', *available], 'noise900_evaluation.log')
        update(phase='audit')
        run('audit_noise_baseline', [*options, '--output', root/'noise900_audit.json'], 'noise900_audit.log')
        update(status='completed', phase='evaluation_and_audit_completed', exit_code=0)
    except BaseException:
        update(status='failed', traceback=traceback.format_exc())
        raise
    finally:
        stop_process(child)


if __name__ == '__main__':
    main()
