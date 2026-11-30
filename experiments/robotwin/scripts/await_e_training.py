"""Wait on E's actual training handle, then admit one frozen final-model evaluation."""
import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from .io_utils import write_json


def alive(pid, needle):
    if not pid: return False
    try:
        root = Path('/proc')/str(pid)
        return needle in (root/'cmdline').read_bytes().decode() and (root/'stat').read_text().split()[2] != 'Z'
    except FileNotFoundError:
        return False


def extra_idle_devices(candidates):
    """Admit optional physical GPUs only when all GPU LIST idle checks pass."""
    if not candidates:
        return [], {}
    try:
        hardware = subprocess.check_output([
            'nvidia-smi', '--query-gpu=index,uuid,memory.used,utilization.gpu',
            '--format=csv,noheader,nounits'], text=True, timeout=15)
        processes = subprocess.check_output([
            'nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
            '--format=csv,noheader,nounits'], text=True, timeout=15)
        busy = {line.split(',')[0].strip() for line in processes.splitlines() if line.strip()}
        inventory = {}
        for line in hardware.splitlines():
            index, uuid, memory, utilization = [value.strip() for value in line.split(',')]
            try:
                idle = float(memory) <= 1024 and float(utilization) <= 10 and uuid not in busy
                status = 'available' if idle else 'busy'
            except ValueError:
                status = 'unknown'
            inventory[int(index)] = {'uuid':uuid, 'memory_used_mib':memory,
                                     'utilization_percent':utilization, 'status':status}
        evidence = {str(i):inventory.get(i, {'status':'unknown'}) for i in candidates}
        return [i for i in candidates if evidence[str(i)]['status']=='available'], evidence
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        return [], {'status':'unknown', 'error':repr(error)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--b-root', type=Path, required=True)
    p.add_argument('--d-root', type=Path, required=True)
    p.add_argument('--d-source', type=Path, required=True)
    p.add_argument('--gpu', type=int, required=True)
    p.add_argument('--extra-idle-gpus', type=int, nargs='*', default=[],
                   help='Optional physical GPUs; recheck all idle criteria after training finishes')
    args = p.parse_args()
    if len(set([args.gpu, *args.extra_idle_gpus])) != 1+len(args.extra_idle_gpus):
        p.error('Base and optional GPU indices must be distinct')
    lock = (args.root/'evaluation_wait.lock').open('w'); fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    state = {'pid':os.getpid(),'status':'waiting','started_unix':time.time(),'planned_gpu':args.gpu,
             'optional_idle_gpus':args.extra_idle_gpus}
    def update(**fields):
        state.update(fields,updated_unix=time.time()); write_json(args.root/'evaluation_wait_status.json',state)
    try:
        while True:
            train = json.loads((args.root/'training_job_status.json').read_text())
            if train['status'] == 'completed' and train.get('exit_code') == 0:
                break
            if train['status'] == 'failed': raise RuntimeError('E training explicitly failed; evaluation not started')
            handles = [alive(train.get('pid'),'scripts.run_e_training'), alive(train.get('child_pid'),'scripts.train')]
            if not any(handles): raise RuntimeError('Training handles missing; refusing to infer completion')
            update(training_pid=train.get('child_pid'),training_handles_alive=handles)
            time.sleep(30)
        extra_gpus, evidence = extra_idle_devices(args.extra_idle_gpus)
        selected_gpus = [args.gpu, *extra_gpus]
        update(selected_gpus=selected_gpus, optional_gpu_admission=evidence)
        command = [sys.executable,'-u','-m','experiments.robotwin.scripts.run_e_evaluation',
                   '--root',str(args.root),'--b-root',str(args.b_root),'--d-root',str(args.d_root),
                   '--d-source',str(args.d_source),'--gpus',*map(str,selected_gpus)]
        child = subprocess.Popen(command)
        update(status='evaluating',child_pid=child.pid,command=command)
        code = child.wait()
        if code: raise RuntimeError(f'E evaluation exited {code}; inspect its admission/logs')
        update(status='completed',exit_code=0)
    except BaseException as error:
        update(status='failed',error=repr(error))
        raise


if __name__ == '__main__': main()
