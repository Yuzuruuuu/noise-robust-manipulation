"""Durable I server supervisor: accepted labels -> batch64 admission -> 50 epochs -> final audit."""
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


def free_gpu(candidates):
    gpu_text = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,pci.bus_id,memory.used,utilization.gpu',
                                        '--format=csv,noheader,nounits'], text=True)
    processes = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                                         '--format=csv,noheader,nounits'], text=True)
    occupied = {line.split(',')[0].strip() for line in processes.splitlines() if line.strip()}
    devices = {}
    for line in gpu_text.splitlines():
        index, uuid, pci, used, utilization = [v.strip() for v in line.split(',')]
        if int(index) in candidates and uuid not in occupied and float(used) <= 1024 and float(utilization) <= 10:
            devices[int(index)] = {'index': int(index), 'uuid': uuid, 'pci': pci, 'memory_used_mib_before': float(used)}
    return next((devices[g] for g in candidates if g in devices), None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--source-cache', type=Path, required=True)
    p.add_argument('--candidate-gpus', nargs='+', type=int, default=[2, 3, 4, 5, 6])
    p.add_argument('--resume', action='store_true')
    a = p.parse_args()
    root = a.root.resolve(); report = root / 'reports'; report.mkdir(exist_ok=True)
    lock = (report / 'training_supervisor.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    status_path = report / 'training_supervisor.json'
    state = {'status': 'running', 'phase': 'waiting_for_data', 'pid': os.getpid(), 'started_unix': time.time(),
             'resume': a.resume, 'candidate_physical_gpus': a.candidate_gpus}
    scripts = Path(__file__).parent
    names = ('run_i_training.py', 'i_runtime.py', 'i_train.py', 'i_model.py', 'i_bbox.py',
             'i_act_forward.py', 'i_protocol.py', 'protocol.py', 'io_utils.py', 'dataset.py',
             'h_augmentation.py', 'corruptions.py', 'i_dataset.py', 'audit_i_environment.py',
             'audit_i_preflight.py', 'audit_i_checkpoint.py')
    source_pins = {name: sha256(scripts / name) for name in names}
    pin_path = report / 'training_supervisor_sources.json'
    if pin_path.exists() and json.loads(pin_path.read_text()) != source_pins:
        raise RuntimeError('Supervisor source pins differ; inspect before a new admission/run')
    write_json(pin_path, source_pins)
    if status_path.exists():
        write_json(report / f'training_supervisor_previous_{time.time_ns()}.json', json.loads(status_path.read_text()))

    def stage(phase, **values):
        state.update(phase=phase, updated_unix=time.time(), **values)
        write_json(status_path, state)

    def check_sources():
        for name, expected in source_pins.items():
            if sha256(scripts / name) != expected:
                raise RuntimeError(f'Frozen training source changed: {name}')

    def run(module, args, logfile, environment):
        check_sources()
        command = [sys.executable, '-u', '-m', 'experiments.robotwin.scripts.' + module, *map(str, args)]
        with logfile.open('a' if a.resume else 'x') as log:
            process = subprocess.Popen(command, env=environment, stdout=log, stderr=subprocess.STDOUT)
            stage(state['phase'], child_pid=process.pid, command=command, log=str(logfile))
            code = process.wait()
        stage(state['phase'], child_exit_code=code)
        if code:
            raise RuntimeError(f'{module} exited {code}; see {logfile}')
        check_sources()

    try:
        stage('waiting_for_data')
        while True:
            check_sources()
            data_state = json.loads((report / 'data_supervisor.json').read_text())
            if data_state['status'] == 'failed':
                raise RuntimeError('Data supervisor failed: ' + data_state['error'])
            if data_state['status'] == 'data_ready_for_preflight':
                break
            cmd = Path(f"/proc/{data_state['pid']}/cmdline")
            if not cmd.exists() or b'scripts.await_i_data' not in cmd.read_bytes():
                raise RuntimeError('Data supervisor missing before acceptance')
            time.sleep(30)
        runtime = root / 'runtime.data_accepted.json'
        if sha256(runtime) != data_state['runtime_sha256']:
            raise RuntimeError('Accepted runtime fingerprint mismatch')
        config = json.loads(runtime.read_text())
        stage('waiting_for_idle_gpu', runtime_sha256=sha256(runtime))
        device = None
        while device is None:
            check_sources()
            device = free_gpu(a.candidate_gpus)
            if device is None:
                time.sleep(30)
        env = os.environ.copy()
        env.update(LOW_RANK_ROBOTWIN_CONFIG=str(runtime), CUDA_VISIBLE_DEVICES=device['uuid'])
        stage('environment_audit', execution_device=device)
        run('audit_i_environment', ['--b-root', root.parent / 'v1', '--simulation-python', config['simulation_python'],
            '--output', report / 'environment_audit_formal.json'], report / 'environment_audit_formal.log', env)
        preflight = report / 'preflight_batch64_v1'
        admission = preflight / 'admission.json'
        if not a.resume:
            stage('preflight_batch64')
            run('audit_i_preflight', ['--cache', a.source_cache.resolve(), '--output', preflight], report / 'preflight_batch64.log', env)
        if not admission.exists() or json.loads(admission.read_text())['status'] != 'passed':
            raise RuntimeError('Missing successful independent admission')
        stage('training', admission_sha256=sha256(admission))
        train_args = ['--cache', a.source_cache.resolve(), '--output', root / 'runs/I_seed42',
                      '--checkpoint-dir', root / 'checkpoints', '--admission', admission]
        if a.resume: train_args.append('--resume')
        run('i_train', train_args, report / 'training.log', env)
        stage('final_audit')
        run('audit_i_checkpoint', ['--checkpoint', root / 'checkpoints/final.pt', '--run', root / 'runs/I_seed42',
            '--admission', admission, '--observation', preflight / 'gt_free_observation.pt',
            '--output', report / 'training_final_audit.json'], report / 'training_final_audit.log', env)
        final = json.loads((report / 'training_final_audit.json').read_text())
        if final['status'] != 'passed': raise RuntimeError('Final checkpoint audit did not pass')
        stage('training_complete', status='completed', finished_unix=time.time(), checkpoint_sha256=final['checkpoint_sha256'])
    except Exception as error:
        stage(state['phase'], status='failed', error=str(error), traceback=traceback.format_exc(), finished_unix=time.time())
        raise
    finally:
        lock.close()


if __name__ == '__main__':
    main()
