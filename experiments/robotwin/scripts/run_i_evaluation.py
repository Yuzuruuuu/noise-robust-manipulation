"""Wait for audited I training, then execute and audit 180 new frozen-scene rollouts."""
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
from .run_i_training import free_gpu
from .i_evaluate import CORE_FILES


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--candidate-gpus',type=int,nargs='+',default=[2,3,4,5,6])
    p.add_argument('--max-workers',type=int,default=2)
    a=p.parse_args()
    if a.max_workers<1 or not a.candidate_gpus:raise ValueError('Need at least one worker')
    root=a.root.resolve(); reports=root/'reports'
    lock=(reports/'evaluation_supervisor.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    scripts=Path(__file__).parent
    names=set(CORE_FILES)|{'run_i_evaluation.py','run_i_training.py','audit_i_rollouts.py','audit_i_execution.py',
        'prepare_i_scenes.py','audit_i_environment.py','io_utils.py','check_i_rollout.py'}
    pins={name:sha256(scripts/name) for name in sorted(names)}
    pin_path=reports/'evaluation_supervisor_sources.json'
    if pin_path.exists() and json.loads(pin_path.read_text())!=pins:
        raise RuntimeError('Evaluation sources changed; inspect before resuming')
    write_json(pin_path,pins)
    status_path=reports/'evaluation_supervisor.json'
    if status_path.exists():write_json(reports/f'evaluation_supervisor_previous_{time.time_ns()}.json',json.loads(status_path.read_text()))
    state=dict(status='running',phase='waiting_for_training',pid=os.getpid(),started_unix=time.time())
    def stage(phase,**fields):
        state.update(phase=phase,updated_unix=time.time(),**fields);write_json(status_path,state)
    def check_sources():
        for name,pin in pins.items():
            if sha256(scripts/name)!=pin:raise RuntimeError(f'Frozen evaluation source changed: {name}')
    def run(module,args,env):
        check_sources()
        logfile=reports/f'{module}_{time.time_ns()}.log'
        command=[sys.executable,'-u','-m','experiments.robotwin.scripts.'+module,*map(str,args)]
        with logfile.open('x') as log:
            child=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT)
            stage(state['phase'],child_pid=child.pid,command=command,log=str(logfile))
            code=child.wait()
        stage(state['phase'],child_exit_code=code)
        if code:raise RuntimeError(f'{module} exited {code}; see {logfile}')
        check_sources()
    try:
        stage('waiting_for_training')
        while True:
            check_sources()
            training=json.loads((reports/'training_supervisor.json').read_text())
            if training['status']=='failed':raise RuntimeError('Training supervisor failed: '+training['error'])
            if training['status']=='completed':break
            cmd=Path(f"/proc/{training['pid']}/cmdline")
            if not cmd.exists() or b'scripts.run_i_training' not in cmd.read_bytes():
                raise RuntimeError('Training supervisor missing before final acceptance')
            time.sleep(30)
        final=json.loads((reports/'training_final_audit.json').read_text())
        checkpoint=root/'checkpoints/final.pt'
        if final['status']!='passed' or sha256(checkpoint)!=final['checkpoint_sha256']:
            raise RuntimeError('Final checkpoint has not passed audit')
        config_path=root/'runtime.data_accepted.json';config=json.loads(config_path.read_text())
        env=os.environ.copy();env.update(LOW_RANK_ROBOTWIN_CONFIG=str(config_path),I_SIMULATION_PYTHON=config['simulation_python'])
        stage('evaluation_environment_audit',checkpoint_sha256=final['checkpoint_sha256'])
        run('audit_i_environment',['--b-root',root.parent/'v1','--simulation-python',config['simulation_python'],
            '--output',reports/'environment_audit_evaluation.json'],env)
        run('prepare_i_scenes',['--b-root',root.parent/'v1','--output',root/'initial_states.json'],env)
        stage('waiting_for_idle_gpus')
        devices=[]
        while not devices:
            check_sources();candidates=list(a.candidate_gpus)
            while candidates and len(devices)<a.max_workers:
                device=free_gpu(candidates)
                if device is None:break
                devices.append(device);candidates.remove(device['index'])
            if not devices:time.sleep(30)
        stage('closed_loop_diagnostic',execution_devices=devices)
        env['CUDA_VISIBLE_DEVICES']=devices[0]['uuid']
        diagnostic=reports/f'closed_loop_wiring_{time.time_ns()}'
        run('check_i_rollout',['--output',diagnostic,'--scenes',root/'initial_states.json',
            '--statistics',root/'runs/I_seed42/statistics.json','--gpu',devices[0]['index']],env)
        stage('evaluation')
        run('i_evaluate',['--scenes',root/'initial_states.json','--checkpoint',checkpoint,
            '--output',root/'evaluation_20','--gpus',*[d['index'] for d in devices]],env)
        stage('rollout_audit')
        run('audit_i_rollouts',['--root',root],env)
        if json.loads((reports/'I180_audit.json').read_text())['status']!='passed':raise RuntimeError('Rollout audit failed')
        stage('evaluation_complete',status='completed',finished_unix=time.time(),paired_report_pending=True)
    except Exception as error:
        stage(state['phase'],status='failed',error=str(error),traceback=traceback.format_exc());raise
    finally:lock.close()

if __name__=='__main__':main()
