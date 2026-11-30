"""Run H final 180 episodes only after final-training and environment admission."""
import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path
from .audit_h_environment import audit as environment_audit
from .io_utils import sha256,write_json,append_json
from .protocol import ROOT,EXP,read_config,digest


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--b-root',type=Path,required=True)
    p.add_argument('--simulation-python',required=True);p.add_argument('--gpus',type=int,nargs='+',required=True)
    a=p.parse_args();root=a.root.resolve();read=lambda p:json.loads(p.read_text())
    lock=(root/'evaluation.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    c=read_config('H_lowrank_augmentation.json'); final=root/'final.pt'; training=read(root/'training_final_audit.json')
    assert training['status']=='passed' and training['final'] and training['step']==42300
    assert training['training_config']==c and sha256(final)==training['sha256']
    check=read(root/'closed_loop_check/status.json');assert check['status']=='passed' and check['formal_rollouts']==0
    assert check['config_sha256']==digest(c)
    for name,value in check['source_sha256'].items():assert sha256(EXP/'scripts'/name)==value,name
    env_audit=environment_audit(a.b_root,a.simulation_python,root/'evaluation_deployment.json')
    write_json(root/'environment_audit_final.json',env_audit)
    hardware=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free','--format=csv,noheader,nounits'],text=True)
    hardware={int(row.split(',')[0]):[x.strip() for x in row.split(',')] for row in hardware.splitlines()}
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
    assert a.gpus and len(a.gpus)==len(set(a.gpus))
    for i in a.gpus: assert hardware[i][1] not in apps and float(hardware[i][2])>=10000,'Selected GPU occupied'
    status={'status':'running','phase':'evaluation','pid':os.getpid(),'started_unix':time.time(),'gpus':a.gpus,
            'gpu_uuids':[hardware[i][1] for i in a.gpus],'checkpoint_sha256':training['sha256']}
    env=dict(os.environ,LOW_RANK_ROBOTWIN_CONFIG=str(EXP/'configs/H_lowrank_augmentation.json'),
             H_SIMULATION_PYTHON=a.simulation_python)
    def update(**fields):
        status.update(fields,updated_unix=time.time());write_json(root/'evaluation_job_status.json',status)
    try:
        command=[sys.executable,'-u','-m','experiments.robotwin.scripts.h_evaluate','--scenes',str(root/'initial_states.json'),
                 '--checkpoint',str(final),'--output',str(root/'evaluation_20'),'--gpus',*map(str,a.gpus)]
        with (root/'evaluation.log').open('a') as log:
            child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            update(child_pid=child.pid,command=command)
            while child.poll() is None:
                path=root/'evaluation_20/status.json'
                if path.exists():
                    progress=read(path)
                    append_json(root/'evaluation_metrics.jsonl',{'run_id':'h-eval-180-v1','status':'running',
                        'step':progress['completed'],'total_steps':180,'updated_unix':time.time()})
                time.sleep(15)
            if child.returncode: raise RuntimeError(f'Evaluation exited {child.returncode}')
        update(phase='result_audit',evaluation_exit_code=0)
        with (root/'result_audit.log').open('a') as log:
            subprocess.run([sys.executable,'-m','experiments.robotwin.scripts.audit_h_results','--root',str(root),
                            '--b-root',str(a.b_root)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        result=read(root/'H20_audit.json');assert result['status']=='passed' and result['H_rollouts']==180
        environment_audit(a.b_root,a.simulation_python,root/'evaluation_deployment.json')
        update(status='completed',phase='audited',exit_code=0,child_pid=None)
        append_json(root/'evaluation_metrics.jsonl',{'run_id':'h-eval-180-v1','status':'completed','step':180,'total_steps':180})
    except BaseException:
        update(status='failed',traceback=traceback.format_exc());raise

if __name__=='__main__':main()
