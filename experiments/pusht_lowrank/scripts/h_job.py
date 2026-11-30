"""Supervise one authorized group through training, GT-free deployment and fixed evaluation."""
import argparse
import os
import subprocess
import sys
import time
from .common import EXP,ROOT,write_json,read_json,lock
from .h_model import GROUPS


def run(group,resume=False):
    out=EXP/'runs'/group/'seed_42';status=out/'job_status.json'
    python=sys.executable
    def execute(stage,args,cwd,log):
        with log.open('a',buffering=1) as stream:
            child=subprocess.Popen(args,cwd=cwd,stdout=stream,stderr=subprocess.STDOUT)
            write_json(status,dict(group=group,stage=stage,status='running',pid=os.getpid(),child_pid=child.pid,
                                   cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),timestamp=time.time()))
            code=child.wait()
        write_json(out/f'{stage}_supervisor_exit.json',dict(exit_code=code,timestamp=time.time(),command=args))
        if code:raise RuntimeError(f'{stage} exited {code}; see {log}')
    if not (out/'selection.json').exists():
        args=[python,'-m','experiments.pusht_lowrank.scripts.h_train','--group',group]
        if resume:args.append('--resume')
        execute('training',args,ROOT,out/'train.log')
    else:
        assert read_json(out/'train_exit.json')['exit_code']==0
    execute('training_diagnostic',[python,'-m','experiments.pusht_lowrank.scripts.h_pose_diagnose','--group',group],ROOT,out/'training_diagnostic.log')
    deployment=EXP/'deployments'/group
    if not deployment.exists():
        execute('deployment_export',[python,'-m','experiments.pusht_lowrank.scripts.h_deploy','--group',group],ROOT,out/'deployment.log')
    execute('deployment_check',[python,'-m','experiments.pusht_lowrank.scripts.h_infer'],deployment,out/'deployment.log')
    execute('evaluation',[python,'-m','experiments.pusht_lowrank.scripts.h_evaluate','--group',group],ROOT,out/'evaluation.log')
    write_json(status,dict(group=group,status='completed',stage='group_complete',pid=os.getpid(),timestamp=time.time()))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--group',required=True,choices=GROUPS)
    parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    out=EXP/'runs'/args.group/'seed_42'
    with lock(out/'job.lock'):
        try:run(args.group,args.resume)
        except BaseException as exc:
            write_json(out/'job_exit.json',dict(exit_code=1,error=repr(exc),timestamp=time.time()));raise
        else:write_json(out/'job_exit.json',dict(exit_code=0,timestamp=time.time()))
