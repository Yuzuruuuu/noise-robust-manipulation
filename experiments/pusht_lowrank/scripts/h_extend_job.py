"""Supervise the authorized H_full continuation and identical fixed evaluation."""
import subprocess
import sys
import os
import time
from .common import ROOT,write_json,lock
from .h_extend_train import out_dir
out=out_dir('H_full')
with lock(out/'job.lock'):
    try:
        for stage,module in [('training','h_extend_train'),('evaluation','h_extend_evaluate')]:
            with (out/f'{stage}.log').open('a') as log:
                child=subprocess.Popen([sys.executable,'-m',f'experiments.pusht_lowrank.scripts.{module}','--group','H_full'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
                write_json(out/'job_status.json',dict(stage=stage,pid=os.getpid(),child_pid=child.pid,status='running',timestamp=time.time()))
                code=child.wait()
            write_json(out/f'{stage}_supervisor_exit.json',dict(exit_code=code,timestamp=time.time()))
            if code: raise RuntimeError(f'{stage} exited {code}')
        write_json(out/'job_status.json',dict(status='completed',timestamp=time.time()))
    except BaseException as e:
        write_json(out/'job_exit.json',dict(exit_code=1,error=repr(e),timestamp=time.time()));raise
    else: write_json(out/'job_exit.json',dict(exit_code=0,timestamp=time.time()))
