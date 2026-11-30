"""Wait for the existing jobs, run all offline diagnostics, then produce the report."""
import os
import subprocess
import sys
import time
from .common import EXP, ROOT, GROUPS, read_json, write_json, lock, run_dir, sha256
from .launch import GPU_UUIDS

def finish():
    write_json(EXP/'logs/finish_runtime.json',{'pid':os.getpid(),'started':time.time(),
               'sources':{name:sha256(EXP/'scripts'/name) for name in ['analyze.py','report.py','finish.py']}})
    pending=set(GROUPS)
    running={}
    failures={}
    while pending or running:
        for group,uuid in zip(GROUPS,GPU_UUIDS):
            if group not in pending: continue
            acceptance=EXP/'evaluation'/group/'acceptance.json'
            if not acceptance.exists() or not read_json(acceptance)['complete']: continue
            env={**os.environ,'CUDA_VISIBLE_DEVICES':uuid,'PYTHONUNBUFFERED':'1'}
            with (run_dir(group)/'analyze.log').open('a') as log:
                proc=subprocess.Popen([sys.executable,'-m','experiments.pusht_lowrank.scripts.analyze','--group',group],
                                      cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            running[group]=proc
            pending.remove(group)
        for group,proc in list(running.items()):
            if proc.poll() is None: continue
            del running[group]
            if proc.returncode: failures[group]=proc.returncode
        status=EXP/'logs/supervisor_status.json'
        if status.exists():
            upstream=read_json(status)
            for group,code in upstream['failures'].items():
                if group in pending:
                    pending.remove(group)
                    failures[group]=f'upstream exit {code}'
        write_json(EXP/'logs/finish_status.json',{'waiting_for_evaluation':sorted(pending),
                   'analyzing':{g:p.pid for g,p in running.items()},'failures':failures,'time':time.time()})
        if pending or running: time.sleep(10)
    if failures:
        raise RuntimeError(f'Incomplete groups remain explicitly reported: {failures}')
    from .report import report
    report()

if __name__=='__main__':
    with lock(EXP/'logs/finish.lock'):
        finish()
