"""Start A/B/C/D on four selected local GPUs behind one release barrier."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time
from .common import EXP, ROOT, GROUPS, read_json, write_json, lock, run_dir
from .prepare import verify_manifest

def select_gpus(query, indices):
    """Resolve explicit device indices and reject duplicates or insufficient memory."""
    if len(indices) != len(GROUPS) or len(set(indices)) != len(indices):
        raise ValueError('Select exactly four distinct GPU indices')
    rows = [[field.strip() for field in line.split(',')] for line in query.strip().splitlines()]
    devices = {int(row[0]): row for row in rows}
    if any(index not in devices for index in indices):
        raise ValueError('A selected GPU is absent from the local inventory')
    selected = [devices[index] for index in indices]
    if any(float(row[3]) < 16000 for row in selected):
        raise ValueError('Insufficient free GPU memory for shared batch-64 run')
    return [row[1] for row in selected]


def launch(resume=False, gpu_indices=(0, 1, 2, 3)):
    assert read_json(EXP/'logs/checks.json')['passed']
    manifest_hash=verify_manifest()
    query=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.free',
                                   '--format=csv,noheader,nounits'],text=True)
    gpu_uuids = select_gpus(query, gpu_indices)
    stamp=time.strftime('%Y%m%d_%H%M%S',time.gmtime())
    barrier=EXP/'logs'/f'launch_{stamp}'
    barrier.mkdir()
    jobs=[]
    for group,uuid in zip(GROUPS,gpu_uuids):
        out=run_dir(group)
        out.mkdir(parents=True,exist_ok=True)
        env={**os.environ,'CUDA_VISIBLE_DEVICES':uuid,'PYTHONUNBUFFERED':'1'}
        command=[sys.executable,'-m','experiments.pusht_lowrank.scripts.train','--group',group,'--barrier',str(barrier)]
        if resume: command.append('--resume')
        with (out/'train.log').open('a') as log:
            proc=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        jobs.append((group,uuid,proc,env))
    write_json(EXP/'logs/launch.json',{'supervisor_pid':os.getpid(),'manifest_hash':manifest_hash,
               'barrier':str(barrier),'shared_gpu_authorized':True,'launched_at':time.time(),
               'jobs':[{'group':g,'gpu_uuid':u,'gpu_index':gpu_indices[i],'pid':p.pid} for i,(g,u,p,e) in enumerate(jobs)]})
    begin=time.monotonic()
    while not all((barrier/f'{g}.ready.json').exists() for g,_,_,_ in jobs):
        if any(p.poll() is not None for _,_,p,_ in jobs):
            raise RuntimeError('A training worker failed before the start barrier; inspect train.log')
        if time.monotonic()-begin>600:
            raise TimeoutError('Workers did not reach launch barrier')
        time.sleep(.5)
    write_json(barrier/'release.json',{'time':time.time(),'groups':list(GROUPS)})
    print('Four training workers released together',flush=True)
    # Each method can finish at a different time. Evaluation stays on its assigned GPU.
    pending={g:(u,p,e) for g,u,p,e in jobs}
    evaluations={}
    failures={}
    while pending or evaluations:
        for group,(uuid,proc,env) in list(pending.items()):
            if proc.poll() is None: continue
            del pending[group]
            if proc.returncode:
                failures[group]=proc.returncode
                continue
            with (run_dir(group)/'evaluate.log').open('a') as log:
                ev=subprocess.Popen([sys.executable,'-m','experiments.pusht_lowrank.scripts.evaluate','--group',group],
                                    cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            evaluations[group]=ev
        for group,proc in list(evaluations.items()):
            if proc.poll() is None: continue
            del evaluations[group]
            if proc.returncode: failures[group]=proc.returncode
        write_json(EXP/'logs/supervisor_status.json',{'training':{g:p.pid for g,(u,p,e) in pending.items()},
                   'evaluating':{g:p.pid for g,p in evaluations.items()},'failures':failures,'timestamp':time.time()})
        if pending or evaluations: time.sleep(10)
    if failures:
        raise RuntimeError(f'Experiment failures (all results retained): {failures}')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--gpus', type=int, nargs=4, default=[0, 1, 2, 3])
    args=parser.parse_args()
    with lock(EXP/'logs/supervisor.lock'):
        launch(args.resume, args.gpus)
