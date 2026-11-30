"""H local training supervisor: admission gates, immutable inputs and explicit exit status."""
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
from .protocol import EXP, ROOT, digest, read_config


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--resume',action='store_true'); a=parser.parse_args()
    root=EXP/'reports/h_lowrank_augmentation_20_v1'
    lock=(root/'training.lock').open('w'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    c=read_config('H_lowrank_augmentation.json')
    read=lambda p:json.loads(p.read_text())
    audit=read(root/'data_audit.json'); preflight=read(root/'preflight/preflight.json')
    aug=ROOT/c['augmentation']['directory']/'manifest.json'
    assert audit['status']==preflight['status']=='passed'
    assert audit['manifest_sha256']==preflight['augmentation_manifest_sha256']==sha256(aug)
    assert preflight['config_sha256']==digest(c)
    if c.get('execution',{}).get('deterministic_algorithms'):
        assert preflight['model_replay_exact'] and preflight['optimizer_replay_exact']
    pins=read(root/'input_pins.json')
    for name,expected in pins['backbone'].items(): assert sha256(ROOT/c['backbone']/name)==expected
    assert sha256(EXP/'configs/H_lowrank_augmentation.json')==pins['config_sha256']
    hardware=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free','--format=csv,noheader,nounits'],text=True)
    device=next(line.split(', ') for line in hardware.splitlines() if int(line.split(',')[0])==0)
    if float(device[2])/1024 < preflight['peak_cuda_reserved_gib']+.25:
        raise RuntimeError('Insufficient currently free VRAM for measured batch64')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=device[1],LOW_RANK_ROBOTWIN_CONFIG=str(EXP/'configs/H_lowrank_augmentation.json'))
    output=EXP/'runs/h_lowrank_augmentation_20_v1'; checkpoints=EXP/'checkpoints/h_lowrank_augmentation_20_v1'
    command=[sys.executable,'-u','-m','experiments.robotwin.scripts.train','--cache',str(EXP/'data/h_source_cache_v1'),
             '--output',str(output),'--checkpoint-dir',str(checkpoints)]
    if a.resume: command+=['--resume']
    training_modules=('run_h_training.py','train.py','model.py','dataset.py','protocol.py',
                      'io_utils.py','h_augmentation.py','corruptions.py','audit_patch_weight.py','patch_weight.py')
    sources={str(p.relative_to(ROOT)):sha256(p) for p in (EXP/'scripts'/n for n in training_modules)}
    sources.update({str(p.relative_to(ROOT)):sha256(p) for p in (ROOT/'third_party/lerobot/src/lerobot').rglob('*.py')})
    if not a.resume: write_json(root/'training_sources.json',sources)
    else:
        frozen=read(root/'training_sources.json')
        for name,value in frozen.items(): assert sha256(ROOT/name)==value, name
    status={'status':'running','pid':os.getpid(),'gpu_index':0,'gpu_uuid':device[1],'started_unix':time.time(),'command':command}
    try:
        with (root/'training.log').open('a') as log:
            child=subprocess.Popen(command,env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            status['child_pid']=child.pid; write_json(root/'training_status.json',status)
            code=child.wait()
        if code: raise RuntimeError(f'Training exited {code}')
        result=read(output/'status.json')
        assert result['status']=='complete' and result['completed_epochs']==50 and result['step']==42300
        for name,expected in read(root/'training_sources.json').items(): assert sha256(ROOT/name)==expected,name
        status.update(status='completed',exit_code=0,checkpoint_sha256=sha256(checkpoints/'final.pt'),finished_unix=time.time())
        write_json(root/'training_status.json',status)
    except BaseException:
        status.update(status='failed',traceback=traceback.format_exc(),finished_unix=time.time())
        write_json(root/'training_status.json',status); raise

if __name__=='__main__': main()
