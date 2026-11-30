"""Sequential A/G execution, durable exit records; never marks project complete."""
import os
from pathlib import Path
import subprocess
import sys
import time
from .common import ROOT, EXP, write_json
from .g_model import GROUPS, output, STEPS

BOARD=Path.home()/'.codex/skills/project-progress-board/scripts/board.py'
ID='pusht-g-large-20261113'

def board(*args):
    subprocess.run(['/usr/bin/python3',str(BOARD),*args],check=False,stdout=subprocess.DEVNULL)

def run(module,group,logname):
    out=output(group)
    with (out/logname).open('a',buffering=1) as f:
        proc=subprocess.Popen([sys.executable,'-m',module,'--group',group],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
        write_json(out/(logname+'.process.json'),dict(pid=proc.pid,started=time.time(),module=module))
        code=proc.wait()
    write_json(out/(logname+'.exit.json'),dict(returncode=code,finished=time.time()))
    if code:
        raise RuntimeError(f'{module} {group} exited {code}')

def main():
    for group in reversed(GROUPS):
        out=output(group)
        board('train','--id',ID,'--run-id','pusht-g-'+group+'-seed42-v1','--total-steps',str(STEPS),'--total-epochs','50','--status','running')
        board('gpu','--id',ID,'--cluster','local','--devices','0','--model','NVIDIA GeForce RTX 5090','--note',group+' training; CUDA_VISIBLE_DEVICES=0')
        board('source','--id',ID,'--path',str(out/'updates.jsonl'),'--format','jsonl','--stage','train','--stale-after','600')
        board('project','--id',ID,'--note','正在训练 '+group+'；另一组及920回合尚待完成','--next','核验final后完成另一组训练和两组评测')
        run('experiments.pusht_lowrank.scripts.g_train',group,'train.log')
        board('collect','--id',ID)
        board('source','--id',ID,'--disable')
    board('stage','--id',ID,'--stage','train','--status','completed','--note','两组训练进程正常退出；待完整产物审计')
    board('stage','--id',ID,'--stage','deliver','--status','running','--note','开始两组各460回合评测')
    for group in GROUPS:
        run('experiments.pusht_lowrank.scripts.g_evaluate',group,'evaluation.log')
    board('project','--id',ID,'--note','训练与评测进程退出；等待独立全量审计、配对统计和报告','--next','独立审计920回合、统计和报告')

if __name__=='__main__':
    path=EXP/'runs/g_pipeline_exit.json'
    try:
        main()
    except Exception as error:
        write_json(path,dict(returncode=1,error=repr(error),timestamp=time.time()))
        board('project','--id',ID,'--status','blocked','--note',repr(error),'--next','核验退出记录后修复，禁止重复启动存活任务')
        raise
    write_json(path,dict(returncode=0,timestamp=time.time()))
