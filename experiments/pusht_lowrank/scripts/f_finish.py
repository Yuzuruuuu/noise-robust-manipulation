"""Supervise the launched systemd training; evaluate and report only on success."""
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path
from .common import ROOT, lock, read_json, write_json
from .f_model import OUT, RUN_ID

PROJECT = 'pusht-f-vae-20261112'
UNIT = PROJECT+'.service'
BOARD = Path.home()/'.codex/skills/project-progress-board/scripts/board.py'


def board(*args):
    p = subprocess.run(['python3',str(BOARD),*args],capture_output=True,text=True)
    if p.returncode:
        print('Board sync error',p.stdout,p.stderr,flush=True)


def child(stage, module):
    with (OUT/f'{stage}.log').open('a') as log:
        p = subprocess.Popen([sys.executable,'-u','-m','experiments.pusht_lowrank.scripts.'+module],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        write_json(OUT/'pipeline.json',dict(pid=os.getpid(),child_pid=p.pid,stage=stage,timestamp=time.time()))
        while p.poll() is None:
            if stage == 'evaluation':
                from .f_evaluate import EV
                if (EV/'status.json').exists():
                    s = read_json(EV/'status.json')
                    board('stage','--id',PROJECT,'--stage','eval','--status','running','--progress',str(100*s['completed']/s['total']),
                          '--note',f"已完成 {s['completed']}/{s['total']} 回合")
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                pass
    write_json(OUT/f'{stage}_exit.json',dict(returncode=p.returncode,timestamp=time.time(),pid=p.pid))
    if p.returncode:
        raise RuntimeError(f'{stage} failed: {p.returncode}')


def run():
    while True:
        p = subprocess.run(['systemctl','--user','show',UNIT,'--property=ActiveState','--value'],capture_output=True,text=True)
        if p.returncode:
            raise RuntimeError('Cannot inspect training unit: '+p.stderr)
        status = p.stdout.strip()
        if status not in ['active','activating','deactivating']:
            break
        write_json(OUT/'pipeline.json',dict(pid=os.getpid(),stage='waiting_for_training',training_unit=UNIT,timestamp=time.time()))
        time.sleep(30)
    assert int((OUT/'train.exit').read_text()) == 0, 'Training did not exit successfully'
    assert read_json(OUT/'selection.json')['epoch'] == 100
    board('collect','--id',PROJECT)
    board('train','--id',PROJECT,'--run-id',RUN_ID,'--status','completed')
    board('source','--id',PROJECT,'--disable')
    board('stage','--id',PROJECT,'--stage','train','--status','completed','--note','100轮训练正常退出，epoch100 final已保存')
    board('project','--id',PROJECT,'--note','训练完成，开始460回合正式评测','--next','完整回合审计与F/B/E100配对统计')
    board('gpu','--id',PROJECT,'--cluster','local','--devices','0','--model','NVIDIA GeForce RTX 5090','--note','正式评测继承已核实的CUDA_VISIBLE_DEVICES=0，物理GPU0')
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '0'
    child('evaluation','f_evaluate')
    board('stage','--id',PROJECT,'--stage','eval','--status','completed','--note','460回合评测进程正常退出，等待完整审计')
    board('stage','--id',PROJECT,'--stage','report','--status','running','--note','逐回合审计、配对统计及Markdown/HTML报告')
    child('audit_report','f_report')
    write_json(OUT/'pipeline.json',dict(pid=os.getpid(),stage='awaiting_final_review',timestamp=time.time()))
    board('project','--id',PROJECT,'--note','100轮训练、460回合评测及自动审计报告完成，等待最终核验','--next','检查报告与交付产物后提交待确认')


if __name__ == '__main__':
    with lock(OUT/'pipeline.lock'):
        try:
            run()
            write_json(OUT/'pipeline_exit.json',dict(returncode=0,timestamp=time.time()))
        except Exception:
            write_json(OUT/'pipeline_exit.json',dict(returncode=1,timestamp=time.time(),traceback=traceback.format_exc()))
            board('project','--id',PROJECT,'--status','blocked','--note','实验流程异常；未发布完成结论','--blocked','查看pipeline_exit.json及对应阶段日志','--next','定位异常并从已核验状态恢复')
            raise
