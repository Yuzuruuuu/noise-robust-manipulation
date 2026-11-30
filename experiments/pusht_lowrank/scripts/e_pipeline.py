"""Continue only the observed E run, then evaluate and produce an audited report."""
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path
import psutil
from .common import EXP, ROOT, read_json, write_json, sha256, lock
from .e_model import OUT, GROUP

PROJECT = 'pusht-e-patch-weight-20261112'
BOARD = Path.home()/'.codex/skills/project-progress-board/scripts/board.py'


def board(*args):
    result = subprocess.run(['python3',str(BOARD),*args],text=True,capture_output=True)
    if result.returncode:
        print('Board synchronization error:',result.stderr,result.stdout,flush=True)


def run():
    runtime = read_json(OUT/'runtime.json')
    pid = runtime['pid']
    process = psutil.Process(pid)
    assert 'experiments.pusht_lowrank.scripts.e_train' in process.cmdline()
    created = process.create_time()
    write_json(OUT/'pipeline.json',dict(pid=os.getpid(),start_time=time.time(),training_pid=pid,
                                      training_created_at=created,stage='waiting_for_training'))
    frozen = {str(p.relative_to(ROOT)):sha256(p) for p in (EXP/'scripts').glob('e_*.py')}
    write_json(OUT/'pipeline_source_manifest.json',dict(files=frozen))
    last_report = 0
    while not (OUT/'training_exit.json').exists():
        try:
            current = psutil.Process(pid)
            live = current.create_time() == created and current.status() != psutil.STATUS_ZOMBIE
        except psutil.NoSuchProcess:
            live = False
        if not live:
            # The parent records the actual return code immediately after wait().
            time.sleep(2)
            assert (OUT/'training_exit.json').exists(), 'Observed training process exited without a recorded return code'
            break
        if time.time()-last_report > 120:
            subprocess.run([sys.executable,'-m','experiments.pusht_lowrank.scripts.e_report'],cwd=ROOT,check=True)
            last_report=time.time()
        time.sleep(10)
    assert read_json(OUT/'training_exit.json')['returncode'] == 0, 'Training failed; no evaluation started'
    assert read_json(OUT/'selection.json')['epoch'] == 50
    board('collect','--id',PROJECT)
    board('train','--id',PROJECT,'--status','completed')
    board('source','--id',PROJECT,'--disable')
    board('stage','--id',PROJECT,'--stage','deliver','--status','running','--note','训练正常退出；开始固定初态评测与门控诊断')
    board('gpu','--id',PROJECT,'--cluster','local','--devices','0','--model','NVIDIA GeForce RTX 5090','--note','正式训练已结束，评测使用本机物理GPU0，CUDA_VISIBLE_DEVICES=0')
    stages = [('E_evaluation','e_evaluate',[]),('B_noise_reference','e_evaluate',['--group','B_lowrank']),
              ('diagnostics','e_diagnose',[]),('audit','e_audit',[]),('report','e_report',[])]
    for label,module,args in stages:
        for path,digest in frozen.items():
            assert sha256(ROOT/path) == digest,f'Pipeline source changed: {path}'
        board('project','--id',PROJECT,'--note',f'训练50轮完成；当前阶段：{label}','--next','全部评测审计后完成HTML展示检查')
        write_json(OUT/'pipeline.json',dict(pid=os.getpid(),stage=label,timestamp=time.time()))
        with (OUT/f'{label}.log').open('a') as log:
            child = subprocess.Popen([sys.executable,'-m',f'experiments.pusht_lowrank.scripts.{module}',*args],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            write_json(OUT/'pipeline_child.json',dict(stage=label,pid=child.pid,started_at=time.time()))
            code = child.wait()
        write_json(OUT/f'{label}_exit.json',dict(returncode=code,timestamp=time.time()))
        assert code == 0,f'{label} exited with {code}'
    write_json(OUT/'pipeline.json',dict(pid=os.getpid(),stage='awaiting_visual_review',timestamp=time.time()))
    board('project','--id',PROJECT,'--note','训练、620个新回合、诊断和结果审计完成，HTML已生成；等待最终页面核验','--next','核验页面与交付完整性后提交待确认')


if __name__ == '__main__':
    with lock(OUT/'pipeline.lock'):
        try:
            run()
            write_json(OUT/'pipeline_exit.json',dict(returncode=0,time=time.time()))
        except Exception:
            write_json(OUT/'pipeline_exit.json',dict(returncode=1,time=time.time(),traceback=traceback.format_exc()))
            board('project','--id',PROJECT,'--status','blocked','--note','自动流程异常；原始日志已保存，需要检查后继续','--next','检查pipeline_exit.json及阶段日志')
            raise
