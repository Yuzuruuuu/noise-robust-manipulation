"""Supervise the E100 continuation and record real process exit codes."""
import argparse
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path
import psutil
from .common import EXP, ROOT, lock, read_json, write_json
from .e_extend_train import OUT, RUN_ID

PROJECT = 'pusht-e-patch-weight-20261112'
BOARD = Path.home() / '.codex/skills/project-progress-board/scripts/board.py'


def board(*args):
    result = subprocess.run(['python3', str(BOARD), *args], capture_output=True, text=True)
    if result.returncode:
        print('Board sync failed:', result.stderr, result.stdout, flush=True)


def child(stage, module, args=()):
    with (OUT / f'{stage}.log').open('a') as log:
        process = subprocess.Popen([sys.executable, '-u', '-m', f'experiments.pusht_lowrank.scripts.{module}', *args],
                                   cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        write_json(OUT / 'pipeline.json', dict(pid=os.getpid(), child_pid=process.pid,
                   child_created_at=psutil.Process(process.pid).create_time(), stage=stage, timestamp=time.time()))
        code = process.wait()
    write_json(OUT / f'{stage}_exit.json', dict(returncode=code, timestamp=time.time(), pid=process.pid))
    if code:
        raise RuntimeError(f'{stage} failed with exit code {code}; see {stage}.log')


def run(resume=False):
    if not (OUT / 'selection.json').exists():
        board('train', '--id', PROJECT, '--run-id', RUN_ID, '--status', 'running')
        board('source', '--id', PROJECT, '--path', str(OUT / 'updates.jsonl'), '--format', 'jsonl', '--stage', 'train', '--stale-after', '600')
        child('training', 'e_extend_train', ['--resume'] if resume else [])
    assert read_json(OUT / 'selection.json')['epoch'] == 100
    assert read_json(OUT / 'training_exit.json')['returncode'] == 0
    board('collect', '--id', PROJECT)
    board('train', '--id', PROJECT, '--status', 'completed')
    board('source', '--id', PROJECT, '--disable')
    board('stage', '--id', PROJECT, '--stage', 'deliver', '--status', 'running', '--note', '100轮训练正常退出，正在重新评测460个回合')
    board('project', '--id', PROJECT, '--note', 'E已续训至100轮，开始同协议300背景+160噪声回合', '--next', '核验全部回合并汇总50→100轮成功率')
    board('gpu', '--id', PROJECT, '--cluster', 'local', '--devices', '0', '--model', 'NVIDIA GeForce RTX 5090', '--note', 'E100正式评测使用物理GPU0，CUDA_VISIBLE_DEVICES=0')
    child('evaluation', 'e_extend_evaluate')
    child('audit_report', 'e_extend_report')
    write_json(OUT / 'pipeline.json', dict(pid=os.getpid(), stage='awaiting_final_review', timestamp=time.time()))
    board('project', '--id', PROJECT, '--note', '100轮续训和460回合评测已结束，审计/汇总已生成，正在最终核验', '--next', '核对最终checkpoint和成功率报告')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    with lock(OUT / 'pipeline.lock'):
        try:
            run(args.resume)
            write_json(OUT / 'pipeline_exit.json', dict(returncode=0, timestamp=time.time()))
        except Exception:
            write_json(OUT / 'pipeline_exit.json', dict(returncode=1, timestamp=time.time(), traceback=traceback.format_exc()))
            board('project', '--id', PROJECT, '--note', '续训流程异常，已记录真实退出状态和日志，等待检查恢复', '--next', '检查extend100/pipeline_exit.json及阶段日志')
            raise
