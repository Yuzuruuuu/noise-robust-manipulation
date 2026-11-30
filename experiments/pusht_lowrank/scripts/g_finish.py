"""Wait for the actual pipeline terminal state, then audit and prepare delivery."""
import subprocess
import sys
import time
from .common import EXP, ROOT, read_json, write_json, lock
from .g_pipeline import board, ID


def finish():
    while True:
        result=subprocess.run(['systemctl','--user','show','pusht-g-large-20261113.service',
            '--property=ActiveState','--property=Result','--property=ExecMainStatus'],capture_output=True,text=True,check=True)
        state=dict(line.split('=',1) for line in result.stdout.splitlines() if '=' in line)
        if state['ActiveState'] in ['active','activating','deactivating']:
            time.sleep(30)
            continue
        assert state['ActiveState']=='inactive' and state['Result']=='success' and state['ExecMainStatus']=='0',state
        break
    assert read_json(EXP/'runs/g_pipeline_exit.json')['returncode']==0
    board('project','--id',ID,'--note','两组训练及920回合进程正常退出，开始完整证据审计和同设备推理测量','--next','核验报告并提交待确认')
    out=EXP/'evaluation'
    for module in ['g_audit','g_benchmark','g_report']:
        with (out/(module+'.log')).open('a') as log:
            code=subprocess.call([sys.executable,'-m','experiments.pusht_lowrank.scripts.'+module],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        write_json(out/(module+'.exit.json'),dict(returncode=code,timestamp=time.time()))
        assert code==0,(module,code)
    board('project','--id',ID,'--note','独立全量审计、延迟测量、配对统计与报告已生成，等待最终交付复核','--next','复核报告与验收证据后提交pending_confirmation')

if __name__=='__main__':
    with lock(EXP/'runs/g_finish.lock'):
        try:
            finish()
        except Exception as error:
            write_json(EXP/'runs/g_finish_exit.json',dict(returncode=1,error=repr(error),timestamp=time.time()))
            board('project','--id',ID,'--status','blocked','--note','收尾流程失败: '+repr(error),'--next','核验实际失败原因后恢复')
            raise
        write_json(EXP/'runs/g_finish_exit.json',dict(returncode=0,timestamp=time.time()))
