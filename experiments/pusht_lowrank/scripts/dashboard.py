"""Local HTML task board, wall-clock ETA, and an optional loopback-only live server."""
import argparse
import functools
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import statistics
import threading
import time
from urllib.parse import urlsplit
from .common import EXP, GROUPS, BATCHES, STEPS, read_json, write_json, lock

NAMES={'A_full':('A','全通道基线','384 → 512 · ACT 监督'),
       'B_lowrank':('B','低秩瓶颈','384 → 128 → 512 · ACT 监督'),
       'C_consistency':('C','全通道 + 动作一致性','384 → 512 · 特征扰动一致性'),
       'D_lowrank_consistency':('D','低秩 + 动作一致性','384 → 128 → 512 · 特征扰动一致性')}

def percentile(values,q):
    values=sorted(values)
    position=(len(values)-1)*q
    lo=int(position)
    hi=math.ceil(position)
    return values[lo]+(values[hi]-values[lo])*(position-lo)

def estimate(row, observed, launched_at, samples):
    status=row.get('status') or {}
    history=row.get('history') or []
    step=int(status.get('step',0))
    remaining=max(0,STEPS-step)
    if remaining==0:
        return {'seconds':0,'lower_seconds':0,'upper_seconds':0,'basis':'训练完成',
                'seconds_per_step':None,'confidence':'已完成','finish_at':None}
    if not row.get('process_live'):
        return None
    # Completed wall-clock epochs include validation, data loading and observed
    # monitoring overhead; an instantaneous optimizer timing is never the ETA.
    epoch_rates=[r['segment_wall_seconds']/BATCHES for r in history[-10:]
                 if r.get('segment_wall_seconds',0)>0]
    recent=[]
    cutoff=observed-900
    points=[s for s in samples if s['time']>=cutoff]
    for a,b in zip(points,points[1:]):
        ds=b['step']-a['step'];dt=b['time']-a['time']
        if ds>0 and 20<=dt<=180:
            recent.append(dt/ds)
    if epoch_rates:
        rate=statistics.median(epoch_rates)
        # A recent slowdown is reflected without giving a single fast minibatch
        # the power to erase full-epoch validation/IO overhead.
        if len(recent)>=3:
            rate=max(rate*.8,.65*rate+.35*statistics.median(recent))
        basis=f'最近 {len(epoch_rates)} 个完整轮次墙钟耗时'
    elif step>=100 and observed-launched_at>20:
        rate=(observed-launched_at)/step
        basis='启动至今累计墙钟耗时'
    else:
        return None
    spread=epoch_rates+recent
    low=min(percentile(spread,.2),rate*.9) if spread else rate*.8
    high=max(percentile(spread,.8),rate*1.1) if spread else rate*1.2
    return {'seconds':remaining*rate,'lower_seconds':remaining*low,'upper_seconds':remaining*high,
            'finish_at':observed+remaining*rate,'seconds_per_step':rate,'basis':basis,
            'confidence':'初步估算' if len(history)<3 else '滚动估算'}

def collect(state, archive=None):
    archive=archive or {}
    observed=state['sampled_at']
    launch=state.get('launch') or {}
    launched=launch.get('launched_at',observed)
    hardware={j['group']:j for j in launch.get('jobs',[])}
    failures={**(state.get('supervisor') or {}).get('failures',{}),
              **(state.get('finish') or {}).get('failures',{})}
    tasks=[]
    for group in GROUPS:
        row=state.get('groups',{}).get(group,{})
        status=row.get('status') or {}
        history=row.get('history') or []
        step=int(status.get('step',0))
        points=archive.setdefault(group,[])
        if not points or observed>points[-1]['time']:
            points.append({'time':observed,'step':step})
        archive[group]=points=[p for p in points if p['time']>=observed-3600]
        ev=row.get('evaluation') or {}
        analysis=row.get('analysis') or {}
        phase='训练中' if row.get('process_live') else '等待进程核对'
        if step>=STEPS:
            phase='训练完成'
        if ev.get('completed',0):
            phase='闭环评测' if ev['completed']<300 else '等待离线诊断'
        if group in (state.get('finish') or {}).get('analyzing',{}):
            phase='离线诊断'
        if analysis.get('complete'):
            phase='已完成'
        if group in failures:
            phase='阶段异常'
        code,title,description=NAMES[group]
        eta=estimate(row,observed,launched,points)
        tasks.append({'group':group,'code':code,'title':title,'description':description,
                      'gpu':hardware.get(group,{}).get('gpu_index'),
                      'uuid':hardware.get(group,{}).get('gpu_uuid'),
                      'pid':row.get('training_pid'),'live':bool(row.get('process_live')),
                      'phase':phase,'error':failures.get(group),
                      'step':step,'total_steps':STEPS,'percent':min(100,100*step/STEPS),
                      'epoch':min(100,int(status.get('epoch',0))),
                      'completed_epochs':len(history),'epoch_fraction':min(100,step/BATCHES),
                      'status_time':status.get('timestamp'),
                      'eta':eta,'loss':status.get('loss'), 'lr':status.get('lr'),
                      'l1':status.get('l1'),'kl':status.get('kl'),
                      'consistency':status.get('consistency'),'weighted_consistency':status.get('weighted_consistency'),
                      'peak_gib':max([status.get('peak_cuda_bytes',0)]+[r.get('peak_cuda_bytes',0) for r in history])/2**30 or None,
                      'validation_mae':history[-1]['validation_mae_pixels'] if history else None,
                      'history':[{k:r.get(k) for k in ['epoch','loss','validation_mae_pixels','segment_wall_seconds']} for r in history],
                      'evaluation_completed':ev.get('completed',0),'analysis_complete':bool(analysis.get('complete'))})
    incomplete=[t for t in tasks if t['step']<STEPS]
    finishes=[t['eta']['finish_at'] for t in incomplete if t['eta']]
    complete_estimate=len(finishes)==len(incomplete) and bool(finishes)
    result={'schema':1,'sampled_at':observed,'generated_at':time.time(),'launched_at':launched,
            'tasks':tasks,'overall_percent':100*sum(t['step'] for t in tasks)/(4*STEPS),
            'total_updates':sum(t['step'] for t in tasks),'total_budget':4*STEPS,
            'training_live':sum(t['live'] for t in tasks),'training_finished':sum(t['step']>=STEPS for t in tasks),
            'latest_training_finish_at':max(finishes) if complete_estimate else None,
            'rollouts_completed':sum(t['evaluation_completed'] for t in tasks),'rollouts_total':1200,
            'analysis_finished':sum(t['analysis_complete'] for t in tasks),
            'report_complete':bool(state.get('complete')),'shared_gpu':True,
            'refresh_seconds':60,'stale_after_seconds':150}
    return result,archive

def generate():
    state=read_json(EXP/'logs/remote_status.json')
    archive_path=EXP/'logs/dashboard_samples.json'
    archive=read_json(archive_path) if archive_path.exists() else {}
    data,archive=collect(state,archive)
    write_json(archive_path,archive)
    write_json(EXP/'dashboard.json',data)
    payload=json.dumps(data,ensure_ascii=False,allow_nan=False).replace('<','\\u003c')
    source=(EXP/'templates/dashboard.html').read_text()
    html=source.replace('__INITIAL_DATA__',payload)
    for name,content in [('dashboard.html',html),('dashboard_data.js','window.applyTrainingDashboard('+payload+');\n')]:
        path=EXP/name
        tmp=path.with_suffix(path.suffix+'.tmp')
        tmp.write_text(content)
        os.replace(tmp,path)
    return data

class Handler(SimpleHTTPRequestHandler):
    def do_GET(self):
        path=urlsplit(self.path).path
        if path=='/':
            self.path='/dashboard.html'
        elif path not in {'/dashboard.html','/dashboard_data.js','/dashboard.json'}:
            self.send_error(404)
            return
        super().do_GET()

    def end_headers(self):
        self.send_header('Cache-Control','no-store')
        super().end_headers()

    def log_message(self,*args):
        pass

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--serve',action='store_true')
    parser.add_argument('--port',type=int,default=8877)
    args=parser.parse_args()
    if not args.serve:
        print(json.dumps(generate(),ensure_ascii=False))
        return
    with lock(EXP/'logs/dashboard.lock'):
        generate()
        server=ThreadingHTTPServer(('127.0.0.1',args.port),functools.partial(Handler,directory=str(EXP)))
        threading.Thread(target=server.serve_forever,daemon=True).start()
        write_json(EXP/'logs/dashboard_runtime.json',{'pid':os.getpid(),'port':args.port,'started_at':time.time()})
        print(f'http://127.0.0.1:{args.port}',flush=True)
        while True:
            try:
                generate()
            except (OSError,ValueError,KeyError) as error:
                print(f'Dashboard source unavailable; preserving last valid snapshot: {error}',flush=True)
            time.sleep(5)

if __name__=='__main__':
    main()
