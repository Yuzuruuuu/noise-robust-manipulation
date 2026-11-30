"""Gate G's final-only 180 new rollouts, paired A audit and same-device latency."""
import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path
from .audit_g_logging import audit as logging_audit
from .audit_g_lineage import audit as lineage_audit
from .io_utils import sha256, write_json
from .protocol import EXP, ROOT, digest, read_config


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--a-root',type=Path,required=True)
    p.add_argument('--b-root',type=Path,required=True)
    p.add_argument('--d-source',type=Path,required=True)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--gpus',type=int,nargs='+',required=True)
    args=p.parse_args();root=args.root.resolve();read=lambda path:json.loads(path.read_text())
    lock=(root/'evaluation_job.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    c=read_config('experiment.json');assert c['method']=='G_full_dinov3_large'
    job=read(root/'training_job_status.json')
    assert job['status']=='completed' and job['exit_code']==0
    assert (root/'training_coordinator.exit').read_text().strip()=='0'
    final=root/'run/final.pt';assert sha256(final)==job['checkpoint_sha256']
    run=read(root/'run/run.json');assert run['config']==c
    write_json(root/'training_lineage_audit.json',lineage_audit(root))
    assert sha256(EXP/'scripts/model.py')==run['fingerprint']['model_sha256']
    closed=read(root/'closed_loop_check/status.json')
    assert closed['status']=='passed' and closed['config_sha256']==digest(c) and closed['formal_rollouts']==0
    for name,expected in closed['source_sha256'].items():assert sha256(EXP/'scripts'/name)==expected,name
    dependency=ROOT/c.get('lerobot_source','third_party/lerobot/src')
    for name,expected in run['fingerprint']['lerobot_sources'].items():assert sha256(dependency/name)==expected,name
    native=(ROOT/c['agentic_root']/'third_party/RoboTwin').resolve()
    assert subprocess.check_output(['git','-C',str(native),'rev-parse','HEAD'],text=True).strip()==c['robotwin_commit']
    provenance=read(args.b_root/'provenance.json')
    for name,expected in provenance['native_source'].items():assert sha256(native/name)==expected,name
    assets={entry['path']:entry['sha256'] for entry in provenance['assets']['members']}
    for name,expected in assets.items():assert sha256(native/'assets'/name)==expected,name
    manifest={str(path):sha256(path) for folder in ('scripts','configs') for path in sorted((EXP/folder).glob('*')) if path.is_file()}
    for name,expected in provenance['native_source'].items():manifest[str(native/name)]=expected
    for name,expected in assets.items():manifest[str(native/'assets'/name)]=expected
    for name,expected in run['fingerprint']['lerobot_sources'].items():manifest[str(dependency/name)]=expected
    manifest['runtime_config_digest']=digest(c)
    frozen=root/'evaluation_source_manifest.json'
    if frozen.exists():assert read(frozen)==manifest,'Evaluation source drift'
    write_json(frozen,manifest)
    write_json(root/'evaluation_source_audit.json',dict(logging_audit(args.d_source),d_source=str(args.d_source.resolve())))
    inventory_code='import importlib.metadata as m,json;print(json.dumps({d.metadata["Name"]:d.version for d in m.distributions()}))'
    packages={key:json.loads(subprocess.check_output([python,'-c',inventory_code],text=True))
              for key,python in [('policy',sys.executable),('robotwin',c['simulation_python'])]}
    historical_packages=read(args.b_root/'evaluation_packages.json')
    # Source paths for editable distributions differ, but all distribution versions must match.
    assert packages==historical_packages,'Simulation/policy package versions changed from the paired protocol'
    write_json(root/'evaluation_environment.json',dict(packages=packages,
               gpu_inventory=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,driver_version','--format=csv,noheader'],text=True),
               robotwin_commit=c['robotwin_commit'],assets=assets))
    hardware=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'],text=True)
    hardware={int(line.split(',')[0]):line.split(',')[1].strip() for line in hardware.splitlines()}
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True).splitlines()
    assert len(args.gpus)==len(set(args.gpus)) and all(hardware[i] not in apps for i in args.gpus),'GPU occupied'
    os.environ['CUDA_VISIBLE_DEVICES']=hardware[args.gpus[0]]
    status=dict(status='running',phase='final_audit',pid=os.getpid(),gpus=args.gpus,started_unix=time.time())
    def update(**values):
        status.update(values,updated_unix=time.time());write_json(root/'evaluation_job_status.json',status)
    def run_module(module,options,logname):
        command=[sys.executable,'-u','-m','experiments.robotwin.scripts.'+module,*map(str,options)]
        with (root/logname).open('a') as log:
            child=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            update(child_pid=child.pid,command=command);code=child.wait()
        if code:raise RuntimeError(f'{module} exited {code}; see {logname}')
    try:
        update()
        run_module('audit_g_checkpoint',['--checkpoint',final,'--output',root/'final_checkpoint_audit.json','--restore-cuda-rng'],'final_checkpoint_audit.log')
        audited=read(root/'final_checkpoint_audit.json');assert audited['step']==28200 and audited['completed_epochs']==50
        if run.get('execution'):
            assert audited['execution']==run['execution'] and audited['ddp_rank_rng_restore_checked']
        run_module('prepare_g_scenes',['--a-root',args.a_root,'--output',root/'initial_states.json'],'evaluation_prepare.log')
        update(phase='evaluation')
        run_module('evaluate_parallel',['--scenes',root/'initial_states.json','--checkpoint',final,'--output',root/'evaluation_20','--gpus',*args.gpus],'evaluation.log')
        update(phase='result_audit')
        run_module('audit_g_results',['--root',root,'--a-root',args.a_root],'result_audit.log')
        update(phase='latency_benchmark')
        run_module('benchmark_g_latency',['--a-checkpoint',args.a_root/'run/final.pt','--g-checkpoint',final,
                   '--cache',args.cache,'--output',root/'latency_benchmark.json'],'latency_benchmark.log')
        for path,expected in manifest.items():assert (digest(c) if path=='runtime_config_digest' else sha256(path))==expected,path
        for key,python in [('policy',sys.executable),('robotwin',c['simulation_python'])]:
            assert json.loads(subprocess.check_output([python,'-c',inventory_code],text=True))==packages[key]
        update(status='completed',phase='experiments_completed',child_pid=None,exit_code=0,next='Build and verify Markdown/HTML report and delivery audit')
    except BaseException:
        update(status='failed',traceback=traceback.format_exc());raise

if __name__=='__main__':main()
