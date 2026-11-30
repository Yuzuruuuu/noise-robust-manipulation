"""H remote evaluation environment audit against B's frozen simulator/assets."""
import argparse
import importlib.metadata as metadata
import json
import subprocess
import sys
from pathlib import Path
from .io_utils import sha256,write_json
from .protocol import ROOT,EXP,read_config,digest
from .audit_h_eval_sources import audit as source_audit


def audit(b_root,simulation_python,deployment):
    read=lambda p:json.loads(Path(p).read_text())
    c=read_config('H_lowrank_augmentation.json'); original=read(Path(b_root)/'provenance.json')
    native=(ROOT/c['agentic_root']/'third_party/RoboTwin').resolve()
    assert subprocess.check_output(['git','-C',str(native),'rev-parse','HEAD'],text=True).strip()==c['robotwin_commit']
    for name,expected in original['native_source'].items(): assert sha256(native/name)==expected,name
    for entry in original['assets']['members']: assert sha256(native/'assets'/entry['path'])==entry['sha256'],entry['path']
    for name,expected in original['backbone'].items(): assert sha256(ROOT/c['backbone']/name)==expected,name
    for name,expected in original['lerobot_source'].items(): assert sha256(ROOT/'third_party/lerobot/src'/name)==expected,name
    for name,expected in read(deployment).items(): assert sha256(ROOT/name)==expected,name
    code='import importlib.metadata as m,json;print(json.dumps({d.metadata["Name"]:d.version for d in m.distributions()}))'
    packages={k:json.loads(subprocess.check_output([python,'-c',code],text=True))
              for k,python in [('policy',sys.executable),('robotwin',simulation_python)]}
    expected=read(Path(b_root)/'evaluation_packages.json')
    assert packages==expected,'Remote B/D evaluation package inventory changed'
    return {'status':'passed','config_sha256':digest(c),'robotwin_commit':c['robotwin_commit'],
        'assets_sha256_verified':True,'native_source_sha256_verified':True,'backbone_sha256_verified':True,
        'packages':packages,'deployment_manifest_sha256':sha256(deployment),
        'execution_sources':source_audit(b_root),'gpu_driver':subprocess.check_output(
            ['nvidia-smi','--query-gpu=index,uuid,driver_version,name','--format=csv,noheader'],text=True)}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--b-root',type=Path,required=True)
    p.add_argument('--simulation-python',required=True);p.add_argument('--deployment',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    write_json(a.output,audit(a.b_root,a.simulation_python,a.deployment))
