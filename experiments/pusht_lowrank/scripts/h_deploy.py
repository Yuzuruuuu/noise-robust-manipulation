"""Export a portable repository subtree with only action weights, processors and required assets."""
import argparse
import shutil
from pathlib import Path
import torch
from .common import ROOT,EXP,read_json,write_json,sha256
from .h_model import GROUPS


def export(checkpoint,processors,destination):
    destination=Path(destination)
    if destination.exists():raise FileExistsError(destination)
    target=destination/'experiments/pusht_lowrank';target.mkdir(parents=True)
    state=torch.load(checkpoint,map_location='cpu',weights_only=False)
    weights={k:v for k,v in state['model'].items() if not k.startswith('pose_head.')}
    assert not any('pose_head' in k for k in weights)
    torch.save(weights,target/'policy.pt')
    for name in ('h_infer.py','model.py','architecture.py','common.py','rollout.py'):
        (target/'scripts').mkdir(exist_ok=True);shutil.copy2(EXP/'scripts'/name,target/'scripts'/name)
    shutil.copytree(EXP/'envs',target/'envs',ignore=shutil.ignore_patterns('__pycache__'))
    (target/'configs').mkdir()
    for name in ('train.json','evaluation.json','initial_states.json'):
        shutil.copy2(EXP/'configs'/name,target/'configs'/name)
    shutil.copytree(processors,target/'processors')
    shutil.copytree(ROOT/'cache/dinov3-vits16-pretrain-lvd1689m',destination/'cache/dinov3-vits16-pretrain-lvd1689m')
    files={str(p.relative_to(destination)):sha256(p) for p in destination.rglob('*') if p.is_file()}
    write_json(target/'deployment.json',dict(source_checkpoint_sha256=sha256(checkpoint),files=files,
                                           input_whitelist=['observation.images.top','observation.state'],pose_head=False))
    return destination


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--group',required=True,choices=GROUPS);args=parser.parse_args()
    out=EXP/'runs'/args.group/'seed_42';selected=read_json(out/'selection.json')
    checkpoint=out/selected['checkpoint'];assert sha256(checkpoint)==selected['sha256']
    export(checkpoint,out/'processors',EXP/'deployments'/args.group)
