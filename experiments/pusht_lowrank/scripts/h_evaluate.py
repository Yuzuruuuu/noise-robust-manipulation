"""Final-only 300 fixed rollouts; this module never loads a training dataset or sidecar."""
import argparse
import os
from pathlib import Path
import time
import traceback
import torch
from lerobot.policies.factory import make_pre_post_processors
from .common import EXP,ROOT,CONDITIONS,configure,read_json,write_json,sha256,lock
from .h_model import GROUPS,SPATIAL_GROUPS,budget,h_config
from .model import build_model,Predictor
from .rollout import run_episode
from .h_media import configure_media


def load(group):
    out=EXP/'runs'/group/'seed_42';selection=read_json(out/'selection.json');b=budget(group)
    assert selection['selection']=='last' and selection['epoch']==b['epochs'] and selection['step']==b['steps']
    checkpoint=out/selection['checkpoint'];assert sha256(checkpoint)==selection['sha256']
    state=torch.load(checkpoint,map_location='cpu',weights_only=False)
    assert state['step']==b['steps'] and state['epoch']==b['epochs']+1 and state['next_batch']==0
    assert state['group']==group and state['manifest_hash']==selection['manifest_hash']
    cfg=h_config(group);model=build_model(cfg,'B_lowrank',initialize=False)
    policy_state={k:v for k,v in state['model'].items() if not k.startswith('pose_head.')}
    layers = ('visual.0', 'readout.0', 'readout.2') if group in SPATIAL_GROUPS else ('0', '2')
    expected_head_keys = {f'pose_head.{layer}.{name}' for layer in layers for name in ('weight', 'bias')}
    assert set(state['model'])-set(policy_state)==expected_head_keys
    model.load_state_dict(policy_state,strict=True);model.eval()
    pre,post=make_pre_post_processors(cfg.policy,pretrained_path=str(out/'processors'))
    return Predictor(model,pre,post),selection['sha256']


def evaluate(group,limit=None):
    configure();media=configure_media();predictor,digest=load(group);root=EXP/'evaluation'/group
    scenes=read_json(EXP/'configs/initial_states.json')['seeds']
    files=[EXP/'scripts'/n for n in ['h_evaluate.py','h_media.py','h_model.py','rollout.py','model.py','architecture.py','common.py']]
    files+=list((EXP/'envs').glob('*.py'))
    files += [EXP/'configs/initial_states.json',EXP/'configs/evaluation.json',EXP/'configs/train.json']
    signature=dict(group=group,checkpoint_sha256=digest,expected_episodes=300,
                   tasks=[[s,c] for s in range(200000,200100) for c in CONDITIONS],
                   files={str(p.relative_to(ROOT)):sha256(p) for p in files},gt_access=False,media=media)
    sig=root/'evaluation_config.json'
    if sig.exists():assert read_json(sig)==signature,'Evaluation source changed'
    else:write_json(sig,signature)
    completed=0
    for seed,condition in signature['tasks']:
        record=root/f'episodes/{condition}/{seed}.json'
        if record.exists():
            summary=read_json(record)['summary']
            assert summary['checkpoint_hash']==digest and summary['evaluation_config_sha256']==sha256(sig)
            completed+=1;continue
        try:
            summary=run_episode(predictor,seed,condition,expected=scenes[str(seed)]['state'],checkpoint_hash=digest,
                                record_path=record.with_suffix('.partial.json'),video_path=root/f'videos/{condition}/{seed}.mp4')
            data=read_json(record.with_suffix('.partial.json'))
            data['summary']['evaluation_config_sha256']=sha256(sig)
            write_json(record,data);record.with_suffix('.partial.json').unlink()
        except BaseException:
            write_json(root/f'interruptions/{time.time_ns()}_{condition}_{seed}.json',
                       dict(seed=seed,condition=condition,traceback=traceback.format_exc()))
            raise
        completed+=1
        progress=dict(group=group,completed=completed,total=300,seed=seed,condition=condition,
                      coverage=summary['max_coverage'],success=summary['success_reach'],timestamp=time.time())
        write_json(root/'status.json',progress);print(progress,flush=True)
        if limit and completed>=limit:return
    # First successes and failures by the fixed seed ordering, independently per condition.
    examples={}
    for condition in CONDITIONS:
        selected={}
        for seed in range(200000,200100):
            summary=read_json(root/f'episodes/{condition}/{seed}.json')['summary']
            outcome='success' if summary['success_reach'] else 'failure'
            selected.setdefault(outcome,dict(seed=seed,video_path=summary['video_path'],sha256=summary['video_sha256']))
        examples[condition]=selected
    write_json(root/'examples.json',examples)
    write_json(root/'completed.json',dict(episodes=completed,checkpoint_sha256=digest,timestamp=time.time()))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--group',required=True,choices=GROUPS)
    parser.add_argument('--limit',type=int);args=parser.parse_args()
    root=EXP/'evaluation'/args.group
    with lock(root/'evaluate.lock'):
        try:evaluate(args.group,args.limit)
        except BaseException as exc:
            write_json(root/'exit.json',dict(exit_code=1,error=repr(exc),timestamp=time.time()));raise
        else:write_json(root/'exit.json',dict(exit_code=0,limited=args.limit is not None,timestamp=time.time()))
