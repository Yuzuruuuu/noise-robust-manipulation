"""Frozen native rendering protocol: 100 paired states x 3 conditions per last model."""
import argparse
import time
import traceback
import torch
import av
from .common import (EXP, GROUPS, CONDITIONS, STEPS, configure, read_json, write_json,
                     run_dir, sha256, lock)
from .model import config, datasets, processors, build_model, Predictor
from .rollout import run_episode

def load_last(group):
    selection = read_json(run_dir(group) / 'selection.json')
    assert selection['epoch']==100 and selection['step']==STEPS and selection['selection']=='last'
    path=run_dir(group) / selection['checkpoint']
    digest=sha256(path)
    assert digest==selection['sha256']
    cfg=config()
    train,val=datasets(cfg)
    pre,post=processors(cfg,train)
    model=build_model(cfg,group,initialize=False)
    state=torch.load(path,map_location='cpu',weights_only=False)
    assert state['epoch']==101 and state['step']==STEPS and state['group']==group
    model.load_state_dict(state['model'])
    model.eval()
    return model,pre,post,cfg,train,val,digest

def evaluate(group):
    configure()
    model,pre,post,_,_,_,digest=load_last(group)
    predictor=Predictor(model,pre,post)
    out=EXP / 'evaluation' / group
    initial=read_json(EXP / 'configs/initial_states.json')['seeds']
    frozen={'checkpoint_sha256':digest,
            'protocol_sha256':sha256(EXP/'configs/evaluation.json'),
            'environment_sha256':sha256(EXP/'envs/pusht.py'),
            'adapter_sha256':sha256(EXP/'envs/adapter.py'),
            'rollout_sha256':sha256(EXP/'scripts/rollout.py'),
            'initial_states_sha256':sha256(EXP/'configs/initial_states.json')}
    if (out/'lock.json').exists():
        assert read_json(out/'lock.json')==frozen
    else:
        write_json(out/'lock.json',frozen)
    summaries=[]
    for seed in range(200000,200100):
        for condition in CONDITIONS:
            record=out/f'episodes/{condition}/{seed}.json'
            if record.exists():
                summary=read_json(record)['summary']
                assert summary['checkpoint_hash']==digest
                assert sha256(summary['video_path'])==summary['video_sha256']
            else:
                try:
                    summary=run_episode(predictor,seed,condition,expected=initial[str(seed)]['state'],
                         checkpoint_hash=digest,video_path=out/f'videos/{condition}/{seed}.mp4',record_path=record)
                except BaseException:
                    write_json(out/f'interruptions/{time.time_ns()}_{condition}_{seed}.json',
                               {'seed':seed,'condition':condition,'traceback':traceback.format_exc()})
                    raise
            with av.open(summary['video_path']) as video:
                assert sum(1 for _ in video.decode(video=0))==summary['executed_steps']+1
            summaries.append(summary)
            write_json(out/'status.json',{'completed':len(summaries),'total':300,'time':time.time()})
            print({'group':group,'completed':len(summaries),'seed':seed,'condition':condition,
                   'success':summary['success_reach']},flush=True)
    assert len(summaries)==300
    write_json(out/'episodes.json',summaries)
    write_json(out/'acceptance.json',{'complete':True,'rollouts':300,'videos_verified':300,**frozen})

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--group',required=True,choices=GROUPS)
    args=p.parse_args()
    with lock(EXP/'evaluation'/args.group/'evaluate.lock'):
        evaluate(args.group)
