"""Validate continuation provenance, final checkpoint and all fixed evaluation records."""
import math
from pathlib import Path
import numpy as np
import torch
from .common import EXP, ROOT, CONDITIONS, read_json, write_json, sha256
from .h_statistics import summarize, paired
from .rollout import summarize_coverage

RUN=EXP/'runs/H_full/seed_42/extend100'
EV=EXP/'evaluation/H_full/epoch100'

def local_path(path):
    path=Path(path)
    if path.exists():return path
    return EXP/str(path).split('/experiments/pusht_lowrank/',1)[1]

def audit():
    parent=RUN.parent
    for name in ('train_exit.json','training_supervisor_exit.json','evaluation_supervisor_exit.json','job_exit.json'):
        assert read_json(RUN/name)['exit_code']==0,name
    frozen=read_json(RUN/'source_manifest.json')
    assert frozen['parent_manifest_hash']==sha256(parent/'source_manifest.json')
    assert frozen['script_sha256']==sha256(EXP/'scripts/h_extend_train.py')
    assert frozen['budget']['epochs']==100 and frozen['budget']['steps']==54300 and frozen['lr']==1e-5
    assert not frozen['validation']
    for name,digest in read_json(parent/'source_manifest.json')['locked_files'].items():
        assert sha256(ROOT/name)==digest,name
    assert sha256(parent/frozen['parent_checkpoint'])==frozen['parent_checkpoint_sha256']
    resume=read_json(RUN/'resume_audit.json')
    assert resume['passed'] and resume['model_exact'] and resume['optimizer_exact'] and resume['torch_rng_exact']
    assert resume['step']==27150 and resume['parent_checkpoint_sha256']==frozen['parent_checkpoint_sha256']
    sel=read_json(RUN/'selection.json')
    assert sel['epoch']==100 and sel['step']==54300 and sel['selection']=='last'
    assert sha256(RUN/sel['checkpoint'])==sel['sha256']
    state=torch.load(RUN/sel['checkpoint'],map_location='cpu',weights_only=False)
    assert state['epoch']==101 and state['step']==54300 and state['next_batch']==0
    assert state['manifest_hash']==sel['manifest_hash']==sha256(RUN/'source_manifest.json')
    assert state['parent_checkpoint_sha256']==frozen['parent_checkpoint_sha256']
    history=state['history']
    assert history==read_json(RUN/'history.json') and len(history)==100
    assert history[:50]==read_json(parent/'history.json')
    for n,row in enumerate(history,1):
        assert row['epoch']==n and row['step']==n*543 and row['samples']==34704 and row['final_batch']==16
    assert all(int(v['step'])==54300 for v in state['optimizer']['state'].values())
    assert all(pg['lr']==1e-5 for pg in state['optimizer']['param_groups'])
    del state
    ex=read_json(EV/'exit.json');assert ex['exit_code']==0 and not ex['limited']
    done=read_json(EV/'completed.json');assert done['episodes']==300 and done['checkpoint_sha256']==sel['sha256']
    sig=read_json(EV/'evaluation_config.json')
    assert sig['tasks']==[[s,c] for s in range(200000,200100) for c in CONDITIONS]
    assert sig['checkpoint_sha256']==sel['sha256'] and not sig['gt_access']
    for name,digest in sig['files'].items():assert sha256(ROOT/name)==digest,name
    videos=read_json(EV/'video_decode_check.json')
    assert videos['passed'] and videos['videos']==300 and videos['first_success_failure_selection_exact']
    decoded={(r['seed'],r['condition']):r for r in videos['checks']}
    assert len(decoded)==300
    scenes=read_json(EXP/'configs/initial_states.json')['seeds']
    records={};old={}
    assert len(list((EV/'episodes').glob('*/*.json')))==300
    for seed,condition in sig['tasks']:
        episode=read_json(EV/f'episodes/{condition}/{seed}.json');r=episode['summary'];steps=episode['steps']
        assert r['initial_seed']==seed and r['condition']==condition
        assert r['checkpoint_hash']==sel['sha256'] and r['evaluation_config_sha256']==sha256(EV/'evaluation_config.json')
        np.testing.assert_allclose(r['actual_initial_state'],scenes[str(seed)]['state'],atol=1e-10,rtol=0)
        assert r['executed_steps']==len(steps)<=300 and r['appearance_seed']==300000+seed and r['policy_seed']==400000+seed
        metrics=summarize_coverage([x['coverage'] for x in steps],r['valid_run'],r['initial_coverage'])
        for k,v in metrics.items():assert r[k]==v,(seed,condition,k)
        if r['valid_run']:assert r['model_forward_count']==math.ceil(len(steps)/4)
        if r['termination_reason']=='time_limit':assert len(steps)==300
        for i,step in enumerate(steps):
            assert step['env_step']==i+1 and step['chunk_index']==i%4 and step['inference_id']==i//4
            np.testing.assert_array_equal(np.clip(step['action_raw'],0,512),step['action_executed'])
            assert 0<=step['coverage']<=1.0000001
        video=decoded[seed,condition]
        assert video['sha256']==r['video_sha256'] and video['frames']==r['video_frames']==len(steps)+1 and video['fps']==10
        assert sha256(local_path(r['video_path']))==r['video_sha256']
        records[seed,condition]=r
        old[seed,condition]=read_json(EV.parent/f'episodes/{condition}/{seed}.json')['summary']
        assert old[seed,condition]['checkpoint_hash']==frozen['parent_checkpoint_sha256']
    result=dict(passed=True,episodes=300,checkpoint=sel,summary=summarize(records),parent_summary=summarize(old),
                paired_100_minus_50=paired(records,old),training_epochs=100,training_steps=54300,
                parent_checkpoint_sha256=frozen['parent_checkpoint_sha256'],validation=False,
                scope='One training seed; paired scene bootstrap does not cover training randomness')
    write_json(EV/'audit.json',result)
    print(result)
    return result

if __name__=='__main__':audit()
