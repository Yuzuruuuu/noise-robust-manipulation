"""Standalone action-only deployment. No dataset, pose head, labels or expert actions."""
import os
import sys
from pathlib import Path
import torch
from lerobot.policies.factory import make_pre_post_processors
from .common import ROOT,EXP,IMAGE,configure,read_json,sha256,write_json
from .model import config,build_model,Predictor
from .rollout import run_episode


def load():
    spec=read_json(EXP/'deployment.json')
    for name,digest in spec['files'].items():assert sha256(ROOT/name)==digest,name
    cfg=config();model=build_model(cfg,'B_lowrank',initialize=False)
    model.load_state_dict(torch.load(EXP/'policy.pt',map_location='cpu',weights_only=True),strict=True)
    model.eval()
    pre,post=make_pre_post_processors(cfg.policy,pretrained_path=str(EXP/'processors'))
    return Predictor(model,pre,post),spec


def training_data_path(name):
    path=Path(os.fsdecode(name)).resolve()
    pairs=set(zip(path.parts,path.parts[1:]))
    return bool(pairs & {('data','H_pose'),('data','H_augmentation'),('data','pusht_dataset'),('data','pusht_lerobot')}) or path.name in {'states.pth','abs_actions.pth','labels.parquet','source_mapping.json'}


@torch.inference_mode()
def label_permutation_check(predictor):
    from ..envs.adapter import PushTAdapter
    images=[];positions=[]
    for seed in (110000,110001):
        env=PushTAdapter()
        try:
            rgb,position=env.reset(seed)
            images.append(torch.from_numpy(rgb.copy()).permute(2,0,1).float()/255)
            positions.append(torch.from_numpy(position.copy()))
        finally:env.close()
    # Deliberate sentinel labels, not claimed as real object truth or used for pose loss.
    batch={IMAGE:torch.stack(images),'observation.state':torch.stack(positions),
           'target.object_pose':torch.tensor([[10.,20.,.3],[400.,450.,2.]])}
    original=predictor.batch(batch)
    permuted=predictor.batch({**batch,'target.object_pose':batch['target.object_pose'].flip(0)})
    removed=predictor.batch({k:v for k,v in batch.items() if k!='target.object_pose'})
    assert torch.isfinite(original).all()
    assert torch.equal(original,permuted) and torch.equal(original,removed)
    assert not hasattr(predictor.model,'pose_head')
    return dict(gt_field_permuted_actions_exact=True,gt_field_deleted_actions_exact=True,
                label_values='sentinels for interface isolation, not ground-truth claims',pose_head_absent=True)


def smoke():
    # Any accidental GT/training-dataset access fails even if a host-mounted dataset is available.
    attempts=[]
    def guard(event,args):
        if event=='open' and args and isinstance(args[0],(str,bytes)):
            name=os.fsdecode(args[0])
            if training_data_path(name):
                attempts.append(name);raise RuntimeError(f'Forbidden training-data access: {name}')
    sys.addaudithook(guard);configure()
    assert not (ROOT/'data').exists() and not (EXP/'data').exists()
    predictor,spec=load();isolation=label_permutation_check(predictor);scenes=read_json(EXP/'configs/initial_states.json')['seeds']
    outcome=run_episode(predictor,200000,'original',expected=scenes['200000']['state'],
                        checkpoint_hash=spec['source_checkpoint_sha256'],record_path=EXP/'deployment_rollout.json')
    assert not attempts and outcome['valid_run'] and outcome['termination_reason'] in ('success','time_limit','environment_termination')
    write_json(EXP/'deployment_check.json',dict(passed=True,training_data_access_attempts=attempts,
                                              full_rollout=True,summary=outcome,**isolation))


if __name__=='__main__':smoke()
