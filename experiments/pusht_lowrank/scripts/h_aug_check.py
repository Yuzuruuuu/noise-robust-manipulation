"""Supplement formal preflight with an actual mixed original/color/texture batch."""
import argparse
import time
import torch
from .common import EXP, configure, write_json, IMAGE, sha256
from .h_model import GROUPS, h_config, make_h, budget, training_loss
from .h_dataset import HDataset, preprocess
from .model import loader, processors, optimizer_for


def check(group):
    configure();cfg=h_config(group);data=HDataset(cfg,group)
    indices=[];counts={}
    for condition,n in [('original',32),('color_native',16),('texture_native',16)]:
        chosen=[i for i,row in enumerate(data.rows) if row['condition']==condition][:n]
        assert len(chosen)==n;indices.extend(chosen);counts[condition]=n
    raw=next(iter(loader(data,cfg,indices=indices)))
    assert raw['h_row_index'].tolist()==indices
    pre,_=processors(cfg,data);batch=preprocess(pre,raw)
    assert batch[IMAGE].shape==(64,3,224,224)
    model=make_h(cfg,group=group);opt=optimizer_for(model);steps=[]
    for i in range(4):
        opt.zero_grad(set_to_none=True);loss,values=training_loss(model,batch,budget(group)['pose_weight'])
        assert torch.isfinite(loss);loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),10,error_if_nonfinite=True);opt.step()
        steps.append(values)
    result=dict(passed=True,group=group,batch_size=64,updates=4,counts=counts,rows=indices,
                steps=steps,augmentation_manifest_sha256=sha256(EXP/'data/H_augmentation/manifest.json'),timestamp=time.time())
    write_json(EXP/'runs'/group/'seed_42/mixed_augmentation_check.json',result)
    print(dict(passed=True,group=group,counts=counts,updates=4),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--group',choices=[g for g in GROUPS if budget(g)['augmented']],required=True);check(p.parse_args().group)
