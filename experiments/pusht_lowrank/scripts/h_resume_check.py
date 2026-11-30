"""Replay a real mid-epoch checkpoint with its persisted permutation and next-batch offset."""
import argparse
import copy
import os
from pathlib import Path
import time
import torch
from .common import EXP,configure,read_json,sha256,write_json
from .h_model import GROUPS,budget,h_config,make_h,training_loss
from .h_dataset import HDataset,preprocess
from .h_train import out_dir,restore,lr_at
from .h_check import tensor_tree_equal
from .model import loader,processors,optimizer_for


def snapshot(group):
    root=out_dir(group);dest=EXP/'reports/H_resume'/group;dest.mkdir(parents=True,exist_ok=True)
    target=dest/'mid_epoch.pt'
    if target.exists():return target
    for attempt in range(18):
        tmp=dest/f'candidate_{time.time_ns()}.pt'
        os.link(root/'checkpoints/latest.pt',tmp)
        state=torch.load(tmp,map_location='cpu',weights_only=False)
        if state['next_batch']>0 and state['next_batch']+3<budget(group)['batches']:
            tmp.rename(target);return target
        tmp.unlink();del state
        runtime=read_json(root/'runtime.json')
        os.kill(runtime['pid'],0)
        time.sleep(10)
    raise RuntimeError('No mid-epoch snapshot captured; training was left untouched')


def check(group):
    configure();checkpoint=snapshot(group);digest=sha256(checkpoint)
    cfg=h_config(group);data=HDataset(cfg,group);pre,_=processors(cfg,data)
    manifest_hash=sha256(out_dir(group)/'source_manifest.json')
    def replay():
        model=make_h(cfg,initialize=False,group=group);opt=optimizer_for(model)
        state=restore(checkpoint,model,opt,group,manifest_hash)
        epoch=state['epoch'];offset=state['next_batch'];start=state['step']
        order=torch.randperm(len(data),generator=torch.Generator().manual_seed(42+epoch))
        assert torch.equal(order,state['permutation'])
        batches=loader(data,cfg,indices=order[offset*64:(offset+3)*64].tolist(),seed=42+epoch)
        observations=[];model.train()
        for j,raw in enumerate(batches):
            assert torch.equal(raw['h_row_index'],order[(offset+j)*64:(offset+j+1)*64])
            for pg in opt.param_groups:pg['lr']=lr_at(start+j,budget(group)['steps'])
            opt.zero_grad(set_to_none=True)
            loss,values=training_loss(model,preprocess(pre,raw),budget(group)['pose_weight'])
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),10,error_if_nonfinite=True);opt.step()
            observations.append(dict(indices=raw['h_row_index'].tolist(),loss=values['loss']))
        assert len(observations)==3
        weights={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        opt_state=copy.deepcopy(opt.state_dict())
        for slots in opt_state['state'].values():
            for k,v in slots.items():
                if isinstance(v,torch.Tensor):slots[k]=v.cpu()
        return observations,weights,opt_state,dict(epoch=epoch,next_batch=offset,step=start)
    a=replay();b=replay()
    assert tensor_tree_equal(a,b)
    result=dict(passed=True,group=group,snapshot_sha256=digest,manifest_hash=manifest_hash,
                source_position=a[3],replayed_updates=3,actual_batch_size=64,
                indices_losses_model_optimizer_exact=True,source_training_untouched=True,
                cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                script_sha256=sha256(Path(__file__)))
    write_json(checkpoint.parent/'resume_integration.json',result);print(result,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--group',required=True,choices=GROUPS)
    check(parser.parse_args().group)
