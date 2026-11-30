"""Independent H budgets, no validation, exact restart and immutable final selection."""
import argparse
import json
import math
import os
import platform
import time
from pathlib import Path
import torch
from .common import EXP, ROOT, configure, seed_all, rng_state, restore_rng, sha256, read_json, write_json, lock
from .h_model import GROUPS, budget as parent_budget, h_config, make_h, training_loss, latent_zero_diagnostic
from .h_dataset import HDataset, preprocess
from .model import loader, processors, optimizer_for


def budget(group):
    assert group == "H_full"
    return dict(parent_budget(group), epochs=100, steps=54300)

def out_dir(group):
    if group not in GROUPS:
        raise ValueError(group)
    return EXP/'runs'/group/'seed_42'/'extend100'


def lr_at(step,total):
    assert 0<=step<total
    return 1e-5 + .5*9e-5*(1+math.cos(math.pi*step/(total-1)))


def save(path,model,optimizer,state):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.tmp')
    torch.save(dict(**state,model=model.state_dict(),optimizer=optimizer.state_dict(),rng=rng_state()),temporary)
    os.replace(temporary,path)


def restore(path,model,optimizer,group,digest):
    state=torch.load(path,map_location='cpu',weights_only=False)
    assert state['group']==group and state['manifest_hash']==digest
    model.load_state_dict(state.pop('model'),strict=True)
    optimizer.load_state_dict(state.pop('optimizer'))
    restore_rng(state.pop('rng'))
    return state


def manifest(group,create=False):
    from .h_train import manifest as parent_manifest
    parent_digest=parent_manifest(group)
    parent=out_dir(group).parent
    selection=read_json(parent/'selection.json')
    assert selection['epoch']==50 and selection['step']==27150
    assert read_json(parent/'train_exit.json')['exit_code']==0
    assert sha256(parent/selection['checkpoint'])==selection['sha256']
    path=out_dir(group)/'source_manifest.json'
    frozen=dict(parent_manifest_hash=parent_digest,parent_checkpoint_sha256=selection['sha256'],
                parent_checkpoint=selection['checkpoint'],budget=budget(group),lr=1e-5,
                script_sha256=sha256(Path(__file__)),validation=False)
    if path.exists(): assert read_json(path)==frozen
    else: write_json(path,frozen)
    return sha256(path)


def grad_norms(model):
    modules=dict(dino=model.backbone,down=model.encoder_img_feat_input_proj[0],up=model.encoder_img_feat_input_proj[1],
                 encoder=model.encoder,decoder=model.decoder,action=model.action_head,pose=model.pose_head)
    return {name:sum(float(p.grad.detach().square().sum()) for p in module.parameters() if p.grad is not None)**.5
            for name,module in modules.items()}


def train(group,resume=False):
    configure(); out=out_dir(group); b=budget(group); digest=manifest(group)
    check=read_json(out.parent/'preflight.json')
    assert check['passed'] and check['manifest_hash']==read_json(out/'source_manifest.json')['parent_manifest_hash']
    cfg=h_config(group); dataset=HDataset(cfg,group); pre,post=processors(cfg,dataset)
    pre.save_pretrained(out/'processors'); post.save_pretrained(out/'processors')
    model=make_h(cfg); optimizer=optimizer_for(model)
    # Head construction and all diagnostics must not perturb the training RNG.
    seed_all(42)
    latest=out/'checkpoints/latest.pt'
    if latest.exists() and not resume:
        raise FileExistsError(f'Existing run {latest}; use --resume only after confirming no live owner')
    state=dict(group=group,manifest_hash=digest,epoch=1,next_batch=0,step=0,history=[],totals={},epoch_samples=0)
    if resume:
        state=restore(latest,model,optimizer,group,digest)
    else:
        parent=read_json(out/'source_manifest.json')
        checkpoint=out.parent/parent['parent_checkpoint']
        state=restore(checkpoint,model,optimizer,group,parent['parent_manifest_hash'])
        assert state['epoch']==51 and state['step']==27150 and state['next_batch']==0
        assert state['history']==read_json(out.parent/'history.json') and len(state['history'])==50
        assert all(int(v['step'])==27150 for v in optimizer.state.values())
        assert all(pg['lr']==1e-5 for pg in optimizer.param_groups)
        original=torch.load(checkpoint,map_location='cpu',weights_only=False)
        assert all(torch.equal(v.cpu(),original['model'][k]) for k,v in model.state_dict().items())
        actual=optimizer.state_dict()
        assert actual['param_groups']==original['optimizer']['param_groups']
        for k,v in actual['state'].items():
            assert all(torch.equal(t.cpu(),original['optimizer']['state'][k][n]) for n,t in v.items())
        assert torch.equal(rng_state()['torch'],original['rng']['torch'])
        assert all(torch.equal(a,b) for a,b in zip(rng_state()['cuda'],original['rng']['cuda']))
        del original
        state['manifest_hash']=digest
        state['parent_checkpoint_sha256']=parent['parent_checkpoint_sha256']
        write_json(out/'resume_audit.json',dict(passed=True,step=27150,epoch=50,
            model_exact=True,optimizer_exact=True,torch_rng_exact=True,parent_checkpoint_sha256=parent['parent_checkpoint_sha256']))
    runtime=dict(pid=os.getpid(),started_at=time.time(),resume=resume,group=group,budget=b,
                 device=torch.cuda.get_device_name(),cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                 torch=torch.__version__,python=platform.python_version(),batch_size=64,accumulation=1,
                 dtype='float32',tf32=False,validation=False,state_dropout='not supported',full_finetuning=True,
                 manifest_hash=digest)
    write_json(out/f'runtime_{time.time_ns()}.json',runtime);write_json(out/'runtime.json',runtime)
    run_id='pusht-H_full-seed42-extend100-v1'
    with (out/'updates.jsonl').open('a',buffering=1) as log:
        def emit(**values):
            row=dict(run_id=run_id,total_steps=b['steps'],total_epochs=b['epochs'],timestamp=time.time(),**values)
            log.write(json.dumps(row,allow_nan=False)+'\n');write_json(out/'status.json',row);print(row,flush=True)
        emit(step=state['step'],epoch=state['step']/b['batches'],status='running')
        while state['epoch']<=b['epochs']:
            epoch=state['epoch']; begin=time.monotonic()
            order=torch.randperm(len(dataset),generator=torch.Generator().manual_seed(42+epoch))
            if 'permutation' in state:
                assert torch.equal(state['permutation'],order)
            state['permutation']=order
            batches=loader(dataset,cfg,indices=order[state['next_batch']*64:].tolist(),seed=42+epoch)
            model.train();torch.cuda.reset_peak_memory_stats()
            for batch_id,raw in enumerate(batches,state['next_batch']):
                batch=preprocess(pre,raw);lr=1e-5
                for pg in optimizer.param_groups:pg['lr']=lr
                optimizer.zero_grad(set_to_none=True)
                loss,values=training_loss(model,batch,b['pose_weight'])
                assert torch.isfinite(loss)
                loss.backward()
                norms=grad_norms(model) if state['step']<4 or (state['step']+1)%50==0 else None
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),10,error_if_nonfinite=True)
                optimizer.step();state['step']+=1;state['next_batch']=batch_id+1
                state['epoch_samples']+=len(raw['index'])
                for key,value in values.items():state['totals'][key]=state['totals'].get(key,0)+value
                if norms is not None or state['next_batch']==b['batches']:
                    emit(step=state['step'],epoch=state['step']/b['batches'],status='running',lr=lr,
                         gradients=norms,grad_norm=float(norm),peak_cuda_bytes=torch.cuda.max_memory_allocated(),**values)
                if state['step']%500==0:save(latest,model,optimizer,state)
            assert state['epoch_samples']==len(dataset) and state['step']==epoch*b['batches']
            assert len(raw['index'])==len(dataset)%64
            diagnostic=latent_zero_diagnostic(model,batch)
            row=dict(epoch=epoch,step=state['step'],samples=state['epoch_samples'],final_batch=len(raw['index']),
                     wall_seconds=time.monotonic()-begin,**diagnostic,**{k:v/b['batches'] for k,v in state['totals'].items()})
            state['history'].append(row);state.update(epoch=epoch+1,next_batch=0,totals={},epoch_samples=0)
            state.pop('permutation');save(latest,model,optimizer,state)
            if epoch%10==0 or epoch==b['epochs']:
                retained=out/f'checkpoints/epoch_{epoch:03d}.pt'
                if retained.exists():assert sha256(retained)==sha256(latest)
                else:os.link(latest,retained)
            write_json(out/'history.json',state['history'])
        assert state['step']==b['steps'] and len(state['history'])==b['epochs']
        final=out/f"checkpoints/epoch_{b['epochs']:03d}.pt"
        write_json(out/'selection.json',dict(epoch=b['epochs'],step=b['steps'],selection='last',
                   checkpoint=str(final.relative_to(out)),sha256=sha256(final),manifest_hash=digest))
        emit(step=state['step'],epoch=b['epochs'],status='completed',checkpoint=str(final))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--group',required=True,choices=["H_full"])
    parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    with lock(out_dir(args.group)/'train.lock'):
        try:
            train(args.group,args.resume)
        except BaseException as exc:
            write_json(out_dir(args.group)/'train_exit.json',dict(exit_code=1,time=time.time(),error=repr(exc)))
            raise
        else:
            write_json(out_dir(args.group)/'train_exit.json',dict(exit_code=0,time=time.time()))
