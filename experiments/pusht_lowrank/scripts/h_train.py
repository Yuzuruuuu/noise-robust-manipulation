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
from .h_model import GROUPS, budget, h_config, make_h, training_loss, latent_zero_diagnostic
from .h_dataset import HDataset, preprocess
from .model import loader, processors, optimizer_for


def out_dir(group):
    if group not in GROUPS:
        raise ValueError(group)
    return EXP/'runs'/group/'seed_42'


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
    path=out_dir(group)/'source_manifest.json'
    if not path.exists() and create:
        pm=read_json(EXP/'data/H_pose/manifest.json')
        inputs=dict(pm['inputs'])
        paths=[EXP/'data/H_pose/manifest.json',EXP/'data/H_pose/labels.parquet',
               EXP/'configs/train.json',EXP/'configs/common_initialization.pt']
        paths += [EXP/'scripts'/n for n in ['h_train.py','h_model.py','h_dataset.py','h_check.py',
                                           'common.py','model.py','architecture.py']]
        paths += list((ROOT/'cache/dinov3-vits16-pretrain-lvd1689m').rglob('*'))
        paths += list((ROOT/'third_party/lerobot/src/lerobot/policies/dinoact').glob('*.py'))
        paths += list((ROOT/'third_party/lerobot/src/lerobot/policies/act').glob('*.py'))
        paths += list((ROOT/'data/pusht_lerobot/train/meta').rglob('*.json*'))
        if budget(group)['augmented']:
            ap=EXP/'data/H_augmentation/manifest.json'; am=read_json(ap); paths.append(ap)
            for row in am['rows']:
                if 'image' in row:
                    inputs[str((ap.parent/row['image']).relative_to(ROOT))]=row['sha256']
        for p in paths:
            if p.is_file():
                inputs[str(p.relative_to(ROOT))]=sha256(p)
        # Validate historical B's training assets, even when the filesystem has been relocated.
        historical=read_json(EXP/'manifest.json')['locked_files']
        for name,digest in historical.items():
            if name.startswith(('data/pusht_lerobot/train/','cache/dinov3-vits16-pretrain-lvd1689m/')) or name=='experiments/pusht_lowrank/configs/common_initialization.pt':
                assert sha256(ROOT/name)==digest,name
                inputs[name]=digest
        write_json(path,dict(group=group,budget=budget(group),locked_files=inputs,
                            torch=torch.__version__,python=platform.python_version(),validation=False))
    frozen=read_json(path)
    assert frozen['group']==group and frozen['budget']==budget(group)
    for name,digest in frozen['locked_files'].items():
        assert sha256(ROOT/name)==digest,f'Frozen input changed: {name}'
    return sha256(path)


def grad_norms(model):
    modules=dict(dino=model.backbone,down=model.encoder_img_feat_input_proj[0],up=model.encoder_img_feat_input_proj[1],
                 encoder=model.encoder,decoder=model.decoder,action=model.action_head,pose=model.pose_head)
    return {name:sum(float(p.grad.detach().square().sum()) for p in module.parameters() if p.grad is not None)**.5
            for name,module in modules.items()}


def train(group,resume=False):
    configure(); out=out_dir(group); b=budget(group); digest=manifest(group)
    check=read_json(out/'preflight.json')
    assert check['passed'] and check['manifest_hash']==digest
    cfg=h_config(group); dataset=HDataset(cfg,group); pre,post=processors(cfg,dataset)
    pre.save_pretrained(out/'processors'); post.save_pretrained(out/'processors')
    model=make_h(cfg,group=group); optimizer=optimizer_for(model)
    # Head construction and all diagnostics must not perturb the training RNG.
    seed_all(42)
    latest=out/'checkpoints/latest.pt'
    if latest.exists() and not resume:
        raise FileExistsError(f'Existing run {latest}; use --resume only after confirming no live owner')
    state=dict(group=group,manifest_hash=digest,epoch=1,next_batch=0,step=0,history=[],totals={},epoch_samples=0)
    if resume:
        state=restore(latest,model,optimizer,group,digest)
    runtime=dict(pid=os.getpid(),started_at=time.time(),resume=resume,group=group,budget=b,
                 device=torch.cuda.get_device_name(),cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                 torch=torch.__version__,python=platform.python_version(),batch_size=64,accumulation=1,
                 dtype='float32',tf32=False,validation=False,state_dropout='not supported',full_finetuning=True,
                 manifest_hash=digest)
    write_json(out/f'runtime_{time.time_ns()}.json',runtime);write_json(out/'runtime.json',runtime)
    run_id=f'pusht-{group}-seed42-v1'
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
                batch=preprocess(pre,raw);lr=lr_at(state['step'],b['steps'])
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
    parser=argparse.ArgumentParser();parser.add_argument('--group',required=True,choices=GROUPS)
    parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    with lock(out_dir(args.group)/'train.lock'):
        try:
            train(args.group,args.resume)
        except BaseException as exc:
            write_json(out_dir(args.group)/'train_exit.json',dict(exit_code=1,time=time.time(),error=repr(exc)))
            raise
        else:
            write_json(out_dir(args.group)/'train_exit.json',dict(exit_code=0,time=time.time()))
