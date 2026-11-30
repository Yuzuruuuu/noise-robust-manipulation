"""Explicit single-GPU -> two-GPU G continuation, preserving global batches/budget."""
import argparse
import datetime
import hashlib
import json
import os
import random
import shutil
import time
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from experiments.robotwin.scripts.dataset import BatchAdapter, Demonstrations
from experiments.robotwin.scripts.io_utils import append_json, sha256, write_json
from experiments.robotwin.scripts.model import build_policy
from experiments.robotwin.scripts.protocol import read_config, digest, learning_rate, training_budget
from experiments.robotwin.scripts.train import save_checkpoint
from experiments.robotwin.scripts.audit_visual_vae import assert_state_equal


def epoch_batches(size,seed,epoch,rank,world=2):
    # Original DataLoader consumes one base_seed before RandomSampler.randperm.
    generator=torch.Generator().manual_seed(seed+epoch)
    torch.empty((),dtype=torch.int64).random_(generator=generator)
    order=torch.randperm(size,generator=generator).tolist()
    batches=[]
    for offset in range(0,size,64):
        batch=order[offset:offset+64]
        assert len(batch)%world==0
        width=len(batch)//world
        batches.append(batch[rank*width:(rank+1)*width])
    return batches


def rng_state(local):
    return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),
                cuda=[torch.cuda.get_rng_state(local)])


def restore_rng(state,local):
    random.setstate(state['python']);np.random.set_state(state['numpy']);torch.set_rng_state(state['torch'])
    assert len(state['cuda'])==1
    torch.cuda.set_rng_state(state['cuda'][0],local)


def model_hash(model):
    result=hashlib.sha256()
    for name,parameter in model.named_parameters():
        result.update(name.encode());result.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,required=True);parser.add_argument('--checkpoint-sha256',required=True)
    parser.add_argument('--smoke-steps',type=int,default=0)
    args=parser.parse_args();rank=int(os.environ['RANK']);local=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE'])
    assert world==2 and args.smoke_steps>=0
    torch.set_num_threads(4);torch.cuda.set_device(local)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    dist.init_process_group('nccl',timeout=datetime.timedelta(seconds=300))
    cpu_group=dist.new_group(backend='gloo',timeout=datetime.timedelta(seconds=600))
    c=read_config('experiment.json');t=c['training'];assert c['method']=='G_full_dinov3_large'
    assert sha256(args.checkpoint)==args.checkpoint_sha256
    payload=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    assert payload['config']==c and not payload['smoke']
    assert payload['step']==payload['completed_epochs']*564 and payload['completed_epochs']<50
    fingerprint=dict(payload['fingerprint'])
    assert fingerprint['config_sha256']==digest(c)
    source=Path(__file__).resolve();original=Path(__import__('experiments.robotwin.scripts.train',fromlist=['x']).__file__).parent
    for key,name in [('model_sha256','model.py'),('dataset_sha256','dataset.py')]:assert fingerprint[key]==sha256(original/name)
    for name,value in fingerprint['e_sources'].items():assert sha256(original/name)==value
    from experiments.robotwin.scripts.protocol import ROOT
    for name,value in fingerprint['lerobot_sources'].items():assert sha256(ROOT/c.get('lerobot_source','third_party/lerobot/src')/name)==value
    data=Demonstrations(args.cache,c['model']['chunk_size']);budget=training_budget(c,len(data))
    assert len(data)==36088 and len(data.manifest['episodes'])==200
    assert fingerprint['cache_sha256']==sha256(args.cache/'manifest.json')==c['cache_manifest_sha256']
    for name,record in data.manifest['files'].items():assert sha256(args.cache/name)==record['sha256']
    assert data.manifest['statistics']==payload['statistics']
    random.seed(t['seed']);np.random.seed(t['seed']);torch.manual_seed(t['seed'])
    policy=build_policy(c,f'cuda:{local}');policy.load_state_dict(payload['model'],strict=True)
    optimizer=torch.optim.AdamW(policy.parameters(),lr=t['lr_start'],betas=tuple(t['betas']),eps=t['eps'],weight_decay=t['weight_decay'])
    optimizer.load_state_dict(payload['optimizer'])
    assert_state_equal(policy.state_dict(),payload['model']);assert_state_equal(optimizer.state_dict(),payload['optimizer'])
    step=payload['step'];epoch_start=payload['completed_epochs'];initial_step=step
    assert all(int(state['step'])==step for state in optimizer.state.values())
    if 'ddp_rng' in payload:
        assert len(payload['ddp_rng'])==world
        state=payload['ddp_rng'][rank]
    else:
        state=payload['rng']
    model=DDP(policy,device_ids=[local],broadcast_buffers=False,find_unused_parameters=True,gradient_as_bucket_view=True)
    restore_rng(state,local)
    # On first migration both ranks inherit saved RNG. Subsequent checkpoints store each rank separately.
    observed=rng_state(local)
    assert observed['python']==state['python']
    np.testing.assert_equal(observed['numpy'],state['numpy'])
    assert_state_equal(observed['torch'],state['torch'])
    assert_state_equal(observed['cuda'],state['cuda'])
    execution=dict(world_size=2,global_batch=64,batch_size_per_gpu=32,tail_global_batch=56,tail_per_gpu=28,
                   gradient_accumulation=1,precision='float32_tf32_disabled',parent_checkpoint_sha256=args.checkpoint_sha256,
                   resumed_step=step,resumed_completed_epochs=epoch_start,trainer_sha256=sha256(source),
                   communication={k:v for k,v in os.environ.items() if k.startswith('NCCL_')},
                   rng_transition='Each rank inherits saved single-card RNG on first migration; thereafter per-rank restore',
                   protocol_change='User authorized DDP continuation; dropout/random arithmetic differ from single-GPU',
                   cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))
    fingerprint['trainer_sha256']=sha256(source)
    fingerprint['execution']=execution
    output=args.output;output.mkdir(parents=True,exist_ok=True)
    if rank==0:
        write_json(output/'ddp_resume_audit.json',dict(status='passed',model_restored_exact=True,optimizer_restored_exact=True,
                   rng_restored_exact=True,step=step,completed_epochs=epoch_start,execution=execution))
        write_json(output/'run.json',dict(config=c,budget=budget,fingerprint=fingerprint,execution=execution,
                   validation_enabled=False,smoke=bool(args.smoke_steps)))
        write_json(output/'statistics.json',data.manifest['statistics'])
        append_json(output/'resumes.jsonl',dict(step=step,completed_epochs=epoch_start,execution=execution,updated_unix=time.time()))
    del payload,state
    adapter=BatchAdapter(c,data.manifest['statistics'],f'cuda:{local}')
    prior_elapsed=0
    if (output/'updates.jsonl').exists():
        prior_elapsed=json.loads((output/'updates.jsonl').read_text().splitlines()[-1])['elapsed_seconds']
    start=time.monotonic()
    for epoch in range(epoch_start,50):
        batches=epoch_batches(len(data),t['seed'],epoch,rank)
        loader=DataLoader(data,batch_sampler=batches,num_workers=t['num_workers'],pin_memory=True,
                          generator=torch.Generator().manual_seed(t['seed']+epoch))
        model.train();totals={};samples=0;epoch_start_time=time.monotonic()
        for batch_index,batch in enumerate(loader):
            lr=learning_rate(c,step,budget['total_updates'])
            for group in optimizer.param_groups:group['lr']=lr
            optimizer.zero_grad(set_to_none=True);loss,values=model(adapter(batch))
            assert torch.isfinite(loss)
            loss.backward();grad=torch.nn.utils.clip_grad_norm_(policy.parameters(),t['grad_clip'],error_if_nonfinite=True)
            optimizer.step();step+=1
            size=len(batch['state'])*world;samples+=size
            values={k:float(v) for k,v in values.items()};values['loss']=float(loss.detach())
            # CPU diagnostic reduction avoids unsupported diagnostic NCCL kernels.
            keys=sorted(values);metrics=torch.tensor([values[k] for k in keys],dtype=torch.float64)
            dist.all_reduce(metrics,group=cpu_group);metrics/=world
            values=dict(zip(keys,metrics.tolist()))
            for key,value in values.items():totals[key]=totals.get(key,0)+size*value
            if rank==0 and (step%10==0 or batch_index==0 or batch_index+1==len(loader) or args.smoke_steps):
                row=dict(status='training',epoch=epoch+1,epochs=50,batch=batch_index+1,batches=564,step=step,total_steps=28200,total_epochs=50,
                         **values,lr=lr,grad_norm=float(grad),samples_per_second=samples/(time.monotonic()-epoch_start_time),
                         elapsed_seconds=prior_elapsed+time.monotonic()-start,updated_unix=time.time(),pid=os.getpid(),
                         peak_cuda_allocated_gib=torch.cuda.max_memory_allocated()/2**30,world_size=world,global_batch=64)
                append_json(output/'updates.jsonl',row);write_json(output/'status.json',row);print(json.dumps(row),flush=True)
            if args.smoke_steps and step-initial_step>=args.smoke_steps:break
        checksums=[None]*world;dist.all_gather_object(checksums,model_hash(policy),group=cpu_group)
        assert len(set(checksums))==1
        if args.smoke_steps:
            if rank==0:write_json(output/'smoke_complete.json',dict(status='passed',steps=step-initial_step,restored_step=initial_step,
                         final_step=step,parameters_synchronized=True,parameter_sha256=checksums[0],execution=execution))
            break
        states=[None]*world;dist.all_gather_object(states,rng_state(local),group=cpu_group)
        if rank==0:
            append_json(output/'epochs.jsonl',dict(epoch=epoch+1,step=step,samples=samples,wall_seconds=time.monotonic()-epoch_start_time,
                        samples_per_second=samples/(time.monotonic()-epoch_start_time),**{k:v/samples for k,v in totals.items()},world_size=world))
            saved=dict(model=policy.state_dict(),optimizer=optimizer.state_dict(),rng=states[0],ddp_rng=states,config=c,
                       statistics=data.manifest['statistics'],fingerprint=fingerprint,completed_epochs=epoch+1,step=step,smoke=False,execution=execution)
            save_checkpoint(output/'latest.pt',saved)
            if (epoch+1)%10==0:shutil.copyfile(output/'latest.pt',output/f'epoch_{epoch+1:03d}.pt')
            if epoch+1==50:shutil.copyfile(output/'latest.pt',output/'final.pt')
        dist.barrier(group=cpu_group)
    if not args.smoke_steps:
        assert step==28200
        if rank==0:write_json(output/'status.json',dict(status='complete',completed_epochs=50,step=step,checkpoint='final.pt',world_size=world,updated_unix=time.time()))
    dist.destroy_process_group()


if __name__=='__main__':main()
