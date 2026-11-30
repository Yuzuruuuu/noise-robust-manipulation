"""Isolated real-data FP32 G throughput probe; never writes formal checkpoints."""
import argparse
import datetime
import hashlib
import json
import os
import random
import time
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from experiments.robotwin.scripts.dataset import Demonstrations, BatchAdapter
from experiments.robotwin.scripts.model import build_policy
from experiments.robotwin.scripts.protocol import read_config
from experiments.robotwin.scripts.io_utils import write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--warmup',type=int,default=5);p.add_argument('--steps',type=int,default=20)
    args=p.parse_args();world=int(os.environ.get('WORLD_SIZE',1));rank=int(os.environ.get('RANK',0));local=int(os.environ.get('LOCAL_RANK',0))
    assert 64%world==0
    torch.set_num_threads(4);torch.cuda.set_device(local)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    if world>1:dist.init_process_group('nccl',timeout=datetime.timedelta(seconds=180))
    random.seed(42);np.random.seed(42);torch.manual_seed(42)
    c=read_config('experiment.json');assert c['method']=='G_full_dinov3_large'
    policy=build_policy(c,f'cuda:{local}')
    if world>1:model=DistributedDataParallel(policy,device_ids=[local],broadcast_buffers=False,find_unused_parameters=True,gradient_as_bucket_view=True)
    else:model=policy
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4,betas=(.9,.999),eps=1e-8,weight_decay=1e-4)
    data=Demonstrations(args.cache);adapter=BatchAdapter(c,data.manifest['statistics'],f'cuda:{local}')
    order=torch.randperm(len(data),generator=torch.Generator().manual_seed(42)).tolist()
    micro=64//world
    batches=[order[i*64+rank*micro:i*64+(rank+1)*micro] for i in range(args.warmup+args.steps)]
    loader=iter(DataLoader(data,batch_sampler=batches,num_workers=4,pin_memory=True))
    model.train();measurements=[];records=[]
    if world>1:dist.barrier()
    torch.cuda.synchronize();wall=time.perf_counter();measure_start=None
    for i in range(args.warmup+args.steps):
        if i==args.warmup:
            if world>1:dist.barrier()
            torch.cuda.synchronize();measure_start=time.perf_counter();torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        batch=next(loader);optimizer.zero_grad(set_to_none=True)
        loss,values=model(adapter(batch));assert torch.isfinite(loss)
        loss.backward();grad=torch.nn.utils.clip_grad_norm_(model.parameters(),10,error_if_nonfinite=True);optimizer.step()
        torch.cuda.synchronize();elapsed=time.perf_counter()-start
        if i>=args.warmup:measurements.append(elapsed)
        row=dict(step=i+1,rank=rank,loss=float(loss.detach()),seconds=elapsed,grad_norm=float(grad))
        records.append(row)
        if rank==0:print(json.dumps(row),flush=True)
    torch.cuda.synchronize();duration=time.perf_counter()-measure_start
    # Audit every parameter using CPU/Gloo; do not mix diagnostic fp64/object
    # collectives into the FP32 NCCL training path.
    checksum=hashlib.sha256()
    for name,parameter in policy.named_parameters():
        checksum.update(name.encode())
        checksum.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    checksum=checksum.hexdigest()
    audit_group=dist.new_group(backend='gloo') if world>1 else None
    if world>1:
        checksums=[None]*world;dist.all_gather_object(checksums,checksum,group=audit_group)
        assert len(set(checksums))==1,checksums
    result=dict(rank=rank,world_size=world,global_batch=64,physical_batch_per_rank=micro,precision='float32_tf32_disabled',
                warmup=args.warmup,measured_steps=args.steps,seconds=duration,seconds_per_update=duration/args.steps,
                samples_per_second=64*args.steps/duration,step_seconds=measurements,
                peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                records=records,all_parameter_sha256=checksum,unused_parameter_handling='find_unused_parameters: mask_token unused',
                cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),pid=os.getpid(),
                torch_version=torch.__version__,nccl_version=torch.cuda.nccl.version(),
                communication_environment={k:v for k,v in os.environ.items() if k.startswith('NCCL_') or k=='LD_PRELOAD'},
                caveat='Throughput probe only; distributed dropout/RNG differ from single GPU, no protocol equivalence claim')
    gathered=[None]*world if rank==0 else None
    if world>1:dist.gather_object(result,gathered,dst=0,group=audit_group)
    else:gathered=[result]
    if rank==0:
        maximum=max(x['seconds'] for x in gathered)
        write_json(args.output,dict(status='passed',world_size=world,global_batch=64,ranks=gathered,
                                   seconds_per_update=maximum/args.steps,samples_per_second=64*args.steps/maximum,
                                   elapsed_seconds=time.perf_counter()-wall,parameters_synchronized=True))
    if world>1:dist.destroy_process_group()

if __name__=='__main__':main()
