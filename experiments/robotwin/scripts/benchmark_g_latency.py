"""Same-device, same-batch A/G final-policy inference benchmark on real RGB."""
import argparse
import gc
import json
import os
import subprocess
import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from .dataset import Demonstrations, BatchAdapter
from .io_utils import sha256, write_json
from .model import build_policy


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--a-checkpoint',type=Path,required=True)
    p.add_argument('--g-checkpoint',type=Path,required=True)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    data=Demonstrations(args.cache)
    raw=next(iter(DataLoader(data,batch_size=64,shuffle=False)))
    records=[];stats=None
    for name,path in [('A',args.a_checkpoint),('G',args.g_checkpoint)]:
        payload=torch.load(path,map_location='cpu',weights_only=False)
        assert not payload['smoke'] and payload['step']==28200 and payload['completed_epochs']==50
        assert payload['config']['method']==('A_full' if name=='A' else 'G_full_dinov3_large')
        if stats is None:stats=payload['statistics']
        else:assert stats==payload['statistics']
        policy=build_policy(payload['config'],'cuda');policy.load_state_dict(payload['model'],strict=True);policy.eval()
        adapter=BatchAdapter(payload['config'],stats,'cuda')
        row=dict(method=name,checkpoint_sha256=sha256(path),parameters=sum(p.numel() for p in policy.parameters()),
                 trainable_parameters=sum(p.numel() for p in policy.parameters() if p.requires_grad),batches=[])
        del payload
        for size in (1,64):
            batch=adapter({k:v[:size] for k,v in raw.items()})
            measurements=[]
            with torch.inference_mode():
                for _ in range(3):policy.predict_action_chunk(batch)
                torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
                for _ in range(20):
                    start=time.perf_counter();actions=policy.predict_action_chunk(batch);torch.cuda.synchronize()
                    measurements.append((time.perf_counter()-start)*1000)
                    assert actions.shape==(size,8,14) and torch.isfinite(actions).all()
            row['batches'].append(dict(batch=size,milliseconds=measurements,mean_ms=float(np.mean(measurements)),
                                       median_ms=float(np.median(measurements)),p95_ms=float(np.quantile(measurements,.95)),
                                       peak_cuda_allocated_gib=torch.cuda.max_memory_allocated()/2**30))
            del batch,actions
        records.append(row);del policy,adapter;gc.collect();torch.cuda.empty_cache()
    write_json(args.output,dict(status='passed',records=records,device=torch.cuda.get_device_name(0),
                               cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                               inventory=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,driver_version','--format=csv,noheader'],text=True),
                               scope='model predict_action_chunk only; preloaded normalized real RGB/state; no JPEG decode or simulator',
                               precision='float32_tf32_disabled',warmup=3,repetitions=20,cache_sha256=sha256(args.cache/'manifest.json')))

if __name__=='__main__':main()
