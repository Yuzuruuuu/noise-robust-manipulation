"""Sequential batch1 final-checkpoint inference on the same physical device."""
import gc
import time
import torch
import numpy as np
from .common import EXP, configure, read_json, write_json
from .g_model import GROUPS
from .g_evaluate import load
from ..envs.adapter import PushTAdapter


def benchmark():
    configure()
    scene=read_json(EXP/'configs/initial_states.json')['seeds']['200000']['state']
    env=PushTAdapter('original',500000)
    try:
        rgb,state=env.reset(200000,scene)
    finally:
        env.close()
    results={}
    for group in GROUPS:
        predictor,digest=load(group)
        predictor.setup(200000,'original',EXP/'evaluation'/group/'unused.npz')
        # Benchmark base deployment predictor, excluding evidence recording.
        from .model import Predictor
        predict=Predictor(predictor.model,predictor.pre,predictor.post)
        predict.reset()
        for _ in range(10): predict(rgb,state)
        torch.cuda.synchronize()
        samples=[]
        for _ in range(100):
            start=time.perf_counter()
            actions=predict(rgb,state)
            torch.cuda.synchronize()
            samples.append((time.perf_counter()-start)*1000)
            assert actions.shape==(4,2) and np.isfinite(actions).all()
        results[group]=dict(checkpoint_sha256=digest,batch=1,warmup=10,repeats=100,
            median_ms=float(np.median(samples)),p95_ms=float(np.quantile(samples,.95)),
            mean_ms=float(np.mean(samples)),samples_ms=samples)
        del predictor,predict
        gc.collect();torch.cuda.empty_cache()
    write_json(EXP/'evaluation/G_latency.json',dict(groups=results,device=torch.cuda.get_device_name(),
        timestamp=time.time(),scope='RGB/state tensor conversion, normalization, backbone+ACT and CPU output; no simulation or recording'))

if __name__=='__main__': benchmark()
