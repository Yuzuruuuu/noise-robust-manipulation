"""CPU wiring smoke using a stable intermediate snapshot, excluded from evaluation."""
import gc
import os
from pathlib import Path
import time
import numpy as np
import torch
from .common import EXP, configure, read_json, write_json, sha256
from .g_model import GROUPS, output, g_config, make_model, training_data
from .model import processors, Predictor
from .rollout import Video, finish_video
from ..envs.adapter import PushTAdapter


def smoke():
    configure()
    group=GROUPS[1]
    out=output(group)/'wiring_smoke'
    out.mkdir(exist_ok=True)
    snapshot=out/'intermediate.pt'
    if snapshot.exists(): raise RuntimeError('Do not overwrite prior smoke snapshot')
    os.link(output(group)/'checkpoints/latest.pt',snapshot)
    digest=sha256(snapshot)
    state=torch.load(snapshot,map_location='cpu',weights_only=False)
    step=state['step']
    cfg=g_config()
    data=training_data(cfg)
    pre,post=processors(cfg,data)
    model=make_model(cfg,group,device='cpu')
    model.load_state_dict(state['model'],strict=True)
    del state
    gc.collect()
    predictor=Predictor(model,pre,post)
    predictor.reset()
    scene=read_json(EXP/'configs/initial_states.json')['seeds']['200000']['state']
    env=PushTAdapter('original',500000)
    video_path=out/'wiring.mp4'
    video=Video(video_path)
    records=[]
    try:
        rgb,obs=env.reset(200000,scene)
        video.append(rgb)
        for query in range(2):
            action=predictor(rgb,obs)
            assert action.shape==(4,2) and np.isfinite(action).all()
            records.append(dict(query=query,actions=action.tolist(),state=obs.tolist()))
            for a in action:
                # Adapter API is exercised exactly as in the production rollout.
                (rgb,obs),coverage,terminated,truncated=env.step(np.clip(a,0,512))
                video.append(rgb)
    finally:
        video.close();env.close()
    final,title=finish_video(video_path,'wiring_smoke',200000,False)
    import av
    with av.open(final) as c: count=sum(1 for _ in c.decode(video=0))
    assert count==9
    write_json(out/'audit.json',dict(passed=True,timestamp=time.time(),checkpoint_sha256=digest,
        intermediate_step=step,scope='CPU 2 queries / 8 native steps and video pipeline only; excluded from formal evaluation',
        records=records,video_path=str(final),video_sha256=sha256(final),video_frames=count))
    snapshot.unlink()

if __name__=='__main__': smoke()
