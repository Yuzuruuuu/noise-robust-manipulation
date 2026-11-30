"""Engineering-only full rollout and video roundtrip, using a four-update preflight model."""
import time
import torch
import av
from lerobot.policies.factory import make_pre_post_processors
from .common import EXP,configure,write_json,sha256
from .h_media import configure_media
from .h_model import h_config
from .model import build_model,Predictor
from .rollout import run_episode


def check():
    configure();media=configure_media()
    root=EXP/'runs/H_B50/seed_42';checkpoint=root/'preflight_checkpoint.pt'
    cfg=h_config('H_B50');model=build_model(cfg,'B_lowrank',initialize=False)
    state=torch.load(checkpoint,map_location='cpu',weights_only=False)
    assert state['step']==4
    model.load_state_dict({k:v for k,v in state['model'].items() if not k.startswith('pose_head.')},strict=True)
    pre,post=make_pre_post_processors(cfg.policy,pretrained_path=str(root/'processors'))
    out=EXP/'reports/H_evaluation_io'/f'attempt_{time.time_ns()}';out.mkdir(parents=True)
    result=run_episode(Predictor(model,pre,post),110000,'texture_native',checkpoint_hash=sha256(checkpoint),
                       record_path=out/'episode.json',video_path=out/'engineering.mp4')
    with av.open(result['video_path']) as container:
        rate=float(container.streams.video[0].average_rate)
        frames=sum(1 for _ in container.decode(video=0))
    assert frames==result['executed_steps']+1==result['video_frames'] and rate==10
    report=dict(passed=True,engineering_only=True,formal_test_result=False,checkpoint_updates=4,
                seed=110000,media=media,decoded_frames=frames,fps=rate,summary=result)
    write_json(out/'io_check.json',report)
    write_json(EXP/'reports/H_evaluation_io/latest.json',dict(path=str(out/'io_check.json'),sha256=sha256(out/'io_check.json')))
    print(dict(passed=True,frames=frames,fps=rate,media=media,output=str(out)),flush=True)

if __name__=='__main__':check()
