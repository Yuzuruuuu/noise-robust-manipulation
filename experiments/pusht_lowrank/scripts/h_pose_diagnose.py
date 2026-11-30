"""Final training-set-only pose diagnostic; never used for selection or test feedback."""
import argparse
from pathlib import Path
import torch
from .common import EXP,configure,read_json,sha256,write_json
from .h_model import GROUPS,SPATIAL_GROUPS,budget,h_config,make_h,pose_forward,pose_target
from .h_dataset import HDataset,preprocess
from .model import loader,processors


@torch.inference_mode()
def diagnose(group):
    configure();out=EXP/'runs'/group/'seed_42';selection=read_json(out/'selection.json')
    checkpoint=out/selection['checkpoint'];assert sha256(checkpoint)==selection['sha256']
    cfg=h_config(group);cfg.num_workers=0
    # All source training observations once, independent of augmentation multiplicity.
    data=HDataset(cfg,'H_pose');pre,_=processors(cfg,data)
    spatial = group in SPATIAL_GROUPS
    model=make_h(cfg,initialize=False,group=group)
    model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=False)['model'],strict=True)
    model.eval();count=0;totals=dict(pose_mse=0.,position_mse=0.,sincos_mse=0.,xy_mae_pixels=0.,angle_mae_radians=0.,sincos_norm=0.)
    for raw in loader(data,cfg):
        batch=preprocess(pre,raw);target=batch.pop('target.object_pose');batch.pop('action',None);batch.pop('action_is_pad',None)
        _,posterior,pred=pose_forward(model,batch)
        assert posterior==(None,None)
        error=(pred-pose_target(target,spatial=spatial)).square()
        xy=pred[:,:2]*512 if spatial else (pred[:,:2]+1)*256
        angle=torch.atan2(pred[:,2],pred[:,3])
        angle_error=torch.atan2((angle-target[:,2]).sin(),(angle-target[:,2]).cos()).abs()
        n=len(pred);count+=n
        values=dict(pose_mse=error.mean(),position_mse=error[:,:2].mean(),sincos_mse=error[:,2:].mean(),
                    xy_mae_pixels=(xy-target[:,:2]).abs().mean(),angle_mae_radians=angle_error.mean(),
                    sincos_norm=pred[:,2:].norm(dim=-1).mean())
        for key,value in values.items():totals[key]+=float(value)*n
    assert count==23136
    result=dict(group=group,checkpoint_sha256=selection['sha256'],samples=count,split='training source samples',
                posterior=False,latent='zero',checkpoint_selection=False,
                auxiliary_head_trained=budget(group)['pose_weight']>0,
                pose_manifest_sha256=sha256(EXP/'data/H_pose/manifest.json'),script_sha256=sha256(Path(__file__)),
                note='Zero-weight controls have an untrained auxiliary head; errors are descriptive, not a representation ranking.',
                **{key:value/count for key,value in totals.items()})
    write_json(out/'training_pose_diagnostic.json',result);print(result,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--group',required=True,choices=GROUPS)
    diagnose(parser.parse_args().group)
