"""Read-only H checkpoint and complete training-budget admission."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from .io_utils import sha256,write_json
from .model import build_policy
from .protocol import ROOT,EXP,digest


def audit(checkpoint,run,report,final=True):
    torch.set_num_threads(4)
    checkpoint,run,report=map(Path,(checkpoint,run,report))
    read=lambda p:json.loads(p.read_text())
    before=checkpoint.stat()
    data=torch.load(checkpoint,map_location='cpu',weights_only=False)
    c=data['config']; epochs=data['completed_epochs']; step=data['step']
    assert c['method']=='H_lowrank_augmentation' and not data['smoke']
    assert step==846*epochs and 1<=epochs<=50
    if final: assert epochs==50 and step==42300
    descriptor=read(run/'run.json')
    assert descriptor['config']==c and not descriptor['smoke'] and not descriptor['validation_enabled']
    assert descriptor['budget']=={'frames':54132,'updates_per_epoch':846,'total_updates':42300,
        'physical_batch_per_gpu':64,'effective_global_batch':64}
    assert data['fingerprint']==descriptor['fingerprint']
    assert data['fingerprint']['config_sha256']==digest(c)
    pins=read(report/'input_pins.json')
    assert data['fingerprint']['backbone']==pins['backbone']
    assert read(report/'data_audit.json')['manifest_sha256']==data['fingerprint']['augmentation_manifest_sha256']
    assert data['augmentation_exposures']==epochs*18044
    assert {'python','numpy','torch','cuda'}<=data['rng'].keys() and len(data['rng']['cuda'])==1
    assert torch.equal(data['next_epoch_sampler_rng'],torch.Generator().manual_seed(42+epochs).get_state())
    def finite(obj):
        if isinstance(obj,torch.Tensor): assert torch.isfinite(obj).all()
        elif isinstance(obj,dict):
            for v in obj.values(): finite(v)
        elif isinstance(obj,(tuple,list)):
            for v in obj: finite(v)
    finite(data['model']); finite(data['optimizer'])
    policy=build_policy(c,'cpu'); policy.load_state_dict(data['model'],strict=True)
    projection=policy.model.encoder_img_feat_input_proj
    assert projection.down.weight.shape==(128,384,1,1) and projection.up.weight.shape==(512,128,1,1)
    assert set(projection._modules)=={'down','up'}
    assert all(p.requires_grad for p in policy.parameters())
    assert len(data['optimizer']['param_groups'])==1
    states=data['optimizer']['state']; group=data['optimizer']['param_groups'][0]
    assert all(int(s['step'])==step for s in states.values())
    assert len(group['params'])==len(list(policy.parameters()))
    missing=[name for (name,_),i in zip(policy.named_parameters(),group['params']) if i not in states]
    assert missing==['model.backbone.model.embeddings.mask_token'],missing
    optimizer=torch.optim.AdamW(policy.parameters(),lr=1e-4); optimizer.load_state_dict(data['optimizer'])
    history=[json.loads(s) for s in (run/'epochs.jsonl').read_text().splitlines()]
    history=[r for r in history if r['epoch']<=epochs]
    assert [r['epoch'] for r in history]==list(range(1,epochs+1))
    assert all(r['samples']==54132 and r['augmented_samples']==18044 and r['step']==846*r['epoch'] for r in history)
    assert all(np.isfinite(r['loss']) for r in history)
    updates=[json.loads(s) for s in (run/'updates.jsonl').read_text().splitlines()]
    if final:
        status=read(run/'status.json'); supervisor=read(report/'training_status.json')
        assert status['status']=='complete' and status['step']==42300
        assert supervisor['status']=='completed' and supervisor['exit_code']==0
        assert group['lr']==1e-5
        for name,expected in read(report/'training_sources.json').items(): assert sha256(ROOT/name)==expected,name
        for name,expected in pins['backbone'].items(): assert sha256(ROOT/c['backbone']/name)==expected
        for epoch in range(10,51,10): assert (checkpoint.parent/f'epoch_{epoch:03d}.pt').is_file()
    checksum=sha256(checkpoint); after=checkpoint.stat()
    assert (before.st_ino,before.st_size,before.st_mtime_ns)==(after.st_ino,after.st_size,after.st_mtime_ns)
    if final: assert checksum==supervisor['checkpoint_sha256']
    return {'status':'passed','final':final,'checkpoint':str(checkpoint),'sha256':checksum,
        'completed_epochs':epochs,'step':step,'training_config':c,'fingerprint':data['fingerprint'],
        'all_model_optimizer_tensors_finite':True,'strict_model_optimizer_load':True,
        'unused_parameters':missing,'global_rng_present':True,'next_epoch_sampler_rng_verified':True,
        'clean_exposures':epochs*36088,'augmentation_exposures':epochs*18044,
        'combined_exposures':epochs*54132,'epoch_seconds':sum(r['wall_seconds'] for r in history),
        'peak_cuda_allocated_gib':max(r['peak_cuda_allocated_gib'] for r in updates),
        'initialization_sha256':sha256(run/'initialization.json')}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--run',type=Path,required=True);p.add_argument('--report',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--intermediate',action='store_true')
    a=p.parse_args();write_json(a.output,audit(a.checkpoint,a.run,a.report,not a.intermediate))
