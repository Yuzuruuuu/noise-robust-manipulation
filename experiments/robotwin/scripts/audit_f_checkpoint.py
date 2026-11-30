"""Read-only structural, finite-state and strict-load audit of an atomic F checkpoint."""
import argparse
from pathlib import Path
import torch
from .io_utils import sha256, write_json
from .model import build_policy


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); torch.set_num_threads(4)
    before=args.checkpoint.stat()
    data=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    assert data['config']['method']=='F_vae_latent128' and not data['smoke']
    assert data['step']==564*data['completed_epochs'] and 1<=data['completed_epochs']<=50
    def finite(obj):
        if isinstance(obj,torch.Tensor): assert torch.isfinite(obj).all()
        elif isinstance(obj,dict):
            for value in obj.values(): finite(value)
        elif isinstance(obj,(list,tuple)):
            for value in obj: finite(value)
    finite(data['model']); finite(data['optimizer'])
    states=data['optimizer']['state']
    assert all(int(v['step'])==data['step'] for v in states.values())
    model=build_policy(data['config'],'cpu')
    model.load_state_dict(data['model'],strict=True)
    visual=model.model.encoder_img_feat_input_proj
    assert torch.equal(visual.generator.get_state(),data['model']['model.encoder_img_feat_input_proj._extra_state']['visual_rng'])
    assert {'python','numpy','torch','cuda'}<=data['rng'].keys()
    identifiers = data['optimizer']['param_groups'][0]['params']
    missing = [name for (name,_), key in zip(model.named_parameters(),identifiers) if key not in states]
    # The clean-image backbone never passes bool_masked_pos, so DINO's mask
    # token has no graph edge; every other trainable parameter must be updated.
    assert missing == ['model.backbone.model.embeddings.mask_token'], missing
    checksum=sha256(args.checkpoint); after=args.checkpoint.stat()
    assert (before.st_ino,before.st_size,before.st_mtime_ns)==(after.st_ino,after.st_size,after.st_mtime_ns), 'Checkpoint changed during audit; retry read-only'
    write_json(args.output,{'status':'passed','checkpoint':str(args.checkpoint),'sha256':checksum,
        'completed_epochs':data['completed_epochs'],'step':data['step'],
        'optimizer_parameter_states':len(states),'unused_parameters':missing,'all_model_optimizer_tensors_finite':True,
        'strict_load':True,'visual_rng_restored_exact':True,'global_rng_present':True,
        'config':data['config'],'fingerprint':data['fingerprint']})


if __name__=='__main__': main()
