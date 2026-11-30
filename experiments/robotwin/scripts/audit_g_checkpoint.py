"""Read-only structural, finite-state and strict-load audit of an atomic G checkpoint."""
import argparse
import random
from pathlib import Path
import numpy as np
import torch
from .audit_visual_vae import assert_state_equal
from .io_utils import sha256, write_json
from .model import build_policy


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--restore-cuda-rng',action='store_true')
    args=parser.parse_args(); torch.set_num_threads(4)
    before=args.checkpoint.stat()
    data=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    assert data['config']['method']=='G_full_dinov3_large' and not data['smoke']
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
    t=data['config']['training']
    optimizer=torch.optim.AdamW(model.parameters(),lr=t['lr_start'],betas=tuple(t['betas']),eps=t['eps'],weight_decay=t['weight_decay'])
    optimizer.load_state_dict(data['optimizer'])
    assert_state_equal(optimizer.state_dict(),data['optimizer'])
    assert {'python','numpy','torch','cuda'}<=data['rng'].keys()
    random.setstate(data['rng']['python']);np.random.set_state(data['rng']['numpy']);torch.set_rng_state(data['rng']['torch'])
    assert random.getstate()==data['rng']['python'] and torch.equal(torch.get_rng_state(),data['rng']['torch'])
    observed=np.random.get_state();expected=data['rng']['numpy']
    assert observed[0]==expected[0] and observed[2:]==expected[2:]
    np.testing.assert_array_equal(observed[1],expected[1])
    if args.restore_cuda_rng:
        assert torch.cuda.is_available() and len(data['rng']['cuda'])==torch.cuda.device_count()
        torch.cuda.set_rng_state_all(data['rng']['cuda'])
        assert all(torch.equal(a,b) for a,b in zip(torch.cuda.get_rng_state_all(),data['rng']['cuda']))
    ddp_rng_checked=False
    if 'ddp_rng' in data:
        assert data['execution']['world_size']==len(data['ddp_rng'])==2
        for state in data['ddp_rng']:
            random.setstate(state['python']);np.random.set_state(state['numpy']);torch.set_rng_state(state['torch'])
            assert len(state['cuda'])==1
            if args.restore_cuda_rng:
                torch.cuda.set_rng_state(state['cuda'][0],0)
                assert torch.equal(torch.cuda.get_rng_state(0),state['cuda'][0])
        ddp_rng_checked=args.restore_cuda_rng
    identifiers = data['optimizer']['param_groups'][0]['params']
    assert len(identifiers)==len(list(model.parameters())) and len(identifiers)==len(set(identifiers))
    missing = [name for (name,_), key in zip(model.named_parameters(),identifiers) if key not in states]
    # The clean-image backbone never passes bool_masked_pos, so DINO's mask
    # token has no graph edge; every other trainable parameter must be updated.
    assert missing == ['model.backbone.model.embeddings.mask_token'], missing
    checksum=sha256(args.checkpoint); after=args.checkpoint.stat()
    assert (before.st_ino,before.st_size,before.st_mtime_ns)==(after.st_ino,after.st_size,after.st_mtime_ns), 'Checkpoint changed during audit; retry read-only'
    write_json(args.output,{'status':'passed','checkpoint':str(args.checkpoint),'sha256':checksum,
        'completed_epochs':data['completed_epochs'],'step':data['step'],
        'optimizer_parameter_states':len(states),'unused_parameters':missing,'all_model_optimizer_tensors_finite':True,
        'strict_load':True,'optimizer_restored_exact':True,'global_rng_present':True,
        'cpu_rng_restored_exact':True,'cuda_rng_restored_exact':args.restore_cuda_rng,
        'config':data['config'],'fingerprint':data['fingerprint'],
        'execution':data.get('execution'),'ddp_rank_rng_restore_checked':ddp_rng_checked})


if __name__=='__main__': main()
