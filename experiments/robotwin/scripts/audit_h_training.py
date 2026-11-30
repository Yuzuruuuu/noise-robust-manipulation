"""H real batch64 admission, B initialization and exact checkpoint replay."""
import argparse
import copy
import json
import os
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from .audit_patch_weight import hashes
from .audit_visual_vae import assert_state_equal
from .dataset import BatchAdapter
from .h_augmentation import MixedDemonstrations, verify_source
from .io_utils import sha256, write_json
from .model import build_policy
from .protocol import EXP, ROOT, read_config, digest, learning_rate
from .train import random_state, restore_random_state, save_checkpoint


def main():
    p=argparse.ArgumentParser(); p.add_argument('--cache',type=Path,required=True); p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(); a.output.mkdir(parents=True,exist_ok=True)
    c=read_config('H_lowrank_augmentation.json')
    if c.get('execution',{}).get('deterministic_algorithms'):
        os.environ['CUBLAS_WORKSPACE_CONFIG']=c['execution']['cublas_workspace_config']
        torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False; torch.backends.cudnn.benchmark=False
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    verify_source(a.cache)
    data=MixedDemonstrations(a.cache, ROOT/c['augmentation']['directory'])
    policy=build_policy(c,'cuda')
    initial=hashes(policy)
    historical=json.loads((EXP/'reports/e_patch_weight_20_v1/remote/initialization_audit.json').read_text())
    reference=historical['common_parameter_hashes']
    down_name='model.encoder_img_feat_input_proj.down.weight'
    assert {k:v for k,v in initial.items() if k!=down_name}=={k:v for k,v in reference.items() if k!=down_name}
    remote=json.loads((EXP/'reports/h_lowrank_augmentation_20_v1/remote_B_initial_projection.json').read_text())
    assert remote['hashes']==reference and remote['matches_historical_B']
    down=policy.model.encoder_img_feat_input_proj.down.weight.detach().cpu()
    target=torch.tensor(remote['down'],dtype=down.dtype)
    ulp=(torch.nextafter(target,torch.full_like(target,float('inf')))-target).abs()
    assert torch.all((down-target).abs()<=ulp), 'Historical SVD difference exceeds one FP32 ULP'
    # Same B construction on this machine must be bitwise identical, including SVD.
    rng=random_state(); torch.manual_seed(42)
    local_b=build_policy(read_config('experiment.json'),'cpu')
    assert hashes(local_b)==initial
    del local_b; restore_random_state(rng)
    initialization={'parameter_hashes':initial,'matches_local_B_exactly':True,
        'historical_B_exact':initial==reference,'historical_B_identical_tensors':sum(initial[k]==v for k,v in reference.items()),
        'historical_down_max_abs_difference':float((down-target).abs().max()),
        'historical_down_changed_elements':int((down!=target).sum()),'historical_down_within_one_fp32_ulp':True}
    write_json(a.output/'initialization.json',initialization)
    assert all(p.requires_grad for p in policy.parameters())
    adapter=BatchAdapter(c,data.manifest['statistics'],'cuda')
    optimizer=torch.optim.AdamW(policy.parameters(),lr=1e-4,betas=(.9,.999),eps=1e-8,weight_decay=1e-4)
    names=[n for n,_ in policy.named_parameters() if 'backbone' in n and any(x in n for x in ('layer.0.','layer.5.','layer.11.')) and n.endswith('weight')]
    # Match actual Transformers naming rather than silently accepting no probes.
    if not names:
        names=[n for n,_ in policy.named_parameters() if 'backbone' in n and any(x in n for x in ('layer.0.','layer.5.','layer.11.','layers.0.','layers.5.','layers.11.')) and n.endswith('weight')]
    assert names, [n for n,_ in policy.named_parameters() if 'backbone' in n][:30]
    params=dict(policy.named_parameters())
    records=[]
    def update(raw,step):
        torch.cuda.synchronize(); start=time.monotonic()
        policy.train(); optimizer.zero_grad(set_to_none=True)
        for group in optimizer.param_groups: group['lr']=learning_rate(c,step,42300)
        before={n:params[n].detach().clone() for n in names}
        loss,values=policy(adapter(raw)); assert torch.isfinite(loss)
        loss.backward()
        norms={n:float(params[n].grad.norm()) for n in names}
        assert all(np.isfinite(v) and v>0 for v in norms.values())
        grad=torch.nn.utils.clip_grad_norm_(policy.parameters(),10,error_if_nonfinite=True)
        optimizer.step(); torch.cuda.synchronize()
        changes={n:float((params[n]-before[n]).abs().max()) for n in names}
        assert all(v>0 for v in changes.values())
        result={'step':step+1,'loss':float(loss.detach()),'grad_norm':float(grad),'seconds':time.monotonic()-start,
                'gradient_norms':norms,'parameter_max_changes':changes,'augmented_samples':int(raw['augmented'].sum())}
        print(json.dumps(result),flush=True); return result
    loader=iter(DataLoader(data,batch_size=64,shuffle=True,num_workers=4,generator=torch.Generator().manual_seed(42)))
    checkpoint=a.output/'preflight_restore.pt'
    for step in range(4):
        raw=next(loader)
        if step==3:
            save_checkpoint(checkpoint,{'model':policy.state_dict(),'optimizer':optimizer.state_dict(),'rng':random_state()})
        records.append(update(raw,step))
    expected={k:v.detach().cpu().clone() for k,v in policy.state_dict().items()}
    expected_optimizer=copy.deepcopy(optimizer.state_dict())
    payload=torch.load(checkpoint,map_location='cpu',weights_only=False)
    policy.load_state_dict(payload['model'],strict=True); optimizer.load_state_dict(payload['optimizer'])
    assert_state_equal(policy.state_dict(),payload['model']); assert_state_equal(optimizer.state_dict(),payload['optimizer'])
    restore_random_state(payload['rng'])
    restored_rng=random_state()
    assert torch.equal(restored_rng['torch'],payload['rng']['torch'])
    assert all(torch.equal(x,y) for x,y in zip(restored_rng['cuda'],payload['rng']['cuda']))
    assert restored_rng['python']==payload['rng']['python']
    np.testing.assert_equal(restored_rng['numpy'],payload['rng']['numpy'])
    del payload
    replay=update(raw,3)
    deltas={k:float((v.detach().cpu()-expected[k]).abs().max()) for k,v in policy.state_dict().items()}
    model_exact=all(v==0 for v in deltas.values())
    # Same numerical replay tolerance as the pre-existing B/E/F GPU preflight;
    # exact restoration is asserted above, and bitwise replay is reported separately.
    assert_state_equal(policy.state_dict(),expected,rtol=1e-5,atol=3e-6)
    assert_state_equal(optimizer.state_dict(),expected_optimizer,rtol=1e-5,atol=3e-6)
    optimizer_exact=True
    try: assert_state_equal(optimizer.state_dict(),expected_optimizer)
    except AssertionError: optimizer_exact=False
    generator=torch.Generator().manual_seed(43)
    state=generator.get_state(); order=torch.randperm(len(data),generator=generator)
    restored=torch.Generator(); restored.set_state(state)
    assert torch.equal(order,torch.randperm(len(data),generator=restored))
    assert torch.equal(order.sort().values,torch.arange(54132))
    write_json(a.output/'preflight.json',{'status':'passed','config_sha256':digest(c),
        'augmentation_manifest_sha256':sha256(data.directory/'manifest.json'),
        'initialization':initialization,'batch64_updates':records,'replay':replay,
        'model_restored_exact':True,'optimizer_restored_exact':True,'rng_restored_exact':True,
        'model_replay_exact':model_exact,'optimizer_replay_exact':optimizer_exact,
        'model_replay_max_abs_difference':max(deltas.values()),
        'replay_within_historical_preflight_tolerance':True,'replay_tolerance':{'rtol':1e-5,'atol':3e-6},
        'next_epoch_sampler_replay_exact':True,
        'all_parameters_trainable':True,'peak_cuda_allocated_gib':torch.cuda.max_memory_allocated()/2**30,
        'peak_cuda_reserved_gib':torch.cuda.max_memory_reserved()/2**30,
        'estimated_training_minutes':float(np.mean([r['seconds'] for r in records[1:]]))*42300/60})

if __name__=='__main__': main()
