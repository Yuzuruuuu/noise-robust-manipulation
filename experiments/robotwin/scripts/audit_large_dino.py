"""G initialization and real-cache batch64 gradient/update/restore audit."""
import argparse
import copy
import hashlib
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from .dataset import Demonstrations, BatchAdapter
from .io_utils import sha256, write_json
from .model import build_policy, RMSFullProjection
from .protocol import ROOT, read_config, digest, learning_rate
from .train import random_state, restore_random_state, save_checkpoint
from .audit_visual_vae import assert_state_equal


def hashes(policy):
    return {k: hashlib.sha256(v.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
            for k, v in policy.state_dict().items()
            if not k.startswith(('model.backbone.', 'model.encoder_img_feat_input_proj.'))}


def cpu_state(value):
    if isinstance(value, torch.Tensor): return value.detach().cpu().clone()
    if isinstance(value, dict): return {k:cpu_state(v) for k,v in value.items()}
    if isinstance(value, list): return [cpu_state(v) for v in value]
    if isinstance(value, tuple): return tuple(cpu_state(v) for v in value)
    return value


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cache', type=Path)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--initialization-only', action='store_true')
    ap.add_argument('--historical-a', type=Path, required=True)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    c = read_config('experiment.json')
    assert c['method'] == 'G_full_dinov3_large'
    pin = json.loads((ROOT/c['backbone']/'provenance.json').read_text())
    assert pin['revision'] == c['backbone_revision'] and pin['repo_id'] == c['backbone_repo_id']
    assert {'config.json','model.safetensors'} <= pin['sha256'].keys()
    for name, expected_hash in pin['sha256'].items():
        assert sha256(ROOT/c['backbone']/name) == expected_hash, name
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    a = read_config('baseline_full.json')
    a['backbone'] = c['initialization_backbone']
    if 'lerobot_source' in c: a['lerobot_source'] = c['lerobot_source']
    torch.manual_seed(42)
    baseline = build_policy(a)
    expected = hashes(baseline)
    historical = json.loads(args.historical_a.read_text())['shared_tensor_sha256']
    historical = {k:v for k,v in historical.items() if not k.startswith('model.backbone.')}
    assert expected == historical, 'Reconstructed A differs from historical A initialization'
    rng = torch.get_rng_state().clone()
    del baseline
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    policy = build_policy(c)
    actual = hashes(policy)
    assert expected == actual
    assert torch.equal(rng, torch.get_rng_state())
    assert isinstance(policy.model.encoder_img_feat_input_proj, RMSFullProjection)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        expected_projection = torch.nn.Conv2d(1024,512,1,bias=True)
    assert_state_equal(policy.model.encoder_img_feat_input_proj.full.state_dict(), expected_projection.state_dict())
    projection_hash = hashlib.sha256(expected_projection.weight.detach().numpy().tobytes()).hexdigest()
    del expected_projection
    assert all(p.requires_grad for p in policy.model.backbone.parameters())
    result = dict(config_sha256=digest(c), common_parameter_hashes=actual,
                  common_initialization_matches_A=True, historical_A_matches=True,
                  historical_A_audit_sha256=sha256(args.historical_a), initialization_rng_matches_A=True,
                  backbone_provenance=pin, projection_isolated_seed42=True, projection_weight_sha256=projection_hash,
                  parameters=sum(p.numel() for p in policy.parameters()),
                  trainable_parameters=sum(p.numel() for p in policy.parameters() if p.requires_grad))
    write_json(args.output/'common_initialization.json', result)
    if args.initialization_only: return
    assert args.cache and sha256(args.cache/'manifest.json') == c['cache_manifest_sha256']
    data = Demonstrations(args.cache)
    assert len(data) == 36088 and len(data.manifest['episodes']) == 200
    for name, entry in data.manifest['files'].items():
        assert sha256(args.cache/name) == entry['sha256'], name
    write_json(args.output/'data_audit.json', {'status':'passed', 'files':len(data.manifest['files']),
                                              'manifest_sha256':sha256(args.cache/'manifest.json')})
    policy.to('cuda').train()
    adapter = BatchAdapter(c, data.manifest['statistics'], 'cuda')
    loader = iter(DataLoader(data,batch_size=64,shuffle=True,num_workers=4,
                            generator=torch.Generator().manual_seed(42)))
    optimizer = torch.optim.AdamW(policy.parameters(),lr=1e-4,betas=(.9,.999),eps=1e-8,weight_decay=1e-4)
    assert {id(p) for g in optimizer.param_groups for p in g['params']} == {id(p) for p in policy.parameters()}
    names = [n for n,p in policy.named_parameters() if n.startswith('model.backbone.')]
    representatives = [next(n for n in names if 'patch_embeddings' in n and n.endswith('weight'))]
    for layer in (0,11,23):
        representatives.append(next(n for n in names if f'layer.{layer}.' in n and n.endswith('weight')))
    parameters = dict(policy.named_parameters())
    def update(raw,step):
        optimizer.zero_grad(set_to_none=True)
        for group in optimizer.param_groups: group['lr']=learning_rate(c,step,28200)
        before = {n:parameters[n].detach().clone() for n in representatives}
        start=time.monotonic()
        loss, values=policy(adapter(raw)); assert torch.isfinite(loss)
        loss.backward()
        gradients={n:float(parameters[n].grad.norm()) for n in representatives}
        assert all(np.isfinite(v) and v>0 for v in gradients.values())
        torch.nn.utils.clip_grad_norm_(policy.parameters(),10,error_if_nonfinite=True)
        optimizer.step(); torch.cuda.synchronize()
        changes={n:float((parameters[n]-before[n]).detach().abs().max()) for n in representatives}
        assert all(v>0 for v in changes.values())
        record=dict(step=step+1,loss=float(loss.detach()),losses={k:float(v) for k,v in values.items()},
                    gradient_norms=gradients,max_weight_changes=changes,seconds=time.monotonic()-start)
        print(json.dumps(record),flush=True)
        return record
    records=[]; checkpoint=args.output/'preflight_restore.pt'
    for step in range(4):
        raw=next(loader)
        if step==3:
            policy.eval()
            prepared=adapter({k:v[:1] for k,v in raw.items()})
            with torch.no_grad():
                features=policy.model.backbone(prepared['observation.images.head_camera'])['feature_map']
                assert features.shape==(1,1024,14,14)
                assert policy.model.encoder_img_feat_input_proj(features).shape==(1,512,14,14)
                inference_before=policy.predict_action_chunk(prepared).clone()
            policy.train()
            save_checkpoint(checkpoint,dict(model=policy.state_dict(),optimizer=optimizer.state_dict(),rng=random_state()))
        records.append(update(raw,step))
    after={k:v.detach().cpu().clone() for k,v in policy.state_dict().items()}
    optimizer_after=cpu_state(optimizer.state_dict())
    payload=torch.load(checkpoint,map_location='cpu',weights_only=False)
    policy.load_state_dict(payload['model'],strict=True); optimizer.load_state_dict(payload['optimizer'])
    assert_state_equal(policy.state_dict(),payload['model'])
    assert_state_equal(optimizer.state_dict(),payload['optimizer'])
    policy.eval()
    with torch.no_grad(): assert_state_equal(inference_before,policy.predict_action_chunk(prepared))
    policy.train()
    restore_random_state(payload['rng']); del payload
    replay=update(raw,3)
    assert_state_equal(policy.state_dict(),after,rtol=1e-5,atol=3e-6)
    assert_state_equal(optimizer.state_dict(),optimizer_after,rtol=1e-5,atol=3e-6)
    assert abs(records[-1]['loss']-replay['loss'])<1e-5
    result.update(status='passed',batch64_updates=records,replayed_step4=replay,
                  optimizer_coverage_complete=True,strict_restore=True,rng_update_replay=True,
                  optimizer_update_replay=True,
                  patch_shape=[1,1024,14,14],strict_restore_inference_equal=True,
                  peak_cuda_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                  peak_cuda_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                  estimated_training_minutes=np.mean([r['seconds'] for r in records])*28200/60)
    write_json(args.output/'initialization_audit.json',result)
    checkpoint.unlink()

if __name__=='__main__': main()
