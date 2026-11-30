"""F real-cache batch64 x4 and checkpoint replay preflight (never formal weights)."""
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
from .model import build_policy
from .protocol import EXP, read_config, digest, learning_rate
from .train import random_state, restore_random_state, save_checkpoint
from .visual_vae import training_loss, gradient_norms


def assert_state_equal(a, b, rtol=0, atol=0):
    if isinstance(a, torch.Tensor):
        torch.testing.assert_close(a.cpu(), b.cpu(), rtol=rtol, atol=atol)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a: assert_state_equal(a[k], b[k], rtol, atol)
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b): assert_state_equal(x, y, rtol, atol)
    else:
        assert a == b


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    config = read_config('experiment.json')
    assert config['method'] == 'F_vae_latent128'
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    assert sha256(args.cache/'manifest.json') == config['cache_manifest_sha256']
    data = Demonstrations(args.cache)
    assert len(data) == 36088 and len(data.manifest['episodes']) == 200
    for name, entry in data.manifest['files'].items():
        assert sha256(args.cache/name) == entry['sha256'], name
    policy = build_policy(config, 'cuda')
    p = policy.model.encoder_img_feat_input_proj
    common = {k: hashlib.sha256(v.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
              for k, v in policy.state_dict().items() if 'encoder_img_feat_input_proj' not in k}
    historical = json.loads((EXP/'reports/e_patch_weight_20_v1/remote/initialization_audit.json').read_text())
    expected = {k: v for k, v in historical['common_parameter_hashes'].items()
                if 'encoder_img_feat_input_proj' not in k}
    assert common == expected
    adapter = BatchAdapter(config, data.manifest['statistics'], 'cuda')
    loader = iter(DataLoader(data, batch_size=64, shuffle=True, num_workers=4,
                            generator=torch.Generator().manual_seed(42)))
    raw = next(loader)
    prepared = adapter({k:v[:2] for k,v in raw.items()})
    # Each loss's gradient paths are checked separately on actual camera inputs.
    policy.train(); p.begin()
    action_loss, _ = policy(prepared)
    action_loss.backward()
    action_norms = gradient_norms(policy)
    assert all(action_norms[k] > 0 for k in ('visual_encoder','visual_mu','visual_projection','backbone'))
    policy.zero_grad(set_to_none=True); p.begin()
    policy(prepared)
    rec = torch.stack([x[0] for x in p.losses]).mean()
    rec.backward()
    rec_norms = gradient_norms(policy)
    assert all(rec_norms[k] > 0 for k in ('visual_encoder','visual_decoder','backbone'))
    del action_loss, rec
    p.begin(); policy.zero_grad(set_to_none=True)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-4, betas=(.9,.999), eps=1e-8, weight_decay=1e-4)
    records = []

    def update(batch, step):
        policy.train(); optimizer.zero_grad(set_to_none=True)
        for group in optimizer.param_groups: group['lr'] = learning_rate(config, step, 28200)
        start = time.monotonic()
        loss, values = training_loss(policy, adapter(batch), capture=True)
        assert torch.isfinite(loss)
        loss.backward()
        norms = gradient_norms(policy)
        assert all(v > 0 and np.isfinite(v) for v in norms.values())
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 10, error_if_nonfinite=True)
        optimizer.step(); torch.cuda.synchronize()
        record = {'step': step+1, 'loss': float(loss.detach()), 'losses': values,
                  'gradients': norms, 'cameras': dict(zip(config['cameras'], p.records)),
                  'seconds': time.monotonic()-start}
        print(json.dumps(record), flush=True)
        return record

    checkpoint = args.output/'preflight_restore.pt'
    for step in range(4):
        if step: raw = next(loader)
        if step == 3:
            policy.eval(); p.begin()
            with torch.no_grad(): before = policy.predict_action_chunk(prepared).clone()
            save_checkpoint(checkpoint, {'model': policy.state_dict(), 'optimizer': optimizer.state_dict(), 'rng': random_state()})
        records.append(update(raw, step))
    after = copy.deepcopy({k:(v.cpu() if isinstance(v,torch.Tensor) else v) for k,v in policy.state_dict().items()})
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    policy.load_state_dict(payload['model'], strict=True); optimizer.load_state_dict(payload['optimizer'])
    assert_state_equal(policy.state_dict(), payload['model'])
    assert_state_equal(optimizer.state_dict(), payload['optimizer'])
    policy.eval(); p.begin()
    with torch.no_grad(): assert_state_equal(before, policy.predict_action_chunk(prepared))
    restore_random_state(payload['rng']); del payload
    replay = update(raw, 3)
    assert_state_equal(policy.state_dict(), after, rtol=1e-5, atol=3e-6)
    assert abs(records[-1]['loss']-replay['loss']) < 1e-5
    del after
    policy.eval(); p.begin(False)
    with torch.no_grad():
        a = policy.predict_action_chunk(prepared)
        state = torch.get_rng_state().clone(); visual_state = p.generator.get_state().clone()
        cuda_state = torch.cuda.get_rng_state().clone()
        p.begin(True); b = policy.predict_action_chunk(prepared)
        assert_state_equal(a,b)
        assert torch.equal(state,torch.get_rng_state()) and torch.equal(visual_state,p.generator.get_state())
        assert torch.equal(cuda_state,torch.cuda.get_rng_state())
        assert len(p.records) == 3
        p.intervention = 'zero'; zero = policy.predict_action_chunk(prepared)
        delta = (a-zero).abs().max().item(); assert delta > 1e-6
        p.intervention = 'normal'
    result = {'status':'passed','config_sha256':digest(config),'cache_sha256':sha256(args.cache/'manifest.json'),
              'common_initialization_matches_E':True,'common_parameter_hashes':common,
              'batch64_updates':records,'replayed_step4':replay,
              'optimizer_state_restored_exact':True,'optimizer_rng_replay_within_tolerance':True,
              'strict_save_load_actions_exact':True,'logging_action_rng_invariant':True,
              'action_gradient_norms':action_norms,'reconstruction_gradient_norms':rec_norms,
              'mu_zero_action_max_delta':delta,'parameters':sum(v.numel() for v in policy.parameters()),
              'inference_parameters':sum(v.numel() for v in policy.parameters())-sum(v.numel() for v in p.decoder.parameters()),
              'peak_cuda_allocated_gib':torch.cuda.max_memory_allocated()/2**30,
              'estimated_training_minutes':np.mean([v['seconds'] for v in records])*28200/60}
    write_json(args.output/'initialization_audit.json', result)
    checkpoint.unlink()


if __name__ == '__main__':
    main()
