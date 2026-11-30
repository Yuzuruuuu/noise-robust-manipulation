"""E admission gate on the actual cached three-camera batch and historical B code."""
import argparse
import copy
import hashlib
import importlib.util
import json
import platform
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .dataset import BatchAdapter, Demonstrations
from .io_utils import sha256, write_json
from .model import build_policy
from .patch_weight import gradient_norms, start_capture, weight_statistics
from .protocol import digest, learning_rate, read_config
from .train import random_state, restore_random_state, save_checkpoint


def hashes(policy):
    return {k: hashlib.sha256(v.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
            for k, v in policy.state_dict().items()}


def equal_rng(a, b):
    assert torch.equal(a['torch'], b['torch'])
    assert len(a['cuda']) == len(b['cuda'])
    assert all(torch.equal(x, y) for x, y in zip(a['cuda'], b['cuda']))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--b-run', type=Path, required=True)
    p.add_argument('--b-model', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    config = read_config('experiment.json')
    assert config['method'] == 'E_lowrank_patch_weight'
    data = Demonstrations(args.cache)
    b_run = json.loads((args.b_run/'run.json').read_text())
    assert sha256(args.cache/'manifest.json') == b_run['fingerprint']['cache_sha256']
    assert data.manifest['statistics'] == json.loads((args.b_run/'statistics.json').read_text())
    assert len(data) == 36088 and len(data.manifest['episodes']) == 200
    for name, record in data.manifest['files'].items():
        assert sha256(args.cache/name) == record['sha256'], name
    assert sha256(args.b_model) == b_run['fingerprint']['model_sha256']
    spec = importlib.util.spec_from_file_location(
        'experiments.robotwin.scripts.historical_b_model', args.b_model)
    historical = importlib.util.module_from_spec(spec); spec.loader.exec_module(historical)
    # Use the exact historical config and model, not B's trained checkpoint.
    torch.manual_seed(42)
    b = historical.build_policy(b_run['config'], 'cuda')
    b_rng = random_state()
    b_hashes = hashes(b)
    batch = next(iter(DataLoader(data, batch_size=2, shuffle=False)))
    adapter = BatchAdapter(config, data.manifest['statistics'], 'cuda')
    prepared = adapter(batch)
    b.eval()
    with torch.no_grad():
        expected_actions = b.predict_action_chunk(prepared).clone()
        b_features = [b.model.backbone(prepared[k])['feature_map'] for k in b.config.image_features]
        expected_projection = [b.model.encoder_img_feat_input_proj(x).clone() for x in b_features]
    b.train(); loss_rng = random_state()
    with torch.no_grad(): expected_loss = float(b(prepared)[0])
    del b
    torch.cuda.empty_cache()
    torch.manual_seed(42)
    policy = build_policy(config, 'cuda')
    equal_rng(b_rng, random_state())
    e_hashes = hashes(policy)
    common = {k: v for k, v in e_hashes.items() if '.gate.' not in k}
    assert common == b_hashes
    projection = policy.model.encoder_img_feat_input_proj
    assert sum(p.numel() for p in projection.gate.parameters()) == 8321
    assert policy.config.pre_norm is False
    policy.eval()
    with torch.no_grad():
        start_capture(policy)
        actual_actions = policy.predict_action_chunk(prepared)
        torch.testing.assert_close(actual_actions, expected_actions, rtol=1e-6, atol=1e-6)
        assert len(projection.captured_weights) == 3
        assert all(torch.equal(w, torch.ones_like(w)) for w in projection.captured_weights)
        initial_stats = weight_statistics(projection, config['cameras'])
        for features, target in zip(b_features, expected_projection):
            torch.testing.assert_close(projection(features), target, rtol=0, atol=0)
        # A deliberately spatially nonuniform content scale must affect ACT actions.
        def spatial_scale(module, inputs, output):
            return output * torch.linspace(.1, 1.9, 196, device=output.device).reshape(1, 1, 14, 14)
        handle = projection.register_forward_hook(spatial_scale)
        changed = policy.predict_action_chunk(prepared)
        handle.remove()
        nonuniform_action_delta = float((changed - actual_actions).abs().max())
        assert nonuniform_action_delta > 1e-6
    policy.train(); restore_random_state(loss_rng)
    with torch.no_grad(): actual_loss = float(policy(prepared)[0])
    assert abs(expected_loss - actual_loss) <= 1e-5
    del b_features, expected_projection
    optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-4, betas=(.9, .999), eps=1e-8, weight_decay=1e-4)
    loader = iter(DataLoader(data, batch_size=64, shuffle=True,
                            generator=torch.Generator().manual_seed(42), num_workers=0))
    records = []
    original_hidden = projection.gate[0].weight.detach().clone()
    original_output = projection.gate[2].weight.detach().clone()
    restore_path = args.output.parent/'audit_resume.pt'

    def update(raw, step):
        policy.train(); optimizer.zero_grad(set_to_none=True)
        for group in optimizer.param_groups: group['lr'] = learning_rate(config, step, 28200)
        start_capture(policy)
        loss, _ = policy(adapter(raw)); assert torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in policy.parameters())
        norms = gradient_norms(policy)
        assert all(norms[n] > 0 for n in ('gate_output', 'down', 'up', 'backbone', 'act_encoder', 'action_head'))
        if step: assert norms['gate_hidden'] > 0
        stats = weight_statistics(projection, config['cameras'])
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 10, error_if_nonfinite=True)
        optimizer.step()
        return {'step': step+1, 'loss': float(loss.detach()), 'gradients': norms, 'weights': stats}

    for step in range(4):
        raw = next(loader)
        if step == 3:
            policy.eval()
            with torch.no_grad(): before_resume_actions = policy.predict_action_chunk(prepared).clone()
            save_checkpoint(restore_path, {'model': policy.state_dict(), 'optimizer': optimizer.state_dict(),
                                           'rng': random_state()})
        records.append(update(raw, step))
    assert not torch.equal(original_output, projection.gate[2].weight)
    assert not torch.equal(original_hidden, projection.gate[0].weight)
    after_four = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
    payload = torch.load(restore_path, map_location='cpu', weights_only=False)
    policy.load_state_dict(payload['model'], strict=True); optimizer.load_state_dict(payload['optimizer'])
    for name, value in policy.state_dict().items():
        torch.testing.assert_close(value.cpu(), payload['model'][name], rtol=0, atol=0)
    restored_optimizer = optimizer.state_dict()
    assert restored_optimizer['param_groups'] == payload['optimizer']['param_groups']
    for index, state in payload['optimizer']['state'].items():
        for name, value in state.items():
            torch.testing.assert_close(restored_optimizer['state'][index][name].cpu(), value, rtol=0, atol=0)
    policy.eval()
    with torch.no_grad():
        torch.testing.assert_close(before_resume_actions, policy.predict_action_chunk(prepared), rtol=0, atol=0)
    restore_random_state(payload['rng']); del payload
    replay = update(raw, 3)
    replay_differences = {k: float((v.detach().cpu() - after_four[k]).abs().max())
                          for k, v in policy.state_dict().items() if v.is_floating_point()}
    write_json(args.output.parent/'replay_diagnostics.json', {
        'first_step4': records[-1], 'replay_step4': replay,
        'parameter_max_abs_differences': replay_differences})
    # FP32 CUDA backward is not bitwise deterministic under B's runtime settings.
    # The restored model/optimizer and pre-update actions above must be exact;
    # the repeated backward/update is checked numerically and its errors retained.
    for name, value in policy.state_dict().items():
        torch.testing.assert_close(value.cpu(), after_four[name], rtol=1e-5, atol=3e-6)
    assert abs(records[-1]['loss'] - replay['loss']) <= 1e-5
    del after_four
    policy.eval()
    with torch.no_grad():
        start_capture(policy)
        logged = policy.predict_action_chunk(prepared)
        maps = [w.clone() for w in projection.captured_weights]
        assert any(float((w[0]-w[1]).abs().max()) > 0 for w in maps)
        learned_stats = weight_statistics(projection, config['cameras'])
        rng = random_state()
        unlogged = policy.predict_action_chunk(prepared)
        equal_rng(rng, random_state())
        torch.testing.assert_close(logged, unlogged, rtol=0, atol=0)
        save_checkpoint(restore_path, {'model': policy.state_dict(), 'optimizer': optimizer.state_dict()})
        payload = torch.load(restore_path, map_location='cpu', weights_only=False)
        policy.load_state_dict(payload['model'], strict=True); optimizer.load_state_dict(payload['optimizer'])
        torch.testing.assert_close(logged, policy.predict_action_chunk(prepared), rtol=0, atol=0)
    restore_path.unlink()
    result = {'status': 'passed', 'config_sha256': digest(config),
              'cache_sha256': sha256(args.cache/'manifest.json'), 'statistics_match_B': True,
              'historical_B_model_sha256': sha256(args.b_model),
              'common_parameter_count': len(common), 'common_parameter_hashes': common,
              'identical_common_initialization': True, 'construction_cpu_cuda_rng_unchanged': True,
              'initial_projection_equal': True, 'initial_actions_max_delta': float((actual_actions-expected_actions).abs().max()),
              'initial_loss_B': expected_loss, 'initial_loss_E': actual_loss,
              'initial_weights': initial_stats, 'pre_norm': policy.config.pre_norm,
              'nonuniform_gate_action_max_delta': nonuniform_action_delta,
              'batch64_updates': records, 'replayed_step4': replay,
              'optimizer_state_restored_exact': True, 'optimizer_rng_replay_within_tolerance': True,
              'replay_parameter_max_abs_delta': max(replay_differences.values()),
              'replay_tolerance': {'rtol': 1e-5, 'atol': 3e-6},
              'strict_save_load_actions_exact': True,
              'logging_action_rng_invariant': True, 'weights_depend_on_input': True,
              'learned_weights': learned_stats, 'added_parameters': 8321,
              'peak_cuda_allocated_gib': torch.cuda.max_memory_allocated()/2**30,
              'environment': {'torch': torch.__version__, 'cuda': torch.version.cuda,
                              'python': platform.python_version(), 'gpu': torch.cuda.get_device_name()}}
    write_json(args.output, result)
    print(json.dumps({k:v for k,v in result.items() if k != 'common_parameter_hashes'}), flush=True)


if __name__ == '__main__':
    main()
